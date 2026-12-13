#include "rocmfpx/kernels.hpp"
#include "rocmfpx/usb4.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rocmfpx {

namespace {

static constexpr int WAVE_SIZE = 32;

// -----------------------------------------------------------------------------
// Exact Device Helpers for ROCmFPX, ROCmTrellis, Q6_K, Q8_0, BF16/FP16
// -----------------------------------------------------------------------------

__device__ __forceinline__ float dev_fp16_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ uint16_t dev_f32_to_fp16_bits(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float dev_bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

__device__ __forceinline__ float dev_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = u < 8u;
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    const float f = __uint_as_float(bits);
    return sub ? (f - (1.0f / 128.0f)) : f;
}

__device__ __forceinline__ uint32_t dev_trellis_mul_u24(uint32_t s) {
    uint32_t lo = __umul24(s, TRELLIS_MUL_LO);
    uint32_t hi = __umul24(s, TRELLIS_MUL_HI);
    return lo + (hi << 24);
}

template <uint32_t k_bits>
__device__ __forceinline__ int32_t dev_trellis_pack4(uint32_t bits) {
    const uint32_t s0 = bits & 0x3FFFu;
    const uint32_t s1 = __builtin_amdgcn_ubfe(bits, 1u * k_bits, 14u);
    const uint32_t s2 = __builtin_amdgcn_ubfe(bits, 2u * k_bits, 14u);
    const uint32_t s3 = __builtin_amdgcn_ubfe(bits, 3u * k_bits, 14u);
    const uint32_t u0 = dev_trellis_mul_u24(s0);
    const uint32_t u1 = dev_trellis_mul_u24(s1);
    const uint32_t u2 = dev_trellis_mul_u24(s2);
    const uint32_t u3 = dev_trellis_mul_u24(s3);
    uint32_t p02 = __builtin_amdgcn_sad_u8(u0, 0u, 0x02030203u);
    p02 = __builtin_amdgcn_sad_hi_u8(u2, 0u, p02);
    uint32_t p13 = __builtin_amdgcn_sad_u8(u1, 0u, 0x02030203u);
    p13 = __builtin_amdgcn_sad_hi_u8(u3, 0u, p13);
    return (int32_t) (((p02 >> 2) & 0x00FF00FFu) | ((p13 << 6) & 0xFF00FF00u));
}

template <uint32_t k_bits, bool swizzled>
__device__ __forceinline__ uint32_t dev_trellis_load_word(const uint32_t * base, uint32_t wi) {
    if constexpr (swizzled) {
        return base[wi * 16u];
    } else {
        return base[wi];
    }
}

template <uint32_t k_bits, bool swizzled>
__device__ __forceinline__ int32_t dev_trellis_unpack4_at(const uint32_t * blk_base, uint32_t j) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const uint32_t p  = (32u - 14u + k_bits) + j * k_bits;
    const uint32_t wi = p >> 5;
    const uint32_t sh = p & 31u;
    const uint32_t lo = dev_trellis_load_word<k_bits, swizzled>(blk_base, wi);
    uint32_t bits = lo;
    if (sh != 0u) {
        const uint32_t hi = (wi + 1u < nwords) ? dev_trellis_load_word<k_bits, swizzled>(blk_base, wi + 1u) : 0u;
        bits = __builtin_amdgcn_alignbit(hi, lo, sh);
    }
    return dev_trellis_pack4<k_bits>(bits);
}

__device__ __forceinline__ int2 dev_rocmi4_unpack_nibbles(uint32_t q4) {
    const uint32_t even = q4 & 0x0F0F0F0Fu;
    const uint32_t odd  = (q4 >> 4) & 0x0F0F0F0Fu;
    return make_int2((int) (even | ((even & 0x08080808u) * 0x1Eu)),
                     (int) (odd  | ((odd  & 0x08080808u) * 0x1Eu)));
}

__device__ __constant__ int8_t c_fp4_e2m1_x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __constant__ uint64_t c_rocme8_table[256] = ROCME8_TABLE_U64_INIT;

__device__ __constant__ uint32_t c_sign4_mask[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu
};

__device__ __constant__ uint32_t c_sign4_add[16] = {
    0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
    0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
    0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
    0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u
};

__device__ __constant__ int8_t c_rocmfp2_lut[4] = { -4, -1, 1, 4 };

__device__ __forceinline__ int8_t dev_rocmfp6_i8(uint32_t c) {
    const uint32_t m = c & 31u;
    const int32_t  neg = (m == 0u) ? -32 : -(int32_t) m;
    return (int8_t) ((c & 32u) ? neg : (int32_t) m);
}

__device__ __forceinline__ int2 dev_rocme8_unpack8(uint8_t signs, uint8_t idx) {
    const uint64_t m8   = c_rocme8_table[idx];
    const uint32_t lo   = (uint32_t) (m8 & 0xFFFFFFFFu);
    const uint32_t hi   = (uint32_t) (m8 >> 32);
    const uint32_t s_lo = signs & 0x0Fu;
    const uint32_t s_hi = signs >> 4;
    // All magnitude bytes in c_rocme8_table are in [4..30] (never 0), so byte-wise (~m + 1) has zero cross-byte carry.
    return make_int2((int32_t) ((lo ^ c_sign4_mask[s_lo]) + c_sign4_add[s_lo]),
                     (int32_t) ((hi ^ c_sign4_mask[s_hi]) + c_sign4_add[s_hi]));
}

__device__ __forceinline__ int32_t dev_rocmfp2_unpack4(uint8_t byte) {
    const uint32_t b0 = (uint8_t) c_rocmfp2_lut[(byte >> 0) & 3u];
    const uint32_t b1 = (uint8_t) c_rocmfp2_lut[(byte >> 2) & 3u];
    const uint32_t b2 = (uint8_t) c_rocmfp2_lut[(byte >> 4) & 3u];
    const uint32_t b3 = (uint8_t) c_rocmfp2_lut[(byte >> 6) & 3u];
    return (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int32_t dev_rocmfp6_unpack4(uint32_t v24) {
    // Pure branchless SWAR 4-byte decode (0..31 -> +m, 32 -> -32, 33..63 -> -m): ZERO constant-memory LUT loads!
    const uint32_t p = (v24 & 0x00003Fu)
                     | ((v24 & 0x000FC0u) << 2)
                     | ((v24 & 0x03F000u) << 4)
                     | ((v24 & 0xFC0000u) << 6);
    const uint32_t m    = p & 0x1F1F1F1Fu;
    const uint32_t s    = p & 0x20202020u;
    const uint32_t nz   = (m + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t meff = m | (s & ~(nz >> 2));
    const uint32_t add1 = s >> 5;
    const uint32_t mask = add1 * 0xFFu;
    return (int32_t) ((meff ^ mask) + add1);
}

__device__ __forceinline__ int dev_sdot4(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c + (int)(int8_t)(a & 0xFF) * (int)(int8_t)(b & 0xFF)
             + (int)(int8_t)((a >> 8) & 0xFF) * (int)(int8_t)((b >> 8) & 0xFF)
             + (int)(int8_t)((a >> 16) & 0xFF) * (int)(int8_t)((b >> 16) & 0xFF)
             + (int)(int8_t)((a >> 24) & 0xFF) * (int)(int8_t)((b >> 24) & 0xFF);
#endif
}

__device__ __forceinline__ float dev_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float dev_warp_reduce_max(float v) {
#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset, WAVE_SIZE));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Bandwidth-Saturated ROCmFPX -> BF16 Dequantizer (Raw & AMD_TILE16_SWIZ)
// -----------------------------------------------------------------------------

template <uint32_t k_bits, bool swizzled>
__global__ void k_dequant_trellis_to_bf16(const uint32_t * __restrict__ src,
                                          uint16_t * __restrict__ dst_bf16,
                                          int64_t n_rows, int64_t n_cols) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = n_cols / 256;

    if constexpr (swizzled) {
        // Each block handles one tile of 16 rows x 1 K-block (256 cols):
        // Phase 1: threadIdx.x in [0..15] = row_in_tile (100% coalesced 64B reads!),
        // Phase 2: LDS transpose -> 100% coalesced 128-bit uint4 BF16 writes!
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x; // 0..15
        const int g = threadIdx.y; // 0..15 (handles j = g*16 + 0,4,8,12)
        const int64_t row = tile * 16 + r;

        __shared__ uint32_t smem[16][128]; // 16 rows x 256 bf16 (packed u32 pairs) = 8 KB
        if (row < n_rows) {
            const uint32_t * blk = src + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t j = (uint32_t) (g * 16 + q * 4);
                const int32_t packed = dev_trellis_unpack4_at<k_bits, true>(blk, j);
                const uint32_t p01 = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (packed & 0xFF))
                                   | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 8) & 0xFF)) << 16);
                const uint32_t p23 = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 16) & 0xFF))
                                   | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 24) & 0xFF)) << 16);
                smem[r][g * 8 + q * 2 + 0] = p01;
                smem[r][g * 8 + q * 2 + 1] = p23;
            }
        }
        __syncthreads();
        const int tid = g * 16 + r; // 0..255
        const int rr  = tid >> 4;   // 0..15
        const int c16 = tid & 15;   // 0..15 (16 BF16 = 2x uint4)
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            const uint4 * src4 = (const uint4 *) smem[rr];
            uint4 * dst4 = (uint4 *) (dst_bf16 + orow * n_cols + bk * 256);
            dst4[c16 * 2 + 0] = src4[c16 * 2 + 0];
            dst4[c16 * 2 + 1] = src4[c16 * 2 + 1];
        }
    } else {
        // Raw row-major: 64 threads per block handle 1 (row, bk) = 256 weights (4 weights/thread).
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x;
        if (row >= n_rows) return;
        const uint32_t * blk = src + (row * n_blocks_k + bk) * nwords;
        const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
        const uint32_t j = threadIdx.x * 4u;
        const int32_t packed = dev_trellis_unpack4_at<k_bits, false>(blk, j);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 256 + j;
        out[0] = dev_f32_to_bf16_bits(d * (float) (int8_t) (packed & 0xFF));
        out[1] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 8) & 0xFF));
        out[2] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 16) & 0xFF));
        out[3] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 24) & 0xFF));
    }
}

template <bool swizzled, bool is_fp4>
__global__ void k_dequant_rocmi4_to_bf16(const uint8_t * __restrict__ src,
                                         uint16_t * __restrict__ dst_bf16,
                                         int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 32;
    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x; // 0..15 (row in tile)
        const int w = threadIdx.y; // 0..3  (u32 word in block -> 4 low + 4 high weights)
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16]; // 16 rows x 32 bf16 = 1 KB
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint32_t q4 = ((const uint32_t *) tb)[w * 16 + r];
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * (is_fp4 ? 0.5f : 1.0f);
            if constexpr (is_fp4) {
                const uint8_t b0 = (uint8_t) (q4 & 0xFFu), b1 = (uint8_t) ((q4 >> 8) & 0xFFu);
                const uint8_t b2 = (uint8_t) ((q4 >> 16) & 0xFFu), b3 = (uint8_t) ((q4 >> 24) & 0xFFu);
                smem[r][w * 2 + 0]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b0 & 15])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b1 & 15]) << 16);
                smem[r][w * 2 + 1]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b2 & 15])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b3 & 15]) << 16);
                smem[r][8 + w * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b0 >> 4])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b1 >> 4]) << 16);
                smem[r][8 + w * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b2 >> 4])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b3 >> 4]) << 16);
            } else {
                const int2 v = dev_rocmi4_unpack_nibbles(q4);
                smem[r][w * 2 + 0]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.x & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 8) & 0xFF)) << 16);
                smem[r][w * 2 + 1]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 16) & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 24) & 0xFF)) << 16);
                smem[r][8 + w * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.y & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 8) & 0xFF)) << 16);
                smem[r][8 + w * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 16) & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 24) & 0xFF)) << 16);
            }
        }
        __syncthreads();
        const int tid = w * 16 + r; // 0..63
        const int rr  = tid >> 2;   // 0..15
        const int c4  = tid & 3;    // 0..3 (8 BF16 = uint4)
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst_bf16 + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int w = threadIdx.x; // 0..3
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 17;
        uint32_t q4;
        memcpy(&q4, blk + w * 4, 4);
        const float d = dev_ue4m3_to_f32(blk[16]) * (is_fp4 ? 0.5f : 1.0f);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32;
        if constexpr (is_fp4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t b = (uint8_t) ((q4 >> (8 * i)) & 0xFFu);
                out[w * 4 + i]      = dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b & 0x0Fu]);
                out[16 + w * 4 + i] = dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b >> 4]);
            }
        } else {
            const int2 v = dev_rocmi4_unpack_nibbles(q4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                out[w * 4 + i]      = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> (8 * i)) & 0xFF));
                out[16 + w * 4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> (8 * i)) & 0xFF));
            }
        }
    }
}

template <bool swizzled>
__global__ void k_dequant_rocme8_to_bf16(const uint8_t * __restrict__ src,
                                         uint16_t * __restrict__ dst_bf16,
                                         int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 32;
    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x; // 0..15 (row in tile)
        const int g = threadIdx.y; // 0..3  (8-weight group in block)
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16]; // 16 rows x 32 bf16 = 1 KB
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float d      = dev_ue4m3_to_f32(tb[128 + r]) * ROCME8_SCALE_SHIFT;
            const int2 v = dev_rocme8_unpack8((uint8_t) ((sv >> (8 * g)) & 0xFFu),
                                              (uint8_t) ((iv >> (8 * g)) & 0xFFu));
            smem[r][g * 4 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.x & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 24) & 0xFF)) << 16);
            smem[r][g * 4 + 2] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.y & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 3] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 24) & 0xFF)) << 16);
        }
        __syncthreads();
        const int tid = g * 16 + r; // 0..63
        const int rr  = tid >> 2;   // 0..15
        const int c4  = tid & 3;    // 0..3
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst_bf16 + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int g = threadIdx.x; // 0..3
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 9;
        const float d = dev_ue4m3_to_f32(blk[8]) * ROCME8_SCALE_SHIFT;
        const int2 v = dev_rocme8_unpack8(blk[g], blk[4 + g]);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> (8 * i)) & 0xFF));
            out[4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> (8 * i)) & 0xFF));
        }
    }
}

template <bool swizzled>
__global__ void k_dequant_rocmfp2_to_bf16(const uint8_t * __restrict__ src,
                                          uint16_t * __restrict__ dst_bf16,
                                          int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 32;
    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x; // 0..15
        const int g = threadIdx.y; // 0..3 (8 weights/thread: half = g>>1, sub = g&1)
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16];
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const int half = g >> 1;
            const int sub  = g & 1;
            const uint32_t qw = ((const uint32_t *) tb)[half * 16 + r];
            const uint16_t ev = ((const uint16_t *) (tb + 128))[r];
            const float d = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu));
            const int32_t p0 = dev_rocmfp2_unpack4((uint8_t) ((qw >> (sub * 16)) & 0xFFu));
            const int32_t p1 = dev_rocmfp2_unpack4((uint8_t) ((qw >> (sub * 16 + 8)) & 0xFFu));
            smem[r][g * 4 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p0 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 24) & 0xFF)) << 16);
            smem[r][g * 4 + 2] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p1 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 3] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 24) & 0xFF)) << 16);
        }
        __syncthreads();
        const int tid = g * 16 + r;
        const int rr  = tid >> 2;
        const int c4  = tid & 3;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst_bf16 + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int g = threadIdx.x; // 0..3
        const int half = g >> 1;
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 10;
        const float d = dev_ue4m3_to_f32(blk[8 + half]);
        const int32_t p0 = dev_rocmfp2_unpack4(blk[g * 2]);
        const int32_t p1 = dev_rocmfp2_unpack4(blk[g * 2 + 1]);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> (8 * i)) & 0xFF));
            out[4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> (8 * i)) & 0xFF));
        }
    }
}

template <bool swizzled>
__global__ void k_dequant_rocmfp6_to_bf16(const uint8_t * __restrict__ src,
                                          uint16_t * __restrict__ dst_bf16,
                                          int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 32;
    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x; // 0..15
        const int g = threadIdx.y; // 0..3 (8 weights/thread)
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16];
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint32_t * q32 = (const uint32_t *) tb;
            const int half = g >> 1;
            const int sub  = g & 1;
            const uint16_t ev = ((const uint16_t *) (tb + 384))[r];
            const float d = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu));
            const uint32_t w0 = q32[(half * 3 + 0) * 16 + r];
            const uint32_t w1 = q32[(half * 3 + 1) * 16 + r];
            const uint32_t w2 = q32[(half * 3 + 2) * 16 + r];
            const uint32_t v0 = sub ? ((w1 >> 16) | ((w2 & 0xFFu) << 16)) : (w0 & 0xFFFFFFu);
            const uint32_t v1 = sub ? (w2 >> 8)                           : ((w0 >> 24) | ((w1 & 0xFFFFu) << 8));
            const int32_t p0 = dev_rocmfp6_unpack4(v0);
            const int32_t p1 = dev_rocmfp6_unpack4(v1);
            smem[r][g * 4 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p0 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 24) & 0xFF)) << 16);
            smem[r][g * 4 + 2] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p1 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 3] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 24) & 0xFF)) << 16);
        }
        __syncthreads();
        const int tid = g * 16 + r;
        const int rr  = tid >> 2;
        const int c4  = tid & 3;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst_bf16 + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int g = threadIdx.x; // 0..3
        const int half = g >> 1;
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 26;
        const float d = dev_ue4m3_to_f32(blk[24 + half]);
        const uint8_t * p = blk + g * 6;
        const uint32_t v0 = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        const uint32_t v1 = (uint32_t) p[3] | ((uint32_t) p[4] << 8) | ((uint32_t) p[5] << 16);
        const int32_t p0 = dev_rocmfp6_unpack4(v0);
        const int32_t p1 = dev_rocmfp6_unpack4(v1);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> (8 * i)) & 0xFF));
            out[4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> (8 * i)) & 0xFF));
        }
    }
}

__global__ void k_dequant_q6k_to_bf16(const uint8_t * __restrict__ src,
                                      uint16_t * __restrict__ dst_bf16,
                                      int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 256;
    const int64_t row = blockIdx.y;
    const int64_t bk  = blockIdx.x;
    if (row >= n_rows || bk >= n_blocks_k) return;

    // 64 threads handle 256 elements (4 elements per thread: 2 halves x 2 offsets).
    const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 210;
    const uint8_t * ql  = blk;
    const uint8_t * qh  = blk + 128;
    const int8_t *  sc  = (const int8_t *) (blk + 192);
    uint16_t d_bits;
    memcpy(&d_bits, blk + 208, 2);
    const float d = dev_fp16_bits_to_f32(d_bits);

    const int tid = threadIdx.x; // 0..63
    const int n   = tid >> 5;    // 0 or 1 (which 128-elem half)
    const int l   = tid & 31;    // 0..31
    const uint8_t * ql_n = ql + 64 * n;
    const uint8_t * qh_n = qh + 32 * n;
    const int8_t *  sc_n = sc + 8 * n;
    const int is = l >> 4;

    const int q1 = (int) ((ql_n[l]      & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
    const int q2 = (int) ((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
    const int q3 = (int) ((ql_n[l]      >> 4)    | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
    const int q4 = (int) ((ql_n[l + 32] >> 4)    | (((qh_n[l] >> 6) & 3u) << 4)) - 32;

    uint16_t * out = dst_bf16 + row * n_cols + bk * 256 + 128 * n;
    out[l +  0] = dev_f32_to_bf16_bits(d * (float) sc_n[is + 0] * (float) q1);
    out[l + 32] = dev_f32_to_bf16_bits(d * (float) sc_n[is + 2] * (float) q2);
    out[l + 64] = dev_f32_to_bf16_bits(d * (float) sc_n[is + 4] * (float) q3);
    out[l + 96] = dev_f32_to_bf16_bits(d * (float) sc_n[is + 6] * (float) q4);
}

__device__ __forceinline__ int32_t dev_q6k_unpack4(uint32_t ql4, uint32_t qh4, int ql_sh, int qh_sh) {
    const uint32_t u6 = ((ql4 >> ql_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4);
    const uint32_t m  = (~u6) & 0x20202020u;
    return (int32_t) ((u6 & 0x1F1F1F1Fu) | m | (m << 1) | (m << 2));
}

__global__ void k_dequant_q6k_swiz_to_bf16(const uint8_t * __restrict__ src,
                                           uint16_t * __restrict__ dst_bf16,
                                           int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 256;
    const int64_t tile = blockIdx.y;
    const int64_t bk   = blockIdx.x;
    const int r = threadIdx.x; // 0..15 (row in tile, 100% 64B coalesced!)
    const int g = threadIdx.y; // 0..15 (n=g>>3, qg=(g>>1)&3, half16=g&1 -> 16 weights/thread)
    const int64_t row = tile * 16 + r;

    __shared__ uint32_t smem[16][128]; // 16 rows x 256 bf16 = 8 KB
    if (row < n_rows) {
        const uint8_t * tb   = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
        const uint32_t * ql32 = (const uint32_t *) tb;
        const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
        const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
        const float d = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);

        const int n      = g >> 3;
        const int qg     = (g >> 1) & 3;
        const int half16 = g & 1;
        const int sc_idx = 8 * n + 2 * qg + half16;
        const float dsc  = d * (float) (int8_t) ((sc32[(sc_idx >> 2) * 16 + r] >> ((sc_idx & 3) * 8)) & 0xFFu);
        const int ql_w0  = 16 * n + ((qg & 1) ? 8 : 0) + half16 * 4;
        const int qh_w0  = 8 * n + half16 * 4;
        const int ql_sh  = (qg >= 2) ? 4 : 0;
        const int qh_sh  = qg * 2;
        const int col_u32 = 64 * n + 16 * qg + half16 * 8;

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t ql4 = ql32[(ql_w0 + q) * 16 + r];
            const uint32_t qh4 = qh32[(qh_w0 + q) * 16 + r];
            const int32_t  w4  = dev_q6k_unpack4(ql4, qh4, ql_sh, qh_sh);
            smem[r][col_u32 + q * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(dsc * (float) (int8_t) (w4 & 0xFF))
                                         | ((uint32_t) dev_f32_to_bf16_bits(dsc * (float) (int8_t) ((w4 >> 8) & 0xFF)) << 16);
            smem[r][col_u32 + q * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(dsc * (float) (int8_t) ((w4 >> 16) & 0xFF))
                                         | ((uint32_t) dev_f32_to_bf16_bits(dsc * (float) (int8_t) ((w4 >> 24) & 0xFF)) << 16);
        }
    }
    __syncthreads();
    const int tid = g * 16 + r;
    const int rr  = tid >> 4;
    const int c16 = tid & 15;
    const int64_t orow = tile * 16 + rr;
    if (orow < n_rows) {
        const uint4 * src4 = (const uint4 *) smem[rr];
        uint4 * dst4 = (uint4 *) (dst_bf16 + orow * n_cols + bk * 256);
        dst4[c16 * 2 + 0] = src4[c16 * 2 + 0];
        dst4[c16 * 2 + 1] = src4[c16 * 2 + 1];
    }
}

__global__ void k_dequant_q8_swiz_to_bf16(const uint8_t * __restrict__ src,
                                          uint16_t * __restrict__ dst_bf16,
                                          int64_t n_rows, int64_t n_cols) {
    const int64_t n_blocks_k = n_cols / 32;
    const int64_t tile = blockIdx.y;
    const int64_t bk   = blockIdx.x;
    const int r = threadIdx.x; // 0..15
    const int w = threadIdx.y; // 0..7 (4 elements/thread)
    const int64_t row = tile * 16 + r;
    __shared__ uint32_t smem[16][16]; // 16 rows x 32 bf16 = 1 KB
    if (row < n_rows) {
        const uint8_t * tb  = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 34);
        const uint32_t qw   = ((const uint32_t *) tb)[w * 16 + r];
        const float d       = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
        smem[r][w * 2 + 0]  = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (qw & 0xFFu))
                            | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 8) & 0xFFu)) << 16);
        smem[r][w * 2 + 1]  = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 16) & 0xFFu))
                            | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 24) & 0xFFu)) << 16);
    }
    __syncthreads();
    const int tid = w * 16 + r; // 0..127
    const int rr  = tid >> 3;   // 0..15
    const int c2  = tid & 7;    // 0..7 (4 BF16 = uint2)
    const int64_t orow = tile * 16 + rr;
    if (orow < n_rows) {
        ((uint2 *) (dst_bf16 + orow * n_cols + bk * 32))[c2] = ((const uint2 *) smem[rr])[c2];
    }
}

__device__ __forceinline__ uint32_t dev_load_u32_unaligned2(const uint8_t * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__global__ void k_dequant_q8_to_bf16(const uint8_t * __restrict__ src,
                                     uint16_t * __restrict__ dst_bf16,
                                     int64_t n_rows, int64_t n_cols, bool is_rocmfp8) {
    const int64_t n_blocks_k = n_cols / 32;
    const int64_t row = blockIdx.y;
    const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows || bk >= n_blocks_k) return;
    const int q = threadIdx.x; // 0..7 (each thread handles 4 elements!)
    if (is_rocmfp8) {
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 33;
        const float d = dev_ue4m3_to_f32(blk[32]);
        const int8_t * qs = (const int8_t *) blk + q * 4;
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32 + q * 4;
        uint32_t b01 = (uint32_t) dev_f32_to_bf16_bits(d * (float) qs[0]) | ((uint32_t) dev_f32_to_bf16_bits(d * (float) qs[1]) << 16);
        uint32_t b23 = (uint32_t) dev_f32_to_bf16_bits(d * (float) qs[2]) | ((uint32_t) dev_f32_to_bf16_bits(d * (float) qs[3]) << 16);
        ((uint32_t *) out)[0] = b01;
        ((uint32_t *) out)[1] = b23;
    } else {
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 34;
        const float d = dev_fp16_bits_to_f32(*(const uint16_t *) blk);
        const uint32_t qw = dev_load_u32_unaligned2(blk + 2 + q * 4);
        uint16_t * out = dst_bf16 + row * n_cols + bk * 32 + q * 4;
        uint32_t b01 = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (qw & 0xFFu))
                     | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 8) & 0xFFu)) << 16);
        uint32_t b23 = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 16) & 0xFFu))
                     | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((qw >> 24) & 0xFFu)) << 16);
        ((uint32_t *) out)[0] = b01;
        ((uint32_t *) out)[1] = b23;
    }
}

template <uint32_t k_bits, bool swizzled>
__global__ void k_dequant_experts_trellis_batch_to_bf16(const uint32_t * __restrict__ src_all,
                                                        const int32_t * __restrict__ eids,
                                                        const float * __restrict__ sc_arr,
                                                        float sc_scalar,
                                                        uint16_t * __restrict__ dst_bf16,
                                                        int64_t n_rows, int64_t n_cols,
                                                        size_t exp_u32_stride,
                                                        size_t dst_batch_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = n_cols / 256;
    const int b = (int) blockIdx.z;
    const int e = eids[b];
    const float sc_e = sc_arr ? sc_arr[e] : sc_scalar;
    const uint32_t * src = src_all + (size_t) e * exp_u32_stride;
    uint16_t * dst = dst_bf16 + (size_t) b * dst_batch_stride;

    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x;
        const int g = threadIdx.y;
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][128];
        if (row < n_rows) {
            const uint32_t * blk = src + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu)) * sc_e;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t j = (uint32_t) (g * 16 + q * 4);
                const int32_t packed = dev_trellis_unpack4_at<k_bits, true>(blk, j);
                smem[r][g * 8 + q * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (packed & 0xFF))
                                           | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 8) & 0xFF)) << 16);
                smem[r][g * 8 + q * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 16) & 0xFF))
                                           | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 24) & 0xFF)) << 16);
            }
        }
        __syncthreads();
        const int tid = g * 16 + r;
        const int rr  = tid >> 4;
        const int c16 = tid & 15;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            const uint4 * src4 = (const uint4 *) smem[rr];
            uint4 * dst4 = (uint4 *) (dst + orow * n_cols + bk * 256);
            dst4[c16 * 2 + 0] = src4[c16 * 2 + 0];
            dst4[c16 * 2 + 1] = src4[c16 * 2 + 1];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x;
        if (row >= n_rows) return;
        const uint32_t * blk = src + (row * n_blocks_k + bk) * nwords;
        const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu)) * sc_e;
        const uint32_t j = threadIdx.x * 4u;
        const int32_t packed = dev_trellis_unpack4_at<k_bits, false>(blk, j);
        uint16_t * out = dst + row * n_cols + bk * 256 + j;
        out[0] = dev_f32_to_bf16_bits(d * (float) (int8_t) (packed & 0xFF));
        out[1] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 8) & 0xFF));
        out[2] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 16) & 0xFF));
        out[3] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((packed >> 24) & 0xFF));
    }
}

template <bool swizzled, bool is_fp4>
__global__ void k_dequant_experts_rocmi4_batch_to_bf16(const uint8_t * __restrict__ src_all,
                                                       const int32_t * __restrict__ eids,
                                                       const float * __restrict__ sc_arr,
                                                       float sc_scalar,
                                                       uint16_t * __restrict__ dst_bf16,
                                                       int64_t n_rows, int64_t n_cols,
                                                       size_t exp_byte_stride,
                                                       size_t dst_batch_stride) {
    const int64_t n_blocks_k = n_cols / 32;
    const int b = (int) blockIdx.z;
    const int e = eids[b];
    const float sc_e = (sc_arr ? sc_arr[e] : sc_scalar) * (is_fp4 ? 0.5f : 1.0f);
    const uint8_t * src = src_all + (size_t) e * exp_byte_stride;
    uint16_t * dst = dst_bf16 + (size_t) b * dst_batch_stride;

    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x;
        const int w = threadIdx.y;
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16]; // 16 rows x 32 bf16 = 1 KB
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint32_t q4 = ((const uint32_t *) tb)[w * 16 + r];
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * sc_e;
            if constexpr (is_fp4) {
                const uint8_t b0 = (uint8_t) (q4 & 0xFFu), b1 = (uint8_t) ((q4 >> 8) & 0xFFu);
                const uint8_t b2 = (uint8_t) ((q4 >> 16) & 0xFFu), b3 = (uint8_t) ((q4 >> 24) & 0xFFu);
                smem[r][w * 2 + 0]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b0 & 15])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b1 & 15]) << 16);
                smem[r][w * 2 + 1]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b2 & 15])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b3 & 15]) << 16);
                smem[r][8 + w * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b0 >> 4])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b1 >> 4]) << 16);
                smem[r][8 + w * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b2 >> 4])
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[b3 >> 4]) << 16);
            } else {
                const int2 v = dev_rocmi4_unpack_nibbles(q4);
                smem[r][w * 2 + 0]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.x & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 8) & 0xFF)) << 16);
                smem[r][w * 2 + 1]     = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 16) & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 24) & 0xFF)) << 16);
                smem[r][8 + w * 2 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.y & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 8) & 0xFF)) << 16);
                smem[r][8 + w * 2 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 16) & 0xFF))
                                       | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 24) & 0xFF)) << 16);
            }
        }
        __syncthreads();
        const int tid = w * 16 + r;
        const int rr  = tid >> 2;
        const int c4  = tid & 3;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int w = threadIdx.x;
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 17;
        uint32_t q4; memcpy(&q4, blk + w * 4, 4);
        const float d = dev_ue4m3_to_f32(blk[16]) * sc_e;
        uint16_t * out = dst + row * n_cols + bk * 32;
        if constexpr (is_fp4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t bt = (uint8_t) ((q4 >> (8 * i)) & 0xFFu);
                out[w * 4 + i]      = dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[bt & 0x0Fu]);
                out[16 + w * 4 + i] = dev_f32_to_bf16_bits(d * (float) c_fp4_e2m1_x2[bt >> 4]);
            }
        } else {
            const int2 v = dev_rocmi4_unpack_nibbles(q4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                out[w * 4 + i]      = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> (8 * i)) & 0xFF));
                out[16 + w * 4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> (8 * i)) & 0xFF));
            }
        }
    }
}

template <bool swizzled>
__global__ void k_dequant_experts_rocme8_batch_to_bf16(const uint8_t * __restrict__ src_all,
                                                       const int32_t * __restrict__ eids,
                                                       const float * __restrict__ sc_arr,
                                                       float sc_scalar,
                                                       uint16_t * __restrict__ dst_bf16,
                                                       int64_t n_rows, int64_t n_cols,
                                                       size_t exp_byte_stride,
                                                       size_t dst_batch_stride) {
    const int64_t n_blocks_k = n_cols / 32;
    const int b = (int) blockIdx.z;
    const int e = eids[b];
    const float sc_e = (sc_arr ? sc_arr[e] : sc_scalar) * ROCME8_SCALE_SHIFT;
    const uint8_t * src = src_all + (size_t) e * exp_byte_stride;
    uint16_t * dst = dst_bf16 + (size_t) b * dst_batch_stride;

    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x;
        const int g = threadIdx.y;
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16];
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float d      = dev_ue4m3_to_f32(tb[128 + r]) * sc_e;
            const int2 v = dev_rocme8_unpack8((uint8_t) ((sv >> (8 * g)) & 0xFFu),
                                              (uint8_t) ((iv >> (8 * g)) & 0xFFu));
            smem[r][g * 4 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.x & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> 24) & 0xFF)) << 16);
            smem[r][g * 4 + 2] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (v.y & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 3] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> 24) & 0xFF)) << 16);
        }
        __syncthreads();
        const int tid = g * 16 + r;
        const int rr  = tid >> 2;
        const int c4  = tid & 3;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int g = threadIdx.x;
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 9;
        const float d = dev_ue4m3_to_f32(blk[8]) * sc_e;
        const int2 v = dev_rocme8_unpack8(blk[g], blk[4 + g]);
        uint16_t * out = dst + row * n_cols + bk * 32 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.x >> (8 * i)) & 0xFF));
            out[4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((v.y >> (8 * i)) & 0xFF));
        }
    }
}

template <bool swizzled>
__global__ void k_dequant_experts_rocmfp2_batch_to_bf16(const uint8_t * __restrict__ src_all,
                                                        const int32_t * __restrict__ eids,
                                                        const float * __restrict__ sc_arr,
                                                        float sc_scalar,
                                                        uint16_t * __restrict__ dst_bf16,
                                                        int64_t n_rows, int64_t n_cols,
                                                        size_t exp_byte_stride,
                                                        size_t dst_batch_stride) {
    const int64_t n_blocks_k = n_cols / 32;
    const int b = (int) blockIdx.z;
    const int e = eids[b];
    const float sc_e = sc_arr ? sc_arr[e] : sc_scalar;
    const uint8_t * src = src_all + (size_t) e * exp_byte_stride;
    uint16_t * dst = dst_bf16 + (size_t) b * dst_batch_stride;

    if constexpr (swizzled) {
        const int64_t tile = blockIdx.y;
        const int64_t bk   = blockIdx.x;
        const int r = threadIdx.x;
        const int g = threadIdx.y;
        const int64_t row = tile * 16 + r;
        __shared__ uint32_t smem[16][16];
        if (row < n_rows) {
            const uint8_t * tb = src + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const int half = g >> 1;
            const int sub  = g & 1;
            const uint32_t qw = ((const uint32_t *) tb)[half * 16 + r];
            const uint16_t ev = ((const uint16_t *) (tb + 128))[r];
            const float d = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu)) * sc_e;
            const int32_t p0 = dev_rocmfp2_unpack4((uint8_t) ((qw >> (sub * 16)) & 0xFFu));
            const int32_t p1 = dev_rocmfp2_unpack4((uint8_t) ((qw >> (sub * 16 + 8)) & 0xFFu));
            smem[r][g * 4 + 0] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p0 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 1] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> 24) & 0xFF)) << 16);
            smem[r][g * 4 + 2] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) (p1 & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 8) & 0xFF)) << 16);
            smem[r][g * 4 + 3] = (uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 16) & 0xFF))
                               | ((uint32_t) dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> 24) & 0xFF)) << 16);
        }
        __syncthreads();
        const int tid = g * 16 + r;
        const int rr  = tid >> 2;
        const int c4  = tid & 3;
        const int64_t orow = tile * 16 + rr;
        if (orow < n_rows) {
            ((uint4 *) (dst + orow * n_cols + bk * 32))[c4] = ((const uint4 *) smem[rr])[c4];
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= n_rows || bk >= n_blocks_k) return;
        const int g = threadIdx.x;
        const int half = g >> 1;
        const uint8_t * blk = src + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 10;
        const float d = dev_ue4m3_to_f32(blk[8 + half]) * sc_e;
        const int32_t p0 = dev_rocmfp2_unpack4(blk[g * 2]);
        const int32_t p1 = dev_rocmfp2_unpack4(blk[g * 2 + 1]);
        uint16_t * out = dst + row * n_cols + bk * 32 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p0 >> (8 * i)) & 0xFF));
            out[4 + i] = dev_f32_to_bf16_bits(d * (float) (int8_t) ((p1 >> (8 * i)) & 0xFF));
        }
    }
}

// Fused MoE Gather + F32->BF16 (eliminates writing/reading 128 MB moe_gathered_x!)
__global__ void k_moe_gather_to_bf16(const float * __restrict__ X,
                                     const int32_t * __restrict__ sorted_idx,
                                     uint16_t * __restrict__ dst_bf16,
                                     int n_entries, int k, int d_model) {
    const int entry = blockIdx.y;
    const int c4    = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4    = d_model / 4;
    if (entry >= n_entries || c4 >= d4) return;
    const int tok = sorted_idx[entry] / k;
    const float4 v = ((const float4 *) (X + (int64_t) tok * d_model))[c4];
    const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(v.x) | ((uint32_t) dev_f32_to_bf16_bits(v.y) << 16);
    const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(v.z) | ((uint32_t) dev_f32_to_bf16_bits(v.w) << 16);
    ((uint2 *) (dst_bf16 + (int64_t) entry * d_model))[c4] = make_uint2(lo, hi);
}

// Fused Unpack Gate+Up [bn, max_c, 2*d_ff] -> SiLU(gate)*up directly to BF16 or F32!
template <bool to_bf16>
__global__ void k_moe_unpack_gu_silu(const float * __restrict__ src_pad,
                                     void * __restrict__ dst_packed,
                                     const int32_t * __restrict__ meta,
                                     int max_c, int64_t d_ff) {
    const int b   = (int) blockIdx.z;
    const int t   = (int) blockIdx.y;
    const int64_t d4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t dim4 = d_ff / 4;
    if (d4 >= dim4) return;
    const int off = meta[b * 2 + 0];
    const int c_e = meta[b * 2 + 1];
    if (t >= c_e) return;
    const float * base = src_pad + ((size_t) b * (size_t) max_c + (size_t) t) * (size_t) (2 * d_ff);
    const float4 g = ((const float4 *) base)[d4];
    const float4 u = ((const float4 *) (base + d_ff))[d4];
    const float r0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
    const float r1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
    const float r2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
    const float r3 = (g.w / (1.0f + __expf(-g.w))) * u.w;
    if constexpr (to_bf16) {
        const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(r0) | ((uint32_t) dev_f32_to_bf16_bits(r1) << 16);
        const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(r2) | ((uint32_t) dev_f32_to_bf16_bits(r3) << 16);
        ((uint2 *) ((uint16_t *) dst_packed + (size_t) (off + t) * (size_t) d_ff))[d4] = make_uint2(lo, hi);
    } else {
        ((float4 *) ((float *) dst_packed + (size_t) (off + t) * (size_t) d_ff))[d4] = make_float4(r0, r1, r2, r3);
    }
}

// Fused Unpack Down [bn, max_c, d_model] + weighted scatter-add directly into Y_f32 (eliminates 256 MB moe_inter_out)!
__global__ void k_moe_unpack_scatter_add(const float * __restrict__ src_pad,
                                         const int32_t * __restrict__ sorted_idx,
                                         const float * __restrict__ topk_weights,
                                         const int32_t * __restrict__ meta,
                                         float * __restrict__ Y,
                                         int max_c, int k, int64_t d_model) {
    const int b   = (int) blockIdx.z;
    const int t   = (int) blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_model) return;
    const int off = meta[b * 2 + 0];
    const int c_e = meta[b * 2 + 1];
    if (t >= c_e) return;
    const int entry  = off + t;
    const int packed = sorted_idx[entry];
    const int tok    = packed / k;
    const float w    = topk_weights[packed];
    const float val  = src_pad[((size_t) b * (size_t) max_c + (size_t) t) * (size_t) d_model + (size_t) c];
    atomicAdd(&Y[(int64_t) tok * d_model + c], val * w);
}

// Pack variable-count active experts' BF16 activations into uniform-stride [bn, max_c, dim] for rocblas_gemm_strided_batched_ex!
__global__ void k_moe_pack_bf16_padded(const uint16_t * __restrict__ src_bf16,
                                       uint16_t * __restrict__ dst_pad,
                                       const int32_t * __restrict__ meta,
                                       int max_c, int64_t dim) {
    const int b   = (int) blockIdx.z;
    const int t   = (int) blockIdx.y;
    const int64_t d4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t dim4 = dim / 4;
    if (t >= max_c || d4 >= dim4) return;
    const int off = meta[b * 2 + 0];
    const int c_e = meta[b * 2 + 1];
    uint2 * dst4 = (uint2 *) (dst_pad + ((size_t) b * (size_t) max_c + (size_t) t) * (size_t) dim);
    if (t < c_e) {
        const uint2 * src4 = (const uint2 *) (src_bf16 + (size_t) (off + t) * (size_t) dim);
        dst4[d4] = src4[d4];
    } else {
        dst4[d4] = make_uint2(0u, 0u);
    }
}

// Unpack uniform-stride [bn, max_c, dim] F32 batched GEMM outputs back into packed [n_entries, dim]!
__global__ void k_moe_unpack_f32_padded(const float * __restrict__ src_pad,
                                        float * __restrict__ dst_packed,
                                        const int32_t * __restrict__ meta,
                                        int max_c, int64_t dim) {
    const int b   = (int) blockIdx.z;
    const int t   = (int) blockIdx.y;
    const int64_t d4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t dim4 = dim / 4;
    if (d4 >= dim4) return;
    const int off = meta[b * 2 + 0];
    const int c_e = meta[b * 2 + 1];
    if (t >= c_e) return;
    const float4 * s4 = (const float4 *) (src_pad + ((size_t) b * (size_t) max_c + (size_t) t) * (size_t) dim);
    float4 *       d4p = (float4 *) (dst_packed + (size_t) (off + t) * (size_t) dim);
    d4p[d4] = s4[d4];
}

__global__ void k_convert_f32_to_bf16_vec4(const float4 * __restrict__ src, uint2 * __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(v.x) | ((uint32_t) dev_f32_to_bf16_bits(v.y) << 16);
    const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(v.z) | ((uint32_t) dev_f32_to_bf16_bits(v.w) << 16);
    dst[i] = make_uint2(lo, hi);
}

__global__ void k_convert_to_bf16(const void * __restrict__ src, uint16_t * __restrict__ dst,
                                  int64_t n, int src_kind) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (src_kind == 0) {
        dst[idx] = dev_f32_to_bf16_bits(((const float *) src)[idx]);
    } else if (src_kind == 1) {
        dst[idx] = dev_f32_to_bf16_bits(dev_fp16_bits_to_f32(((const uint16_t *) src)[idx]));
    } else {
        dst[idx] = ((const uint16_t *) src)[idx];
    }
}

__global__ void k_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = dev_bf16_bits_to_f32(src[idx]);
}

// -----------------------------------------------------------------------------
// 2. Preswizzled Direct-Register Wave32 Decode GEMV (T = 1, Zero Dequant Scratch)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void dev_warp_quant_f32_to_q8(float v, int lane,
                                                         int32_t * __restrict__ dst_qs8,
                                                         float * __restrict__ dst_d) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
    const float d   = amax / 127.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const uint32_t q  = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q1 = __shfl_down(q, 1, WAVE_SIZE);
    const uint32_t q2 = __shfl_down(q, 2, WAVE_SIZE);
    const uint32_t q3 = __shfl_down(q, 3, WAVE_SIZE);
    if ((lane & 3) == 0) {
        dst_qs8[lane >> 2] = (int32_t) (q | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) *dst_d = d;
}

__global__ void k_quantize_f32_to_q8(const float * __restrict__ x,
                                     int32_t * __restrict__ out_qs,
                                     float * __restrict__ out_d,
                                     int64_t n_blocks) {
    // 1 wave32 per 32-element block, 4 waves per block (ZERO LDS, ZERO __syncthreads!).
    const int64_t blk = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x; // 0..31
    dev_warp_quant_f32_to_q8(x[blk * 32 + lane], lane, out_qs + blk * 8, out_d + blk);
}

template <uint32_t k_bits>
__device__ __forceinline__ float dev_trellis_dot128_q8_swiz(const uint32_t * __restrict__ blk,
                                                            const int32_t * __restrict__ xq,
                                                            const float * __restrict__ xd,
                                                            int half) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    float bsum = 0.0f;
    if constexpr (k_bits == 4u) {
        const uint32_t wbase = (uint32_t) (half * 16);
        uint32_t w0 = blk[wbase * 16u];
        uint32_t w1 = blk[(wbase + 1u) * 16u];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int isum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t wi = wbase + (uint32_t) (sb * 4 + i);
                const uint32_t w2 = (wi + 2u < nwords) ? blk[(wi + 2u) * 16u] : 0u;
                const int32_t p0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w1, w0, 22u));
                const int32_t p1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w2, w1, 6u));
                isum = dev_sdot4(p0, xq[sb * 8 + i * 2],     isum);
                isum = dev_sdot4(p1, xq[sb * 8 + i * 2 + 1], isum);
                w0 = w1;
                w1 = w2;
            }
            bsum += (float) isum * xd[sb];
        }
    } else {
        const uint32_t p0_init = (32u - 14u + k_bits) + (uint32_t) (half * 128) * k_bits;
        uint32_t cur_wi = p0_init >> 5;
        uint32_t w0 = blk[cur_wi * 16u];
        uint32_t w1 = (cur_wi + 1u < nwords) ? blk[(cur_wi + 1u) * 16u] : 0u;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int isum = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint32_t p  = p0_init + (uint32_t) ((sb * 8 + q) * 4) * k_bits;
                const uint32_t wi = p >> 5;
                const uint32_t sh = p & 31u;
                if (wi != cur_wi) {
                    w0 = (wi == cur_wi + 1u) ? w1 : blk[wi * 16u];
                    w1 = (wi + 1u < nwords) ? blk[(wi + 1u) * 16u] : 0u;
                    cur_wi = wi;
                }
                const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
                const int32_t pv = dev_trellis_pack4<k_bits>(bits);
                isum = dev_sdot4(pv, xq[sb * 8 + q], isum);
            }
            bsum += (float) isum * xd[sb];
        }
    }
    return bsum;
}

template <uint32_t k_bits>
__global__ void k_gemv_trellis_t1_q8(const uint32_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, float scale_w, bool accumulate) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    __shared__ float smem_acc[4][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint32_t * blk = W + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
            const int32_t * xq = x_qs + bk * 64 + half * 32;
            const float *   xd = x_d  + bk * 8  + half * 4;
            acc += d * dev_trellis_dot128_q8_swiz<k_bits>(blk, xq, xd, half);
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = ((smem_acc[0][r] + smem_acc[0][r + 16])
                     + (smem_acc[1][r] + smem_acc[1][r + 16])
                     + (smem_acc[2][r] + smem_acc[2][r + 16])
                     + (smem_acc[3][r] + smem_acc[3][r + 16])) * scale_w;
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

// Fused Dual Q4_0_ROCMI4 T=1 GEMV (runs W1 + W2 in ONE kernel saturating all 64 CUs for small M=512 K/V!)
template <int NWARPS>
__global__ void k_gemv_rocmi4_pair_t1_q8(const uint8_t * __restrict__ W1, const uint8_t * __restrict__ W2,
                                         const int32_t * __restrict__ x_qs, const float * __restrict__ x_d,
                                         float * __restrict__ y1, float * __restrict__ y2,
                                         int64_t M1, int64_t M2, int64_t tiles1, int64_t K,
                                         float sc1, float sc2) {
    const int64_t n_blocks_k = K / 32;
    const bool    is_second  = ((int64_t) blockIdx.x >= tiles1);
    const int64_t tile       = is_second ? ((int64_t) blockIdx.x - tiles1) : (int64_t) blockIdx.x;
    const uint8_t * W        = is_second ? W2 : W1;
    float *         y        = is_second ? y2 : y1;
    const int64_t   M        = is_second ? M2 : M1;
    const float     scale_w  = is_second ? sc2 : sc1;
    const int lane           = threadIdx.x;
    const int warp           = threadIdx.y;
    const int r              = lane & 15;
    const int half           = lane >> 4;
    const int64_t row        = tile * 16 + r;
    __shared__ float smem_acc[NWARPS][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * x_d[bk];
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq = x_qs + bk * 8;
            int isum = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                isum = dev_sdot4(v.x, xq[w],     isum);
                isum = dev_sdot4(v.y, xq[w + 4], isum);
            }
            acc += d * (float) isum;
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) total += smem_acc[w][r] + smem_acc[w][r + 16];
        y[row] = total * scale_w;
    }
}

// 1-wave32-per-tile-16 NOSYNC Q4_0_ROCMI4 GEMV (4 independent tiles/block, ZERO LDS, ZERO __syncthreads()!)
__global__ void k_gemv_rocmi4_t1_q8_nosync(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ y,
                                           int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int lane      = threadIdx.x;
    const int r         = lane & 15;
    const int half      = lane >> 4;
    const int64_t row   = tile * 16 + r;

    float acc = 0.0f;
    if (row < M) {
        const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 17);
#pragma unroll 4
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb = w_tile + (size_t) bk * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * x_d[bk];
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq = x_qs + bk * 8;
            int isum = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                isum = dev_sdot4(v.x, xq[w],     isum);
                isum = dev_sdot4(v.y, xq[w + 4], isum);
            }
            acc += d * (float) isum;
        }
    }
    const float total = (acc + __shfl_xor(acc, 16, WAVE_SIZE)) * scale_w;
    if (half == 0 && row < M) {
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

// 4 or 8 warps/block (ZERO hipMemsetAsync, ZERO atomicAdd!)
template <int NWARPS>
__global__ void k_gemv_rocmi4_t1_q8(const uint8_t * __restrict__ W,
                                    const int32_t * __restrict__ x_qs,
                                    const float * __restrict__ x_d,
                                    float * __restrict__ y,
                                    int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int lane      = threadIdx.x;
    const int warp      = threadIdx.y;
    const int r         = lane & 15;
    const int half      = lane >> 4;
    const int64_t row   = tile * 16 + r;
    __shared__ float smem_acc[NWARPS][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * x_d[bk];
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq = x_qs + bk * 8;
            int isum = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                isum = dev_sdot4(v.x, xq[w],     isum);
                isum = dev_sdot4(v.y, xq[w + 4], isum);
            }
            acc += d * (float) isum;
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) total += smem_acc[w][r] + smem_acc[w][r + 16];
        total *= scale_w;
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

// 1-wave32-per-tile-16 NOSYNC Q2_0_ROCME8 GEMV (4 independent tiles/block, ZERO LDS, ZERO sync!)
__global__ void k_gemv_rocme8_t1_q8_nosync(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ y,
                                           int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int lane    = threadIdx.x;
    const int r       = lane & 15;
    const int half    = lane >> 4;
    const int64_t row = tile * 16 + r;
    const int sh0     = half * 16;
    const int sh1     = half * 16 + 8;

    float acc = 0.0f;
    if (row < M) {
        const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 9);
#pragma unroll 4
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb = w_tile + (size_t) bk * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float d      = dev_ue4m3_to_f32(tb[128 + r]) * x_d[bk];
            const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
            const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
            const int32_t * xq = x_qs + bk * 8 + half * 4;
            int isum = dev_sdot4(v0.x, xq[0], 0);
            isum     = dev_sdot4(v0.y, xq[1], isum);
            isum     = dev_sdot4(v1.x, xq[2], isum);
            isum     = dev_sdot4(v1.y, xq[3], isum);
            acc += d * (float) isum;
        }
    }
    const float total = (acc + __shfl_xor(acc, 16, WAVE_SIZE)) * (scale_w * ROCME8_SCALE_SHIFT);
    if (half == 0 && row < M) {
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

template <int NWARPS>
__global__ void k_gemv_rocme8_t1_q8(const uint8_t * __restrict__ W,
                                    const int32_t * __restrict__ x_qs,
                                    const float * __restrict__ x_d,
                                    float * __restrict__ y,
                                    int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int sh0      = half * 16;
    const int sh1      = half * 16 + 8;
    __shared__ float smem_acc[NWARPS][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float d      = dev_ue4m3_to_f32(tb[128 + r]) * x_d[bk];
            const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
            const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
            const int32_t * xq = x_qs + bk * 8 + half * 4;
            int isum = dev_sdot4(v0.x, xq[0], 0);
            isum     = dev_sdot4(v0.y, xq[1], isum);
            isum     = dev_sdot4(v1.x, xq[2], isum);
            isum     = dev_sdot4(v1.y, xq[3], isum);
            acc += d * (float) isum;
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) total += smem_acc[w][r] + smem_acc[w][r + 16];
        total *= (scale_w * ROCME8_SCALE_SHIFT);
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

template <int NWARPS>
__global__ void k_gemv_rocmfp2_t1_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    __shared__ float smem_acc[NWARPS][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const uint32_t qw  = ((const uint32_t *) tb)[half * 16 + r];
            const uint16_t ev  = ((const uint16_t *) (tb + 128))[r];
            const float d      = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu)) * x_d[bk];
            const int32_t * xq = x_qs + bk * 8 + half * 4;
            int isum = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qw & 0xFFu)),         xq[0], 0);
            isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qw >> 8) & 0xFFu)),  xq[1], isum);
            isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qw >> 16) & 0xFFu)), xq[2], isum);
            isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qw >> 24)),           xq[3], isum);
            acc += d * (float) isum;
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) total += smem_acc[w][r] + smem_acc[w][r + 16];
        total *= scale_w;
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

__global__ void k_gemv_rocmfp6_t1_q8_nosync(const uint8_t * __restrict__ W,
                                            const int32_t * __restrict__ x_qs,
                                            const float * __restrict__ x_d,
                                            float * __restrict__ y,
                                            int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int lane    = threadIdx.x;
    const int r       = lane & 15;
    const int half    = lane >> 4;
    const int64_t row = tile * 16 + r;
    float acc = 0.0f;
    if (row < M) {
        const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 26);
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb   = w_tile + (size_t) bk * (16 * 26);
            const uint32_t * q32 = (const uint32_t *) tb;
            const uint16_t ev    = ((const uint16_t *) (tb + 384))[r];
            const float d        = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu)) * x_d[bk];
            const uint32_t w0    = q32[(half * 3 + 0) * 16 + r];
            const uint32_t w1    = q32[(half * 3 + 1) * 16 + r];
            const uint32_t w2    = q32[(half * 3 + 2) * 16 + r];
            const int32_t * xq   = x_qs + bk * 8 + half * 4;
            int isum = dev_sdot4(dev_rocmfp6_unpack4(w0 & 0xFFFFFFu),                         xq[0], 0);
            isum     = dev_sdot4(dev_rocmfp6_unpack4((w0 >> 24) | ((w1 & 0xFFFFu) << 8)),     xq[1], isum);
            isum     = dev_sdot4(dev_rocmfp6_unpack4((w1 >> 16) | ((w2 & 0xFFu) << 16)),      xq[2], isum);
            isum     = dev_sdot4(dev_rocmfp6_unpack4(w2 >> 8),                                xq[3], isum);
            acc += d * (float) isum;
        }
    }
    const float total = (acc + __shfl_xor(acc, 16, WAVE_SIZE)) * scale_w;
    if (half == 0 && row < M) {
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

template <int NWARPS>
__global__ void k_gemv_rocmfp6_t1_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    __shared__ float smem_acc[NWARPS][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint32_t * q32 = (const uint32_t *) tb;
            const uint16_t ev    = ((const uint16_t *) (tb + 384))[r];
            const float d        = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu)) * x_d[bk];
            const uint32_t w0    = q32[(half * 3 + 0) * 16 + r];
            const uint32_t w1    = q32[(half * 3 + 1) * 16 + r];
            const uint32_t w2    = q32[(half * 3 + 2) * 16 + r];
            const int32_t * xq   = x_qs + bk * 8 + half * 4;
            int isum = dev_sdot4(dev_rocmfp6_unpack4(w0 & 0xFFFFFFu),                         xq[0], 0);
            isum     = dev_sdot4(dev_rocmfp6_unpack4((w0 >> 24) | ((w1 & 0xFFFFu) << 8)),     xq[1], isum);
            isum     = dev_sdot4(dev_rocmfp6_unpack4((w1 >> 16) | ((w2 & 0xFFu) << 16)),      xq[2], isum);
            isum     = dev_sdot4(dev_rocmfp6_unpack4(w2 >> 8),                                xq[3], isum);
            acc += d * (float) isum;
        }
    }
    smem_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) total += smem_acc[w][r] + smem_acc[w][r + 16];
        total *= scale_w;
        if (accumulate) y[row] += total;
        else y[row] = total;
    }
}

// Fast raw (non-swizzled) Q8-sdot4 GEMV for small-M matrices (e.g. hc_attn_inject [10240, 4]).
// mode: 0 = Q2_0_ROCME8, 1 = Q2_0_ROCMFPX, 2 = Q6_0_ROCMFPX, 3 = Q4_0_ROCMI4
template <int MODE>
__global__ void k_gemv_rocm_raw_t1_q8(const uint8_t * __restrict__ W,
                                      const int32_t * __restrict__ x_qs,
                                      const float * __restrict__ x_d,
                                      float * __restrict__ y,
                                      int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t n_blocks_k = K / 32;
    constexpr size_t bb = (MODE == 0) ? 9 : ((MODE == 1) ? 10 : ((MODE == 2) ? 26 : 17));
    const uint8_t * wr = W + (size_t) row * (size_t) n_blocks_k * bb;
    float acc = 0.0f;
    for (int64_t bk = warp * WAVE_SIZE + lane; bk < n_blocks_k; bk += 4 * WAVE_SIZE) {
        const uint8_t * blk = wr + (size_t) bk * bb;
        const int32_t * xq  = x_qs + bk * 8;
        const float dx      = x_d[bk];
        if constexpr (MODE == 0) {
            const float d = dev_ue4m3_to_f32(blk[8]) * dx;
            int isum = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int2 v = dev_rocme8_unpack8(blk[g], blk[4 + g]);
                isum = dev_sdot4(v.x, xq[g * 2],     isum);
                isum = dev_sdot4(v.y, xq[g * 2 + 1], isum);
            }
            acc += d * (float) isum;
        } else if constexpr (MODE == 1) {
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0 = dev_sdot4(dev_rocmfp2_unpack4(blk[i]),     xq[i],     s0);
                s1 = dev_sdot4(dev_rocmfp2_unpack4(blk[4 + i]), xq[4 + i], s1);
            }
            acc += dx * (dev_ue4m3_to_f32(blk[8]) * (float) s0 + dev_ue4m3_to_f32(blk[9]) * (float) s1);
        } else if constexpr (MODE == 2) {
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * p0 = blk + i * 3;
                const uint8_t * p1 = blk + 12 + i * 3;
                const uint32_t v0 = (uint32_t) p0[0] | ((uint32_t) p0[1] << 8) | ((uint32_t) p0[2] << 16);
                const uint32_t v1 = (uint32_t) p1[0] | ((uint32_t) p1[1] << 8) | ((uint32_t) p1[2] << 16);
                s0 = dev_sdot4(dev_rocmfp6_unpack4(v0), xq[i],     s0);
                s1 = dev_sdot4(dev_rocmfp6_unpack4(v1), xq[4 + i], s1);
            }
            acc += dx * (dev_ue4m3_to_f32(blk[24]) * (float) s0 + dev_ue4m3_to_f32(blk[25]) * (float) s1);
        } else {
            const float d = dev_ue4m3_to_f32(blk[16]) * dx;
            int isum = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t q4; memcpy(&q4, blk + w * 4, 4);
                const int2 v = dev_rocmi4_unpack_nibbles(q4);
                isum = dev_sdot4(v.x, xq[w],     isum);
                isum = dev_sdot4(v.y, xq[w + 4], isum);
            }
            acc += d * (float) isum;
        }
    }
    acc = dev_warp_reduce_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float sc_eff = (MODE == 0) ? (scale_w * ROCME8_SCALE_SHIFT) : scale_w;
        const float tot = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * sc_eff;
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

template <bool split_k>
__global__ void k_gemv_q6k_t1_q8(const uint8_t * __restrict__ W,
                                 const int32_t * __restrict__ x_qs,
                                 const float * __restrict__ x_d,
                                 float * __restrict__ y,
                                 int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t row = split_k ? (int64_t) blockIdx.x : ((int64_t) blockIdx.x * 4 + threadIdx.y);
    if (row >= M) return;
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int n      = (lane >> 4) & 1; // 0..1 (128-elem half)
    const int qg     = (lane >> 2) & 3; // 0..3 (32-elem sub-block)
    const int half16 = (lane >> 1) & 1; // 0..1 (16-elem scale)
    const int pair   = lane & 1;        // 0..1 (8-elem = 2 quads)
    const int l0     = half16 * 16 + pair * 8;
    const int ql_off = 64 * n + ((qg & 1) ? 32 : 0) + l0;
    const int qh_off = 128 + 32 * n + l0;
    const int ql_sh  = (qg >= 2) ? 4 : 0;
    const int qh_sh  = qg * 2;
    const int sc_idx = 8 * n + 2 * qg + half16;
    const int xq_off = n * 32 + qg * 8 + (l0 >> 2);
    const int xd_off = n * 4 + qg;

    const int64_t n_blocks_k = K / 256;
    const int64_t bk0 = split_k ? warp : 0;
    const int64_t bks = split_k ? 4 : 1;
    float acc = 0.0f;
    for (int64_t bk = bk0; bk < n_blocks_k; bk += bks) {
        const uint8_t * blk = W + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 210;
        const float d  = dev_fp16_bits_to_f32(*(const uint16_t *) (blk + 208));
        const float sc = (float) ((const int8_t *) (blk + 192))[sc_idx];
        const uint32_t ql0 = dev_load_u32_unaligned2(blk + ql_off);
        const uint32_t ql1 = dev_load_u32_unaligned2(blk + ql_off + 4);
        const uint32_t qh0 = dev_load_u32_unaligned2(blk + qh_off);
        const uint32_t qh1 = dev_load_u32_unaligned2(blk + qh_off + 4);
        const int32_t w0 = dev_q6k_unpack4(ql0, qh0, ql_sh, qh_sh);
        const int32_t w1 = dev_q6k_unpack4(ql1, qh1, ql_sh, qh_sh);
        const int32_t * xq = x_qs + bk * 64 + xq_off;
        int isum = dev_sdot4(w0, xq[0], 0);
        isum     = dev_sdot4(w1, xq[1], isum);
        acc += d * sc * x_d[bk * 8 + xd_off] * (float) isum;
    }
    acc = dev_warp_reduce_sum(acc);
    if constexpr (split_k) {
        __shared__ float s_w[4];
        if (lane == 0) s_w[warp] = acc;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            const float tot = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale_w;
            if (accumulate) y[row] += tot;
            else y[row] = tot;
        }
    } else {
        if (lane == 0) {
            const float tot = acc * scale_w;
            if (accumulate) y[row] += tot;
            else y[row] = tot;
        }
    }
}

template <bool split_k, bool is_rocmfp8>
__global__ void k_gemv_q8_t1_q8(const uint8_t * __restrict__ W,
                                const int32_t * __restrict__ x_qs,
                                const float * __restrict__ x_d,
                                float * __restrict__ y,
                                int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t row = split_k ? (int64_t) blockIdx.x : ((int64_t) blockIdx.x * 4 + threadIdx.y);
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t n_blocks_k = K / 32;
    constexpr size_t bb = is_rocmfp8 ? 33 : 34;
    const uint8_t * wr = W + (size_t) row * (size_t) n_blocks_k * bb;
    const int64_t start = split_k ? (warp * WAVE_SIZE + lane) : lane;
    const int64_t step  = split_k ? (4 * WAVE_SIZE) : WAVE_SIZE;
    float acc = 0.0f;
    for (int64_t bk = start; bk < n_blocks_k; bk += step) {
        const uint8_t * blk = wr + (size_t) bk * bb;
        float d;
        const uint8_t * qs;
        if constexpr (is_rocmfp8) {
            d = dev_ue4m3_to_f32(blk[32]);
            qs = blk;
        } else {
            d = dev_fp16_bits_to_f32(*(const uint16_t *) blk);
            qs = blk + 2;
        }
        const int32_t * xq = x_qs + bk * 8;
        int isum = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int32_t qw;
            if constexpr (is_rocmfp8) { memcpy(&qw, qs + q * 4, 4); }
            else { qw = (int32_t) dev_load_u32_unaligned2(qs + q * 4); }
            isum = dev_sdot4(qw, xq[q], isum);
        }
        acc += d * x_d[bk] * (float) isum;
    }
    acc = dev_warp_reduce_sum(acc);
    if constexpr (split_k) {
        __shared__ float s_w[4];
        if (lane == 0) s_w[warp] = acc;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            const float tot = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale_w;
            if (accumulate) y[row] += tot;
            else y[row] = tot;
        }
    } else {
        if (lane == 0) {
            const float tot = acc * scale_w;
            if (accumulate) y[row] += tot;
            else y[row] = tot;
        }
    }
}

// High-occupancy Q8_0 / Q8_0_ROCMFPX GEMV for small K (e.g. K=256 HC_up: 8 lanes/row = 16 rows/block, 100% lane util!).
template <bool is_rocmfp8>
__global__ void k_gemv_q8_t1_k256_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int sub_lane = threadIdx.x & 7;      // 0..7 (handles 1 block of 32 elems)
    const int row_in_w = threadIdx.x >> 3;     // 0..3
    const int64_t row  = (int64_t) blockIdx.x * 16 + threadIdx.y * 4 + row_in_w;
    if (row >= M) return;
    const int64_t n_blocks_k = K / 32;
    constexpr size_t bb = is_rocmfp8 ? 33 : 34;
    const uint8_t * wr = W + (size_t) row * (size_t) n_blocks_k * bb;
    float acc = 0.0f;
    for (int64_t bk = sub_lane; bk < n_blocks_k; bk += 8) {
        const uint8_t * blk = wr + (size_t) bk * bb;
        float d;
        const uint8_t * qs;
        if constexpr (is_rocmfp8) { d = dev_ue4m3_to_f32(blk[32]); qs = blk; }
        else { d = dev_fp16_bits_to_f32(*(const uint16_t *) blk); qs = blk + 2; }
        const int32_t * xq = x_qs + bk * 8;
        int isum = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int32_t qw;
            if constexpr (is_rocmfp8) { memcpy(&qw, qs + q * 4, 4); }
            else { qw = (int32_t) dev_load_u32_unaligned2(qs + q * 4); }
            isum = dev_sdot4(qw, xq[q], isum);
        }
        acc += d * x_d[bk] * (float) isum;
    }
    acc += __shfl_down(acc, 4, 8);
    acc += __shfl_down(acc, 2, 8);
    acc += __shfl_down(acc, 1, 8);
    if (sub_lane == 0) {
        const float tot = acc * scale_w;
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

// -----------------------------------------------------------------------------
// 2b. 100% Coalesced Tile-16 Q6_K & Q8_0 Decode GEMV + ZERO-SPILL TN=4 Spec-Verify GEMMs!
// -----------------------------------------------------------------------------

__global__ void k_gemv_q6k_swiz_t1_q8_nosync(const uint8_t * __restrict__ W,
                                             const int32_t * __restrict__ x_qs,
                                             const float * __restrict__ x_d,
                                             float * __restrict__ y,
                                             int64_t M, int64_t K, float scale_w, bool accumulate) {
    // 1 wave32 per tile-16, 4 independent tiles/block — ZERO LDS, ZERO __syncthreads() (ideal for 248K LM head!).
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int lane    = threadIdx.x;
    const int r       = lane & 15;
    const int n       = lane >> 4;
    const int64_t row = tile * 16 + r;

    float acc = 0.0f;
    if (row < M) {
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb    = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d         = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
            const uint32_t sc_lo  = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi  = sc32[(2 * n + 1) * 16 + r];
            const int32_t * xq_n  = x_qs + bk * 64 + n * 32;
            const float *   xd_n  = x_d  + bk * 8  + n * 4;
            float bsum = 0.0f;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0 = (qg & 1) * 16;
                const float sc0  = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float sc1  = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0  = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0  = 8 * n;
                const int ql_sh  = (qg >= 2) ? 4 : 0;
                const int qh_sh  = qg * 2;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0 + q)     * 16 + r], qh32[(qh_w0 + q)     * 16 + r], ql_sh, qh_sh);
                    const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0 + 4 + q) * 16 + r], qh32[(qh_w0 + 4 + q) * 16 + r], ql_sh, qh_sh);
                    s0 = dev_sdot4(w0, xq_n[qg * 8 + q],     s0);
                    s1 = dev_sdot4(w1, xq_n[qg * 8 + 4 + q], s1);
                }
                bsum += xd_n[qg] * (sc0 * (float) s0 + sc1 * (float) s1);
            }
            acc += d * bsum;
        }
    }
    const float tot = (acc + __shfl_xor(acc, 16, WAVE_SIZE)) * scale_w;
    if (n == 0 && row < M) {
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

// High-occupancy 8-warp T=1 Split-K GEMV for Q8_0 / Q4_0_ROCMI4 (doubles MLP on hc_down across 80 HC layers!)
template <bool is_q8>
__global__ void k_gemv_swiz_splitk_t1_8w(const uint8_t * __restrict__ W,
                                         const int32_t * __restrict__ x_qs,
                                         const float * __restrict__ x_d,
                                         float * __restrict__ split_buf,
                                         int64_t M, int64_t K, int SK) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y; // 0..7
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    constexpr size_t tile_bytes = is_q8 ? (16 * 34) : (16 * 17);

    float a0 = 0.0f;
    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 8) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint32_t * q32 = (const uint32_t *) tb;
            const float dw = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r])
                                   : dev_ue4m3_to_f32(tb[256 + r]);
            const int32_t * xq_b = x_qs + bk * 8;
            int s0 = 0;
            if constexpr (is_q8) {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int w = half * 4 + wi;
                    s0 = dev_sdot4((int32_t) q32[w * 16 + r], xq_b[w], s0);
                }
            } else {
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                    s0 = dev_sdot4(v.x, xq_b[w], s0); s0 = dev_sdot4(v.y, xq_b[w + 4], s0);
                }
            }
            a0 += dw * x_d[bk] * (float) s0;
        }
    }
    __shared__ float smem[8][32];
    smem[warp][lane] = a0;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w][r] + smem[w][r + 16];
        split_buf[(int64_t) sk * M + row] = tot;
    }
}

// Zero-memset, zero-atomic Split-K GEMV/GEMM for Q4_0_ROCMI4 & Q8_0 (AMD_TILE16_SWIZ)!
// Writes unscaled partials into split_buf[((t0+ti)*SK + sk)*M + row] for fused downstream reduction!
template <bool is_q8, bool multi_t>
__global__ void k_gemv_swiz_splitk_tn(const uint8_t * __restrict__ W,
                                      const int32_t * __restrict__ x_qs,
                                      const float * __restrict__ x_d,
                                      float * __restrict__ split_buf,
                                      int64_t M, int64_t K, int64_t n_tokens, int SK) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int64_t t0   = multi_t ? ((int64_t) blockIdx.z * 4) : 0;
    const int     nt   = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;
    constexpr size_t tile_bytes = is_q8 ? (16 * 34) : (16 * 17);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint32_t * q32 = (const uint32_t *) tb;
            const float dw = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r])
                                   : dev_ue4m3_to_f32(tb[256 + r]);
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            if constexpr (is_q8) {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int w = half * 4 + wi;
                    const int32_t qv = (int32_t) q32[w * 16 + r];
                    s0 = dev_sdot4(qv, xq_b[w], s0);
                    if constexpr (multi_t) {
                        if (nt > 1) s1 = dev_sdot4(qv, xq_b[1 * q_stride + w], s1);
                        if (nt > 2) s2 = dev_sdot4(qv, xq_b[2 * q_stride + w], s2);
                        if (nt > 3) s3 = dev_sdot4(qv, xq_b[3 * q_stride + w], s3);
                    }
                }
            } else {
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                    s0 = dev_sdot4(v.x, xq_b[w], s0); s0 = dev_sdot4(v.y, xq_b[w + 4], s0);
                    if constexpr (multi_t) {
                        if (nt > 1) { s1 = dev_sdot4(v.x, xq_b[1 * q_stride + w], s1); s1 = dev_sdot4(v.y, xq_b[1 * q_stride + w + 4], s1); }
                        if (nt > 2) { s2 = dev_sdot4(v.x, xq_b[2 * q_stride + w], s2); s2 = dev_sdot4(v.y, xq_b[2 * q_stride + w + 4], s2); }
                        if (nt > 3) { s3 = dev_sdot4(v.x, xq_b[3 * q_stride + w], s3); s3 = dev_sdot4(v.y, xq_b[3 * q_stride + w + 4], s3); }
                    }
                }
            }
            a0 += dw * xd_b[0] * (float) s0;
            if constexpr (multi_t) {
                if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) s1;
                if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) s2;
                if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) s3;
            }
        }
    }

    if constexpr (!multi_t) {
        __shared__ float smem[4][32];
        smem[warp][lane] = a0;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            split_buf[(int64_t) sk * M + row] =
                (smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16]) +
                (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16]);
        }
    } else {
        __shared__ float smem[4][4][32];
        smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
        smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            auto st_t = [&](int ti) {
                split_buf[((t0 + ti) * SK + sk) * M + row] =
                    (smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                    (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16]);
            };
            st_t(0);
            if (nt > 1) st_t(1);
            if (nt > 2) st_t(2);
            if (nt > 3) st_t(3);
        }
    }
}

template <bool multi_t>
__global__ void k_gemv_rocme8_swiz_splitk_tn(const uint8_t * __restrict__ W,
                                             const int32_t * __restrict__ x_qs,
                                             const float * __restrict__ x_d,
                                             float * __restrict__ split_buf,
                                             int64_t M, int64_t K, int64_t n_tokens, int SK) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int64_t t0   = multi_t ? ((int64_t) blockIdx.z * 4) : 0;
    const int     nt   = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int     sh0  = half * 16;
    const int     sh1  = half * 16 + 8;
    const int64_t row  = tile * 16 + r;

    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float dw     = dev_ue4m3_to_f32(tb[128 + r]);
            const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
            const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            auto dot4 = [&](const int32_t * xp) {
                int s = dev_sdot4(v0.x, xp[0], 0);
                s = dev_sdot4(v0.y, xp[1], s);
                s = dev_sdot4(v1.x, xp[2], s);
                return dev_sdot4(v1.y, xp[3], s);
            };
            a0 += dw * xd_b[0] * (float) dot4(xq_b);
            if constexpr (multi_t) {
                if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot4(xq_b + 1 * q_stride);
                if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot4(xq_b + 2 * q_stride);
                if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot4(xq_b + 3 * q_stride);
            }
        }
    }

    if constexpr (!multi_t) {
        __shared__ float smem[4][32];
        smem[warp][lane] = a0;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            split_buf[(int64_t) sk * M + row] =
                (smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16]) +
                (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16]);
        }
    } else {
        __shared__ float smem[4][4][32];
        smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
        smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            auto st_t = [&](int ti) {
                split_buf[((t0 + ti) * SK + sk) * M + row] =
                    (smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                    (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16]);
            };
            st_t(0);
            if (nt > 1) st_t(1);
            if (nt > 2) st_t(2);
            if (nt > 3) st_t(3);
        }
    }
}

template <bool multi_t>
__global__ void k_gemv_rocmfp6_swiz_splitk_tn(const uint8_t * __restrict__ W,
                                              const int32_t * __restrict__ x_qs,
                                              const float * __restrict__ x_d,
                                              float * __restrict__ split_buf,
                                              int64_t M, int64_t K, int64_t n_tokens, int SK) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int64_t t0   = multi_t ? ((int64_t) blockIdx.z * 4) : 0;
    const int     nt   = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint32_t * q32 = (const uint32_t *) tb;
            const uint16_t ev    = ((const uint16_t *) (tb + 384))[r];
            const float dw       = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu));
            const uint32_t w0    = q32[(half * 3 + 0) * 16 + r];
            const uint32_t w1    = q32[(half * 3 + 1) * 16 + r];
            const uint32_t w2    = q32[(half * 3 + 2) * 16 + r];
            const int32_t p0     = dev_rocmfp6_unpack4(w0 & 0xFFFFFFu);
            const int32_t p1     = dev_rocmfp6_unpack4((w0 >> 24) | ((w1 & 0xFFFFu) << 8));
            const int32_t p2     = dev_rocmfp6_unpack4((w1 >> 16) | ((w2 & 0xFFu) << 16));
            const int32_t p3     = dev_rocmfp6_unpack4(w2 >> 8);
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            auto dot4 = [&](const int32_t * xp) {
                int s = dev_sdot4(p0, xp[0], 0);
                s = dev_sdot4(p1, xp[1], s);
                s = dev_sdot4(p2, xp[2], s);
                return dev_sdot4(p3, xp[3], s);
            };
            a0 += dw * xd_b[0] * (float) dot4(xq_b);
            if constexpr (multi_t) {
                if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot4(xq_b + 1 * q_stride);
                if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot4(xq_b + 2 * q_stride);
                if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot4(xq_b + 3 * q_stride);
            }
        }
    }

    if constexpr (!multi_t) {
        __shared__ float smem[4][32];
        smem[warp][lane] = a0;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            split_buf[(int64_t) sk * M + row] =
                (smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16]) +
                (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16]);
        }
    } else {
        __shared__ float smem[4][4][32];
        smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
        smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            auto st_t = [&](int ti) {
                split_buf[((t0 + ti) * SK + sk) * M + row] =
                    (smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                    (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16]);
            };
            st_t(0);
            if (nt > 1) st_t(1);
            if (nt > 2) st_t(2);
            if (nt > 3) st_t(3);
        }
    }
}

__global__ void k_gemv_q6k_swiz_t1_q8(const uint8_t * __restrict__ W,
                                      const int32_t * __restrict__ x_qs,
                                      const float * __restrict__ x_d,
                                      float * __restrict__ y,
                                      int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int n        = lane >> 4; // 0 or 1 (128-elem half)
    const int64_t row  = tile * 16 + r;

    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb    = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d         = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
            const uint32_t sc_lo  = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi  = sc32[(2 * n + 1) * 16 + r];
            const int32_t * xq_n  = x_qs + bk * 64 + n * 32;
            const float *   xd_n  = x_d  + bk * 8  + n * 4;
            float bsum = 0.0f;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0 = (qg & 1) * 16;
                const float sc0  = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float sc1  = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0  = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0  = 8 * n;
                const int ql_sh  = (qg >= 2) ? 4 : 0;
                const int qh_sh  = qg * 2;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0 + q)     * 16 + r], qh32[(qh_w0 + q)     * 16 + r], ql_sh, qh_sh);
                    const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0 + 4 + q) * 16 + r], qh32[(qh_w0 + 4 + q) * 16 + r], ql_sh, qh_sh);
                    s0 = dev_sdot4(w0, xq_n[qg * 8 + q],     s0);
                    s1 = dev_sdot4(w1, xq_n[qg * 8 + 4 + q], s1);
                }
                bsum += xd_n[qg] * (sc0 * (float) s0 + sc1 * (float) s1);
            }
            acc += d * bsum;
        }
    }
    __shared__ float smem[4][32];
    smem[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float tot = ((smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16]) +
                           (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16])) * scale_w;
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

template <int NWARPS>
__global__ void k_gemv_q8_swiz_t1_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int lane      = threadIdx.x;
    const int warp      = threadIdx.y;
    const int r         = lane & 15;
    const int half      = lane >> 4; // 0 or 1 (4 u32 words each = 16 elems)
    const int64_t row   = tile * 16 + r;

    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += NWARPS) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 34);
            const uint32_t * q32 = (const uint32_t *) tb;
            const float d        = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]) * x_d[bk];
            const int32_t * xq   = x_qs + bk * 8 + half * 4;
            int isum = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                isum = dev_sdot4((int32_t) q32[(half * 4 + wi) * 16 + r], xq[wi], isum);
            }
            acc += d * (float) isum;
        }
    }
    __shared__ float smem[NWARPS][32];
    smem[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += smem[w][r] + smem[w][r + 16];
        tot *= scale_w;
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

// ZERO-SPILL TN=4 Multi-Token Spec-Verify GEMMs (compile-time scalar accumulators a0..a3 = 100% VGPR, 0 local spill!)
template <uint32_t k_bits>
__global__ void k_gemm_trellis_tn_q8(const uint32_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, int64_t n_tokens,
                                     float scale_w, bool accumulate) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint32_t * blk = W + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 64 + half * 32;
            const float *   xd_b = x_d  + t0 * d_stride + bk * 8  + half * 4;
            if constexpr (k_bits == 4u) {
                const uint32_t wbase = (uint32_t) (half * 16);
                uint32_t w0 = blk[wbase * 16u];
                uint32_t w1 = blk[(wbase + 1u) * 16u];
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t wi = wbase + (uint32_t) (sb * 4 + i);
                        const uint32_t w2 = (wi + 2u < nwords) ? blk[(wi + 2u) * 16u] : 0u;
                        const int32_t p0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w1, w0, 22u));
                        const int32_t p1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w2, w1, 6u));
                        const int q0 = sb * 8 + i * 2;
                        s0 = dev_sdot4(p0, xq_b[q0], s0); s0 = dev_sdot4(p1, xq_b[q0 + 1], s0);
                        if (nt > 1) { s1 = dev_sdot4(p0, xq_b[1 * q_stride + q0], s1); s1 = dev_sdot4(p1, xq_b[1 * q_stride + q0 + 1], s1); }
                        if (nt > 2) { s2 = dev_sdot4(p0, xq_b[2 * q_stride + q0], s2); s2 = dev_sdot4(p1, xq_b[2 * q_stride + q0 + 1], s2); }
                        if (nt > 3) { s3 = dev_sdot4(p0, xq_b[3 * q_stride + q0], s3); s3 = dev_sdot4(p1, xq_b[3 * q_stride + q0 + 1], s3); }
                        w0 = w1; w1 = w2;
                    }
                    a0 += d * (float) s0 * xd_b[sb];
                    if (nt > 1) a1 += d * (float) s1 * xd_b[1 * d_stride + sb];
                    if (nt > 2) a2 += d * (float) s2 * xd_b[2 * d_stride + sb];
                    if (nt > 3) a3 += d * (float) s3 * xd_b[3 * d_stride + sb];
                }
            } else {
                const uint32_t p0_init = (32u - 14u + k_bits) + (uint32_t) (half * 128) * k_bits;
                uint32_t cur_wi = p0_init >> 5;
                uint32_t w0 = blk[cur_wi * 16u];
                uint32_t w1 = (cur_wi + 1u < nwords) ? blk[(cur_wi + 1u) * 16u] : 0u;
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const uint32_t p  = p0_init + (uint32_t) ((sb * 8 + q) * 4) * k_bits;
                        const uint32_t wi = p >> 5;
                        const uint32_t sh = p & 31u;
                        if (wi != cur_wi) {
                            w0 = (wi == cur_wi + 1u) ? w1 : blk[wi * 16u];
                            w1 = (wi + 1u < nwords) ? blk[(wi + 1u) * 16u] : 0u;
                            cur_wi = wi;
                        }
                        const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
                        const int32_t pv = dev_trellis_pack4<k_bits>(bits);
                        const int qo = sb * 8 + q;
                        s0 = dev_sdot4(pv, xq_b[qo], s0);
                        if (nt > 1) s1 = dev_sdot4(pv, xq_b[1 * q_stride + qo], s1);
                        if (nt > 2) s2 = dev_sdot4(pv, xq_b[2 * q_stride + qo], s2);
                        if (nt > 3) s3 = dev_sdot4(pv, xq_b[3 * q_stride + qo], s3);
                    }
                    a0 += d * (float) s0 * xd_b[sb];
                    if (nt > 1) a1 += d * (float) s1 * xd_b[1 * d_stride + sb];
                    if (nt > 2) a2 += d * (float) s2 * xd_b[2 * d_stride + sb];
                    if (nt > 3) a3 += d * (float) s3 * xd_b[3 * d_stride + sb];
                }
            }
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

// 1-wave32-per-tile-16 NOSYNC Q4_0_ROCMI4 TN=8 GEMM (single weight pass for T=2..8, ZERO LDS, ZERO sync, bit-exact with T=1!)
template <int TN>
__global__ void k_gemm_rocmi4_tn_q8_nosync(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ y,
                                           int64_t M, int64_t K, int64_t n_tokens,
                                           float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int64_t t0   = (int64_t) blockIdx.y * TN;
    const int     nt   = (int) min((int64_t) TN, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a[TN];
#pragma unroll
    for (int ti = 0; ti < TN; ++ti) a[ti] = 0.0f;
    if (row < M) {
        const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 17);
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb = w_tile + (size_t) bk * (16 * 17);
            const float dw = dev_ue4m3_to_f32(tb[256 + r]);
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            int s[TN];
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) s[ti] = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
#pragma unroll
                for (int ti = 0; ti < TN; ++ti) {
                    if (ti < nt) {
                        s[ti] = dev_sdot4(v.x, xq_b[ti * q_stride + w],     s[ti]);
                        s[ti] = dev_sdot4(v.y, xq_b[ti * q_stride + w + 4], s[ti]);
                    }
                }
            }
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) {
                if (ti < nt) a[ti] += (dw * xd_b[ti * d_stride]) * (float) s[ti];
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TN; ++ti) {
        if (ti < nt) {
            const float tot = (a[ti] + __shfl_xor(a[ti], 16, WAVE_SIZE)) * scale_w;
            if (half == 0 && row < M) {
                if (accumulate) y[(t0 + ti) * M + row] += tot;
                else y[(t0 + ti) * M + row] = tot;
            }
        }
    }
}

// 1-wave32-per-tile-16 NOSYNC Q6_K swiz TN=4/8 GEMM (single weight pass for T=2..8, ZERO LDS, ZERO sync, bit-exact with T=1!)
template <int TN>
__global__ void k_gemm_q6k_swiz_tn_q8_nosync(const uint8_t * __restrict__ W,
                                             const int32_t * __restrict__ x_qs,
                                             const float * __restrict__ x_d,
                                             float * __restrict__ y,
                                             int64_t M, int64_t K, int64_t n_tokens,
                                             float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (tile * 16 >= M) return;
    const int64_t t0   = (int64_t) blockIdx.y * TN;
    const int     nt   = (int) min((int64_t) TN, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int r        = lane & 15;
    const int n        = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a[TN];
#pragma unroll
    for (int ti = 0; ti < TN; ++ti) a[ti] = 0.0f;
    if (row < M) {
        const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 210);
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb    = w_tile + (size_t) bk * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d         = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
            const uint32_t sc_lo  = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi  = sc32[(2 * n + 1) * 16 + r];
            const int32_t * xq_b  = x_qs + t0 * q_stride + bk * 64 + n * 32;
            const float *   xd_b  = x_d  + t0 * d_stride + bk * 8  + n * 4;
            float b[TN];
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) b[ti] = 0.0f;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0 = (qg & 1) * 16;
                const float sc0  = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float sc1  = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0  = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0  = 8 * n;
                const int ql_sh  = (qg >= 2) ? 4 : 0;
                const int qh_sh  = qg * 2;
                int p[TN], rr[TN];
#pragma unroll
                for (int ti = 0; ti < TN; ++ti) { p[ti] = 0; rr[ti] = 0; }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0 + q)     * 16 + r], qh32[(qh_w0 + q)     * 16 + r], ql_sh, qh_sh);
                    const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0 + 4 + q) * 16 + r], qh32[(qh_w0 + 4 + q) * 16 + r], ql_sh, qh_sh);
                    const int xo0 = qg * 8 + q;
                    const int xo1 = qg * 8 + 4 + q;
#pragma unroll
                    for (int ti = 0; ti < TN; ++ti) {
                        if (ti < nt) {
                            p[ti]  = dev_sdot4(w0, xq_b[ti * q_stride + xo0], p[ti]);
                            rr[ti] = dev_sdot4(w1, xq_b[ti * q_stride + xo1], rr[ti]);
                        }
                    }
                }
#pragma unroll
                for (int ti = 0; ti < TN; ++ti) {
                    if (ti < nt) b[ti] += xd_b[ti * d_stride + qg] * (sc0 * (float) p[ti] + sc1 * (float) rr[ti]);
                }
            }
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) {
                if (ti < nt) a[ti] += d * b[ti];
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TN; ++ti) {
        if (ti < nt) {
            const float tot = (a[ti] + __shfl_xor(a[ti], 16, WAVE_SIZE)) * scale_w;
            if (n == 0 && row < M) {
                if (accumulate) y[(t0 + ti) * M + row] += tot;
                else y[(t0 + ti) * M + row] = tot;
            }
        }
    }
}

__global__ void k_gemm_rocmi4_tn_q8(const uint8_t * __restrict__ W,
                                    const int32_t * __restrict__ x_qs,
                                    const float * __restrict__ x_d,
                                    float * __restrict__ y,
                                    int64_t M, int64_t K, int64_t n_tokens,
                                    float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const float dw = dev_ue4m3_to_f32(tb[256 + r]);
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                s0 = dev_sdot4(v.x, xq_b[w], s0); s0 = dev_sdot4(v.y, xq_b[w + 4], s0);
                if (nt > 1) { s1 = dev_sdot4(v.x, xq_b[1 * q_stride + w], s1); s1 = dev_sdot4(v.y, xq_b[1 * q_stride + w + 4], s1); }
                if (nt > 2) { s2 = dev_sdot4(v.x, xq_b[2 * q_stride + w], s2); s2 = dev_sdot4(v.y, xq_b[2 * q_stride + w + 4], s2); }
                if (nt > 3) { s3 = dev_sdot4(v.x, xq_b[3 * q_stride + w], s3); s3 = dev_sdot4(v.y, xq_b[3 * q_stride + w + 4], s3); }
            }
            a0 += dw * xd_b[0] * (float) s0;
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) s1;
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) s2;
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) s3;
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

__global__ void k_gemm_rocme8_tn_q8(const uint8_t * __restrict__ W,
                                    const int32_t * __restrict__ x_qs,
                                    const float * __restrict__ x_d,
                                    float * __restrict__ y,
                                    int64_t M, int64_t K, int64_t n_tokens,
                                    float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int sh0      = half * 16;
    const int sh1      = half * 16 + 8;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint32_t sv  = ((const uint32_t *) tb)[r];
            const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
            const float dw     = dev_ue4m3_to_f32(tb[128 + r]);
            const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
            const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            auto dot4 = [&](const int32_t * xp) {
                int s = dev_sdot4(v0.x, xp[0], 0);
                s = dev_sdot4(v0.y, xp[1], s);
                s = dev_sdot4(v1.x, xp[2], s);
                return dev_sdot4(v1.y, xp[3], s);
            };
            a0 += dw * xd_b[0] * (float) dot4(xq_b);
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot4(xq_b + 1 * q_stride);
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot4(xq_b + 2 * q_stride);
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot4(xq_b + 3 * q_stride);
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float sc_eff = scale_w * ROCME8_SCALE_SHIFT;
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * sc_eff;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

__global__ void k_gemm_rocmfp2_tn_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, int64_t n_tokens,
                                     float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const uint32_t qw  = ((const uint32_t *) tb)[half * 16 + r];
            const uint16_t ev  = ((const uint16_t *) (tb + 128))[r];
            const float dw     = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu));
            const int32_t p0   = dev_rocmfp2_unpack4((uint8_t) (qw & 0xFFu));
            const int32_t p1   = dev_rocmfp2_unpack4((uint8_t) ((qw >> 8) & 0xFFu));
            const int32_t p2   = dev_rocmfp2_unpack4((uint8_t) ((qw >> 16) & 0xFFu));
            const int32_t p3   = dev_rocmfp2_unpack4((uint8_t) (qw >> 24));
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            auto dot4 = [&](const int32_t * xp) {
                int s = dev_sdot4(p0, xp[0], 0);
                s = dev_sdot4(p1, xp[1], s);
                s = dev_sdot4(p2, xp[2], s);
                return dev_sdot4(p3, xp[3], s);
            };
            a0 += dw * xd_b[0] * (float) dot4(xq_b);
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot4(xq_b + 1 * q_stride);
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot4(xq_b + 2 * q_stride);
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot4(xq_b + 3 * q_stride);
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

__global__ void k_gemm_rocmfp6_tn_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, int64_t n_tokens,
                                     float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint32_t * q32 = (const uint32_t *) tb;
            const uint16_t ev    = ((const uint16_t *) (tb + 384))[r];
            const float dw       = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu));
            const uint32_t w0    = q32[(half * 3 + 0) * 16 + r];
            const uint32_t w1    = q32[(half * 3 + 1) * 16 + r];
            const uint32_t w2    = q32[(half * 3 + 2) * 16 + r];
            const int32_t p0     = dev_rocmfp6_unpack4(w0 & 0xFFFFFFu);
            const int32_t p1     = dev_rocmfp6_unpack4((w0 >> 24) | ((w1 & 0xFFFFu) << 8));
            const int32_t p2     = dev_rocmfp6_unpack4((w1 >> 16) | ((w2 & 0xFFu) << 16));
            const int32_t p3     = dev_rocmfp6_unpack4(w2 >> 8);
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            auto dot4 = [&](const int32_t * xp) {
                int s = dev_sdot4(p0, xp[0], 0);
                s = dev_sdot4(p1, xp[1], s);
                s = dev_sdot4(p2, xp[2], s);
                return dev_sdot4(p3, xp[3], s);
            };
            a0 += dw * xd_b[0] * (float) dot4(xq_b);
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot4(xq_b + 1 * q_stride);
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot4(xq_b + 2 * q_stride);
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot4(xq_b + 3 * q_stride);
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

template <int MODE>
__global__ void k_gemm_rocm_raw_tn_q8(const uint8_t * __restrict__ W,
                                      const int32_t * __restrict__ x_qs,
                                      const float * __restrict__ x_d,
                                      float * __restrict__ y,
                                      int64_t M, int64_t K, int64_t n_tokens,
                                      float scale_w, bool accumulate) {
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    constexpr size_t bb = (MODE == 0) ? 9 : ((MODE == 1) ? 10 : ((MODE == 2) ? 26 : 17));
    const uint8_t * wr = W + (size_t) row * (size_t) n_blocks_k * bb;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp * WAVE_SIZE + lane; bk < n_blocks_k; bk += 4 * WAVE_SIZE) {
        const uint8_t * blk  = wr + (size_t) bk * bb;
        const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
        const float *   xd_b = x_d  + t0 * d_stride + bk;
        if constexpr (MODE == 0) {
            const float dw = dev_ue4m3_to_f32(blk[8]);
            int2 v[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) v[g] = dev_rocme8_unpack8(blk[g], blk[4 + g]);
            auto dot8 = [&](const int32_t * xp) {
                int s = 0;
#pragma unroll
                for (int g = 0; g < 4; ++g) { s = dev_sdot4(v[g].x, xp[g * 2], s); s = dev_sdot4(v[g].y, xp[g * 2 + 1], s); }
                return s;
            };
            a0 += dw * xd_b[0] * (float) dot8(xq_b);
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot8(xq_b + 1 * q_stride);
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot8(xq_b + 2 * q_stride);
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot8(xq_b + 3 * q_stride);
        } else if constexpr (MODE == 1) {
            const float d0 = dev_ue4m3_to_f32(blk[8]), d1 = dev_ue4m3_to_f32(blk[9]);
            int32_t p[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) p[i] = dev_rocmfp2_unpack4(blk[i]);
            auto dot8 = [&](const int32_t * xp, float dx) {
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) { s0 = dev_sdot4(p[i], xp[i], s0); s1 = dev_sdot4(p[4 + i], xp[4 + i], s1); }
                return dx * (d0 * (float) s0 + d1 * (float) s1);
            };
            a0 += dot8(xq_b, xd_b[0]);
            if (nt > 1) a1 += dot8(xq_b + 1 * q_stride, xd_b[1 * d_stride]);
            if (nt > 2) a2 += dot8(xq_b + 2 * q_stride, xd_b[2 * d_stride]);
            if (nt > 3) a3 += dot8(xq_b + 3 * q_stride, xd_b[3 * d_stride]);
        } else if constexpr (MODE == 2) {
            const float d0 = dev_ue4m3_to_f32(blk[24]), d1 = dev_ue4m3_to_f32(blk[25]);
            int32_t p[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t * pb = blk + i * 3;
                p[i] = dev_rocmfp6_unpack4((uint32_t) pb[0] | ((uint32_t) pb[1] << 8) | ((uint32_t) pb[2] << 16));
            }
            auto dot8 = [&](const int32_t * xp, float dx) {
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) { s0 = dev_sdot4(p[i], xp[i], s0); s1 = dev_sdot4(p[4 + i], xp[4 + i], s1); }
                return dx * (d0 * (float) s0 + d1 * (float) s1);
            };
            a0 += dot8(xq_b, xd_b[0]);
            if (nt > 1) a1 += dot8(xq_b + 1 * q_stride, xd_b[1 * d_stride]);
            if (nt > 2) a2 += dot8(xq_b + 2 * q_stride, xd_b[2 * d_stride]);
            if (nt > 3) a3 += dot8(xq_b + 3 * q_stride, xd_b[3 * d_stride]);
        } else {
            const float dw = dev_ue4m3_to_f32(blk[16]);
            int2 v[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) { uint32_t q4; memcpy(&q4, blk + w * 4, 4); v[w] = dev_rocmi4_unpack_nibbles(q4); }
            auto dot8 = [&](const int32_t * xp) {
                int s = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) { s = dev_sdot4(v[w].x, xp[w], s); s = dev_sdot4(v[w].y, xp[w + 4], s); }
                return s;
            };
            a0 += dw * xd_b[0] * (float) dot8(xq_b);
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) dot8(xq_b + 1 * q_stride);
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) dot8(xq_b + 2 * q_stride);
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) dot8(xq_b + 3 * q_stride);
        }
    }
    a0 = dev_warp_reduce_sum(a0); a1 = dev_warp_reduce_sum(a1);
    a2 = dev_warp_reduce_sum(a2); a3 = dev_warp_reduce_sum(a3);
    __shared__ float s_w[4][4];
    if (lane == 0) { s_w[0][warp] = a0; s_w[1][warp] = a1; s_w[2][warp] = a2; s_w[3][warp] = a3; }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float sc_eff = (MODE == 0) ? (scale_w * ROCME8_SCALE_SHIFT) : scale_w;
        auto wr_t = [&](int ti) {
            const float tot = (s_w[ti][0] + s_w[ti][1] + s_w[ti][2] + s_w[ti][3]) * sc_eff;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        wr_t(0);
        if (nt > 1) wr_t(1);
        if (nt > 2) wr_t(2);
        if (nt > 3) wr_t(3);
    }
}

__global__ void k_gemm_q6k_swiz_tn_q8(const uint8_t * __restrict__ W,
                                      const int32_t * __restrict__ x_qs,
                                      const float * __restrict__ x_d,
                                      float * __restrict__ y,
                                      int64_t M, int64_t K, int64_t n_tokens,
                                      float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int n        = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb    = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d         = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
            const uint32_t sc_lo  = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi  = sc32[(2 * n + 1) * 16 + r];
            const int32_t * xq_b  = x_qs + t0 * q_stride + bk * 64 + n * 32;
            const float *   xd_b  = x_d  + t0 * d_stride + bk * 8  + n * 4;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0 = (qg & 1) * 16;
                const float sc0  = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float sc1  = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0  = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0  = 8 * n;
                const int ql_sh  = (qg >= 2) ? 4 : 0;
                const int qh_sh  = qg * 2;
                int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0 + q)     * 16 + r], qh32[(qh_w0 + q)     * 16 + r], ql_sh, qh_sh);
                    const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0 + 4 + q) * 16 + r], qh32[(qh_w0 + 4 + q) * 16 + r], ql_sh, qh_sh);
                    const int xo0 = qg * 8 + q;
                    const int xo1 = qg * 8 + 4 + q;
                    p0 = dev_sdot4(w0, xq_b[xo0], p0); r0 = dev_sdot4(w1, xq_b[xo1], r0);
                    if (nt > 1) { p1 = dev_sdot4(w0, xq_b[1 * q_stride + xo0], p1); r1 = dev_sdot4(w1, xq_b[1 * q_stride + xo1], r1); }
                    if (nt > 2) { p2 = dev_sdot4(w0, xq_b[2 * q_stride + xo0], p2); r2 = dev_sdot4(w1, xq_b[2 * q_stride + xo1], r2); }
                    if (nt > 3) { p3 = dev_sdot4(w0, xq_b[3 * q_stride + xo0], p3); r3 = dev_sdot4(w1, xq_b[3 * q_stride + xo1], r3); }
                }
                b0 += xd_b[qg] * (sc0 * (float) p0 + sc1 * (float) r0);
                if (nt > 1) b1 += xd_b[1 * d_stride + qg] * (sc0 * (float) p1 + sc1 * (float) r1);
                if (nt > 2) b2 += xd_b[2 * d_stride + qg] * (sc0 * (float) p2 + sc1 * (float) r2);
                if (nt > 3) b3 += xd_b[3 * d_stride + qg] * (sc0 * (float) p3 + sc1 * (float) r3);
            }
            a0 += d * b0;
            if (nt > 1) a1 += d * b1;
            if (nt > 2) a2 += d * b2;
            if (nt > 3) a3 += d * b3;
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

__global__ void k_gemm_q8_swiz_tn_q8(const uint8_t * __restrict__ W,
                                     const int32_t * __restrict__ x_qs,
                                     const float * __restrict__ x_d,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, int64_t n_tokens,
                                     float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int     nt   = (int) min((int64_t) 4, n_tokens - t0);
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb   = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 34);
            const uint32_t * q32 = (const uint32_t *) tb;
            const float dw       = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
            const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = x_d  + t0 * d_stride + bk;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const int32_t qw = (int32_t) q32[(half * 4 + wi) * 16 + r];
                s0 = dev_sdot4(qw, xq_b[wi], s0);
                if (nt > 1) s1 = dev_sdot4(qw, xq_b[1 * q_stride + wi], s1);
                if (nt > 2) s2 = dev_sdot4(qw, xq_b[2 * q_stride + wi], s2);
                if (nt > 3) s3 = dev_sdot4(qw, xq_b[3 * q_stride + wi], s3);
            }
            a0 += dw * xd_b[0] * (float) s0;
            if (nt > 1) a1 += dw * xd_b[1 * d_stride] * (float) s1;
            if (nt > 2) a2 += dw * xd_b[2 * d_stride] * (float) s2;
            if (nt > 3) a3 += dw * xd_b[3 * d_stride] * (float) s3;
        }
    }
    __shared__ float smem[4][4][32];
    smem[0][warp][lane] = a0; smem[1][warp][lane] = a1;
    smem[2][warp][lane] = a2; smem[3][warp][lane] = a3;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto write_t = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r + 16]) + (smem[ti][1][r] + smem[ti][1][r + 16]) +
                               (smem[ti][2][r] + smem[ti][2][r + 16]) + (smem[ti][3][r] + smem[ti][3][r + 16])) * scale_w;
            if (accumulate) y[(t0 + ti) * M + row] += tot;
            else y[(t0 + ti) * M + row] = tot;
        };
        write_t(0);
        if (nt > 1) write_t(1);
        if (nt > 2) write_t(2);
        if (nt > 3) write_t(3);
    }
}

__global__ void k_gemm_q6k_tn_q8(const uint8_t * __restrict__ W,
                                 const int32_t * __restrict__ x_qs,
                                 const float * __restrict__ x_d,
                                 float * __restrict__ y,
                                 int64_t M, int64_t K, int64_t n_tokens,
                                 float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x;
    const int n      = (lane >> 4) & 1;
    const int qg     = (lane >> 2) & 3;
    const int half16 = (lane >> 1) & 1;
    const int pair   = lane & 1;
    const int l0     = half16 * 16 + pair * 8;
    const int ql_off = 64 * n + ((qg & 1) ? 32 : 0) + l0;
    const int qh_off = 128 + 32 * n + l0;
    const int ql_sh  = (qg >= 2) ? 4 : 0;
    const int qh_sh  = qg * 2;
    const int sc_idx = 8 * n + 2 * qg + half16;
    const int xq_off = n * 32 + qg * 8 + (l0 >> 2);
    const int xd_off = n * 4 + qg;
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const uint8_t * blk = W + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 210;
        const float dsc = dev_fp16_bits_to_f32(*(const uint16_t *) (blk + 208)) * (float) ((const int8_t *) (blk + 192))[sc_idx];
        const int32_t w0 = dev_q6k_unpack4(dev_load_u32_unaligned2(blk + ql_off),     dev_load_u32_unaligned2(blk + qh_off),     ql_sh, qh_sh);
        const int32_t w1 = dev_q6k_unpack4(dev_load_u32_unaligned2(blk + ql_off + 4), dev_load_u32_unaligned2(blk + qh_off + 4), ql_sh, qh_sh);
        const int32_t * xq_b = x_qs + t0 * q_stride + bk * 64 + xq_off;
        const float *   xd_b = x_d  + t0 * d_stride + bk * 8  + xd_off;
        a0 += dsc * xd_b[0] * (float) dev_sdot4(w1, xq_b[1], dev_sdot4(w0, xq_b[0], 0));
        if (nt > 1) a1 += dsc * xd_b[1 * d_stride] * (float) dev_sdot4(w1, xq_b[1 * q_stride + 1], dev_sdot4(w0, xq_b[1 * q_stride + 0], 0));
        if (nt > 2) a2 += dsc * xd_b[2 * d_stride] * (float) dev_sdot4(w1, xq_b[2 * q_stride + 1], dev_sdot4(w0, xq_b[2 * q_stride + 0], 0));
        if (nt > 3) a3 += dsc * xd_b[3 * d_stride] * (float) dev_sdot4(w1, xq_b[3 * q_stride + 1], dev_sdot4(w0, xq_b[3 * q_stride + 0], 0));
    }
    auto wr = [&](int ti, float v) {
        const float tot = dev_warp_reduce_sum(v) * scale_w;
        if (lane == 0) { if (accumulate) y[(t0 + ti) * M + row] += tot; else y[(t0 + ti) * M + row] = tot; }
    };
    wr(0, a0);
    if (nt > 1) wr(1, a1);
    if (nt > 2) wr(2, a2);
    if (nt > 3) wr(3, a3);
}

template <bool is_rocmfp8>
__global__ void k_gemm_q8_tn_q8(const uint8_t * __restrict__ W,
                                const int32_t * __restrict__ x_qs,
                                const float * __restrict__ x_d,
                                float * __restrict__ y,
                                int64_t M, int64_t K, int64_t n_tokens,
                                float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x;
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;
    constexpr size_t bb = is_rocmfp8 ? 33 : 34;
    const uint8_t * wr_ptr = W + (size_t) row * (size_t) n_blocks_k * bb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t bk = lane; bk < n_blocks_k; bk += WAVE_SIZE) {
        const uint8_t * blk = wr_ptr + (size_t) bk * bb;
        float d;
        const uint8_t * qs;
        if constexpr (is_rocmfp8) { d = dev_ue4m3_to_f32(blk[32]); qs = blk; }
        else { d = dev_fp16_bits_to_f32(*(const uint16_t *) blk); qs = blk + 2; }
        const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
        const float *   xd_b = x_d  + t0 * d_stride + bk;
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int32_t qw;
            if constexpr (is_rocmfp8) { memcpy(&qw, qs + q * 4, 4); }
            else { qw = (int32_t) dev_load_u32_unaligned2(qs + q * 4); }
            s0 = dev_sdot4(qw, xq_b[q], s0);
            if (nt > 1) s1 = dev_sdot4(qw, xq_b[1 * q_stride + q], s1);
            if (nt > 2) s2 = dev_sdot4(qw, xq_b[2 * q_stride + q], s2);
            if (nt > 3) s3 = dev_sdot4(qw, xq_b[3 * q_stride + q], s3);
        }
        a0 += d * xd_b[0] * (float) s0;
        if (nt > 1) a1 += d * xd_b[1 * d_stride] * (float) s1;
        if (nt > 2) a2 += d * xd_b[2 * d_stride] * (float) s2;
        if (nt > 3) a3 += d * xd_b[3 * d_stride] * (float) s3;
    }
    auto wr = [&](int ti, float v) {
        const float tot = dev_warp_reduce_sum(v) * scale_w;
        if (lane == 0) { if (accumulate) y[(t0 + ti) * M + row] += tot; else y[(t0 + ti) * M + row] = tot; }
    };
    wr(0, a0);
    if (nt > 1) wr(1, a1);
    if (nt > 2) wr(2, a2);
    if (nt > 3) wr(3, a3);
}

template <uint32_t k_bits>
__device__ __forceinline__ float dev_trellis_dot128_swiz(const uint32_t * __restrict__ blk,
                                                         const float4 * __restrict__ xb4,
                                                         int half) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    float bsum = 0.0f;
    if constexpr (k_bits == 4u) {
        const uint32_t wbase = (uint32_t) (half * 16);
        uint32_t w0 = blk[wbase * 16u];
        uint32_t w1 = blk[(wbase + 1u) * 16u];
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const uint32_t w2 = (wbase + (uint32_t) i + 2u < nwords) ? blk[(wbase + (uint32_t) i + 2u) * 16u] : 0u;
            const int32_t p0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w1, w0, 22u));
            const int32_t p1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w2, w1, 6u));
            const float4 x0 = xb4[i * 2];
            const float4 x1 = xb4[i * 2 + 1];
            bsum += x0.x * (float) (int8_t) (p0 & 0xFF)
                  + x0.y * (float) (int8_t) ((p0 >> 8) & 0xFF)
                  + x0.z * (float) (int8_t) ((p0 >> 16) & 0xFF)
                  + x0.w * (float) (int8_t) ((p0 >> 24) & 0xFF)
                  + x1.x * (float) (int8_t) (p1 & 0xFF)
                  + x1.y * (float) (int8_t) ((p1 >> 8) & 0xFF)
                  + x1.z * (float) (int8_t) ((p1 >> 16) & 0xFF)
                  + x1.w * (float) (int8_t) ((p1 >> 24) & 0xFF);
            w0 = w1;
            w1 = w2;
        }
    } else {
        const uint32_t p0_init = (32u - 14u + k_bits) + (uint32_t) (half * 128) * k_bits;
        uint32_t cur_wi = p0_init >> 5;
        uint32_t w0 = blk[cur_wi * 16u];
        uint32_t w1 = (cur_wi + 1u < nwords) ? blk[(cur_wi + 1u) * 16u] : 0u;
#pragma unroll 4
        for (int q = 0; q < 32; ++q) {
            const uint32_t p  = p0_init + (uint32_t) (q * 4) * k_bits;
            const uint32_t wi = p >> 5;
            const uint32_t sh = p & 31u;
            if (wi != cur_wi) {
                w0 = (wi == cur_wi + 1u) ? w1 : blk[wi * 16u];
                w1 = (wi + 1u < nwords) ? blk[(wi + 1u) * 16u] : 0u;
                cur_wi = wi;
            }
            const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
            const int32_t pv = dev_trellis_pack4<k_bits>(bits);
            const float4 xv = xb4[q];
            bsum += xv.x * (float) (int8_t) (pv & 0xFF)
                  + xv.y * (float) (int8_t) ((pv >> 8) & 0xFF)
                  + xv.z * (float) (int8_t) ((pv >> 16) & 0xFF)
                  + xv.w * (float) (int8_t) ((pv >> 24) & 0xFF);
        }
    }
    return bsum;
}

template <uint32_t k_bits, bool swizzled>
__global__ void k_gemv_trellis_t1(const uint32_t * __restrict__ W,
                                  const float * __restrict__ x,
                                  float * __restrict__ y,
                                  int64_t M, int64_t K, float scale_w, bool accumulate) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;

    if constexpr (swizzled) {
        // 16 rows per block, 4 warps split K across blocks of 256:
        // lane % 16 = row_in_tile (100% coalesced 64B word loads!),
        // lane / 16 = half of the 256-weight block (each half = 128 weights = 32 quads).
        const int64_t tile = blockIdx.x;
        const int lane     = threadIdx.x; // 0..31
        const int warp     = threadIdx.y; // 0..3
        const int r        = lane & 15;   // row in tile
        const int half     = lane >> 4;   // 0 or 1
        const int64_t row  = tile * 16 + r;

        __shared__ float smem_acc[4][32];

        float acc = 0.0f;
        for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
            if (row < M) {
                const uint32_t * blk = W + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
                const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
                const float4 * xb4 = (const float4 *) (x + bk * 256 + half * 128);
                acc += d * dev_trellis_dot128_swiz<k_bits>(blk, xb4, half);
            }
        }
        smem_acc[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            float total = ((smem_acc[0][r] + smem_acc[0][r + 16])
                         + (smem_acc[1][r] + smem_acc[1][r + 16])
                         + (smem_acc[2][r] + smem_acc[2][r + 16])
                         + (smem_acc[3][r] + smem_acc[3][r + 16])) * scale_w;
            if (accumulate) y[row] += total;
            else y[row] = total;
        }
    } else {
        // Raw row-major: 1 warp per row, 4 warps per block = 4 rows/block.
        const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
        if (row >= M) return;
        const int lane = threadIdx.x; // 0..31 -> handles 2 quads (8 weights) per 256-blk
        float acc = 0.0f;
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint32_t * blk = W + (row * n_blocks_k + bk) * nwords;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
            const float * xb = x + bk * 256 + lane * 8;
            const int32_t p0 = dev_trellis_unpack4_at<k_bits, false>(blk, (uint32_t) (lane * 8));
            const int32_t p1 = dev_trellis_unpack4_at<k_bits, false>(blk, (uint32_t) (lane * 8 + 4));
            const float4 x0 = ((const float4 *) xb)[0];
            const float4 x1 = ((const float4 *) xb)[1];
            float s = x0.x * (float) (int8_t) (p0 & 0xFF)
                    + x0.y * (float) (int8_t) ((p0 >> 8) & 0xFF)
                    + x0.z * (float) (int8_t) ((p0 >> 16) & 0xFF)
                    + x0.w * (float) (int8_t) ((p0 >> 24) & 0xFF)
                    + x1.x * (float) (int8_t) (p1 & 0xFF)
                    + x1.y * (float) (int8_t) ((p1 >> 8) & 0xFF)
                    + x1.z * (float) (int8_t) ((p1 >> 16) & 0xFF)
                    + x1.w * (float) (int8_t) ((p1 >> 24) & 0xFF);
            acc += d * s;
        }
        acc = dev_warp_reduce_sum(acc) * scale_w;
        if (lane == 0) {
            if (accumulate) y[row] += acc;
            else y[row] = acc;
        }
    }
}

template <bool swizzled, bool is_fp4>
__global__ void k_gemv_rocmi4_t1(const uint8_t * __restrict__ W,
                                 const float * __restrict__ x,
                                 float * __restrict__ y,
                                 int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    if constexpr (swizzled) {
        // 16 rows per tile, 8 warps split K blocks, 16 lanes = 16 rows (100% coalesced!).
        const int64_t tile = blockIdx.x;
        const int lane     = threadIdx.x; // 0..31
        const int warp     = threadIdx.y; // 0..3
        const int r        = lane & 15;
        const int half     = lane >> 4;   // 0 or 1 (2 u32 words each)
        const int64_t row  = tile * 16 + r;
        __shared__ float smem_acc[4][32];

        float acc = 0.0f;
        for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
            if (row < M) {
                const uint8_t * tb = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const float d = dev_ue4m3_to_f32(tb[256 + r]) * (is_fp4 ? 0.5f : 1.0f);
                const uint32_t * q32 = (const uint32_t *) tb;
                const float * xb = x + bk * 32;
                float bsum = 0.0f;
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const uint32_t q4 = q32[w * 16 + r];
                    const float4 xlo = ((const float4 *) (xb + w * 4))[0];
                    const float4 xhi = ((const float4 *) (xb + 16 + w * 4))[0];
                    if constexpr (is_fp4) {
                        const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
                        bsum += xlo.x * c_fp4_e2m1_x2[b0 & 15] + xlo.y * c_fp4_e2m1_x2[b1 & 15]
                              + xlo.z * c_fp4_e2m1_x2[b2 & 15] + xlo.w * c_fp4_e2m1_x2[b3 & 15]
                              + xhi.x * c_fp4_e2m1_x2[b0 >> 4] + xhi.y * c_fp4_e2m1_x2[b1 >> 4]
                              + xhi.z * c_fp4_e2m1_x2[b2 >> 4] + xhi.w * c_fp4_e2m1_x2[b3 >> 4];
                    } else {
                        const int2 v = dev_rocmi4_unpack_nibbles(q4);
                        bsum += xlo.x * (float) (int8_t) (v.x & 0xFF)
                              + xlo.y * (float) (int8_t) ((v.x >> 8) & 0xFF)
                              + xlo.z * (float) (int8_t) ((v.x >> 16) & 0xFF)
                              + xlo.w * (float) (int8_t) ((v.x >> 24) & 0xFF)
                              + xhi.x * (float) (int8_t) (v.y & 0xFF)
                              + xhi.y * (float) (int8_t) ((v.y >> 8) & 0xFF)
                              + xhi.z * (float) (int8_t) ((v.y >> 16) & 0xFF)
                              + xhi.w * (float) (int8_t) ((v.y >> 24) & 0xFF);
                    }
                }
                acc += d * bsum;
            }
        }
        smem_acc[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && lane < 16 && row < M) {
            float total = ((smem_acc[0][r] + smem_acc[0][r + 16])
                         + (smem_acc[1][r] + smem_acc[1][r + 16])
                         + (smem_acc[2][r] + smem_acc[2][r + 16])
                         + (smem_acc[3][r] + smem_acc[3][r + 16])) * scale_w;
            if (accumulate) y[row] += total;
            else y[row] = total;
        }
    } else {
        const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
        if (row >= M) return;
        const int lane = threadIdx.x;
        float acc = 0.0f;
        for (int64_t bk = lane; bk < n_blocks_k; bk += WAVE_SIZE) {
            const uint8_t * blk = W + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 17;
            const float d = dev_ue4m3_to_f32(blk[16]) * (is_fp4 ? 0.5f : 1.0f);
            const float * xb = x + bk * 32;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t q4;
                memcpy(&q4, blk + w * 4, 4);
                const float4 xlo = ((const float4 *) (xb + w * 4))[0];
                const float4 xhi = ((const float4 *) (xb + 16 + w * 4))[0];
                if constexpr (is_fp4) {
                    const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
                    s += xlo.x * c_fp4_e2m1_x2[b0 & 15] + xlo.y * c_fp4_e2m1_x2[b1 & 15]
                       + xlo.z * c_fp4_e2m1_x2[b2 & 15] + xlo.w * c_fp4_e2m1_x2[b3 & 15]
                       + xhi.x * c_fp4_e2m1_x2[b0 >> 4] + xhi.y * c_fp4_e2m1_x2[b1 >> 4]
                       + xhi.z * c_fp4_e2m1_x2[b2 >> 4] + xhi.w * c_fp4_e2m1_x2[b3 >> 4];
                } else {
                    const int2 v = dev_rocmi4_unpack_nibbles(q4);
                    s += xlo.x * (float) (int8_t) (v.x & 0xFF)
                       + xlo.y * (float) (int8_t) ((v.x >> 8) & 0xFF)
                       + xlo.z * (float) (int8_t) ((v.x >> 16) & 0xFF)
                       + xlo.w * (float) (int8_t) ((v.x >> 24) & 0xFF)
                       + xhi.x * (float) (int8_t) (v.y & 0xFF)
                       + xhi.y * (float) (int8_t) ((v.y >> 8) & 0xFF)
                       + xhi.z * (float) (int8_t) ((v.y >> 16) & 0xFF)
                       + xhi.w * (float) (int8_t) ((v.y >> 24) & 0xFF);
                }
            }
            acc += d * s;
        }
        acc = dev_warp_reduce_sum(acc) * scale_w;
        if (lane == 0) {
            if (accumulate) y[row] += acc;
            else y[row] = acc;
        }
    }
}

__global__ void k_gemv_q6k_t1(const uint8_t * __restrict__ W,
                              const float * __restrict__ x,
                              float * __restrict__ y,
                              int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x; // 0..31
    const int64_t n_blocks_k = K / 256;
    float acc = 0.0f;
    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const uint8_t * blk = W + ((size_t) row * (size_t) n_blocks_k + (size_t) bk) * 210;
        const uint8_t * ql  = blk;
        const uint8_t * qh  = blk + 128;
        const int8_t *  sc  = (const int8_t *) (blk + 192);
        uint16_t d_bits;
        memcpy(&d_bits, blk + 208, 2);
        const float d = dev_fp16_bits_to_f32(d_bits);
        const int is = lane >> 4;
        float bsum = 0.0f;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t * ql_n = ql + 64 * n;
            const uint8_t * qh_n = qh + 32 * n;
            const int8_t *  sc_n = sc + 8 * n;
            const float * xb = x + bk * 256 + 128 * n;
            const int q1 = (int) ((ql_n[lane]      & 0x0Fu) | (((qh_n[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql_n[lane + 32] & 0x0Fu) | (((qh_n[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql_n[lane]      >> 4)    | (((qh_n[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql_n[lane + 32] >> 4)    | (((qh_n[lane] >> 6) & 3u) << 4)) - 32;
            bsum += (float) sc_n[is + 0] * (float) q1 * xb[lane +  0]
                  + (float) sc_n[is + 2] * (float) q2 * xb[lane + 32]
                  + (float) sc_n[is + 4] * (float) q3 * xb[lane + 64]
                  + (float) sc_n[is + 6] * (float) q4 * xb[lane + 96];
        }
        acc += d * bsum;
    }
    acc = dev_warp_reduce_sum(acc) * scale_w;
    if (lane == 0) {
        if (accumulate) y[row] += acc;
        else y[row] = acc;
    }
}

// 4-warp-per-row F32 GEMV for small-M high-BW projections (e.g. 256x2048 MoE router = 256 blocks -> 580 GB/s!)
__global__ void k_gemv_f32_t1_4w(const float * __restrict__ W,
                                 const float * __restrict__ x,
                                 float * __restrict__ y,
                                 int64_t M, int64_t K, float scale_w, bool accumulate) {
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const float4 * wr4 = (const float4 *) (W + row * K);
    const float4 * x4  = (const float4 *) x;
    const int64_t k4 = K >> 2;
    float acc = 0.0f;
    for (int64_t c = warp * WAVE_SIZE + lane; c < k4; c += 4 * WAVE_SIZE) {
        const float4 wv = wr4[c], xv = x4[c];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = dev_warp_reduce_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float tot = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale_w;
        if (accumulate) y[row] += tot;
        else y[row] = tot;
    }
}

__global__ void k_gemv_dense_t1(const void * __restrict__ W,
                                const float * __restrict__ x,
                                float * __restrict__ y,
                                int64_t M, int64_t K, int kind, float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    float acc = 0.0f;
    if (kind == 0) {
        if ((K & 3) == 0) {
            const float4 * wr4 = (const float4 *) ((const float *) W + row * K);
            const float4 * x4  = (const float4 *) x;
            const int64_t k4 = K >> 2;
            for (int64_t c = lane; c < k4; c += WAVE_SIZE) {
                const float4 wv = wr4[c], xv = x4[c];
                acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        } else {
            const float * wr = (const float *) W + row * K;
            for (int64_t c = lane; c < K; c += WAVE_SIZE) acc += wr[c] * x[c];
        }
    } else if (kind == 1) {
        const uint16_t * wr = (const uint16_t *) W + row * K;
        for (int64_t c = lane; c < K; c += WAVE_SIZE) acc += dev_fp16_bits_to_f32(wr[c]) * x[c];
    } else if (kind == 2) {
        const uint16_t * wr = (const uint16_t *) W + row * K;
        for (int64_t c = lane; c < K; c += WAVE_SIZE) acc += dev_bf16_bits_to_f32(wr[c]) * x[c];
    } else if (kind == 3 || kind == 4) {
        const int64_t n_blocks_k = K / 32;
        const size_t bb = (kind == 4) ? 33 : 34;
        const uint8_t * wr = (const uint8_t *) W + (size_t) row * (size_t) n_blocks_k * bb;
        for (int64_t bk = lane; bk < n_blocks_k; bk += WAVE_SIZE) {
            const uint8_t * blk = wr + (size_t) bk * bb;
            float d;
            const int8_t * qs;
            if (kind == 4) { d = dev_ue4m3_to_f32(blk[32]); qs = (const int8_t *) blk; }
            else { uint16_t db; memcpy(&db, blk, 2); d = dev_fp16_bits_to_f32(db); qs = (const int8_t *) (blk + 2); }
            const float * xb = x + bk * 32;
            const float4 * x4 = (const float4 *) xb;
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t qw;
                memcpy(&qw, qs + q * 4, 4);
                const float4 xv = x4[q];
                s += xv.x * (float) (int8_t) (qw & 0xFFu)
                   + xv.y * (float) (int8_t) ((qw >> 8) & 0xFFu)
                   + xv.z * (float) (int8_t) ((qw >> 16) & 0xFFu)
                   + xv.w * (float) (int8_t) ((qw >> 24) & 0xFFu);
            }
            acc += d * s;
        }
    }
    acc = dev_warp_reduce_sum(acc) * scale_w;
    if (lane == 0) {
        if (accumulate) y[row] += acc;
        else y[row] = acc;
    }
}

// Fast ZERO-SPILL TN=4 F32 GEMM for T=2..16 Spec Verify (eliminates 40 rocBLAS calls/round on F32 MoE router!)
__global__ void k_gemm_f32_tn(const float * __restrict__ W,
                              const float * __restrict__ x,
                              float * __restrict__ y,
                              int64_t M, int64_t K, int64_t n_tokens,
                              float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x;
    const int64_t k4 = K >> 2;
    const float4 * wr4 = (const float4 *) (W + row * K);
    const float4 * x0  = (const float4 *) (x + (t0 + 0) * K);
    const float4 * x1  = (nt > 1) ? (const float4 *) (x + (t0 + 1) * K) : x0;
    const float4 * x2  = (nt > 2) ? (const float4 *) (x + (t0 + 2) * K) : x0;
    const float4 * x3  = (nt > 3) ? (const float4 *) (x + (t0 + 3) * K) : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t c = lane; c < k4; c += WAVE_SIZE) {
        const float4 w = wr4[c];
        const float4 v0 = x0[c];
        a0 += w.x * v0.x + w.y * v0.y + w.z * v0.z + w.w * v0.w;
        if (nt > 1) { const float4 v1 = x1[c]; a1 += w.x * v1.x + w.y * v1.y + w.z * v1.z + w.w * v1.w; }
        if (nt > 2) { const float4 v2 = x2[c]; a2 += w.x * v2.x + w.y * v2.y + w.z * v2.z + w.w * v2.w; }
        if (nt > 3) { const float4 v3 = x3[c]; a3 += w.x * v3.x + w.y * v3.y + w.z * v3.z + w.w * v3.w; }
    }
    auto wr = [&](int ti, float v) {
        const float tot = dev_warp_reduce_sum(v) * scale_w;
        if (lane == 0) { if (accumulate) y[(t0 + ti) * M + row] += tot; else y[(t0 + ti) * M + row] = tot; }
    };
    wr(0, a0);
    if (nt > 1) wr(1, a1);
    if (nt > 2) wr(2, a2);
    if (nt > 3) wr(3, a3);
}

// Fast ZERO-SPILL TN=4 F16/BF16 GEMM for T=2..16 Spec Verify (eliminates rocBLAS calls on BF16/F16 MoE routers
// and matches k_gemv_dense_t1 bit-for-bit in FP32 accumulation order, 100% HIP-Graph capturable!).
template <bool IS_BF16>
__global__ void k_gemm_dense16_tn(const uint16_t * __restrict__ W,
                                  const float * __restrict__ x,
                                  float * __restrict__ y,
                                  int64_t M, int64_t K, int64_t n_tokens,
                                  float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x;
    const uint16_t * wr = W + row * K;
    const float * x0 = x + (t0 + 0) * K;
    const float * x1 = (nt > 1) ? (x + (t0 + 1) * K) : x0;
    const float * x2 = (nt > 2) ? (x + (t0 + 2) * K) : x0;
    const float * x3 = (nt > 3) ? (x + (t0 + 3) * K) : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t c = lane; c < K; c += WAVE_SIZE) {
        const float w = IS_BF16 ? dev_bf16_bits_to_f32(wr[c]) : dev_fp16_bits_to_f32(wr[c]);
        a0 += w * x0[c];
        if (nt > 1) a1 += w * x1[c];
        if (nt > 2) a2 += w * x2[c];
        if (nt > 3) a3 += w * x3[c];
    }
    auto wr_out = [&](int ti, float v) {
        const float tot = dev_warp_reduce_sum(v) * scale_w;
        if (lane == 0) { if (accumulate) y[(t0 + ti) * M + row] += tot; else y[(t0 + ti) * M + row] = tot; }
    };
    wr_out(0, a0);
    if (nt > 1) wr_out(1, a1);
    if (nt > 2) wr_out(2, a2);
    if (nt > 3) wr_out(3, a3);
}

// Ultra-fast 4-warp-per-row F16/BF16 GEMV/GEMM for small-M routers (M <= 256, K % 4 == 0, T = 1..16):
// Lights up all 64 CUs (1 block/row), loads 4 weights (uint2) + 4 floats (float4) per step, bit-exact T=1 == T=2..16!
template <bool IS_BF16>
__global__ void k_gemm_dense16_tn_4w(const uint16_t * __restrict__ W,
                                     const float * __restrict__ x,
                                     float * __restrict__ y,
                                     int64_t M, int64_t K, int64_t n_tokens,
                                     float scale_w, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;
    const int64_t t0 = (int64_t) blockIdx.y * 4;
    const int     nt = (int) min((int64_t) 4, n_tokens - t0);
    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..3
    const int tid    = warp * WAVE_SIZE + lane; // 0..127
    const int64_t k4 = K >> 2;
    const uint2 *  wr4 = (const uint2 *)  (W + row * K);
    const float4 * x0  = (const float4 *) (x + (t0 + 0) * K);
    const float4 * x1  = (nt > 1) ? (const float4 *) (x + (t0 + 1) * K) : x0;
    const float4 * x2  = (nt > 2) ? (const float4 *) (x + (t0 + 2) * K) : x0;
    const float4 * x3  = (nt > 3) ? (const float4 *) (x + (t0 + 3) * K) : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t c = tid; c < k4; c += 128) {
        const uint2 u = wr4[c];
        const float w0 = IS_BF16 ? dev_bf16_bits_to_f32((uint16_t) (u.x & 0xFFFFu)) : dev_fp16_bits_to_f32((uint16_t) (u.x & 0xFFFFu));
        const float w1 = IS_BF16 ? dev_bf16_bits_to_f32((uint16_t) (u.x >> 16))     : dev_fp16_bits_to_f32((uint16_t) (u.x >> 16));
        const float w2 = IS_BF16 ? dev_bf16_bits_to_f32((uint16_t) (u.y & 0xFFFFu)) : dev_fp16_bits_to_f32((uint16_t) (u.y & 0xFFFFu));
        const float w3 = IS_BF16 ? dev_bf16_bits_to_f32((uint16_t) (u.y >> 16))     : dev_fp16_bits_to_f32((uint16_t) (u.y >> 16));
        const float4 v0 = x0[c];
        a0 += w0 * v0.x + w1 * v0.y + w2 * v0.z + w3 * v0.w;
        if (nt > 1) { const float4 v1 = x1[c]; a1 += w0 * v1.x + w1 * v1.y + w2 * v1.z + w3 * v1.w; }
        if (nt > 2) { const float4 v2 = x2[c]; a2 += w0 * v2.x + w1 * v2.y + w2 * v2.z + w3 * v2.w; }
        if (nt > 3) { const float4 v3 = x3[c]; a3 += w0 * v3.x + w1 * v3.y + w2 * v3.z + w3 * v3.w; }
    }
    __shared__ float s_acc[4][4];
    a0 = dev_warp_reduce_sum(a0);
    if (nt > 1) a1 = dev_warp_reduce_sum(a1);
    if (nt > 2) a2 = dev_warp_reduce_sum(a2);
    if (nt > 3) a3 = dev_warp_reduce_sum(a3);
    if (lane == 0) {
        s_acc[warp][0] = a0;
        s_acc[warp][1] = a1;
        s_acc[warp][2] = a2;
        s_acc[warp][3] = a3;
    }
    __syncthreads();
    if (warp == 0 && lane < nt) {
        const float tot = ((s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane])) * scale_w;
        if (accumulate) y[(t0 + lane) * M + row] += tot;
        else            y[(t0 + lane) * M + row] = tot;
    }
}

// -----------------------------------------------------------------------------
// 3. Wave32 In-Register Hadamard-256 FWHT + Sign Flip
// -----------------------------------------------------------------------------

__global__ void k_fwht256_f32(const float * __restrict__ x,
                              const int8_t * __restrict__ signs,
                              float * __restrict__ y,
                              int64_t n_tokens, int64_t dim) {
    const int64_t tok = blockIdx.y;
    const int64_t blk = blockIdx.x;
    const int lane    = threadIdx.x; // 0..31 (each lane owns 8 contiguous elems in 256-blk)
    const int64_t base = blk * 256 + lane * 8;
    const float * xin = x + tok * dim + base;
    float *       yout = y + tok * dim + base;

    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = signs ? (float) signs[base + i] : 1.0f;
        v[i] = xin[i] * s;
    }

    // Stages 0, 1, 2 (intra-thread strides 1, 2, 4)
    auto bfly = [](float & a, float & b) { float t = a + b; b = a - b; a = t; };
    bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
    bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
    bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);

    // Stages 3..7 (cross-lane __shfl_xor masks 1, 2, 4, 8, 16)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor(v[i], mask, WAVE_SIZE);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }

    constexpr float inv_sqrt256 = 0.0625f; // 1 / 16
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        yout[i] = v[i] * inv_sqrt256;
    }
}

// FUSED Wave32 In-Register Hadamard-256 FWHT + Direct Q8 Quantization (ZERO fwht_buf DRAM, ZERO extra launch!)
__global__ void k_fwht256_to_q8(const float * __restrict__ x,
                                const int8_t * __restrict__ signs,
                                int32_t * __restrict__ out_qs,
                                float * __restrict__ out_d,
                                int64_t n_tokens, int64_t dim) {
    const int64_t tok = blockIdx.y;
    const int64_t blk = blockIdx.x;
    const int lane    = threadIdx.x; // 0..31 (4 consecutive lanes = 32 elems = 1 Q8 block!)
    const int64_t base = blk * 256 + lane * 8;
    const float * xin  = x + tok * dim + base;

    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = signs ? (float) signs[base + i] : 1.0f;
        v[i] = xin[i] * s;
    }

    auto bfly = [](float & a, float & b) { float t = a + b; b = a - b; a = t; };
    bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
    bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
    bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor(v[i], mask, WAVE_SIZE);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }

    constexpr float inv_sqrt256 = 0.0625f;
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= inv_sqrt256;
        am = fmaxf(am, fabsf(v[i]));
    }
    am = fmaxf(am, __shfl_xor(am, 1, WAVE_SIZE));
    am = fmaxf(am, __shfl_xor(am, 2, WAVE_SIZE));
    const float d   = am / 127.0f;
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;

    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v[i] * inv)));
    }
    const int sb       = lane >> 2; // 0..7
    const int sub_lane = lane & 3;  // 0..3
    const int64_t g_blk = (tok * (dim / 256) + blk) * 8 + sb;
    out_qs[g_blk * 8 + sub_lane * 2 + 0] = (int32_t) (q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24));
    out_qs[g_blk * 8 + sub_lane * 2 + 1] = (int32_t) (q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24));
    if (sub_lane == 0) out_d[g_blk] = d;
}

// -----------------------------------------------------------------------------
// 4. Embedding, RMSNorm, Elementwise, Split-QG, RoPE+KV, FlashAttention-2
// -----------------------------------------------------------------------------

__global__ void k_embed_lookup(const void * __restrict__ W,
                               const int32_t * __restrict__ tok_ids,
                               float * __restrict__ out,
                               int64_t n_tokens, int64_t dim, uint32_t type_u32) {
    const int64_t tok = blockIdx.y;
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || col >= dim) return;
    const int64_t row = tok_ids[tok];
    const TensorType tt = (TensorType) type_u32;
    float val = 0.0f;

    if (tt == TensorType::F32) {
        val = ((const float *) W)[row * dim + col];
    } else if (tt == TensorType::F16) {
        val = dev_fp16_bits_to_f32(((const uint16_t *) W)[row * dim + col]);
    } else if (tt == TensorType::BF16) {
        val = dev_bf16_bits_to_f32(((const uint16_t *) W)[row * dim + col]);
    } else if (tt == TensorType::Q6_K) {
        const int64_t nb = dim / 256;
        const int64_t bk = col / 256;
        const int     c  = (int) (col % 256);
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 210;
        const int n  = c >> 7;
        const int r  = c & 127;
        const int qg = r >> 5;   // 0..3
        const int l  = r & 31;
        const uint8_t * ql = blk + 64 * n;
        const uint8_t * qh = blk + 128 + 32 * n;
        const int8_t *  sc = (const int8_t *) (blk + 192) + 8 * n;
        uint16_t db; memcpy(&db, blk + 208, 2);
        const float d = dev_fp16_bits_to_f32(db);
        int qv = 0;
        if (qg == 0)      qv = (int) ((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        else if (qg == 1) qv = (int) ((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        else if (qg == 2) qv = (int) ((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
        else              qv = (int) ((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
        const int is = l >> 4;
        val = d * (float) sc[is + 2 * qg] * (float) qv;
    } else if (tt == TensorType::Q4_0_ROCMI4) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const int     c  = (int) (col % 32);
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 17;
        const float d = dev_ue4m3_to_f32(blk[16]);
        const uint8_t byte = blk[c & 15];
        const int nib = (c < 16) ? (byte & 0x0F) : (byte >> 4);
        const int s4  = (nib >= 8) ? (nib - 16) : nib;
        val = d * (float) s4;
    } else if (tt == TensorType::Q8_0) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 34;
        uint16_t db; memcpy(&db, blk, 2);
        val = dev_fp16_bits_to_f32(db) * (float) ((const int8_t *) (blk + 2))[col % 32];
    } else if (tt == TensorType::Q8_0_ROCMFPX) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 33;
        val = dev_ue4m3_to_f32(blk[32]) * (float) ((const int8_t *) blk)[col % 32];
    } else if (tt == TensorType::Q2_T_ROCMFPX || tt == TensorType::Q3_T_ROCMFPX || tt == TensorType::Q4_T_ROCMFPX) {
        const uint32_t kb = (tt == TensorType::Q2_T_ROCMFPX) ? 2u : (tt == TensorType::Q3_T_ROCMFPX ? 3u : 4u);
        const uint32_t nw = 1u + 8u * kb;
        const int64_t nb = dim / 256;
        const int64_t bk = col / 256;
        const uint32_t j = (uint32_t) (col & 255);
        const uint32_t * blk = (const uint32_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * nw;
        const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
        const uint32_t j4 = j & ~3u;
        int32_t p = 0;
        if (kb == 2u)      p = dev_trellis_unpack4_at<2u, false>(blk, j4);
        else if (kb == 3u) p = dev_trellis_unpack4_at<3u, false>(blk, j4);
        else               p = dev_trellis_unpack4_at<4u, false>(blk, j4);
        const int8_t q = (int8_t) ((p >> ((j & 3u) * 8u)) & 0xFF);
        val = d * (float) q;
    } else if (tt == TensorType::Q2_0_ROCME8) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const int     c  = (int) (col & 31);
        const int     g  = c >> 3;
        const int     j  = c & 7;
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 9;
        const float d = dev_ue4m3_to_f32(blk[8]) * ROCME8_SCALE_SHIFT;
        const uint64_t m8 = c_rocme8_table[blk[4 + g]];
        const int mag = (int) ((m8 >> (8 * j)) & 0xFFu);
        const int sv  = ((blk[g] >> j) & 1u) ? -mag : mag;
        val = d * (float) sv;
    } else if (tt == TensorType::Q2_0_ROCMFPX) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const int     c  = (int) (col & 31);
        const int     hf = c >> 4;
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 10;
        const float d = dev_ue4m3_to_f32(blk[8 + hf]);
        const uint8_t code = (blk[c >> 2] >> (2 * (c & 3))) & 3u;
        val = d * (float) c_rocmfp2_lut[code];
    } else if (tt == TensorType::Q6_0_ROCMFPX) {
        const int64_t nb = dim / 32;
        const int64_t bk = col / 32;
        const int     c  = (int) (col & 31);
        const int     hf = c >> 4;
        const int     g4 = c >> 2;
        const int     j4 = c & 3;
        const uint8_t * blk = (const uint8_t *) W + ((size_t) row * (size_t) nb + (size_t) bk) * 26;
        const float d = dev_ue4m3_to_f32(blk[24 + hf]);
        const uint8_t * p = blk + g4 * 3;
        const uint32_t v24 = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        val = d * (float) dev_rocmfp6_i8((v24 >> (6 * j4)) & 63u);
    }
    out[tok * dim + col] = val;
}

__global__ void k_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                          float * __restrict__ y, int64_t dim, float eps, bool add_one) {
    const int64_t tok = blockIdx.x;
    const float * xt = x + tok * dim;
    float *       yt = y + tok * dim;

    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xt[i];
        sum_sq += v * v;
    }
    __shared__ float s_red[32];
    sum_sq = dev_warp_reduce_sum(sum_sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? s_red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float wi = w ? (add_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        yt[i] = xt[i] * inv_rms * wi;
    }
}

__global__ void k_add_f32(const float * a, const float * b, float * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_mul_silu_f32(const float * gate, const float * up, float * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_mul_sigmoid_f32(const float * x, const float * gate, float * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] / (1.0f + expf(-gate[i]));
    }
}

__global__ void k_split_qg(const float * __restrict__ qg, float * __restrict__ q, float * __restrict__ g,
                           int64_t n_tokens, int64_t n_head, int64_t head_dim) {
    const int64_t tok = blockIdx.z;
    const int64_t h   = blockIdx.y;
    const int64_t d   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || h >= n_head || d >= head_dim) return;
    const int64_t src_base = (tok * n_head + h) * (2 * head_dim);
    const int64_t dst_base = (tok * n_head + h) * head_dim;
    q[dst_base + d] = qg[src_base + d];
    g[dst_base + d] = qg[src_base + head_dim + d];
}

__global__ void k_head_rmsnorm(float * __restrict__ x, const float * __restrict__ w,
                               int64_t n_heads, int64_t head_dim, float eps, bool add_one = false) {
    const int64_t row = blockIdx.x; // tok * n_heads + h
    float * xr = x + row * head_dim;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += xr[i] * xr[i];
    __shared__ float red[8];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) head_dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float wi = w ? (add_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        xr[i] = xr[i] * inv * wi;
    }
}

__global__ void k_rope_and_kv_store(float * __restrict__ q, float * __restrict__ k,
                                    const float * __restrict__ v,
                                    uint16_t * __restrict__ k_cache, uint16_t * __restrict__ v_cache,
                                    int64_t n_tokens, int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                    int64_t n_head, int64_t n_head_kv,
                                    int64_t head_dim, int64_t rope_dim, float freq_base,
                                    int64_t max_seq,
                                    const float * __restrict__ q_norm_w,
                                    const float * __restrict__ k_norm_w,
                                    float norm_eps,
                                    bool kv_ring) {
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t pos = pos_start + tok;
    const int64_t half_rope = rope_dim / 2;
    __shared__ float red[8];

    if (h < n_head) {
        float * qh = q + (tok * n_head + h) * head_dim;
        if (q_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += qh[i] * qh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) qh[i] = qh[i] * inv * q_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) rope_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = qh[i];
            const float x1 = qh[i + half_rope];
            qh[i]             = x0 * c - x1 * s;
            qh[i + half_rope] = x0 * s + x1 * c;
        }
    }
    if (h < n_head_kv) {
        float *       kh = k + (tok * n_head_kv + h) * head_dim;
        const float * vh = v + (tok * n_head_kv + h) * head_dim;
        if (k_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += kh[i] * kh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) kh[i] = kh[i] * inv * k_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) rope_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = kh[i];
            const float x1 = kh[i + half_rope];
            kh[i]             = x0 * c - x1 * s;
            kh[i + half_rope] = x0 * s + x1 * c;
        }
        __syncthreads();
        // Store into [n_head_kv, max_seq, head_dim] FP16 KV cache (supports optional circular ring buffer for sliding-window drafters!).
        if (kv_ring || pos < max_seq) {
            const size_t kv_slot = kv_ring ? (size_t) (pos % max_seq) : (size_t) pos;
            const size_t row_off = ((size_t) h * (size_t) max_seq + kv_slot) * (size_t) head_dim;
            uint16_t * kc = k_cache + row_off;
            uint16_t * vc = v_cache + row_off;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                __half hk = __float2half(kh[i]);
                __half hv = __float2half(vh[i]);
                memcpy(&kc[i], &hk, 2);
                memcpy(&vc[i], &hv, 2);
            }
        }
    }
}

__global__ void k_rope_and_kv_store_q8(float * __restrict__ q, float * __restrict__ k,
                                       const float * __restrict__ v,
                                       int8_t * __restrict__ k_q, uint16_t * __restrict__ k_s,
                                       int8_t * __restrict__ v_q, uint16_t * __restrict__ v_s,
                                       int64_t n_tokens, int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                       int64_t n_head, int64_t n_head_kv,
                                       int64_t head_dim, int64_t rope_dim, float freq_base,
                                       int64_t max_seq,
                                       const float * __restrict__ q_norm_w,
                                       const float * __restrict__ k_norm_w,
                                       float norm_eps) {
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t pos = pos_start + tok;
    const int64_t half_rope = rope_dim / 2;
    __shared__ float red[8];

    if (h < n_head) {
        float * qh = q + (tok * n_head + h) * head_dim;
        if (q_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += qh[i] * qh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) qh[i] = qh[i] * inv * q_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) rope_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = qh[i];
            const float x1 = qh[i + half_rope];
            qh[i]             = x0 * c - x1 * s;
            qh[i + half_rope] = x0 * s + x1 * c;
        }
    }
    if (h < n_head_kv) {
        float *       kh = k + (tok * n_head_kv + h) * head_dim;
        const float * vh = v + (tok * n_head_kv + h) * head_dim;
        if (k_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += kh[i] * kh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) kh[i] = kh[i] * inv * k_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) rope_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = kh[i];
            const float x1 = kh[i + half_rope];
            kh[i]             = x0 * c - x1 * s;
            kh[i + half_rope] = x0 * s + x1 * c;
        }
        __syncthreads();
        // Per-32-element symmetric Q8_0 quantization straight into [n_head_kv, max_seq, head_dim] + [n_head_kv, max_seq, head_dim/32].
        if (pos < max_seq) {
            const int64_t n_grp = head_dim / 32;
            const int     warp  = (int) (threadIdx.x >> 5);
            const int     lane  = (int) (threadIdx.x & 31);
            const int     nw    = (int) (blockDim.x >> 5);
            const size_t  slot  = (size_t) h * (size_t) max_seq + (size_t) pos;
            int8_t *      kq_r  = k_q + slot * (size_t) head_dim;
            uint16_t *    ks_r  = k_s + slot * (size_t) n_grp;
            int8_t *      vq_r  = v_q + slot * (size_t) head_dim;
            uint16_t *    vs_r  = v_s + slot * (size_t) n_grp;
            for (int64_t g = warp; g < n_grp; g += nw) {
                const float kv    = kh[g * 32 + lane];
                const float kamax = __shfl(dev_warp_reduce_max(fabsf(kv)), 0, WAVE_SIZE);
                const float ksc   = kamax * (1.0f / 127.0f);
                const float kinv  = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
                kq_r[g * 32 + lane] = (int8_t) max(-127, min(127, __float2int_rn(kv * kinv)));
                if (lane == 0) {
                    __half hs = __float2half(ksc);
                    memcpy(&ks_r[g], &hs, 2);
                }

                const float vv    = vh[g * 32 + lane];
                const float vamax = __shfl(dev_warp_reduce_max(fabsf(vv)), 0, WAVE_SIZE);
                const float vsc   = vamax * (1.0f / 127.0f);
                const float vinv  = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
                vq_r[g * 32 + lane] = (int8_t) max(-127, min(127, __float2int_rn(vv * vinv)));
                if (lane == 0) {
                    __half hs = __float2half(vsc);
                    memcpy(&vs_r[g], &hs, 2);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4b. FP16 WMMA Prefill Attention Helpers (T >= 64) + Split-KV uint4 Decode Attention (T < 64)
// -----------------------------------------------------------------------------

// Transpose + convert Q[T, n_head, head_dim] -> Q_bf16[n_head_kv, T, gqa, head_dim] (for native 68+ TFLOPS RDNA4 BF16 WMMA!)
__global__ void k_fa_q_to_bf16(const float * __restrict__ q,
                               uint16_t * __restrict__ q_bf16,
                               int64_t n_tokens, int64_t n_head, int64_t n_head_kv, int64_t head_dim) {
    const int64_t gqa = n_head / n_head_kv;
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t h_kv = h / gqa;
    const int64_t g    = h % gqa;
    const float * src  = q + (tok * n_head + h) * head_dim;
    uint16_t *    dst  = q_bf16 + ((h_kv * n_tokens + tok) * gqa + g) * head_dim;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = dev_f32_to_bf16_bits(src[d]);
    }
}

__global__ void k_fa_f16_to_bf16(const uint16_t * __restrict__ src_f16,
                                 uint16_t * __restrict__ dst_bf16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_bf16[i] = dev_f32_to_bf16_bits(dev_fp16_bits_to_f32(src_f16[i]));
}

// Fast 1-pass __expf Causal Softmax: S_f32[M_q, kv_len] -> P_bf16[M_q, kv_len]
__global__ void k_fa_causal_softmax_bf16(const float * __restrict__ S,
                                         uint16_t * __restrict__ P_bf16,
                                         int64_t M_q, int64_t kv_len, int64_t gqa,
                                         int64_t pos_start, int64_t q0) {
    const int64_t row = blockIdx.x;
    if (row >= M_q) return;
    const int64_t q_tok = q0 + row / gqa;
    const int64_t lim   = min(kv_len, pos_start + q_tok + 1);
    const float * sr = S + row * kv_len;
    uint16_t *    pr = P_bf16 + row * kv_len;

    float mx = -1e30f;
    for (int64_t j = threadIdx.x; j < lim; j += blockDim.x) mx = fmaxf(mx, sr[j]);
    __shared__ float red[32];
    mx = dev_warp_reduce_max(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : -1e30f;
        v = dev_warp_reduce_max(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float m_max = red[0];

    float lsum = 0.0f;
    if (kv_len <= 4096) {
        float ev[16];
        int   ne = 0;
        for (int64_t j = threadIdx.x; j < lim; j += blockDim.x) {
            const float e = __expf(sr[j] - m_max);
            ev[ne++] = e;
            lsum += e;
        }
        lsum = dev_warp_reduce_sum(lsum);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lsum;
        __syncthreads();
        if (threadIdx.x < 32) {
            const int nw = blockDim.x >> 5;
            float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
            v = dev_warp_reduce_sum(v);
            if (threadIdx.x == 0) red[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
        }
        __syncthreads();
        const float inv_l = red[0];
        int idx = 0;
        for (int64_t j = threadIdx.x; j < kv_len; j += blockDim.x) {
            pr[j] = (j < lim) ? dev_f32_to_bf16_bits(ev[idx++] * inv_l) : 0u;
        }
    } else {
        for (int64_t j = threadIdx.x; j < lim; j += blockDim.x) lsum += __expf(sr[j] - m_max);
        lsum = dev_warp_reduce_sum(lsum);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lsum;
        __syncthreads();
        if (threadIdx.x < 32) {
            const int nw = blockDim.x >> 5;
            float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
            v = dev_warp_reduce_sum(v);
            if (threadIdx.x == 0) red[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
        }
        __syncthreads();
        const float inv_l = red[0];
        for (int64_t j = threadIdx.x; j < kv_len; j += blockDim.x) {
            pr[j] = (j < lim) ? dev_f32_to_bf16_bits(__expf(sr[j] - m_max) * inv_l) : 0u;
        }
    }
}

// Online-Softmax KV-Block Softmax for FlashAttention-2 (supports unlimited 64K/128K+ context!)
// Computes block max m_out[row], block sum l_out[row], and unnormalized P_bf16[row, j] = bf16(exp(S - m_out)).
__global__ void k_fa_online_softmax_bf16(const float * __restrict__ S,
                                         uint16_t * __restrict__ P_bf16,
                                         float * __restrict__ m_out,
                                         float * __restrict__ l_out,
                                         int64_t M_q, int64_t kb, int64_t gqa,
                                         int64_t pos_start, int64_t q0, int64_t k0) {
    const int64_t row = blockIdx.x;
    if (row >= M_q) return;
    const int64_t q_tok     = q0 + row / gqa;
    const int64_t lim_local = min(kb, (pos_start + q_tok + 1) - k0);
    const float * sr = S + row * kb;
    uint16_t *    pr = P_bf16 + row * kb;

    if (lim_local <= 0) {
        for (int64_t j = threadIdx.x; j < kb; j += blockDim.x) pr[j] = 0u;
        if (threadIdx.x == 0) { m_out[row] = -1e30f; l_out[row] = 0.0f; }
        return;
    }

    float mx = -1e30f;
    for (int64_t j = threadIdx.x; j < lim_local; j += blockDim.x) mx = fmaxf(mx, sr[j]);
    __shared__ float red[32];
    mx = dev_warp_reduce_max(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : -1e30f;
        v = dev_warp_reduce_max(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float m_max = red[0];

    float lsum = 0.0f;
    for (int64_t j = threadIdx.x; j < kb; j += blockDim.x) {
        if (j < lim_local) {
            const float e = __expf(sr[j] - m_max);
            pr[j] = dev_f32_to_bf16_bits(e);
            lsum += e;
        } else {
            pr[j] = 0u;
        }
    }
    lsum = dev_warp_reduce_sum(lsum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lsum;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) {
            m_out[row] = m_max;
            l_out[row] = v;
        }
    }
}

// FlashAttention-2 Online Softmax Merge: (m_acc, l_acc, O_acc) += (m_blk, l_blk, O_blk)
__global__ void k_fa_online_merge(float * __restrict__ m_acc,
                                  float * __restrict__ l_acc,
                                  float * __restrict__ O_acc,
                                  const float * __restrict__ m_blk,
                                  const float * __restrict__ l_blk,
                                  const float * __restrict__ O_blk,
                                  int64_t M_q, int64_t head_dim) {
    const int64_t row = blockIdx.x;
    if (row >= M_q) return;
    const float lb = l_blk[row];
    if (lb <= 0.0f) return;
    const float la = l_acc[row];
    const float mb = m_blk[row];
    float *       oa = O_acc + row * head_dim;
    const float * ob = O_blk + row * head_dim;
    if (la <= 0.0f) {
        for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) oa[d] = ob[d];
        if (threadIdx.x == 0) { m_acc[row] = mb; l_acc[row] = lb; }
        return;
    }
    const float ma    = m_acc[row];
    const float m_new = fmaxf(ma, mb);
    const float fa    = __expf(ma - m_new);
    const float fb    = __expf(mb - m_new);
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        oa[d] = oa[d] * fa + ob[d] * fb;
    }
    if (threadIdx.x == 0) {
        m_acc[row] = m_new;
        l_acc[row] = la * fa + lb * fb;
    }
}

// Normalize by l_acc and scatter O_acc[q_blk, gqa, head_dim] -> out[q0 + t, h_kv * gqa + g, head_dim]
__global__ void k_fa_scatter_o_norm(const float * __restrict__ O_acc,
                                    const float * __restrict__ l_acc,
                                    float * __restrict__ out,
                                    int64_t q0, int64_t q_blk, int64_t h_kv,
                                    int64_t n_head, int64_t gqa, int64_t head_dim) {
    const int64_t t = blockIdx.y;
    const int64_t g = blockIdx.x;
    if (t >= q_blk || g >= gqa) return;
    const int64_t row   = t * gqa + g;
    const float   ls    = l_acc[row];
    const float   inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    const float * src   = O_acc + row * head_dim;
    float *       dst   = out   + ((q0 + t) * n_head + h_kv * gqa + g) * head_dim;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d] * inv_l;
    }
}

// Scatter O_f32[q_blk, gqa, head_dim] -> out[q0 + t, h_kv * gqa + g, head_dim]
__global__ void k_fa_scatter_o(const float * __restrict__ O_blk,
                               float * __restrict__ out,
                               int64_t q0, int64_t q_blk, int64_t h_kv,
                               int64_t n_head, int64_t gqa, int64_t head_dim) {
    const int64_t t = blockIdx.y;
    const int64_t g = blockIdx.x;
    if (t >= q_blk || g >= gqa) return;
    const float * src = O_blk + (t * gqa + g) * head_dim;
    float *       dst = out   + ((q0 + t) * n_head + h_kv * gqa + g) * head_dim;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

// High-Bandwidth Split-KV uint4 FlashAttention-2 for Decode & Spec Verify (T < 64):
// 4 Split-KV blocks per (head, tok) x 8 warps = 64+ blocks saturating all 64 RDNA4 CUs!
// Vectorized 128-bit uint4 (8x FP16) loads for head_dim == 256 (8x fewer memory instructions!).
static constexpr int FA_N_SPLITS = 4;

__global__ void k_flash_attention_splitkv(const float * __restrict__ q,
                                          const uint16_t * __restrict__ k_cache,
                                          const uint16_t * __restrict__ v_cache,
                                          float * __restrict__ split_m,
                                          float * __restrict__ split_l,
                                          float * __restrict__ split_o,
                                          int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                          int64_t n_head, int64_t n_head_kv,
                                          int64_t head_dim, int64_t max_seq, float scale) {
    constexpr int NWARPS = 8;
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t tok    = blockIdx.y;
    const int64_t h      = blockIdx.x;
    const int     sp     = (int) blockIdx.z;
    const int64_t h_kv   = h / (n_head / n_head_kv);
    const int64_t kv_len = min(pos_start + tok + 1, max_seq);

    const int64_t p_beg = (kv_len * sp) / FA_N_SPLITS;
    const int64_t p_end = (kv_len * (sp + 1)) / FA_N_SPLITS;

    const float * qh = q + (tok * n_head + h) * head_dim;
    const uint16_t * kh_base = k_cache + h_kv * max_seq * head_dim;
    const uint16_t * vh_base = v_cache + h_kv * max_seq * head_dim;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int n_per_lane = (int) (head_dim / WAVE_SIZE);

    float q_reg[8] = { 0 };
    float o_reg[8] = { 0 };
    const bool vec256 = (head_dim == 256);
    if (vec256) {
        const float4 * q4 = (const float4 *) (qh + lane * 8);
        const float4 a = q4[0], b = q4[1];
        q_reg[0] = a.x; q_reg[1] = a.y; q_reg[2] = a.z; q_reg[3] = a.w;
        q_reg[4] = b.x; q_reg[5] = b.y; q_reg[6] = b.z; q_reg[7] = b.w;
    } else {
        for (int i = 0; i < n_per_lane; ++i) q_reg[i] = qh[i * WAVE_SIZE + lane];
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int64_t p = p_beg + warp; p < p_end; p += NWARPS) {
        const uint16_t * kp = kh_base + p * head_dim;
        const uint16_t * vp = vh_base + p * head_dim;
        float dot = 0.0f;
        if (vec256) {
            const uint4 k4 = ((const uint4 *) kp)[lane]; // 128-bit coalesced load = 8x FP16!
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &k4.x, 4); memcpy(&h1, &k4.y, 4); memcpy(&h2, &k4.z, 4); memcpy(&h3, &k4.w, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
            dot = q_reg[0]*f0.x + q_reg[1]*f0.y + q_reg[2]*f1.x + q_reg[3]*f1.y
                + q_reg[4]*f2.x + q_reg[5]*f2.y + q_reg[6]*f3.x + q_reg[7]*f3.y;
        } else {
            for (int i = 0; i < n_per_lane; ++i) dot += q_reg[i] * dev_fp16_bits_to_f32(kp[i * WAVE_SIZE + lane]);
        }
        dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale;

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float w     = expf(dot - m_new);
        l_sum = l_sum * alpha + w;
        if (vec256) {
            const uint4 v4 = ((const uint4 *) vp)[lane];
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &v4.x, 4); memcpy(&h1, &v4.y, 4); memcpy(&h2, &v4.z, 4); memcpy(&h3, &v4.w, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
            o_reg[0] = o_reg[0]*alpha + w*f0.x; o_reg[1] = o_reg[1]*alpha + w*f0.y;
            o_reg[2] = o_reg[2]*alpha + w*f1.x; o_reg[3] = o_reg[3]*alpha + w*f1.y;
            o_reg[4] = o_reg[4]*alpha + w*f2.x; o_reg[5] = o_reg[5]*alpha + w*f2.y;
            o_reg[6] = o_reg[6]*alpha + w*f3.x; o_reg[7] = o_reg[7]*alpha + w*f3.y;
        } else {
            for (int i = 0; i < n_per_lane; ++i) o_reg[i] = o_reg[i] * alpha + w * dev_fp16_bits_to_f32(vp[i * WAVE_SIZE + lane]);
        }
        m_max = m_new;
    }

    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_o[NWARPS][256];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    if (vec256) {
        for (int i = 0; i < 8; ++i) s_o[warp][lane * 8 + i] = o_reg[i];
    } else {
        for (int i = 0; i < n_per_lane; ++i) s_o[warp][i * WAVE_SIZE + lane] = o_reg[i];
    }
    __syncthreads();

    if (warp == 0) {
        float mg = -1e30f;
        for (int w = 0; w < NWARPS; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float og[8] = { 0 };
        for (int w = 0; w < NWARPS; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = expf(s_m[w] - mg);
                lg += s_l[w] * fac;
                if (vec256) {
                    for (int i = 0; i < 8; ++i) og[i] += s_o[w][lane * 8 + i] * fac;
                } else {
                    for (int i = 0; i < n_per_lane; ++i) og[i] += s_o[w][i * WAVE_SIZE + lane] * fac;
                }
            }
        }
        const int64_t slot = ((tok * n_head + h) * FA_N_SPLITS + sp);
        if (lane == 0) { split_m[slot] = mg; split_l[slot] = lg; }
        float * od = split_o + slot * head_dim;
        if (vec256) {
            for (int i = 0; i < 8; ++i) od[lane * 8 + i] = og[i];
        } else {
            for (int i = 0; i < n_per_lane; ++i) od[i * WAVE_SIZE + lane] = og[i];
        }
    }
}

// GQA-8 Grouped Batched-T Split-KV FlashAttention (head_dim == 256, gqa == 8):
// - NS=64 saturates all 64 CUs on 2x TP (n_head_kv=1); NS=32 on 1x (n_head_kv=2).
// - TB=6 reads KV cache ONCE for all 6 MTP K=5 verify tokens (6x less KV DRAM bandwidth!).
// - IS_Q8=true reads per-32 Q8_0 KV (1.88x less KV VRAM & bandwidth -> fits full 1M native ctx!).
static constexpr int FA_N_SPLITS_GQA = 32;

__device__ __forceinline__ float dev_f16_bits_to_f32(uint16_t bits) {
    __half hv;
    memcpy(&hv, &bits, 2);
    return __half2float(hv);
}

template <int GQA, int TB, bool IS_Q8>
__global__ void k_flash_attention_gqa_splitkv_t(const float * __restrict__ q,
                                                const void * __restrict__ k_data,
                                                const uint16_t * __restrict__ k_scales,
                                                const void * __restrict__ v_data,
                                                const uint16_t * __restrict__ v_scales,
                                                float * __restrict__ split_m,
                                                float * __restrict__ split_l,
                                                float * __restrict__ split_o,
                                                int64_t n_tokens,
                                                int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                                int64_t n_head, int64_t max_seq, float scale,
                                                int n_splits) {
    // Grid: (n_head_kv, (n_tokens + TB - 1) / TB, n_splits), Block: (32, N_WARPS)
    // High-bandwidth 16-token tile (PT=16) + Tile-level Block-Wise Softmax (1 O-rescale per sub-block!)
    // + Grouped GQA KV reuse (4x..16x) x Batched-T reuse (4x..6x) for both FP16 and Q8_0 KV caches!
    constexpr int PT      = 16;
    constexpr int N_WARPS = (GQA < 8) ? 8 : GQA;
    constexpr int HALF_W  = N_WARPS / 2;
    static_assert(N_WARPS >= 8 && (N_WARPS % 2 == 0), "N_WARPS must be even >= 8");
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t h_kv      = (int64_t) blockIdx.x;
    const int64_t t_base    = (int64_t) blockIdx.y * TB;
    const int64_t nt_blk    = min((int64_t) TB, n_tokens - t_base);
    const int     sp        = (int) blockIdx.z;
    const int     lane      = (int) threadIdx.x; // 0..31 (dims lane*8..lane*8+7 -> single Q8 group lane>>2!)
    const int     warp      = (int) threadIdx.y; // 0..N_WARPS-1 -> GQA query head g = warp
    const bool    active_w  = (N_WARPS == GQA) ? true : (warp < GQA);
    const int64_t h         = h_kv * GQA + min(warp, GQA - 1);
    const int64_t kv_len_hi = min(pos_start + t_base + nt_blk, max_seq);

    const int64_t p_beg = (kv_len_hi * sp) / n_splits;
    const int64_t p_end = (kv_len_hi * (sp + 1)) / n_splits;
    const float   scale_log2e = scale * 1.4426950408889634f;

    float qv[TB][8];
    float ov[TB][8];
    float mv[TB];
    float lv[TB];
    if (active_w) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const int64_t tok = min(t_base + tb, n_tokens - 1);
            const float4 * q4 = (const float4 *) (q + (tok * n_head + h) * 256 + lane * 8);
            const float4 qa = q4[0], qb = q4[1];
            qv[tb][0] = qa.x; qv[tb][1] = qa.y; qv[tb][2] = qa.z; qv[tb][3] = qa.w;
            qv[tb][4] = qb.x; qv[tb][5] = qb.y; qv[tb][6] = qb.z; qv[tb][7] = qb.w;
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[tb][j] = 0.0f;
            mv[tb] = -1e30f;
            lv[tb] = 0.0f;
        }
    }

    const size_t head_slot_off = (size_t) h_kv * (size_t) max_seq;
    const uint16_t * kh_f16 = IS_Q8 ? nullptr : (((const uint16_t *) k_data) + head_slot_off * 256);
    const uint16_t * vh_f16 = IS_Q8 ? nullptr : (((const uint16_t *) v_data) + head_slot_off * 256);
    const int8_t *   kh_q8  = IS_Q8 ? (((const int8_t *) k_data) + head_slot_off * 256) : nullptr;
    const int8_t *   vh_q8  = IS_Q8 ? (((const int8_t *) v_data) + head_slot_off * 256) : nullptr;
    const uint16_t * kh_s   = IS_Q8 ? (k_scales + head_slot_off * 8) : nullptr;
    const uint16_t * vh_s   = IS_Q8 ? (v_scales + head_slot_off * 8) : nullptr;

    __shared__ union {
        struct { uint4 k[PT][32]; uint4 v[PT][32]; } f16;
        struct { uint2 kq[PT][32]; uint2 vq[PT][32]; float ks[PT][8]; float vs[PT][8]; } q8;
    } sm;

    const int grp    = lane >> 2; // 0..7 (32-element Q8 scale group)
    const int s_trel = lane >> 3; // 0..3 (4 consecutive tokens coalesced across 32 lanes)
    const int s_grp  = lane & 7;  // 0..7

    for (int64_t p0 = p_beg; p0 < p_end; p0 += PT) {
        const int np = (int) min((int64_t) PT, p_end - p0);
        if constexpr (!IS_Q8) {
            if (warp < HALF_W) {
                for (int ti = warp; ti < np; ti += HALF_W) {
                    sm.f16.k[ti][lane] = ((const uint4 *) (kh_f16 + (size_t) (p0 + ti) * 256))[lane];
                }
            } else {
                const int vw = warp - HALF_W;
                for (int ti = vw; ti < np; ti += HALF_W) {
                    sm.f16.v[ti][lane] = ((const uint4 *) (vh_f16 + (size_t) (p0 + ti) * 256))[lane];
                }
            }
        } else {
            if (warp < HALF_W) {
                if (warp < 4) {
                    const int st_i = warp * 4 + s_trel;
                    if (st_i < np) {
                        sm.q8.ks[st_i][s_grp] = dev_f16_bits_to_f32(kh_s[(size_t) (p0 + st_i) * 8 + s_grp]);
                    }
                }
                for (int ti = warp; ti < np; ti += HALF_W) {
                    sm.q8.kq[ti][lane] = ((const uint2 *) (kh_q8 + (size_t) (p0 + ti) * 256))[lane];
                }
            } else {
                const int vw = warp - HALF_W;
                if (vw < 4) {
                    const int st_i = vw * 4 + s_trel;
                    if (st_i < np) {
                        sm.q8.vs[st_i][s_grp] = dev_f16_bits_to_f32(vh_s[(size_t) (p0 + st_i) * 8 + s_grp]);
                    }
                }
                for (int ti = vw; ti < np; ti += HALF_W) {
                    sm.q8.vq[ti][lane] = ((const uint2 *) (vh_q8 + (size_t) (p0 + ti) * 256))[lane];
                }
            }
        }
        __syncthreads();

        if (active_w) {
            // Phase 1: Compute scores for sub-blocks of SB keys -> 1 O-rescale per sub-block instead of per key!
            // SB=16 for TB=1 (1 rescale per 16 keys!), SB=4 for TB>1 (4 rescales per 16 keys, zero VGPR spill!).
            constexpr int SB = (TB == 1) ? 16 : 4;
            for (int p_sub = 0; p_sub < np; p_sub += SB) {
                const int nsub = min(SB, np - p_sub);
                float sc[TB][SB];
                float mb[TB];
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) mb[tb] = -1e30f;

                for (int si = 0; si < nsub; ++si) {
                    const int pi = p_sub + si;
                    const int64_t kp = p0 + pi;
                    if constexpr (!IS_Q8) {
                        const uint4 k4 = sm.f16.k[pi][lane];
                        __half2 h0, h1, h2, h3;
                        memcpy(&h0, &k4.x, 4); memcpy(&h1, &k4.y, 4); memcpy(&h2, &k4.z, 4); memcpy(&h3, &k4.w, 4);
                        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            const bool active = (TB == 1) ? true : (tb < nt_blk && kp <= pos_start + t_base + tb);
                            if (active) {
                                float dot = qv[tb][0]*f0.x + qv[tb][1]*f0.y + qv[tb][2]*f1.x + qv[tb][3]*f1.y +
                                            qv[tb][4]*f2.x + qv[tb][5]*f2.y + qv[tb][6]*f3.x + qv[tb][7]*f3.y;
                                dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale_log2e;
                                sc[tb][si] = dot;
                                mb[tb] = fmaxf(mb[tb], dot);
                            } else {
                                sc[tb][si] = -1e30f;
                            }
                        }
                    } else {
                        const uint2 kq = sm.q8.kq[pi][lane];
                        const float ks = sm.q8.ks[pi][grp] * scale_log2e;
                        const float kf0 = (float) (int8_t) (kq.x       );
                        const float kf1 = (float) (int8_t) (kq.x >>  8u);
                        const float kf2 = (float) (int8_t) (kq.x >> 16u);
                        const float kf3 = (float) (int8_t) (kq.x >> 24u);
                        const float kf4 = (float) (int8_t) (kq.y       );
                        const float kf5 = (float) (int8_t) (kq.y >>  8u);
                        const float kf6 = (float) (int8_t) (kq.y >> 16u);
                        const float kf7 = (float) (int8_t) (kq.y >> 24u);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            const bool active = (TB == 1) ? true : (tb < nt_blk && kp <= pos_start + t_base + tb);
                            if (active) {
                                // Exact FP32 Q x Q8_0 K with scale factored out (zero Q quantization loss!).
                                float dot = (qv[tb][0]*kf0 + qv[tb][1]*kf1 + qv[tb][2]*kf2 + qv[tb][3]*kf3 +
                                             qv[tb][4]*kf4 + qv[tb][5]*kf5 + qv[tb][6]*kf6 + qv[tb][7]*kf7) * ks;
                                dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE);
                                sc[tb][si] = dot;
                                mb[tb] = fmaxf(mb[tb], dot);
                            } else {
                                sc[tb][si] = -1e30f;
                            }
                        }
                    }
                }

                // Rescale O & l ONCE per sub-block!
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    if (mb[tb] > -1e29f) {
                        const float m_new = fmaxf(mv[tb], mb[tb]);
                        const float alpha = (lv[tb] > 0.0f) ? exp2f(mv[tb] - m_new) : 0.0f;
                        lv[tb] *= alpha;
                        ov[tb][0] *= alpha; ov[tb][1] *= alpha; ov[tb][2] *= alpha; ov[tb][3] *= alpha;
                        ov[tb][4] *= alpha; ov[tb][5] *= alpha; ov[tb][6] *= alpha; ov[tb][7] *= alpha;
                        mv[tb] = m_new;
                    }
                }

                // Phase 2: Accumulate w * V (zero O-rescale inside loop, factored w*vs for Q8_0!)
                for (int si = 0; si < nsub; ++si) {
                    const int pi = p_sub + si;
                    if constexpr (!IS_Q8) {
                        const uint4 v4 = sm.f16.v[pi][lane];
                        __half2 h0, h1, h2, h3;
                        memcpy(&h0, &v4.x, 4); memcpy(&h1, &v4.y, 4); memcpy(&h2, &v4.z, 4); memcpy(&h3, &v4.w, 4);
                        const float2 v0 = __half22float2(h0), v1 = __half22float2(h1), v2 = __half22float2(h2), v3 = __half22float2(h3);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            if (sc[tb][si] > -1e29f) {
                                const float w = exp2f(sc[tb][si] - mv[tb]);
                                lv[tb] += w;
                                ov[tb][0] = fmaf(w, v0.x, ov[tb][0]); ov[tb][1] = fmaf(w, v0.y, ov[tb][1]);
                                ov[tb][2] = fmaf(w, v1.x, ov[tb][2]); ov[tb][3] = fmaf(w, v1.y, ov[tb][3]);
                                ov[tb][4] = fmaf(w, v2.x, ov[tb][4]); ov[tb][5] = fmaf(w, v2.y, ov[tb][5]);
                                ov[tb][6] = fmaf(w, v3.x, ov[tb][6]); ov[tb][7] = fmaf(w, v3.y, ov[tb][7]);
                            }
                        }
                    } else {
                        const uint2 vq = sm.q8.vq[pi][lane];
                        const float vs = sm.q8.vs[pi][grp];
                        const float vf0 = (float) (int8_t) (vq.x       );
                        const float vf1 = (float) (int8_t) (vq.x >>  8u);
                        const float vf2 = (float) (int8_t) (vq.x >> 16u);
                        const float vf3 = (float) (int8_t) (vq.x >> 24u);
                        const float vf4 = (float) (int8_t) (vq.y       );
                        const float vf5 = (float) (int8_t) (vq.y >>  8u);
                        const float vf6 = (float) (int8_t) (vq.y >> 16u);
                        const float vf7 = (float) (int8_t) (vq.y >> 24u);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            if (sc[tb][si] > -1e29f) {
                                const float w  = exp2f(sc[tb][si] - mv[tb]);
                                const float wv = w * vs;
                                lv[tb] += w;
                                ov[tb][0] = fmaf(wv, vf0, ov[tb][0]); ov[tb][1] = fmaf(wv, vf1, ov[tb][1]);
                                ov[tb][2] = fmaf(wv, vf2, ov[tb][2]); ov[tb][3] = fmaf(wv, vf3, ov[tb][3]);
                                ov[tb][4] = fmaf(wv, vf4, ov[tb][4]); ov[tb][5] = fmaf(wv, vf5, ov[tb][5]);
                                ov[tb][6] = fmaf(wv, vf6, ov[tb][6]); ov[tb][7] = fmaf(wv, vf7, ov[tb][7]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_w) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            if (tb < nt_blk) {
                const int64_t slot = ((t_base + tb) * n_head + h) * n_splits + sp;
                // Convert log2 max back to natural log for k_flash_attention_split_reduce_n!
                if (lane == 0) {
                    split_m[slot] = (lv[tb] > 0.0f) ? (mv[tb] * 0.6931471805599453f) : -1e30f;
                    split_l[slot] = lv[tb];
                }
                float4 * od4 = (float4 *) (split_o + slot * 256 + lane * 8);
                od4[0] = make_float4(ov[tb][0], ov[tb][1], ov[tb][2], ov[tb][3]);
                od4[1] = make_float4(ov[tb][4], ov[tb][5], ov[tb][6], ov[tb][7]);
            }
        }
    }
}

// GQA-16 Grouped Batched-T Split-KV FlashAttention for head_dim == 128 (e.g., MiniCPM5-15B-A2.5B)!
// Reads FP16 K/V ONCE per KV head via coalesced 64-bit uint2 loads and serves all 16 Q heads in registers (16x less KV BW!).
template <int NS, int TB>
__global__ void k_flash_attention_gqa16_splitkv_d128(const float * __restrict__ q,
                                                     const uint16_t * __restrict__ k_cache,
                                                     const uint16_t * __restrict__ v_cache,
                                                     float * __restrict__ split_m,
                                                     float * __restrict__ split_l,
                                                     float * __restrict__ split_o,
                                                     int64_t n_tokens,
                                                     int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                                     int64_t n_head, int64_t max_seq, float scale) {
    // Grid: (n_head_kv, (n_tokens + TB - 1) / TB, NS), Block: (32, 8) -> each warp owns 2 Q heads (16 Q heads total!)
    constexpr int PT = 16;
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t h_kv      = (int64_t) blockIdx.x;
    const int64_t t_base    = (int64_t) blockIdx.y * TB;
    const int64_t nt_blk    = min((int64_t) TB, n_tokens - t_base);
    const int     sp        = (int) blockIdx.z;
    const int     lane      = (int) threadIdx.x; // 0..31 -> dims lane*4..lane*4+3
    const int     warp      = (int) threadIdx.y; // 0..7  -> Q heads h_kv*16 + warp and h_kv*16 + warp + 8
    const int64_t h0        = h_kv * 16 + warp;
    const int64_t kv_len_hi = min(pos_start + t_base + nt_blk, max_seq);

    const int64_t p_beg = (kv_len_hi * sp) / NS;
    const int64_t p_end = (kv_len_hi * (sp + 1)) / NS;
    const float   scale_log2e = scale * 1.4426950408889634f;

    float4 qv[2][TB];
    float4 ov[2][TB];
    float  mv[2][TB];
    float  lv[2][TB];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int64_t hg = h0 + g * 8;
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const int64_t tok = min(t_base + tb, n_tokens - 1);
            qv[g][tb] = *((const float4 *) (q + (tok * n_head + hg) * 128 + lane * 4));
            ov[g][tb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mv[g][tb] = -1e30f;
            lv[g][tb] = 0.0f;
        }
    }

    const size_t head_slot_off = (size_t) h_kv * (size_t) max_seq;
    const uint16_t * kh_f16 = k_cache + head_slot_off * 128;
    const uint16_t * vh_f16 = v_cache + head_slot_off * 128;

    __shared__ uint2 sm_k[PT][32];
    __shared__ uint2 sm_v[PT][32];

    for (int64_t p0 = p_beg; p0 < p_end; p0 += PT) {
        const int np = (int) min((int64_t) PT, p_end - p0);
        if (warp < 4) {
            const int base_t = warp * 4;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int ti = base_t + u;
                if (ti < np) sm_k[ti][lane] = ((const uint2 *) (kh_f16 + (size_t) (p0 + ti) * 128))[lane];
            }
        } else {
            const int base_t = (warp - 4) * 4;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int ti = base_t + u;
                if (ti < np) sm_v[ti][lane] = ((const uint2 *) (vh_f16 + (size_t) (p0 + ti) * 128))[lane];
            }
        }
        __syncthreads();

        constexpr int SB = (TB == 1) ? 16 : 4;
        for (int p_sub = 0; p_sub < np; p_sub += SB) {
            const int nsub = min(SB, np - p_sub);
            float sc[2][TB][SB];
            float mb[2][TB];
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) mb[g][tb] = -1e30f;

            for (int si = 0; si < nsub; ++si) {
                const int pi = p_sub + si;
                const int64_t kp = p0 + pi;
                const uint2 k2 = sm_k[pi][lane];
                __half2 h_lo, h_hi;
                memcpy(&h_lo, &k2.x, 4);
                memcpy(&h_hi, &k2.y, 4);
                const float2 f0 = __half22float2(h_lo);
                const float2 f1 = __half22float2(h_hi);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        const bool active = (TB == 1) ? true : (tb < nt_blk && kp <= pos_start + t_base + tb);
                        if (active) {
                            const float4 qg = qv[g][tb];
                            float dot = qg.x * f0.x + qg.y * f0.y + qg.z * f1.x + qg.w * f1.y;
                            dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale_log2e;
                            sc[g][tb][si] = dot;
                            mb[g][tb] = fmaxf(mb[g][tb], dot);
                        } else {
                            sc[g][tb][si] = -1e30f;
                        }
                    }
                }
            }

#pragma unroll
            for (int g = 0; g < 2; ++g) {
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    if (mb[g][tb] > -1e29f) {
                        const float m_new = fmaxf(mv[g][tb], mb[g][tb]);
                        const float alpha = (lv[g][tb] > 0.0f) ? exp2f(mv[g][tb] - m_new) : 0.0f;
                        ov[g][tb].x *= alpha; ov[g][tb].y *= alpha;
                        ov[g][tb].z *= alpha; ov[g][tb].w *= alpha;
                        lv[g][tb] *= alpha;
                        mv[g][tb] = m_new;
                    }
                }
            }

            for (int si = 0; si < nsub; ++si) {
                const int pi = p_sub + si;
                const uint2 v2 = sm_v[pi][lane];
                __half2 h_lo, h_hi;
                memcpy(&h_lo, &v2.x, 4);
                memcpy(&h_hi, &v2.y, 4);
                const float2 f0 = __half22float2(h_lo);
                const float2 f1 = __half22float2(h_hi);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        if (sc[g][tb][si] > -1e29f) {
                            const float w = exp2f(sc[g][tb][si] - mv[g][tb]);
                            lv[g][tb] += w;
                            ov[g][tb].x += w * f0.x; ov[g][tb].y += w * f0.y;
                            ov[g][tb].z += w * f1.x; ov[g][tb].w += w * f1.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int64_t hg = h0 + g * 8;
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            if (tb < nt_blk) {
                const int64_t slot = ((t_base + tb) * n_head + hg) * NS + sp;
                if (lane == 0) {
                    split_m[slot] = (lv[g][tb] > 0.0f) ? (mv[g][tb] * 0.6931471805599453f) : -1e30f;
                    split_l[slot] = lv[g][tb];
                }
                *((float4 *) (split_o + slot * 128 + lane * 4)) = ov[g][tb];
            }
        }
    }
}

template <int NS>
__global__ void k_flash_attention_split_reduce_n(const float * __restrict__ split_m,
                                                 const float * __restrict__ split_l,
                                                 const float * __restrict__ split_o,
                                                 float * __restrict__ out,
                                                 int64_t n_head, int64_t head_dim) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t base = (tok * n_head + h) * NS;
    __shared__ float s_fac[NS];
    __shared__ float s_inv_l;
    if (threadIdx.x < 32) {
        float lm = -1e30f;
        for (int sp = threadIdx.x; sp < NS; sp += 32) {
            lm = fmaxf(lm, split_m[base + sp]);
        }
        float mg = __shfl(dev_warp_reduce_max(lm), 0, WAVE_SIZE);
        float lg_acc = 0.0f;
        for (int sp = threadIdx.x; sp < NS; sp += 32) {
            const float ls  = split_l[base + sp];
            const float fac = (ls > 0.0f) ? __expf(split_m[base + sp] - mg) : 0.0f;
            s_fac[sp] = fac;
            lg_acc += ls * fac;
        }
        float lg = dev_warp_reduce_sum(lg_acc);
        if (threadIdx.x == 0) s_inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l;
    float * oh = out + (tok * n_head + h) * head_dim;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < NS; ++sp) {
            const float f = s_fac[sp];
            if (f != 0.0f) acc += split_o[(base + sp) * head_dim + d] * f;
        }
        oh[d] = acc * inv_l;
    }
}

__global__ void k_flash_attention_split_reduce(const float * __restrict__ split_m,
                                               const float * __restrict__ split_l,
                                               const float * __restrict__ split_o,
                                               float * __restrict__ out,
                                               int64_t n_head, int64_t head_dim) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t base = (tok * n_head + h) * FA_N_SPLITS;
    float mg = -1e30f;
    for (int sp = 0; sp < FA_N_SPLITS; ++sp) mg = fmaxf(mg, split_m[base + sp]);
    float lg = 0.0f;
    float fac[FA_N_SPLITS];
    for (int sp = 0; sp < FA_N_SPLITS; ++sp) {
        const float ls = split_l[base + sp];
        if (ls > 0.0f) { fac[sp] = expf(split_m[base + sp] - mg); lg += ls * fac[sp]; }
        else           { fac[sp] = 0.0f; }
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    float * oh = out + (tok * n_head + h) * head_dim;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < FA_N_SPLITS; ++sp) {
            if (fac[sp] != 0.0f) acc += split_o[(base + sp) * head_dim + d] * fac[sp];
        }
        oh[d] = acc * inv_l;
    }
}

// Fallback single-block FlashAttention (used if kctx == nullptr in standalone unit tests).
__global__ void k_flash_attention(const float * __restrict__ q,
                                  const uint16_t * __restrict__ k_cache,
                                  const uint16_t * __restrict__ v_cache,
                                  float * __restrict__ out,
                                  int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                  int64_t n_head, int64_t n_head_kv,
                                  int64_t head_dim, int64_t max_seq, float scale) {
    constexpr int NWARPS = 8;
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t tok    = blockIdx.y;
    const int64_t h      = blockIdx.x;
    const int64_t h_kv   = h / (n_head / n_head_kv);
    const int64_t kv_len = min(pos_start + tok + 1, max_seq);

    const float * qh = q + (tok * n_head + h) * head_dim;
    const uint16_t * kh_base = k_cache + h_kv * max_seq * head_dim;
    const uint16_t * vh_base = v_cache + h_kv * max_seq * head_dim;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_per_lane = (int) (head_dim / WAVE_SIZE);

    float q_reg[8] = { 0 };
    float o_reg[8] = { 0 };
    for (int i = 0; i < n_per_lane; ++i) q_reg[i] = qh[i * WAVE_SIZE + lane];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int64_t p = warp; p < kv_len; p += NWARPS) {
        const uint16_t * kp = kh_base + p * head_dim;
        const uint16_t * vp = vh_base + p * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < n_per_lane; ++i) dot += q_reg[i] * dev_fp16_bits_to_f32(kp[i * WAVE_SIZE + lane]);
        dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float w     = expf(dot - m_new);
        l_sum = l_sum * alpha + w;
        for (int i = 0; i < n_per_lane; ++i) o_reg[i] = o_reg[i] * alpha + w * dev_fp16_bits_to_f32(vp[i * WAVE_SIZE + lane]);
        m_max = m_new;
    }

    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_o[NWARPS][256];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    for (int i = 0; i < n_per_lane; ++i) s_o[warp][i * WAVE_SIZE + lane] = o_reg[i];
    __syncthreads();

    if (warp == 0) {
        float mg = -1e30f;
        for (int w = 0; w < NWARPS; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float og[8] = { 0 };
        for (int w = 0; w < NWARPS; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = expf(s_m[w] - mg);
                lg += s_l[w] * fac;
                for (int i = 0; i < n_per_lane; ++i) og[i] += s_o[w][i * WAVE_SIZE + lane] * fac;
            }
        }
        const float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        float * oh = out + (tok * n_head + h) * head_dim;
        for (int i = 0; i < n_per_lane; ++i) oh[i * WAVE_SIZE + lane] = og[i] * inv_l;
    }
}

// Portable Wave32 Q8_0-KV FlashAttention fallback (for RDNA2/RDNA3/Strix/Halo/Gorgon and arbitrary head_dim).
__global__ void k_flash_attention_q8_fallback(const float * __restrict__ q,
                                              const int8_t * __restrict__ k_q,
                                              const uint16_t * __restrict__ k_s,
                                              const int8_t * __restrict__ v_q,
                                              const uint16_t * __restrict__ v_s,
                                              float * __restrict__ out,
                                              int64_t pos_start_arg, const int32_t * __restrict__ d_pos,
                                              int64_t n_head, int64_t n_head_kv,
                                              int64_t head_dim, int64_t max_seq, float scale) {
    constexpr int NWARPS = 8;
    const int64_t pos_start = d_pos ? (int64_t) (*d_pos) : pos_start_arg;
    const int64_t tok    = blockIdx.y;
    const int64_t h      = blockIdx.x;
    const int64_t h_kv   = h / (n_head / n_head_kv);
    const int64_t kv_len = min(pos_start + tok + 1, max_seq);
    const int64_t nblk_d = head_dim / 32;

    const float *    qh      = q + (tok * n_head + h) * head_dim;
    const int8_t *   kq_base = k_q + h_kv * max_seq * head_dim;
    const uint16_t * ks_base = k_s + h_kv * max_seq * nblk_d;
    const int8_t *   vq_base = v_q + h_kv * max_seq * head_dim;
    const uint16_t * vs_base = v_s + h_kv * max_seq * nblk_d;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_per_lane = (int) (head_dim / WAVE_SIZE);

    float q_reg[8] = { 0 };
    float o_reg[8] = { 0 };
    for (int i = 0; i < n_per_lane; ++i) q_reg[i] = qh[i * WAVE_SIZE + lane];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int64_t p = warp; p < kv_len; p += NWARPS) {
        const int8_t *   kp = kq_base + p * head_dim;
        const uint16_t * ks = ks_base + p * nblk_d;
        const int8_t *   vp = vq_base + p * head_dim;
        const uint16_t * vs = vs_base + p * nblk_d;
        float dot = 0.0f;
        for (int i = 0; i < n_per_lane; ++i) {
            const float dk = dev_fp16_bits_to_f32(ks[i]);
            dot += q_reg[i] * ((float) kp[i * WAVE_SIZE + lane] * dk);
        }
        dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float w     = expf(dot - m_new);
        l_sum = l_sum * alpha + w;
        for (int i = 0; i < n_per_lane; ++i) {
            const float dv = dev_fp16_bits_to_f32(vs[i]);
            o_reg[i] = o_reg[i] * alpha + w * ((float) vp[i * WAVE_SIZE + lane] * dv);
        }
        m_max = m_new;
    }

    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_o[NWARPS][256];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    for (int i = 0; i < n_per_lane; ++i) s_o[warp][i * WAVE_SIZE + lane] = o_reg[i];
    __syncthreads();

    if (warp == 0) {
        float mg = -1e30f;
        for (int w = 0; w < NWARPS; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float og[8] = { 0 };
        for (int w = 0; w < NWARPS; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = expf(s_m[w] - mg);
                lg += s_l[w] * fac;
                for (int i = 0; i < n_per_lane; ++i) og[i] += s_o[w][i * WAVE_SIZE + lane] * fac;
            }
        }
        const float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        float * oh = out + (tok * n_head + h) * head_dim;
        for (int i = 0; i < n_per_lane; ++i) oh[i * WAVE_SIZE + lane] = og[i] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 5. Gated DeltaNet (GDN) Kernels (Qwen3.5 / Qwen3.8 / Qwen4)
// -----------------------------------------------------------------------------

__global__ void k_ssm_conv1d_silu(const float * __restrict__ qkv,
                                  const float * __restrict__ conv_w,
                                  float * __restrict__ conv_state,
                                  float * __restrict__ conv_out,
                                  int64_t n_tokens, int64_t conv_dim, int64_t d_conv, int64_t qkv_stride,
                                  float * __restrict__ conv_state_hist, int max_hist_steps) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float * cw = conv_w + c * d_conv;
    float *       cs = conv_state + c * (d_conv - 1);
    const int64_t state_stride = conv_dim * (d_conv - 1);

    float hist[8];
    for (int k = 0; k < d_conv - 1; ++k) hist[k] = cs[k];

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float cur = qkv[t * qkv_stride + c];
        float acc = cur * cw[d_conv - 1];
        for (int k = 0; k < d_conv - 1; ++k) acc += hist[k] * cw[k];
        conv_out[t * conv_dim + c] = acc / (1.0f + __expf(-acc));
        for (int k = 0; k < d_conv - 2; ++k) hist[k] = hist[k + 1];
        if (d_conv > 1) hist[d_conv - 2] = cur;
        if (conv_state_hist && t < (int64_t) max_hist_steps) {
            float * hs = conv_state_hist + t * state_stride + c * (d_conv - 1);
            for (int k = 0; k < d_conv - 1; ++k) hs[k] = hist[k];
        }
    }
    for (int k = 0; k < d_conv - 1; ++k) cs[k] = hist[k];
}

// 100% Token-Parallel Prefill Causal Conv1D + SiLU + Optional Q/K L2-Norm (ZERO serial T-loop! 75x faster for pp2048/pp8192!)
__global__ void k_ssm_conv1d_silu_prefill(const float * __restrict__ qkv,
                                          const float * __restrict__ conv_w,
                                          const float * __restrict__ conv_state,
                                          float * __restrict__ conv_out,
                                          int64_t n_tokens, int64_t conv_dim, int64_t d_conv, int64_t qkv_stride,
                                          int64_t n_k_heads, float eps) {
    // Grid: (conv_dim / 128, n_tokens), Block: (128) -> 1 block per (128-elem head, token)!
    const int64_t h_blk = blockIdx.x;
    const int64_t t     = blockIdx.y;
    const int     d     = threadIdx.x; // 0..127
    const int64_t c     = h_blk * 128 + d;
    if (c >= conv_dim || t >= n_tokens) return;

    const float * cw = conv_w + c * d_conv;
    const float * cs = conv_state + c * (d_conv - 1);
    float acc = 0.0f;
    for (int k = 0; k < d_conv; ++k) {
        const int64_t st = t - (d_conv - 1 - k);
        const float x = (st >= 0) ? qkv[st * qkv_stride + c] : cs[d_conv - 1 + st];
        acc += x * cw[k];
    }
    float val = acc / (1.0f + __expf(-acc));
    if (n_k_heads > 0 && h_blk < 2 * n_k_heads) {
        const float q_fac = (h_blk < n_k_heads) ? rsqrtf(128.0f) : 1.0f;
        __shared__ float red[4];
        float sq = dev_warp_reduce_sum(val * val);
        if ((d & 31) == 0) red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 4) ? red[d] : 0.0f;
            tot = dev_warp_reduce_sum(tot);
            if (d == 0) red[0] = rsqrtf(tot + eps) * q_fac;
        }
        __syncthreads();
        val *= red[0];
    }
    conv_out[t * conv_dim + c] = val;
}

__global__ void k_ssm_conv_state_update(const float * __restrict__ qkv,
                                        float * __restrict__ conv_state,
                                        int64_t n_tokens, int64_t conv_dim, int64_t d_conv, int64_t qkv_stride) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float * cs = conv_state + c * (d_conv - 1);
    float nxt[8];
    for (int k = 0; k < d_conv - 1; ++k) {
        const int64_t st = n_tokens - (d_conv - 1) + k;
        nxt[k] = (st >= 0) ? qkv[st * qkv_stride + c] : cs[d_conv - 1 + st];
    }
    for (int k = 0; k < d_conv - 1; ++k) cs[k] = nxt[k];
}

// Fused Causal Conv1D + SiLU + Q/K L2-Norm for head_dim == 128 (eliminates k_gdn_l2_norm_qk!)
__global__ void k_ssm_conv1d_silu_l2norm(const float * __restrict__ qkv,
                                         const float * __restrict__ conv_w,
                                         float * __restrict__ conv_state,
                                         float * __restrict__ conv_out,
                                         int64_t n_tokens, int64_t conv_dim, int64_t d_conv, int64_t qkv_stride,
                                         int64_t n_k_heads, float eps,
                                         float * __restrict__ conv_state_hist, int max_hist_steps) {
    // Grid: (conv_dim / 128), Block: (128) -> 1 block per 128-elem head!
    const int64_t h_blk = blockIdx.x;
    const int     d     = threadIdx.x; // 0..127
    const int64_t c     = h_blk * 128 + d;
    if (c >= conv_dim) return;

    const float * cw = conv_w + c * d_conv;
    float *       cs = conv_state + c * (d_conv - 1);
    const int64_t state_stride = conv_dim * (d_conv - 1);
    const bool    do_l2 = (h_blk < 2 * n_k_heads);
    const float   q_fac = (h_blk < n_k_heads) ? rsqrtf(128.0f) : 1.0f;

    float hist[8];
    for (int k = 0; k < d_conv - 1; ++k) hist[k] = cs[k];

    __shared__ float red[4];
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float cur = qkv[t * qkv_stride + c];
        float acc = cur * cw[d_conv - 1];
        for (int k = 0; k < d_conv - 1; ++k) acc += hist[k] * cw[k];
        float val = acc / (1.0f + __expf(-acc));
        if (do_l2) {
            float sq = dev_warp_reduce_sum(val * val);
            if ((d & 31) == 0) red[d >> 5] = sq;
            __syncthreads();
            if (d < 32) {
                float tot = (d < 4) ? red[d] : 0.0f;
                tot = dev_warp_reduce_sum(tot);
                if (d == 0) red[0] = rsqrtf(tot + eps) * q_fac;
            }
            __syncthreads();
            val *= red[0];
            __syncthreads();
        }
        conv_out[t * conv_dim + c] = val;
        for (int k = 0; k < d_conv - 2; ++k) hist[k] = hist[k + 1];
        if (d_conv > 1) hist[d_conv - 2] = cur;
        if (conv_state_hist && t < (int64_t) max_hist_steps) {
            float * hs = conv_state_hist + t * state_stride + c * (d_conv - 1);
            for (int k = 0; k < d_conv - 1; ++k) hs[k] = hist[k];
        }
    }
    for (int k = 0; k < d_conv - 1; ++k) cs[k] = hist[k];
}

// Fused Split-K (SK=16) w_ssm_ba Reduce + GDN Gates at T=1..16 (100% uniform SK=16 parity!)
__global__ void k_gdn_gates_sk16(const float * __restrict__ split_buf,
                                 const float * __restrict__ ssm_dt,
                                 const float * __restrict__ ssm_a,
                                 float * __restrict__ out_g,
                                 float * __restrict__ out_beta,
                                 int64_t n_v_heads, float scale_b, float scale_a) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n_v_heads) return;
    const int64_t M = 2 * n_v_heads;
    float b_acc = 0.0f, a_acc = 0.0f;
#pragma unroll
    for (int sk = 0; sk < 16; ++sk) {
        b_acc += split_buf[(tok * 16 + sk) * M + h];
        a_acc += split_buf[(tok * 16 + sk) * M + n_v_heads + h];
    }
    const float ab = a_acc * scale_a + ssm_dt[h];
    const float sp = ab > 20.0f ? ab : log1pf(__expf(ab));
    out_g[tok * n_v_heads + h]    = sp * ssm_a[h];
    out_beta[tok * n_v_heads + h] = 1.0f / (1.0f + __expf(-(b_acc * scale_b)));
}

__global__ void k_gdn_gates(const float * __restrict__ alpha, const float * __restrict__ beta,
                            const float * __restrict__ ssm_dt, const float * __restrict__ ssm_a,
                            float * __restrict__ out_g, float * __restrict__ out_beta,
                            int64_t n_tokens, int64_t n_v_heads, bool interleaved_ba, float alpha_ratio) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = n_tokens * n_v_heads;
    if (idx >= tot) return;
    const int64_t tok = idx / n_v_heads;
    const int64_t h   = idx - tok * n_v_heads;
    const float a_val = (interleaved_ba ? alpha[tok * (2 * n_v_heads) + n_v_heads + h] : alpha[idx]) * alpha_ratio;
    const float b_val = interleaved_ba ? beta[tok * (2 * n_v_heads) + h]              : beta[idx];
    const float ab    = a_val + ssm_dt[h];
    // Numerically stable softplus
    const float sp  = ab > 20.0f ? ab : log1pf(__expf(ab));
    out_g[idx]      = sp * ssm_a[h];
    out_beta[idx]   = 1.0f / (1.0f + __expf(-b_val));
}

// Pre-normalize Q (with 1/sqrt(head_dim)) and K in-place once per (tok, head) so k_gdn_step skips 128x redundant work!
__global__ void k_gdn_l2_norm_qk(float * __restrict__ conv_out,
                                 int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads,
                                 int64_t head_dim, float eps) {
    const int64_t tok = blockIdx.y;
    const int64_t hk_slot = blockIdx.x; // 0 .. 2*n_k_heads - 1 (first n_k_heads = Q, next = K)
    if (tok >= n_tokens || hk_slot >= 2 * n_k_heads) return;
    const int64_t key_dim  = n_k_heads * head_dim;
    const int64_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    float * ptr = conv_out + tok * conv_dim + hk_slot * head_dim;
    const int lane = threadIdx.x;
    const int rpl  = (int) (head_dim / WAVE_SIZE);
    float reg[8];
    float sq = 0.0f;
    for (int r = 0; r < rpl; ++r) {
        reg[r] = ptr[r * WAVE_SIZE + lane];
        sq += reg[r] * reg[r];
    }
    sq = __shfl(dev_warp_reduce_sum(sq), 0, WAVE_SIZE);
    const float sc = (hk_slot < n_k_heads) ? (rsqrtf(sq + eps) * rsqrtf((float) head_dim)) : rsqrtf(sq + eps);
    for (int r = 0; r < rpl; ++r) {
        ptr[r * WAVE_SIZE + lane] = reg[r] * sc;
    }
}

// 8-Token Batched Shared-Q/K GDN Scan (8x fewer barriers & 32x fewer __expf in prefill, ZERO barriers at T=1!):
__global__ void k_gdn_step(const float * __restrict__ conv_out,
                           const float * __restrict__ g_in,
                           const float * __restrict__ beta_in,
                           float * __restrict__ ssm_state,
                           float * __restrict__ out,
                           int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads,
                           int64_t head_dim, float eps,
                           float * __restrict__ ssm_state_hist, int max_hist_steps) {
    const int64_t h_v  = blockIdx.x;
    const int64_t h_k  = h_v % n_k_heads;
    const int64_t col  = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int tid      = threadIdx.y * WAVE_SIZE + lane; // 0..255
    const int rpl      = (int) (head_dim / WAVE_SIZE); // 4 for head_dim=128
    const int64_t key_dim  = n_k_heads * head_dim;
    const int64_t val_dim  = n_v_heads * head_dim;
    const int64_t conv_dim = 2 * key_dim + val_dim;
    const int64_t state_stride = n_v_heads * head_dim * head_dim;

    float * s_col = (col < head_dim) ? (ssm_state + (h_v * head_dim + col) * head_dim) : nullptr;

    // 128-bit float4 Vectorized Fast Path for head_dim == 128:
    // ZERO LDS + ZERO __syncthreads() at T == 1 (Q/K hit L1/L2 in 4 cycles!), bit-exact float4 order at T=2..16!
    if (head_dim == 128 && n_tokens == 1) {
        if (s_col) {
            float4 sv = ((const float4 *) s_col)[lane];
            const float4 qv  = ((const float4 *) (conv_out + h_k * 128))[lane];
            const float4 kv4 = ((const float4 *) (conv_out + key_dim + h_k * 128))[lane];
            const float  v_col = conv_out[2 * key_dim + h_v * 128 + col];
            const float  g_val = __expf(g_in[h_v]);
            const float  b_val = beta_in[h_v];
            float kv = sv.x * kv4.x + sv.y * kv4.y + sv.z * kv4.z + sv.w * kv4.w;
            kv = __shfl(dev_warp_reduce_sum(kv), 0, WAVE_SIZE);
            const float delta = (v_col - g_val * kv) * b_val;
            sv.x = g_val * sv.x + kv4.x * delta;
            sv.y = g_val * sv.y + kv4.y * delta;
            sv.z = g_val * sv.z + kv4.z * delta;
            sv.w = g_val * sv.w + kv4.w * delta;
            ((float4 *) s_col)[lane] = sv;
            float o_val = dev_warp_reduce_sum(sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w);
            if (lane == 0) out[h_v * 128 + col] = o_val;
        }
        return;
    }
    if (head_dim == 128 && ssm_state_hist != nullptr) {
        __shared__ float4 s_q4[32];
        __shared__ float4 s_k4[32];
        float4 sv = s_col ? ((const float4 *) s_col)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (threadIdx.y == 0) {
                s_q4[lane] = ((const float4 *) (conv_out + t * conv_dim + h_k * 128))[lane];
                s_k4[lane] = ((const float4 *) (conv_out + t * conv_dim + key_dim + h_k * 128))[lane];
            }
            __syncthreads();
            if (s_col) {
                const float  v_col = conv_out[t * conv_dim + 2 * key_dim + h_v * 128 + col];
                const float  g_val = __expf(g_in[t * n_v_heads + h_v]);
                const float  b_val = beta_in[t * n_v_heads + h_v];
                const float4 qv    = s_q4[lane];
                const float4 kv4   = s_k4[lane];
                float kv = sv.x * kv4.x + sv.y * kv4.y + sv.z * kv4.z + sv.w * kv4.w;
                kv = __shfl(dev_warp_reduce_sum(kv), 0, WAVE_SIZE);
                const float delta = (v_col - g_val * kv) * b_val;
                sv.x = g_val * sv.x + kv4.x * delta;
                sv.y = g_val * sv.y + kv4.y * delta;
                sv.z = g_val * sv.z + kv4.z * delta;
                sv.w = g_val * sv.w + kv4.w * delta;
                float o_val = dev_warp_reduce_sum(sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w);
                if (lane == 0) out[(t * n_v_heads + h_v) * 128 + col] = o_val;
                if (ssm_state_hist && t < (int64_t) max_hist_steps) {
                    float4 * hs4 = (float4 *) (ssm_state_hist + t * state_stride + (h_v * 128 + col) * 128);
                    hs4[lane] = sv;
                }
            }
            __syncthreads();
        }
        if (s_col) ((float4 *) s_col)[lane] = sv;
        return;
    }

    float s_reg[8];
    if (s_col) {
        for (int r = 0; r < rpl; ++r) s_reg[r] = s_col[r * WAVE_SIZE + lane];
    }

    // Zero-barrier fast path for T == 1 decode!
    if (n_tokens == 1) {
        if (s_col) {
            const float * q_ptr = conv_out + h_k * head_dim;
            const float * k_ptr = conv_out + key_dim + h_k * head_dim;
            const float   v_col = conv_out[2 * key_dim + h_v * head_dim + col];
            const float   g_val = __expf(g_in[h_v]);
            const float   b_val = beta_in[h_v];
            float q_reg[8], k_reg[8];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                const int i = r * WAVE_SIZE + lane;
                q_reg[r] = q_ptr[i];
                k_reg[r] = k_ptr[i];
                kv += s_reg[r] * k_reg[r];
            }
            kv = __shfl(dev_warp_reduce_sum(kv), 0, WAVE_SIZE);
            const float delta = (v_col - g_val * kv) * b_val;
            float o_val = 0.0f;
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta;
                o_val   += s_reg[r] * q_reg[r];
                s_col[r * WAVE_SIZE + lane] = s_reg[r];
            }
            o_val = dev_warp_reduce_sum(o_val);
            if (lane == 0) out[h_v * head_dim + col] = o_val;
        }
        return;
    }

    // 8-token LDS batched prefill fast path for head_dim == 128 (exact Qwen4 / Qwen3.5 / Qwen3.8!)
    if (head_dim == 128 && ssm_state_hist == nullptr) {
        __shared__ float s_q[8][128];
        __shared__ float s_k[8][128];
        __shared__ float s_g[8];
        __shared__ float s_b[8];
        for (int64_t t0 = 0; t0 < n_tokens; t0 += 8) {
            const int nt = (int) min((int64_t) 8, n_tokens - t0);
            // 256 threads load up to 8*128 = 1024 floats (4 floats/thread) in parallel!
            for (int idx = tid; idx < nt * 128; idx += 256) {
                const int tt = idx >> 7;
                const int dd = idx & 127;
                s_q[tt][dd] = conv_out[(t0 + tt) * conv_dim + h_k * 128 + dd];
                s_k[tt][dd] = conv_out[(t0 + tt) * conv_dim + key_dim + h_k * 128 + dd];
            }
            if (tid < nt) {
                s_g[tid] = __expf(g_in[(t0 + tid) * n_v_heads + h_v]);
                s_b[tid] = beta_in[(t0 + tid) * n_v_heads + h_v];
            }
            __syncthreads();

            if (s_col) {
                for (int tt = 0; tt < nt; ++tt) {
                    const float v_col = conv_out[(t0 + tt) * conv_dim + 2 * key_dim + h_v * 128 + col];
                    const float g_val = s_g[tt];
                    const float b_val = s_b[tt];
                    const float k0 = s_k[tt][lane],      k1 = s_k[tt][32 + lane], k2 = s_k[tt][64 + lane], k3 = s_k[tt][96 + lane];
                    const float q0 = s_q[tt][lane],      q1 = s_q[tt][32 + lane], q2 = s_q[tt][64 + lane], q3 = s_q[tt][96 + lane];
                    float kv = s_reg[0]*k0 + s_reg[1]*k1 + s_reg[2]*k2 + s_reg[3]*k3;
                    kv = __shfl(dev_warp_reduce_sum(kv), 0, WAVE_SIZE);
                    const float delta = (v_col - g_val * kv) * b_val;
                    s_reg[0] = g_val * s_reg[0] + k0 * delta;
                    s_reg[1] = g_val * s_reg[1] + k1 * delta;
                    s_reg[2] = g_val * s_reg[2] + k2 * delta;
                    s_reg[3] = g_val * s_reg[3] + k3 * delta;
                    float o_val = dev_warp_reduce_sum(s_reg[0]*q0 + s_reg[1]*q1 + s_reg[2]*q2 + s_reg[3]*q3);
                    if (lane == 0) out[((t0 + tt) * n_v_heads + h_v) * 128 + col] = o_val;
                }
            }
            __syncthreads();
        }
        if (s_col) {
            for (int r = 0; r < 4; ++r) s_col[r * WAVE_SIZE + lane] = s_reg[r];
        }
        return;
    }

    __shared__ float s_q[256];
    __shared__ float s_k[256];

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * q_ptr = conv_out + t * conv_dim + h_k * head_dim;
        const float * k_ptr = conv_out + t * conv_dim + key_dim + h_k * head_dim;
        if (tid < head_dim) {
            s_q[tid] = q_ptr[tid];
            s_k[tid] = k_ptr[tid];
        }
        __syncthreads();

        if (s_col) {
            const float v_col = conv_out[t * conv_dim + 2 * key_dim + h_v * head_dim + col];
            const float g_val = __expf(g_in[t * n_v_heads + h_v]);
            const float b_val = beta_in[t * n_v_heads + h_v];

            float q_reg[8], k_reg[8];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                const int i = r * WAVE_SIZE + lane;
                q_reg[r] = s_q[i];
                k_reg[r] = s_k[i];
                kv += s_reg[r] * k_reg[r];
            }
            kv = __shfl(dev_warp_reduce_sum(kv), 0, WAVE_SIZE);
            const float delta = (v_col - g_val * kv) * b_val;

            float o_val = 0.0f;
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta;
                o_val   += s_reg[r] * q_reg[r];
            }
            o_val = dev_warp_reduce_sum(o_val);
            if (lane == 0) {
                out[(t * n_v_heads + h_v) * head_dim + col] = o_val;
            }
            if (ssm_state_hist && t < (int64_t) max_hist_steps) {
                float * hs = ssm_state_hist + t * state_stride + (h_v * head_dim + col) * head_dim;
                for (int r = 0; r < rpl; ++r) hs[r * WAVE_SIZE + lane] = s_reg[r];
            }
        }
        __syncthreads();
    }

    if (s_col) {
        for (int r = 0; r < rpl; ++r) s_col[r * WAVE_SIZE + lane] = s_reg[r];
    }
}

// -----------------------------------------------------------------------------
// 5a-2. 100% WMMA Tensor-Core Chunked WY GDN Prefill (C = 64, ZERO O(C^2*D) scalar loops!)
// -----------------------------------------------------------------------------
__global__ void k_gdn_wy_pack_qkv(const float * __restrict__ conv_out,
                                  const float * __restrict__ g_in,
                                  const float * __restrict__ beta_in,
                                  uint16_t * __restrict__ K_bf16,
                                  uint16_t * __restrict__ Q_bf16,
                                  uint16_t * __restrict__ K_w_bf16,
                                  uint16_t * __restrict__ K_end_T_bf16,
                                  uint16_t * __restrict__ Q_dec_bf16,
                                  uint16_t * __restrict__ V_b_bf16,
                                  float * __restrict__ G_cum_out,
                                  float * __restrict__ Beta_out,
                                  int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads) {
    constexpr int C = 64;
    constexpr int D = 128;
    const int h_v = (int) blockIdx.x;
    const int c   = (int) blockIdx.y;
    const int d   = (int) threadIdx.x; // 0..127
    const int h_k = (int) (h_v % n_k_heads);
    const int64_t key_dim  = n_k_heads * D;
    const int64_t conv_dim = 2 * key_dim + n_v_heads * D;
    const int64_t t_beg    = (int64_t) c * C;
    const int clen = (int) min((int64_t) C, n_tokens - t_beg);

    __shared__ float sG[C];
    __shared__ float sBeta[C];
    __shared__ float sWsum[2];
    __shared__ uint16_t sKend[C][D + 8]; // 17.4 KB for coalesced [64,128] -> [128,64] K_end_T transpose!

    // Parallel 2-warp inclusive prefix scan for sG[0..63] (replaces 64-step serial d==0 loop!)
    if (d < C) {
        const bool valid = (d < clen);
        float v = valid ? g_in[(t_beg + d) * n_v_heads + h_v] : 0.0f;
        const int lane = d & 31;
        const int warp = d >> 5;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float ov = __shfl_up(v, off, WAVE_SIZE);
            if (lane >= off) v += ov;
        }
        if (lane == 31) sWsum[warp] = v;
        sBeta[d] = valid ? beta_in[(t_beg + d) * n_v_heads + h_v] : 0.0f;
        sG[d] = v;
    }
    __syncthreads();
    if (d < C) {
        float gv = sG[d] + ((d >= 32) ? sWsum[0] : 0.0f);
        sG[d] = gv;
        const size_t gb = ((size_t) c * (size_t) n_v_heads + (size_t) h_v) * C;
        G_cum_out[gb + d] = gv;
        Beta_out[gb + d]  = sBeta[d];
    }
    __syncthreads();

    const size_t hv_base = ((size_t) c * (size_t) n_v_heads + (size_t) h_v) * (size_t) (C * D);
    const size_t hk_base = ((size_t) c * (size_t) n_k_heads + (size_t) h_k) * (size_t) (C * D);
    const bool write_qk  = (h_v < n_k_heads);
    const float g_end    = sG[clen - 1];

    for (int t = 0; t < C; ++t) {
        if (t < clen) {
            const float * base_t = conv_out + (t_beg + t) * conv_dim;
            const float qv = base_t[h_k * D + d];
            const float kv = base_t[key_dim + h_k * D + d];
            const float vv = base_t[2 * key_dim + h_v * D + d];
            const float eg = __expf(sG[t]);
            const float bt = sBeta[t];
            if (write_qk) {
                Q_bf16[hk_base + t * D + d] = dev_f32_to_bf16_bits(qv);
                K_bf16[hk_base + t * D + d] = dev_f32_to_bf16_bits(kv);
            }
            K_w_bf16[hv_base + t * D + d]   = dev_f32_to_bf16_bits(bt * eg * kv);
            sKend[t][d]                     = dev_f32_to_bf16_bits(__expf(g_end - sG[t]) * kv);
            Q_dec_bf16[hv_base + t * D + d] = dev_f32_to_bf16_bits(eg * qv);
            V_b_bf16[hv_base + t * D + d]   = dev_f32_to_bf16_bits(bt * vv);
        } else {
            if (write_qk) {
                Q_bf16[hk_base + t * D + d] = 0u;
                K_bf16[hk_base + t * D + d] = 0u;
            }
            K_w_bf16[hv_base + t * D + d]   = 0u;
            sKend[t][d]                     = 0u;
            Q_dec_bf16[hv_base + t * D + d] = 0u;
            V_b_bf16[hv_base + t * D + d]   = 0u;
        }
    }
    __syncthreads();

    // 100% Coalesced uint4 store of transposed K_end_T_bf16[128, 64] (8 uint4s/thread!)
    uint4 * dst4 = (uint4 *) (K_end_T_bf16 + hv_base);
    const int t8 = (d & 7) * 8;   // 0, 8, ..., 56
    const int d_loc = d >> 3;     // 0..15
#pragma unroll
    for (int db = 0; db < 128; db += 16) {
        const int dd = db + d_loc;
        uint16_t tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = sKend[t8 + i][dd];
        dst4[dd * 8 + (d & 7)] = *((const uint4 *) tmp);
    }
}

using rfp_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using rfp_f32x8_wy = float __attribute__((ext_vector_type(8)));

// 4-Warp (128 thr) Block-Recursive 16x16 WMMA Inversion of 64x64 Unit Lower-Triangular Matrix!
// Replaces 126 serial __syncthreads() with 5 syncs + 16 BF16 WMMAs -> ~6x faster!
__global__ void k_gdn_wy_invert_and_mask(const float * __restrict__ KK_f32,
                                         const float * __restrict__ QK_f32,
                                         const float * __restrict__ G_cum,
                                         const float * __restrict__ Beta_in,
                                         uint16_t * __restrict__ T_inv_bf16,
                                         uint16_t * __restrict__ L_intra_bf16,
                                         int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int C = 64;
    const int h_v  = (int) blockIdx.x;
    const int c    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..3
    const int tid  = warp * 32 + lane;  // 0..127
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int h_k  = (int) (h_v % n_k_heads);
    const int clen = (int) min((int64_t) C, n_tokens - (int64_t) c * C);

    __shared__ uint16_t sA[64][72]; // 9.2 KB (16B-aligned rows, padded +8 u16!)
    __shared__ uint16_t sT[64][72]; // 9.2 KB
    __shared__ uint16_t sQ[32][40]; // 2.6 KB (4 temporary 16x16 tiles: [0..15][0..15]=Q0, [0..15][16..31]=Q1, [16..31][0..15]=Q2, [16..31][16..31]=Q3)
    __shared__ float    sG[C];
    __shared__ float    sB[C];

    const size_t gb = ((size_t) c * (size_t) n_v_heads + (size_t) h_v) * C;
    if (tid < C) {
        sG[tid] = G_cum[gb + tid];
        sB[tid] = Beta_in[gb + tid];
    }
    __syncthreads();

    const size_t hk_mat = ((size_t) c * (size_t) n_k_heads + (size_t) h_k) * (size_t) (C * C);
    const size_t hv_mat = ((size_t) c * (size_t) n_v_heads + (size_t) h_v) * (size_t) (C * C);

    // 1. Build strictly lower-triangular sA AND causal L_intra_bf16 with all 128 threads (2 rows/iter!)
    const int col = tid & 63;
    const int r_off = tid >> 6; // 0 or 1
    for (int i0 = 0; i0 < C; i0 += 2) {
        const int i = i0 + r_off;
        const float gi = sG[i];
        const float bi = sB[i];
        uint16_t a_bf = 0u, l_bf = 0u;
        if (i < clen && col < i) {
            const float dec = __expf(gi - sG[col]);
            a_bf = dev_f32_to_bf16_bits(bi * dec * KK_f32[hk_mat + i * C + col]);
            l_bf = dev_f32_to_bf16_bits(dec * QK_f32[hk_mat + i * C + col]);
        } else if (i < clen && col == i) {
            l_bf = dev_f32_to_bf16_bits(QK_f32[hk_mat + i * C + col]);
        }
        sA[i][col] = a_bf;
        sT[i][col] = (i == col) ? 0x3F80u : 0u; // identity init
        L_intra_bf16[hv_mat + i * C + col] = l_bf;
    }
    __syncthreads();

    // 2. Invert ALL FOUR 16x16 diagonal blocks IN PARALLEL in registers via Wave32 __shfl (ZERO syncs!)
    {
        const int b0 = warp * 16;
        float tcol[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            tcol[i] = (i == r) ? 1.0f : ((i > r && lane < 16) ? dev_bf16_bits_to_f32(sA[b0 + i][b0 + r]) : 0.0f);
        }
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float ai_lane = tcol[i]; // lane m holds A[b0+i][b0+m] for m < i!
            float acc = ai_lane;
            for (int m = 1; m < i; ++m) {
                const float a_im = __shfl(ai_lane, m, WAVE_SIZE); // 100% uniform EXEC across all 32 lanes!
                if (m > r) acc += a_im * tcol[m];
            }
            if (r < i && lane < 16) tcol[i] = -acc;
        }
        if (lane < 16) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sT[b0 + i][b0 + r] = dev_f32_to_bf16_bits(tcol[i]);
            }
        }
    }
    __syncthreads();

    // Helper: 16x16x16 BF16 WMMA C = (+ or -) X @ Y (reads X row-major, Y col-major from LDS)
    auto wmma_tile = [&](const uint16_t (*X)[72], int xr, int xc,
                         const uint16_t (*Y)[72], int yr, int yc,
                         rfp_f32x8_wy acc) -> rfp_f32x8_wy {
        const uint4 av = *((const uint4 *) (&X[xr + r][xc + h * 8]));
        const rfp_bf16x8 a = __builtin_bit_cast(rfp_bf16x8, av);
        rfp_bf16x8 b;
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = __builtin_bit_cast(__bf16, Y[yr + h * 8 + i][yc + r]);
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
    };
    auto wmma_q_t = [&](int qr, int qc, int yr, int yc, rfp_f32x8_wy acc) -> rfp_f32x8_wy {
        const uint4 av = *((const uint4 *) (&sQ[qr + r][qc + h * 8]));
        const rfp_bf16x8 a = __builtin_bit_cast(rfp_bf16x8, av);
        rfp_bf16x8 b;
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = __builtin_bit_cast(__bf16, sT[yr + h * 8 + i][yc + r]);
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
    };
    const rfp_f32x8_wy z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    // 3a. P10 = -T1 @ A10 (warp 0), P32 = -T3 @ A32 (warp 1)
    if (warp == 0 || warp == 1) {
        const int br = (warp == 0) ? 16 : 48;
        const int bc = (warp == 0) ? 0  : 32;
        const rfp_f32x8_wy p = wmma_tile(sT, br, br, sA, br, bc, z8);
        const int qr = (warp == 0) ? 0 : 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) sQ[qr + h * 8 + i][r] = dev_f32_to_bf16_bits(-p[i]);
    }
    __syncthreads();

    // 3b. T10 = P10 @ T0 (warp 0), T32 = P32 @ T2 (warp 1)
    if (warp == 0 || warp == 1) {
        const int br = (warp == 0) ? 16 : 48;
        const int bc = (warp == 0) ? 0  : 32;
        const int qr = (warp == 0) ? 0  : 16;
        const rfp_f32x8_wy t_off = wmma_q_t(qr, 0, bc, bc, z8);
#pragma unroll
        for (int i = 0; i < 8; ++i) sT[br + h * 8 + i][bc + r] = dev_f32_to_bf16_bits(t_off[i]);
    }
    __syncthreads();

    // 4a. ALL 4 WARPS: Q_BL = -T_BR @ A_BL (warp 0->Q20, 1->Q21, 2->Q30, 3->Q31)
    {
        const int wrow = warp >> 1; // 0 (row 2) or 1 (row 3)
        const int wcol = warp & 1;  // 0 (col 0) or 1 (col 1)
        const int ac   = wcol * 16;
        rfp_f32x8_wy acc = z8;
        if (wrow == 0) {
            acc = wmma_tile(sT, 32, 32, sA, 32, ac, acc);
        } else {
            acc = wmma_tile(sT, 48, 32, sA, 32, ac, acc);
            acc = wmma_tile(sT, 48, 48, sA, 48, ac, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sQ[wrow * 16 + h * 8 + i][ac + r] = dev_f32_to_bf16_bits(-acc[i]);
    }
    __syncthreads();

    // 4b. ALL 4 WARPS: T_BL = Q_BL @ T_TL (warp 0->T20, 1->T21, 2->T30, 3->T31)
    {
        const int wrow = warp >> 1;
        const int wcol = warp & 1;
        const int qr   = wrow * 16;
        const int tr   = 32 + qr;
        const int tc   = wcol * 16;
        rfp_f32x8_wy acc = z8;
        if (wcol == 0) {
            acc = wmma_q_t(qr, 0,  0,  0, acc);
            acc = wmma_q_t(qr, 16, 16, 0, acc);
        } else {
            acc = wmma_q_t(qr, 16, 16, 16, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sT[tr + h * 8 + i][tc + r] = dev_f32_to_bf16_bits(acc[i]);
    }
    __syncthreads();

    // 5. 100% Coalesced uint4 store of T_inv_bf16[64, 64] (4 uint4s/thread!)
    uint4 * dst4 = (uint4 *) (T_inv_bf16 + hv_mat);
    const int c8 = (tid & 7) * 8;
    const int rr = tid >> 3; // 0..15
#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
        dst4[(r0 + rr) * 8 + (tid & 7)] = *((const uint4 *) (&sT[r0 + rr][c8]));
    }
#endif
}

// PERSISTENT SINGLE-KERNEL INLINE gfx1201 BF16-WMMA INTER-CHUNK GDN SCAN!
// Vectorized uint4 ds_load_b128 for Step D (8x fewer LDS ops!) + supports NW=1 (zero-sync!), NW=2, NW=4!
template <int NW>
__global__ void k_gdn_wy_scan_wmma(const uint16_t * __restrict__ W_bf16,
                                   const uint16_t * __restrict__ Q_dec_bf16,
                                   const uint16_t * __restrict__ K_end_T_bf16,
                                   const float * __restrict__ U_f32,
                                   const float * __restrict__ G_cum_f32,
                                   uint16_t * __restrict__ V_new_bf16,
                                   float * __restrict__ O_inter_f32,
                                   float * __restrict__ ssm_state,
                                   int64_t nt, int64_t n_chunks, int64_t n_v_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int V_PER_BLK = NW * 16;
    constexpr int R_STEP    = NW * 2;
    const int h_v    = (int) blockIdx.x;
    const int v_blk  = (int) blockIdx.y;
    const int v0     = v_blk * V_PER_BLK;
    const int lane   = (int) threadIdx.x; // 0..31
    const int warp   = (int) threadIdx.y; // 0..NW-1
    const int r      = lane & 15;         // 0..15
    const int h      = lane >> 4;         // 0 or 1
    const int tid    = warp * 32 + lane;  // 0..(NW*32-1)
    const int vw     = v0 + warp * 16;
    const int v_col  = vw + r;

    auto blk_sync = [&]() {
        if constexpr (NW > 1) __syncthreads();
    };

    // 1. Load S[h_v, v_col, 0..127] into 8 register tiles (64 VGPRs/thread, ZERO spill!)
    rfp_f32x8_wy s_reg[8];
    float * s_row = ssm_state + (size_t) h_v * 16384 + (size_t) v_col * 128;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const float4 * sp4 = (const float4 *) (s_row + kt * 16 + h * 8);
        const float4 a = sp4[0], b = sp4[1];
        s_reg[kt] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    }

    __shared__ union {
        uint16_t mat[64][136]; // 17.4 KB (row=t, col=k, 16B aligned)
        uint16_t T[128][72];   // 18.4 KB (row=k, col=t, 16B aligned for uint4 Step D!)
    } s_buf;
    __shared__ uint16_t s_vnew_T[V_PER_BLK][72]; // Transposed [v, t] -> ONE uint4 store/load!

    const int r_loc_mat = tid >> 4;
    const int c8_mat    = (tid & 15) * 8;
    const int r_loc_T   = tid >> 3;        // 0..(NW*4-1)
    const int c8_T      = (tid & 7) * 8;   // 0,8,..,56
    constexpr int R_STEP_T = NW * 4;

    for (int64_t c = 0; c < n_chunks; ++c) {
        const int clen = (int) min((int64_t) 64, nt - c * 64);
        const size_t hv_base = ((size_t) c * (size_t) n_v_heads + (size_t) h_v) * 8192;
        const float decay = __expf(G_cum_f32[((size_t) c * (size_t) n_v_heads + (size_t) h_v) * 64 + (clen - 1)]);

        // Convert current register state S -> BF16 once (reused for BOTH W@S^T and Q_dec@S^T!)
        rfp_bf16x8 s_bf[8];
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_bf[kt][i] = __builtin_bit_cast(__bf16, dev_f32_to_bf16_bits(s_reg[kt][i]));
            }
        }

        // Step A: Load W_bf16[64, 128] -> s_buf.mat -> Tmp = W @ S^T -> V_new = U - Tmp!
        {
            const uint4 * wp4 = (const uint4 *) (W_bf16 + hv_base);
#pragma nounroll
            for (int row = 0; row < 64; row += R_STEP) {
                *((uint4 *) (&s_buf.mat[row + r_loc_mat][c8_mat])) = wp4[(row + r_loc_mat) * 16 + (tid & 15)];
            }
        }
        blk_sync();

        const float * u_col  = U_f32      + hv_base + v_col;
        uint16_t *    vn_col = V_new_bf16 + hv_base + v_col;
#pragma nounroll
        for (int tt = 0; tt < 4; ++tt) {
            rfp_f32x8_wy acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint4 av = *((const uint4 *) (&s_buf.mat[tt * 16 + r][kt * 16 + h * 8]));
                const rfp_bf16x8 a = __builtin_bit_cast(rfp_bf16x8, av);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, s_bf[kt], acc);
            }
            const int t0 = tt * 16 + h * 8;
            auto calc_bv = [&](int i) -> uint16_t {
                const int t = t0 + i;
                const uint16_t bv = (t < clen) ? dev_f32_to_bf16_bits(u_col[t * 128] - acc[i]) : 0u;
                vn_col[t * 128] = bv;
                return bv;
            };
            const uint32_t w0 = (uint32_t) calc_bv(0) | ((uint32_t) calc_bv(1) << 16);
            const uint32_t w1 = (uint32_t) calc_bv(2) | ((uint32_t) calc_bv(3) << 16);
            const uint32_t w2 = (uint32_t) calc_bv(4) | ((uint32_t) calc_bv(5) << 16);
            const uint32_t w3 = (uint32_t) calc_bv(6) | ((uint32_t) calc_bv(7) << 16);
            // ONE 128-bit LDS store into transposed s_vnew_T[v, t]!
            *((uint4 *) (&s_vnew_T[warp * 16 + r][t0])) = make_uint4(w0, w1, w2, w3);
        }
        blk_sync();

        // Step B: Load Q_dec_bf16[64, 128] -> s_buf.mat -> O_inter = Q_dec @ S^T!
        {
            const uint4 * qp4 = (const uint4 *) (Q_dec_bf16 + hv_base);
#pragma nounroll
            for (int row = 0; row < 64; row += R_STEP) {
                *((uint4 *) (&s_buf.mat[row + r_loc_mat][c8_mat])) = qp4[(row + r_loc_mat) * 16 + (tid & 15)];
            }
        }
        blk_sync();

        float * o_col = O_inter_f32 + hv_base + v_col;
#pragma nounroll
        for (int tt = 0; tt < 4; ++tt) {
            rfp_f32x8_wy acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint4 av = *((const uint4 *) (&s_buf.mat[tt * 16 + r][kt * 16 + h * 8]));
                const rfp_bf16x8 a = __builtin_bit_cast(rfp_bf16x8, av);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, s_bf[kt], acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = tt * 16 + h * 8 + i;
                o_col[t * 128] = acc[i];
            }
        }
        blk_sync();

        // Step C: Decay S_reg in registers & Load K_end_T_bf16[128, 64] -> s_buf.T (100% coalesced uint4!)
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_reg[kt][i] *= decay;
        }
        {
            const uint4 * kp4 = (const uint4 *) (K_end_T_bf16 + hv_base);
#pragma nounroll
            for (int row = 0; row < 128; row += R_STEP_T) {
                *((uint4 *) (&s_buf.T[row + r_loc_T][c8_T])) = kp4[(row + r_loc_T) * 8 + (tid & 7)];
            }
        }
        blk_sync();

        // Step D: Update S_reg += K_end^T @ V_new using 128-bit uint4 ds_load_b128 (8x fewer LDS ops!)
#pragma nounroll
        for (int tt = 0; tt < 4; ++tt) {
            const uint4 bv = *((const uint4 *) (&s_vnew_T[warp * 16 + r][tt * 16 + h * 8]));
            const rfp_bf16x8 b = __builtin_bit_cast(rfp_bf16x8, bv);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint4 av = *((const uint4 *) (&s_buf.T[kt * 16 + r][tt * 16 + h * 8]));
                const rfp_bf16x8 a = __builtin_bit_cast(rfp_bf16x8, av);
                s_reg[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, s_reg[kt]);
            }
        }
        blk_sync();
    }

    // Store final S[h_v, v_col, 0..127] back to ssm_state ONCE!
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        float4 * sp4 = (float4 *) (s_row + kt * 16 + h * 8);
        sp4[0] = make_float4(s_reg[kt][0], s_reg[kt][1], s_reg[kt][2], s_reg[kt][3]);
        sp4[1] = make_float4(s_reg[kt][4], s_reg[kt][5], s_reg[kt][6], s_reg[kt][7]);
    }
#endif
}

__global__ void k_gdn_wy_update_prep(const float * __restrict__ U_c,
                                     const float * __restrict__ Tmp_c,
                                     const float * __restrict__ G_cum_c,
                                     uint16_t * __restrict__ V_new_c_bf16,
                                     float * __restrict__ ssm_state,
                                     int64_t n_v_heads, int clen) {
    // Grid: (n_v_heads, 64), Block: 256 -> covers both V_new [H, 64, 128] and S [H, 128, 128]!
    const int h_v = (int) blockIdx.x;
    const int b   = (int) blockIdx.y; // 0..63
    const int tid = (int) threadIdx.x; // 0..255
    // 1. Scale S[h_v, 128, 128] (16384 floats = 64 * 256) by exp(G_cum[h_v, clen-1])!
    const float decay = __expf(G_cum_c[h_v * 64 + (clen - 1)]);
    const size_t s_idx = (size_t) h_v * 16384 + (size_t) b * 256 + (size_t) tid;
    ssm_state[s_idx] *= decay;
    // 2. Compute V_new_c_bf16[h_v, 64, 128] (8192 elems = 64 * 128)!
    if (tid < 128) {
        const size_t v_idx = (size_t) h_v * 8192 + (size_t) b * 128 + (size_t) tid;
        const float val = (b < clen) ? (U_c[v_idx] - Tmp_c[v_idx]) : 0.0f;
        V_new_c_bf16[v_idx] = dev_f32_to_bf16_bits(val);
    }
}

__global__ void k_gdn_wy_scatter_out(const float * __restrict__ O_chunks,
                                     float * __restrict__ out,
                                     int64_t n_tokens, int64_t n_v_heads) {
    const int64_t tok = blockIdx.y;
    const int     h_v = (int) blockIdx.x;
    const int     d4  = (int) threadIdx.x; // 0..31 -> 128 floats!
    if (tok >= n_tokens) return;
    const int64_t c = tok >> 6;
    const int64_t i = tok & 63;
    const float4 * src4 = (const float4 *) (O_chunks + (((c * n_v_heads + h_v) * 64 + i) * 128));
    float4 *       dst4 = (float4 *)       (out + (tok * n_v_heads + h_v) * 128);
    dst4[d4] = src4[d4];
}

// ============================================================================================================
// TRUE FUSED RDNA4 (gfx1201) 8-WARP NATIVE FP16-WMMA FLASHATTENTION-2 PREFILL KERNEL (BQ=128, BKV=64, D=256!)
// - ZERO K/V conversion (k_cache/v_cache are ALREADY FP16 -> raw 128-bit uint4 loads straight to LDS!)
// - ZERO S_f32 / P_bf16 HBM materialization + ZERO Split-D LDS exchange!
// - Reverse causal block scheduling (longest causal blocks launch first -> zero wave-tail imbalance!)
// - Hardware v_cvt_pkrtz_f16_f32 (__float22half2_rn) + __builtin_amdgcn_perm for V transpose + 8x better precision!
// ============================================================================================================
using rfp_f16x8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t dev_f32x2_to_f16x2_bits(float a, float b) {
    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, f16x2{ (_Float16) a, (_Float16) b });
}

// Fast coalesced Q[tok, head, 256] F32 -> Q_f16[h_kv, tok, gqa, 256] FP16 (128-bit stores, ~0.04 ms at 4K!)
__global__ void k_fa2_pack_q_f16_d256(const float * __restrict__ q, uint16_t * __restrict__ q_f16,
                                      int64_t n_tokens, int64_t n_head, int64_t n_head_kv) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int     i8  = threadIdx.x; // 0..31 -> 8 elements each = 256
    if (tok >= n_tokens || h >= n_head) return;
    const int64_t gqa  = n_head / n_head_kv;
    const int64_t h_kv = h / gqa;
    const int64_t g    = h - h_kv * gqa;
    const float4 * src4 = (const float4 *) (q + ((size_t) tok * (size_t) n_head + (size_t) h) * 256 + i8 * 8);
    const float4 a = src4[0], b = src4[1];
    uint4 * dst4 = (uint4 *) (q_f16 + (((size_t) h_kv * (size_t) n_tokens + (size_t) tok) * (size_t) gqa + (size_t) g) * 256);
    dst4[i8] = make_uint4(
        dev_f32x2_to_f16x2_bits(a.x, a.y),
        dev_f32x2_to_f16x2_bits(a.z, a.w),
        dev_f32x2_to_f16x2_bits(b.x, b.y),
        dev_f32x2_to_f16x2_bits(b.z, b.w));
}

__device__ __forceinline__ uint4 dev_q8x8_to_f16x8(uint2 q, float sc) {
    return make_uint4(
        dev_f32x2_to_f16x2_bits((float) (int8_t) (q.x       ) * sc, (float) (int8_t) (q.x >>  8u) * sc),
        dev_f32x2_to_f16x2_bits((float) (int8_t) (q.x >> 16u) * sc, (float) (int8_t) (q.x >> 24u) * sc),
        dev_f32x2_to_f16x2_bits((float) (int8_t) (q.y       ) * sc, (float) (int8_t) (q.y >>  8u) * sc),
        dev_f32x2_to_f16x2_bits((float) (int8_t) (q.y >> 16u) * sc, (float) (int8_t) (q.y >> 24u) * sc));
}

template <int GQA, bool Q_IS_F16, bool KV_IS_Q8 = false>
__global__ __launch_bounds__(256, 2) void k_fa2_wmma_f16_d256(const void * __restrict__ q_ptr,
                                                              const void * __restrict__ k_cache,
                                                              const uint16_t * __restrict__ k_scales,
                                                              const void * __restrict__ v_cache,
                                                              const uint16_t * __restrict__ v_scales,
                                                              float * __restrict__ out,
                                                              int64_t pos_start, int64_t n_tokens,
                                                              int64_t n_head, int64_t max_seq, float scale,
                                                              int n_splits = 1,
                                                              float * __restrict__ split_m = nullptr,
                                                              float * __restrict__ split_l = nullptr,
                                                              float * __restrict__ split_o = nullptr) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(GQA >= 1, "GQA must be >= 1");

    // Reverse blockIdx.x so longest causal blocks launch first -> zero tail load imbalance!
    // Exact 128-row global Q packing: 100% WMMA utilization for EVERY GQA (including GQA=12 and GQA=6!).
    const int64_t q_blk0 = (int64_t) (gridDim.x - 1u - blockIdx.x) * 128;
    const int64_t h_kv   = (int64_t) blockIdx.y;
    const int     sp     = (int) blockIdx.z;
    const int     lane   = (int) threadIdx.x; // 0..31
    const int     warp   = (int) threadIdx.y; // 0..7
    const int     tid    = warp * 32 + lane;  // 0..255
    const int     r      = lane & 15;         // 0..15 (q_row within warp's 16)
    const int     h      = lane >> 4;         // 0 or 1

    const int     q_loc  = warp * 16 + r; // 0..127
    const int64_t q_glob = q_blk0 + q_loc;
    const int64_t tok    = q_glob / GQA;
    const int     g_head = (int) (q_glob - tok * GQA);
    const int64_t head   = h_kv * GQA + g_head;
    const int64_t q_pos  = pos_start + tok;
    const bool    q_ok   = (tok < n_tokens);

    const int64_t t_min       = q_blk0 / GQA;
    const int64_t t_max       = min((q_blk0 + 127) / GQA, max((int64_t) 0, n_tokens - 1));
    const int64_t kv_blk_end  = min(pos_start + t_max + 1, max_seq);
    const int64_t kv_full_lim = pos_start + t_min; // For k0 + 64 <= kv_full_lim, ALL 64 keys are strictly causal!

    // Optional Split-KV FlashDecoding along K (64-token aligned tiles) to saturate all 64 CUs on incremental prefills!
    int64_t k_beg = 0;
    int64_t k_end = kv_blk_end;
    if (n_splits > 1) {
        const int64_t n_tiles = (kv_blk_end + 63) / 64;
        const int64_t t_beg   = (n_tiles * sp) / n_splits;
        const int64_t t_end   = (n_tiles * (sp + 1)) / n_splits;
        k_beg = t_beg * 64;
        k_end = min(kv_blk_end, t_end * 64);
    }

    const rfp_f32x8_wy z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint4        z4 = make_uint4(0u, 0u, 0u, 0u);

    const uint16_t * q_row_f16 = nullptr;
    const float *    q_row_f32 = nullptr;
    if constexpr (Q_IS_F16) {
        q_row_f16 = ((const uint16_t *) q_ptr) + (((size_t) h_kv * (size_t) n_tokens + (size_t) min(tok, n_tokens - 1)) * (size_t) GQA + (size_t) g_head) * 256;
    } else {
        q_row_f32 = ((const float *) q_ptr) + ((size_t) min(tok, n_tokens - 1) * (size_t) n_head + (size_t) head) * 256;
    }

    // Output accumulator O^T[dt*16 + h*8+i, q_loc] for all D=256 in 128 VGPRs (ZERO split-D!)
    rfp_f32x8_wy o_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt] = z8;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;

    // Exact 32.0 KB unioned LDS -> 2 blocks/CU = 16 waves/CU!
    __shared__ union {
        uint16_t K[64][256];   // 32,768 B (XOR swizzled by (row & 7) * 8)
        uint16_t V_T[256][64]; // 32,768 B (XOR swizzled by (d & 7) * 8)
    } s_kv;

    const size_t kv_head_off = (size_t) h_kv * (size_t) max_seq;
    const uint16_t * Kh_f16 = KV_IS_Q8 ? nullptr : (((const uint16_t *) k_cache) + kv_head_off * 256);
    const uint16_t * Vh_f16 = KV_IS_Q8 ? nullptr : (((const uint16_t *) v_cache) + kv_head_off * 256);
    const int8_t *   Kh_q8  = KV_IS_Q8 ? (((const int8_t *) k_cache) + kv_head_off * 256) : nullptr;
    const int8_t *   Vh_q8  = KV_IS_Q8 ? (((const int8_t *) v_cache) + kv_head_off * 256) : nullptr;
    const uint16_t * Kh_s   = KV_IS_Q8 ? (k_scales + kv_head_off * 8) : nullptr;
    const uint16_t * Vh_s   = KV_IS_Q8 ? (v_scales + kv_head_off * 8) : nullptr;
    const int c8     = (tid & 31) * 8;
    const int grp_k  = (tid & 31) >> 2; // 0..7 (32-element Q8 scale group)
    const int r0_k   = tid >> 5;        // 0..7
    const int r_pair = (tid >> 5) * 2;  // 0, 2, 4, 6, 8, 10, 12, 14

    for (int64_t k0 = k_beg; k0 < k_end; k0 += 64) {
        const bool is_full = (k0 + 64 <= kv_full_lim);

        // Step A: Coalesced load of K[k0..k0+63, 0..255] straight into XOR-swizzled FP16 s_kv.K!
#pragma nounroll
        for (int it = 0; it < 8; ++it) {
            const int rr = it * 8 + r0_k;
            const int64_t kp = k0 + rr;
            uint4 raw = z4;
            if (is_full || kp < kv_blk_end) {
                if constexpr (!KV_IS_Q8) {
                    raw = ((const uint4 *) (Kh_f16 + (size_t) kp * 256))[tid & 31];
                } else {
                    const uint2 kq = ((const uint2 *) (Kh_q8 + (size_t) kp * 256))[tid & 31];
                    const float ks = dev_f16_bits_to_f32(Kh_s[(size_t) kp * 8 + grp_k]);
                    raw = dev_q8x8_to_f16x8(kq, ks);
                }
            }
            *((uint4 *) (&s_kv.K[rr][c8 ^ ((rr & 7) * 8)])) = raw;
        }
        __syncthreads();

        // Step B: Full S^T = K @ Q^T (64 Native FP16 WMMAs/warp; each L1-hot Q tile reused 4x across k=0..63!)
        rfp_f32x8_wy s0 = z8, s1 = z8, s2 = z8, s3 = z8;
        const int sw_r = (r & 7) * 8;
#pragma nounroll
        for (int kt = 0; kt < 16; ++kt) {
            const int d_off = kt * 16 + h * 8;
            rfp_f16x8 q_f;
            if (q_ok) {
                if constexpr (Q_IS_F16) {
                    q_f = __builtin_bit_cast(rfp_f16x8, *((const uint4 *) (q_row_f16 + d_off)));
                } else {
                    const float4 * qp4 = (const float4 *) (q_row_f32 + d_off);
                    const float4 qa = qp4[0], qb = qp4[1];
                    const uint4 qh = make_uint4(
                        dev_f32x2_to_f16x2_bits(qa.x, qa.y), dev_f32x2_to_f16x2_bits(qa.z, qa.w),
                        dev_f32x2_to_f16x2_bits(qb.x, qb.y), dev_f32x2_to_f16x2_bits(qb.z, qb.w));
                    q_f = __builtin_bit_cast(rfp_f16x8, qh);
                }
            } else {
                q_f = __builtin_bit_cast(rfp_f16x8, z4);
            }
            const int d_sw = d_off ^ sw_r;
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.K[     r][d_sw]))), q_f, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.K[16 + r][d_sw]))), q_f, s1);
            s2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.K[32 + r][d_sw]))), q_f, s2);
            s3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.K[48 + r][d_sw]))), q_f, s3);
        }

        // Step C1: 100% In-Warp Online Softmax FIRST (hardware v_cvt_pkrtz_f16_f32, frees 16 VGPRs before V-load!)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0[i] *= scale_log2e;
            s1[i] *= scale_log2e;
            s2[i] *= scale_log2e;
            s3[i] *= scale_log2e;
        }
        if (!is_full) {
            const int64_t kl0 = k0 + h * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (!q_ok || (kl0 + i)      > q_pos) s0[i] = -1e30f;
                if (!q_ok || (kl0 + 16 + i) > q_pos) s1[i] = -1e30f;
                if (!q_ok || (kl0 + 32 + i) > q_pos) s2[i] = -1e30f;
                if (!q_ok || (kl0 + 48 + i) > q_pos) s3[i] = -1e30f;
            }
        }

        auto max8 = [](rfp_f32x8_wy v) -> float {
            return fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        };
        const float m_loc = fmaxf(fmaxf(max8(s0), max8(s1)), fmaxf(max8(s2), max8(s3)));
        const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE_SIZE));
        const float m_new = fmaxf(m_max, m_blk);
        const float alpha = (k0 == k_beg || m_new <= -1e29f) ? 0.0f : exp2f(m_max - m_new);

        float l_loc = 0.0f;
        auto pack_p = [&](rfp_f32x8_wy sv) -> rfp_f16x8 {
            const float e0 = (sv[0] > -1e29f) ? exp2f(sv[0] - m_new) : 0.0f;
            const float e1 = (sv[1] > -1e29f) ? exp2f(sv[1] - m_new) : 0.0f;
            const float e2 = (sv[2] > -1e29f) ? exp2f(sv[2] - m_new) : 0.0f;
            const float e3 = (sv[3] > -1e29f) ? exp2f(sv[3] - m_new) : 0.0f;
            const float e4 = (sv[4] > -1e29f) ? exp2f(sv[4] - m_new) : 0.0f;
            const float e5 = (sv[5] > -1e29f) ? exp2f(sv[5] - m_new) : 0.0f;
            const float e6 = (sv[6] > -1e29f) ? exp2f(sv[6] - m_new) : 0.0f;
            const float e7 = (sv[7] > -1e29f) ? exp2f(sv[7] - m_new) : 0.0f;
            l_loc += (e0 + e1) + (e2 + e3) + (e4 + e5) + (e6 + e7);
            const uint4 pw = make_uint4(
                dev_f32x2_to_f16x2_bits(e0, e1), dev_f32x2_to_f16x2_bits(e2, e3),
                dev_f32x2_to_f16x2_bits(e4, e5), dev_f32x2_to_f16x2_bits(e6, e7));
            return __builtin_bit_cast(rfp_f16x8, pw);
        };
        const rfp_f16x8 P0 = pack_p(s0);
        const rfp_f16x8 P1 = pack_p(s1);
        const rfp_f16x8 P2 = pack_p(s2);
        const rfp_f16x8 P3 = pack_p(s3);
        const float l_blk = l_loc + __shfl_xor(l_loc, 16, WAVE_SIZE);
        l_sum = l_sum * alpha + l_blk;
        m_max = m_new;

        if (k0 > k_beg) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
        }
        __syncthreads();

        // Step C2: ZERO-CONVERSION raw uint4 FP16 load of V[k0..k0+63, 0..255] + hardware perm transpose into s_kv.V_T!
        auto store_v_pair = [&](int d, int rr, uint32_t pair_f16) {
            *((uint32_t *) (&s_kv.V_T[d][rr ^ ((d & 7) * 8)])) = pair_f16;
        };
#pragma nounroll
        for (int it = 0; it < 4; ++it) {
            const int rr = it * 16 + r_pair;
            const int64_t kp0 = k0 + rr;
            const int64_t kp1 = kp0 + 1;
            uint4 ha = z4, hb = z4;
            if (is_full || kp0 < kv_blk_end) {
                if constexpr (!KV_IS_Q8) {
                    ha = ((const uint4 *) (Vh_f16 + (size_t) kp0 * 256))[tid & 31];
                } else {
                    const uint2 vq = ((const uint2 *) (Vh_q8 + (size_t) kp0 * 256))[tid & 31];
                    const float vs = dev_f16_bits_to_f32(Vh_s[(size_t) kp0 * 8 + grp_k]);
                    ha = dev_q8x8_to_f16x8(vq, vs);
                }
            }
            if (is_full || kp1 < kv_blk_end) {
                if constexpr (!KV_IS_Q8) {
                    hb = ((const uint4 *) (Vh_f16 + (size_t) kp1 * 256))[tid & 31];
                } else {
                    const uint2 vq = ((const uint2 *) (Vh_q8 + (size_t) kp1 * 256))[tid & 31];
                    const float vs = dev_f16_bits_to_f32(Vh_s[(size_t) kp1 * 8 + grp_k]);
                    hb = dev_q8x8_to_f16x8(vq, vs);
                }
            }
            store_v_pair(c8 + 0, rr, __builtin_amdgcn_perm(hb.x, ha.x, 0x05040100u));
            store_v_pair(c8 + 1, rr, __builtin_amdgcn_perm(hb.x, ha.x, 0x07060302u));
            store_v_pair(c8 + 2, rr, __builtin_amdgcn_perm(hb.y, ha.y, 0x05040100u));
            store_v_pair(c8 + 3, rr, __builtin_amdgcn_perm(hb.y, ha.y, 0x07060302u));
            store_v_pair(c8 + 4, rr, __builtin_amdgcn_perm(hb.z, ha.z, 0x05040100u));
            store_v_pair(c8 + 5, rr, __builtin_amdgcn_perm(hb.z, ha.z, 0x07060302u));
            store_v_pair(c8 + 6, rr, __builtin_amdgcn_perm(hb.w, ha.w, 0x05040100u));
            store_v_pair(c8 + 7, rr, __builtin_amdgcn_perm(hb.w, ha.w, 0x07060302u));
        }
        __syncthreads();

        // Step D: O^T += V^T @ P^T (64 Native FP16 WMMAs/warp, conflict-free uint4 ds_load_b128 on V_T!)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d  = dt * 16 + r;
            const int sw = (d & 7) * 8;
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.V_T[d][(     h * 8) ^ sw]))), P0, o_acc[dt]);
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.V_T[d][(16 + h * 8) ^ sw]))), P1, o_acc[dt]);
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.V_T[d][(32 + h * 8) ^ sw]))), P2, o_acc[dt]);
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(rfp_f16x8, *((const uint4 *) (&s_kv.V_T[d][(48 + h * 8) ^ sw]))), P3, o_acc[dt]);
            if ((dt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // Normalize by 1 / l_sum (n_splits == 1) or write partial (m, l, O) for Split-KV reduce!
    if (q_ok) {
        if (n_splits == 1) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            float * o_row = out + ((size_t) tok * (size_t) n_head + (size_t) head) * 256;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float4 * op4 = (float4 *) (o_row + dt * 16 + h * 8);
                op4[0] = make_float4(o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l, o_acc[dt][2] * inv_l, o_acc[dt][3] * inv_l);
                op4[1] = make_float4(o_acc[dt][4] * inv_l, o_acc[dt][5] * inv_l, o_acc[dt][6] * inv_l, o_acc[dt][7] * inv_l);
            }
        } else {
            const int64_t slot = (tok * n_head + head) * n_splits + sp;
            if (h == 0) {
                split_m[slot] = (l_sum > 0.0f) ? (m_max * 0.6931471805599453f) : -1e30f;
                split_l[slot] = l_sum;
            }
            float * o_row = split_o + (size_t) slot * 256;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float4 * op4 = (float4 *) (o_row + dt * 16 + h * 8);
                op4[0] = make_float4(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                op4[1] = make_float4(o_acc[dt][4], o_acc[dt][5], o_acc[dt][6], o_acc[dt][7]);
            }
        }
    }
#endif
}

__global__ void k_gated_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                                const float * __restrict__ z, float * __restrict__ out,
                                int64_t n_heads, int64_t head_dim, int64_t z_stride,
                                float eps, bool use_sigmoid_gate) {
    const int64_t row = blockIdx.x; // tok * n_heads + h
    const int64_t tok = row / n_heads;
    const int64_t h   = row - tok * n_heads;
    const float * xr = x + row * head_dim;
    const float * zr = z + tok * z_stride + h * head_dim;
    float *       yr = out + row * head_dim;

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += xr[i] * xr[i];
    __shared__ float red[8];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) head_dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float zv = zr[i];
        const float sig = 1.0f / (1.0f + __expf(-zv));
        const float gate_v = use_sigmoid_gate ? sig : (zv * sig);
        yr[i] = xr[i] * inv * (w ? w[i] : 1.0f) * gate_v;
    }
}

// Zero-barrier 1-warp-per-head Gated RMSNorm + Direct Q8 Output for head_dim == 128!
__global__ void k_gated_rmsnorm_q8_hd128(const float * __restrict__ x, const float * __restrict__ w,
                                         const float * __restrict__ z, float * __restrict__ out,
                                         int32_t * __restrict__ q8_qs, float * __restrict__ q8_d,
                                         int64_t n_heads, int64_t z_stride, float eps, bool use_sigmoid_gate) {
    const int64_t row = blockIdx.x; // tok * n_heads + h
    const int64_t tok = row / n_heads;
    const int64_t h   = row - tok * n_heads;
    const int     lane = threadIdx.x; // 0..31
    const float * xr = x + row * 128;
    const float * zr = z + tok * z_stride + h * 128;
    float *       yr = out + row * 128;

    const float v0 = xr[0 * 32 + lane];
    const float v1 = xr[1 * 32 + lane];
    const float v2 = xr[2 * 32 + lane];
    const float v3 = xr[3 * 32 + lane];
    const float sq = __shfl(dev_warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3), 0, WAVE_SIZE);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    auto proc = [&](float v, int b) {
        const int i = b * 32 + lane;
        const float zv = zr[i];
        const float sig = 1.0f / (1.0f + __expf(-zv));
        const float gv = use_sigmoid_gate ? sig : (zv * sig);
        const float ov = v * inv * (w ? w[i] : 1.0f) * gv;
        yr[i] = ov;
        dev_warp_quant_f32_to_q8(ov, lane, q8_qs + (row * 4 + b) * 8, q8_d + (row * 4 + b));
    };
    proc(v0, 0); proc(v1, 1); proc(v2, 2); proc(v3, 3);
}

// -----------------------------------------------------------------------------
// 5b. 100% GPU-Side Zero-Host-Sync Fused T=1 MoE Decode Kernels (RDNA4 Tile-16!)
// -----------------------------------------------------------------------------

template <uint32_t k_bits>
__global__ void k_moe_t1_gate_up_trellis_swiz(const uint32_t * __restrict__ W_gate,
                                              const uint32_t * __restrict__ W_up,
                                              const float * __restrict__ x,
                                              const int32_t * __restrict__ topk_ids,
                                              const float * __restrict__ sc_gate_arr,
                                              const float * __restrict__ sc_up_arr,
                                              float sc_gate_scalar,
                                              float sc_up_scalar,
                                              float * __restrict__ out_inter,
                                              int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + (256u * k_bits) / 32u;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int     slot = (int) blockIdx.y;
    const int     e    = topk_ids[slot];
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const uint32_t * wg_e = W_gate + (size_t) e * exp_u32_stride;
    const uint32_t * wu_e = W_up   + (size_t) e * exp_u32_stride;

    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t blk_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
            const uint32_t * bg = wg_e + blk_off;
            const uint32_t * bu = wu_e + blk_off;
            const float dg = dev_fp16_bits_to_f32((uint16_t) (bg[0] & 0xFFFFu));
            const float du = dev_fp16_bits_to_f32((uint16_t) (bu[0] & 0xFFFFu));
            const float4 * xb4 = (const float4 *) (x + bk * 256 + half * 128);
            acc_g += dg * dev_trellis_dot128_swiz<k_bits>(bg, xb4, half);
            acc_u += du * dev_trellis_dot128_swiz<k_bits>(bu, xb4, half);
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) slot * M + row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

template <uint32_t k_bits>
__global__ void k_moe_t1_down_trellis_swiz(const uint32_t * __restrict__ W_down,
                                           const float * __restrict__ h_in,
                                           const int32_t * __restrict__ topk_ids,
                                           const float * __restrict__ topk_weights,
                                           const float * __restrict__ sc_down_arr,
                                           float sc_down_scalar,
                                           float * __restrict__ Y_out,
                                           int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + (256u * k_bits) / 32u;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int     slot = (int) blockIdx.y;
    const int     e    = topk_ids[slot];
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const uint32_t * wd_e = W_down + (size_t) e * exp_u32_stride;
    const float *    x_e  = h_in   + (int64_t) slot * K;

    __shared__ float s_acc[4][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint32_t * blk = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
            const float4 * xb4 = (const float4 *) (x_e + bk * 256 + half * 128);
            acc += d * dev_trellis_dot128_swiz<k_bits>(blk, xb4, half);
        }
    }
    s_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
        const float val = ((s_acc[0][r] + s_acc[0][r + 16]) + (s_acc[1][r] + s_acc[1][r + 16]) +
                           (s_acc[2][r] + s_acc[2][r + 16]) + (s_acc[3][r] + s_acc[3][r + 16])) * scd * topk_weights[slot];
        atomicAdd(&Y_out[row], val);
    }
}

template <bool is_fp4>
__global__ void k_moe_t1_gate_up_rocmi4_swiz(const uint8_t * __restrict__ W_gate,
                                             const uint8_t * __restrict__ W_up,
                                             const float * __restrict__ x,
                                             const int32_t * __restrict__ topk_ids,
                                             const float * __restrict__ sc_gate_arr,
                                             const float * __restrict__ sc_up_arr,
                                             float sc_gate_scalar,
                                             float sc_up_scalar,
                                             float * __restrict__ out_inter,
                                             int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     slot = (int) blockIdx.y;
    const int     e    = topk_ids[slot];
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;

    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dg = dev_ue4m3_to_f32(tbg[256 + r]) * (is_fp4 ? 0.5f : 1.0f);
            const float du = dev_ue4m3_to_f32(tbu[256 + r]) * (is_fp4 ? 0.5f : 1.0f);
            const uint32_t * qg32 = (const uint32_t *) tbg;
            const uint32_t * qu32 = (const uint32_t *) tbu;
            const float * xb = x + bk * 32;
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const uint32_t qg = qg32[w * 16 + r];
                const uint32_t qu = qu32[w * 16 + r];
                const float4 xlo = ((const float4 *) (xb + w * 4))[0];
                const float4 xhi = ((const float4 *) (xb + 16 + w * 4))[0];
                if constexpr (is_fp4) {
                    const uint8_t g0 = qg & 0xFFu, g1 = (qg >> 8) & 0xFFu, g2 = (qg >> 16) & 0xFFu, g3 = (qg >> 24) & 0xFFu;
                    const uint8_t u0 = qu & 0xFFu, u1 = (qu >> 8) & 0xFFu, u2 = (qu >> 16) & 0xFFu, u3 = (qu >> 24) & 0xFFu;
                    sg += xlo.x * c_fp4_e2m1_x2[g0 & 15] + xlo.y * c_fp4_e2m1_x2[g1 & 15]
                        + xlo.z * c_fp4_e2m1_x2[g2 & 15] + xlo.w * c_fp4_e2m1_x2[g3 & 15]
                        + xhi.x * c_fp4_e2m1_x2[g0 >> 4] + xhi.y * c_fp4_e2m1_x2[g1 >> 4]
                        + xhi.z * c_fp4_e2m1_x2[g2 >> 4] + xhi.w * c_fp4_e2m1_x2[g3 >> 4];
                    su += xlo.x * c_fp4_e2m1_x2[u0 & 15] + xlo.y * c_fp4_e2m1_x2[u1 & 15]
                        + xlo.z * c_fp4_e2m1_x2[u2 & 15] + xlo.w * c_fp4_e2m1_x2[u3 & 15]
                        + xhi.x * c_fp4_e2m1_x2[u0 >> 4] + xhi.y * c_fp4_e2m1_x2[u1 >> 4]
                        + xhi.z * c_fp4_e2m1_x2[u2 >> 4] + xhi.w * c_fp4_e2m1_x2[u3 >> 4];
                } else {
                    const int2 vg = dev_rocmi4_unpack_nibbles(qg);
                    const int2 vu = dev_rocmi4_unpack_nibbles(qu);
                    sg += xlo.x * (float) (int8_t) (vg.x & 0xFF) + xlo.y * (float) (int8_t) ((vg.x >> 8) & 0xFF)
                        + xlo.z * (float) (int8_t) ((vg.x >> 16) & 0xFF) + xlo.w * (float) (int8_t) ((vg.x >> 24) & 0xFF)
                        + xhi.x * (float) (int8_t) (vg.y & 0xFF) + xhi.y * (float) (int8_t) ((vg.y >> 8) & 0xFF)
                        + xhi.z * (float) (int8_t) ((vg.y >> 16) & 0xFF) + xhi.w * (float) (int8_t) ((vg.y >> 24) & 0xFF);
                    su += xlo.x * (float) (int8_t) (vu.x & 0xFF) + xlo.y * (float) (int8_t) ((vu.x >> 8) & 0xFF)
                        + xlo.z * (float) (int8_t) ((vu.x >> 16) & 0xFF) + xlo.w * (float) (int8_t) ((vu.x >> 24) & 0xFF)
                        + xhi.x * (float) (int8_t) (vu.y & 0xFF) + xhi.y * (float) (int8_t) ((vu.y >> 8) & 0xFF)
                        + xhi.z * (float) (int8_t) ((vu.y >> 16) & 0xFF) + xhi.w * (float) (int8_t) ((vu.y >> 24) & 0xFF);
                }
            }
            acc_g += dg * sg;
            acc_u += du * su;
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) slot * M + row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

template <bool is_fp4>
__global__ void k_moe_t1_down_rocmi4_swiz(const uint8_t * __restrict__ W_down,
                                          const float * __restrict__ h_in,
                                          const int32_t * __restrict__ topk_ids,
                                          const float * __restrict__ topk_weights,
                                          const float * __restrict__ sc_down_arr,
                                          float sc_down_scalar,
                                          float * __restrict__ Y_out,
                                          int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile = blockIdx.x;
    const int     slot = (int) blockIdx.y;
    const int     e    = topk_ids[slot];
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;
    const float *   x_e  = h_in   + (int64_t) slot * K;

    __shared__ float s_acc[4][32];
    float acc = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * (is_fp4 ? 0.5f : 1.0f);
            const uint32_t * q32 = (const uint32_t *) tb;
            const float * xb = x_e + bk * 32;
            float bsum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const uint32_t q4 = q32[w * 16 + r];
                const float4 xlo = ((const float4 *) (xb + w * 4))[0];
                const float4 xhi = ((const float4 *) (xb + 16 + w * 4))[0];
                if constexpr (is_fp4) {
                    const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
                    bsum += xlo.x * c_fp4_e2m1_x2[b0 & 15] + xlo.y * c_fp4_e2m1_x2[b1 & 15]
                          + xlo.z * c_fp4_e2m1_x2[b2 & 15] + xlo.w * c_fp4_e2m1_x2[b3 & 15]
                          + xhi.x * c_fp4_e2m1_x2[b0 >> 4] + xhi.y * c_fp4_e2m1_x2[b1 >> 4]
                          + xhi.z * c_fp4_e2m1_x2[b2 >> 4] + xhi.w * c_fp4_e2m1_x2[b3 >> 4];
                } else {
                    const int2 v = dev_rocmi4_unpack_nibbles(q4);
                    bsum += xlo.x * (float) (int8_t) (v.x & 0xFF) + xlo.y * (float) (int8_t) ((v.x >> 8) & 0xFF)
                          + xlo.z * (float) (int8_t) ((v.x >> 16) & 0xFF) + xlo.w * (float) (int8_t) ((v.x >> 24) & 0xFF)
                          + xhi.x * (float) (int8_t) (v.y & 0xFF) + xhi.y * (float) (int8_t) ((v.y >> 8) & 0xFF)
                          + xhi.z * (float) (int8_t) ((v.y >> 16) & 0xFF) + xhi.w * (float) (int8_t) ((v.y >> 24) & 0xFF);
                }
            }
            acc += d * bsum;
        }
    }
    s_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
        const float val = ((s_acc[0][r] + s_acc[0][r + 16]) + (s_acc[1][r] + s_acc[1][r + 16]) +
                           (s_acc[2][r] + s_acc[2][r + 16]) + (s_acc[3][r] + s_acc[3][r + 16])) * scd * topk_weights[slot];
        atomicAdd(&Y_out[row], val);
    }
}

// -----------------------------------------------------------------------------
// 5c. RDNA4 Native v_dot4_i32_iu8 (sudot4) MoE Kernels:
//     - T=1 Zero-Host-Sync Fused Decode
//     - T=2..2048 One-Launch Grouped Prefill & Spec Verify (TN=4 Weight Reuse!)
// -----------------------------------------------------------------------------

template <uint32_t k_bits>
__global__ void k_moe_t1_gate_up_trellis_q8(const uint32_t * __restrict__ W_gate,
                                            const uint32_t * __restrict__ W_up,
                                            const int32_t * __restrict__ x_qs,
                                            const float * __restrict__ x_d,
                                            const int32_t * __restrict__ topk_ids,
                                            const float * __restrict__ sc_gate_arr,
                                            const float * __restrict__ sc_up_arr,
                                            float sc_gate_scalar, float sc_up_scalar,
                                            float * __restrict__ out_inter,
                                            int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile  = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    const uint32_t * wg_e = W_gate + (size_t) e * exp_u32_stride;
    const uint32_t * wu_e = W_up   + (size_t) e * exp_u32_stride;
    const int32_t *  xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *    xd_t = x_d    + (int64_t) tok * (K / 32);
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t blk_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
            const uint32_t * bg = wg_e + blk_off;
            const uint32_t * bu = wu_e + blk_off;
            const float dg = dev_fp16_bits_to_f32((uint16_t) (bg[0] & 0xFFFFu));
            const float du = dev_fp16_bits_to_f32((uint16_t) (bu[0] & 0xFFFFu));
            const int32_t * xq = xq_t + bk * 64 + half * 32;
            const float *   xd = xd_t + bk * 8  + half * 4;
            acc_g += dg * dev_trellis_dot128_q8_swiz<k_bits>(bg, xq, xd, half);
            acc_u += du * dev_trellis_dot128_q8_swiz<k_bits>(bu, xq, xd, half);
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) gslot * M + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// ZERO-ATOMIC 8-Warp MoE Down (1 warp per expert, ZERO hipMemsetAsync, ZERO atomicAdd!)
template <uint32_t k_bits>
__global__ void k_moe_t1_down_trellis_q8(const uint32_t * __restrict__ W_down,
                                         const int32_t * __restrict__ h_qs,
                                         const float * __restrict__ h_d,
                                         const int32_t * __restrict__ topk_ids,
                                         const float * __restrict__ topk_weights,
                                         const float * __restrict__ sc_down_arr,
                                         float sc_down_scalar,
                                         float * __restrict__ Y_out,
                                         int64_t M, int64_t K, int n_expert_used, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile  = blockIdx.x;
    const int     tok   = (int) blockIdx.z;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..7
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    float acc_tot = 0.0f;
    if (row < M) {
        for (int slot = warp; slot < n_expert_used; slot += 8) {
            const int gslot = tok * n_expert_used + slot;
            const int e     = topk_ids[gslot];
            const float ew  = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * topk_weights[gslot];
            const uint32_t * wd_e = W_down + (size_t) e * exp_u32_stride;
            const int32_t *  xq_e = h_qs   + (int64_t) gslot * (K / 4);
            const float *    xd_e = h_d    + (int64_t) gslot * (K / 32);
            float acc_e = 0.0f;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint32_t * blk = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
                const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
                acc_e += d * dev_trellis_dot128_q8_swiz<k_bits>(blk, xq_e + bk * 64 + half * 32, xd_e + bk * 8 + half * 4, half);
            }
            acc_tot += acc_e * ew;
        }
    }
    __shared__ float s_acc[8][32];
    s_acc[warp][lane] = acc_tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc[w][r] + s_acc[w][r + 16];
        Y_out[(int64_t) tok * M + row] = tot;
    }
}

// Fused MoE + Shared Expert Gate+Up+SiLU -> Direct Q8 Output (slot == n_expert_used is Shexp!)
template <bool routed_is_e8, bool shexp_is_e8>
__global__ void k_moe_shexp_gate_up_to_q8(const uint8_t * __restrict__ W_gate_exps,
                                          const uint8_t * __restrict__ W_up_exps,
                                          const uint8_t * __restrict__ W_gate_shexp,
                                          const uint8_t * __restrict__ W_up_shexp,
                                          const int32_t * __restrict__ x_qs,
                                          const float * __restrict__ x_d,
                                          const int32_t * __restrict__ topk_ids,
                                          const float * __restrict__ sc_gate_arr,
                                          const float * __restrict__ sc_up_arr,
                                          float sc_gate_scalar, float sc_up_scalar,
                                          float sc_gate_shexp, float sc_up_shexp,
                                          int32_t * __restrict__ out_qs,
                                          float * __restrict__ out_d,
                                          int64_t M_exp, int64_t M_sh, int64_t M_stride,
                                          int64_t K, int n_expert_used, size_t exp_byte_stride) {
    // Grid: (M_stride/32, n_expert_used + 1, n_tokens), Block: (32, 8)
    const int64_t n_blocks_k = K / 32;
    const int64_t blk_m = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const bool    is_sh = (slot == n_expert_used);
    const int64_t M_cur = is_sh ? M_sh : M_exp;
    if (blk_m * 32 >= M_cur) return;

    const int     tslot = tok * n_expert_used + slot;
    const int     hslot = tok * (n_expert_used + 1) + slot;
    const int     e     = is_sh ? 0 : topk_ids[tslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     ti    = warp >> 2;
    const int     kw    = warp & 3;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t tile  = blk_m * 2 + ti;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = is_sh ? W_gate_shexp : (W_gate_exps + (size_t) e * exp_byte_stride);
    const uint8_t * wu_e = is_sh ? W_up_shexp   : (W_up_exps   + (size_t) e * exp_byte_stride);
    const int32_t * xq_t = x_qs + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d  + (int64_t) tok * (K / 32);

    const bool use_e8 = is_sh ? shexp_is_e8 : routed_is_e8;
    float acc_g = 0.0f, acc_u = 0.0f;
    if (use_e8) {
        const int sh0 = half * 16;
        const int sh1 = half * 16 + 8;
        for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
            if (row < M_cur) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
                const uint8_t * tbg = wg_e + tb_off;
                const uint8_t * tbu = wu_e + tb_off;
                const float dx = xd_t[bk];
                const float dg = dev_ue4m3_to_f32(tbg[128 + r]) * dx;
                const float du = dev_ue4m3_to_f32(tbu[128 + r]) * dx;
                const uint32_t sg = ((const uint32_t *) tbg)[r], ig_w = ((const uint32_t *) (tbg + 64))[r];
                const uint32_t su = ((const uint32_t *) tbu)[r], iu_w = ((const uint32_t *) (tbu + 64))[r];
                const int2 vg0 = dev_rocme8_unpack8((uint8_t) ((sg >> sh0) & 0xFFu), (uint8_t) ((ig_w >> sh0) & 0xFFu));
                const int2 vg1 = dev_rocme8_unpack8((uint8_t) ((sg >> sh1) & 0xFFu), (uint8_t) ((ig_w >> sh1) & 0xFFu));
                const int2 vu0 = dev_rocme8_unpack8((uint8_t) ((su >> sh0) & 0xFFu), (uint8_t) ((iu_w >> sh0) & 0xFFu));
                const int2 vu1 = dev_rocme8_unpack8((uint8_t) ((su >> sh1) & 0xFFu), (uint8_t) ((iu_w >> sh1) & 0xFFu));
                const int32_t * xq = xq_t + bk * 8 + half * 4;
                const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
                int ig = dev_sdot4(vg0.x, x0, 0); ig = dev_sdot4(vg0.y, x1, ig);
                ig     = dev_sdot4(vg1.x, x2, ig); ig = dev_sdot4(vg1.y, x3, ig);
                int iu = dev_sdot4(vu0.x, x0, 0); iu = dev_sdot4(vu0.y, x1, iu);
                iu     = dev_sdot4(vu1.x, x2, iu); iu = dev_sdot4(vu1.y, x3, iu);
                acc_g += dg * (float) ig;
                acc_u += du * (float) iu;
            }
        }
    } else {
        for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
            if (row < M_cur) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const uint8_t * tbg = wg_e + tb_off;
                const uint8_t * tbu = wu_e + tb_off;
                const float dx = xd_t[bk];
                const float dg = dev_ue4m3_to_f32(tbg[256 + r]) * dx;
                const float du = dev_ue4m3_to_f32(tbu[256 + r]) * dx;
                const uint32_t * qg32 = (const uint32_t *) tbg;
                const uint32_t * qu32 = (const uint32_t *) tbu;
                const int32_t * xq = xq_t + bk * 8;
                int ig = 0, iu = 0;
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 vg = dev_rocmi4_unpack_nibbles(qg32[w * 16 + r]);
                    const int2 vu = dev_rocmi4_unpack_nibbles(qu32[w * 16 + r]);
                    const int32_t xlo = xq[w], xhi = xq[w + 4];
                    ig = dev_sdot4(vg.x, xlo, ig); ig = dev_sdot4(vg.y, xhi, ig);
                    iu = dev_sdot4(vu.x, xlo, iu); iu = dev_sdot4(vu.y, xhi, iu);
                }
                acc_g += dg * (float) ig;
                acc_u += du * (float) iu;
            }
        }
    }
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
        const int wb = (lane >> 4) * 4;
        const int rl = lane & 15;
        const float e8_mul = use_e8 ? ROCME8_SCALE_SHIFT : 1.0f;
        const float scg = (is_sh ? sc_gate_shexp : (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar)) * e8_mul;
        const float scu = (is_sh ? sc_up_shexp   : (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar))   * e8_mul;
        const float gv = ((s_g[wb+0][rl] + s_g[wb+0][rl+16]) + (s_g[wb+1][rl] + s_g[wb+1][rl+16]) +
                          (s_g[wb+2][rl] + s_g[wb+2][rl+16]) + (s_g[wb+3][rl] + s_g[wb+3][rl+16])) * scg;
        const float uv = ((s_u[wb+0][rl] + s_u[wb+0][rl+16]) + (s_u[wb+1][rl] + s_u[wb+1][rl+16]) +
                          (s_u[wb+2][rl] + s_u[wb+2][rl+16]) + (s_u[wb+3][rl] + s_u[wb+3][rl+16])) * scu;
        const float val = (gv / (1.0f + __expf(-gv))) * uv;
        const int64_t qblk = (int64_t) hslot * (M_stride / 32) + blk_m;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + qblk * 8, out_d + qblk);
    }
}

// ZERO-ATOMIC Single-Wave MoE + Shared Expert Down (warps 0..N_WARPS-2 = routed experts, warp N_WARPS-1 = shared expert!)
// N_WARPS=9 for K<=8, N_WARPS=11 for K=10 (Qwen3.8 executes all 10 experts + shexp in 1 parallel wave!), N_WARPS=16 for K>10!
// Supports asymmetric TP (K_exp != K_sh) and mixed Q4_0_ROCMI4 / Q2_0_ROCME8 across all AMD architectures!
template <bool routed_is_e8, bool shexp_is_e8, int N_WARPS = 9>
__global__ void k_moe_shexp_down_q8(const uint8_t * __restrict__ W_down_exps,
                                    const uint8_t * __restrict__ W_down_shexp,
                                    const int32_t * __restrict__ h_qs,
                                    const float * __restrict__ h_d,
                                    const int32_t * __restrict__ topk_ids,
                                    const float * __restrict__ topk_weights,
                                    const float * __restrict__ shexp_gate,
                                    const float * __restrict__ sc_down_arr,
                                    float sc_down_scalar, float sc_down_shexp,
                                    float * __restrict__ Y_out,
                                    int64_t M, int64_t K_exp, int64_t K_sh, int64_t K_stride,
                                    int n_expert_used, size_t exp_byte_stride) {
    // Grid: (M/16, 1, n_tokens), Block: (32, N_WARPS)
    constexpr int R_WARPS = N_WARPS - 1;
    const int64_t n_blocks_k_exp = K_exp / 32;
    const int64_t n_blocks_k_sh  = K_sh  / 32;
    const int64_t q_stride       = K_stride / 4;
    const int64_t d_stride       = K_stride / 32;
    const int64_t tile  = blockIdx.x;
    const int     tok   = (int) blockIdx.z;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..N_WARPS-1
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    auto dot_expert_i4 = [&](const uint8_t * wd, const int32_t * xq_e, const float * xd_e, int64_t nbk) -> float {
        float acc_e = 0.0f;
        for (int64_t bk = 0; bk < nbk; ++bk) {
            const uint8_t * tb = wd + ((size_t) tile * (size_t) nbk + (size_t) bk) * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]) * xd_e[bk];
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq = xq_e + bk * 8;
            int isum = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                isum = dev_sdot4(v.x, xq[w], isum); isum = dev_sdot4(v.y, xq[w + 4], isum);
            }
            acc_e += d * (float) isum;
        }
        return acc_e;
    };
    auto dot_expert_e8 = [&](const uint8_t * wd, const int32_t * xq_e, const float * xd_e, int64_t nbk) -> float {
        const int sh0 = half * 16;
        const int sh1 = half * 16 + 8;
        float acc_e = 0.0f;
        for (int64_t bk = 0; bk < nbk; ++bk) {
            const uint8_t * tb = wd + ((size_t) tile * (size_t) nbk + (size_t) bk) * (16 * 9);
            const float d = dev_ue4m3_to_f32(tb[128 + r]) * xd_e[bk];
            const uint32_t sv = ((const uint32_t *) tb)[r], iv = ((const uint32_t *) (tb + 64))[r];
            const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
            const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
            const int32_t * xq = xq_e + bk * 8 + half * 4;
            int isum = dev_sdot4(v0.x, xq[0], 0); isum = dev_sdot4(v0.y, xq[1], isum);
            isum     = dev_sdot4(v1.x, xq[2], isum); isum = dev_sdot4(v1.y, xq[3], isum);
            acc_e += d * (float) isum;
        }
        return acc_e;
    };

    float acc_tot = 0.0f;
    if (row < M) {
        if (warp < R_WARPS) {
            constexpr float r_mul = routed_is_e8 ? ROCME8_SCALE_SHIFT : 1.0f;
            for (int slot = warp; slot < n_expert_used; slot += R_WARPS) {
                const int tslot = tok * n_expert_used + slot;
                const int hslot = tok * (n_expert_used + 1) + slot;
                const int e     = topk_ids[tslot];
                const float ew  = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * r_mul * topk_weights[tslot];
                const uint8_t * wd_e = W_down_exps + (size_t) e * exp_byte_stride;
                const int32_t * xq_e = h_qs + (int64_t) hslot * q_stride;
                const float *   xd_e = h_d  + (int64_t) hslot * d_stride;
                const float acc_e = routed_is_e8 ? dot_expert_e8(wd_e, xq_e, xd_e, n_blocks_k_exp)
                                                 : dot_expert_i4(wd_e, xq_e, xd_e, n_blocks_k_exp);
                acc_tot += acc_e * ew;
            }
        } else {
            constexpr float s_mul = shexp_is_e8 ? ROCME8_SCALE_SHIFT : 1.0f;
            const int hslot = tok * (n_expert_used + 1) + n_expert_used;
            const float ew  = sc_down_shexp * s_mul * (shexp_gate ? shexp_gate[tok] : 1.0f);
            const int32_t * xq_e = h_qs + (int64_t) hslot * q_stride;
            const float *   xd_e = h_d  + (int64_t) hslot * d_stride;
            const float acc_e = shexp_is_e8 ? dot_expert_e8(W_down_shexp, xq_e, xd_e, n_blocks_k_sh)
                                            : dot_expert_i4(W_down_shexp, xq_e, xd_e, n_blocks_k_sh);
            acc_tot = acc_e * ew;
        }
    }
    __shared__ float s_acc[N_WARPS][32];
    s_acc[warp][lane] = acc_tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_acc[w][r] + s_acc[w][r + 16];
        Y_out[(int64_t) tok * M + row] = tot;
    }
}

// =============================================================================
// Zero-Sync GPU-Side Expert Deduplication + Multi-Token MoE+Shexp Verify (T=2..16)
// Eliminates redundant Shared Expert reads (Tx -> 1x!) AND duplicate Routed Expert
// weight reads across speculative verification tokens! 100% HIP-Graph capturable.
// =============================================================================
__global__ void k_moe_dedup_t16(const int32_t * __restrict__ topk_ids,
                                int n_tokens, int n_experts, int n_expert_used,
                                int32_t * __restrict__ uniq_eids,
                                uint32_t * __restrict__ uniq_tmask,
                                uint8_t * __restrict__ uniq_slots,
                                int32_t * __restrict__ d_n_uniq) {
    // Grid: (1), Block: (256). Preconditions: n_tokens <= 16, n_experts <= 1024, n_tokens * n_expert_used <= 256.
    __shared__ int16_t  s_e2u[1024];
    __shared__ int32_t  s_in_e[256];
    __shared__ int32_t  s_eids[256];
    __shared__ uint32_t s_tmask[256];
    alignas(4) __shared__ uint8_t s_slots[256 * 16];
    __shared__ int32_t  s_nu;

    const int tid = (int) threadIdx.x;
    const int n_entries = n_tokens * n_expert_used;
    for (int i = tid; i < n_experts; i += 256) s_e2u[i] = -1;
    if (tid < n_entries) s_in_e[tid] = topk_ids[tid];
    __syncthreads();

    if (tid == 0) {
        int nu = 0;
        for (int idx = 0; idx < n_entries; ++idx) {
            const int e = s_in_e[idx];
            if (e < 0 || e >= n_experts) continue;
            int u = (int) s_e2u[e];
            if (u < 0) {
                u = nu++;
                s_e2u[e]   = (int16_t) u;
                s_eids[u]  = e;
                s_tmask[u] = 0u;
            }
            const int tok  = idx / n_expert_used;
            const int slot = idx - tok * n_expert_used;
            s_tmask[u] |= (1u << tok);
            s_slots[u * 16 + tok] = (uint8_t) slot;
        }
        s_nu = nu;
        d_n_uniq[0] = nu;
    }
    __syncthreads();

    const int nu = s_nu;
    if (tid < nu) {
        uniq_eids[tid]  = s_eids[tid];
        uniq_tmask[tid] = s_tmask[tid];
        const uint32_t * src4 = (const uint32_t *) (s_slots + tid * 16);
        uint32_t *       dst4 = (uint32_t *) (uniq_slots + tid * 16);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
        dst4[2] = src4[2];
        dst4[3] = src4[3];
    }
}

template <bool routed_is_e8, bool shexp_is_e8, int MAX_T>
__global__ void k_moe_dedup_gate_up_to_q8(const uint8_t * __restrict__ W_gate_exps,
                                          const uint8_t * __restrict__ W_up_exps,
                                          const uint8_t * __restrict__ W_gate_shexp,
                                          const uint8_t * __restrict__ W_up_shexp,
                                          const int32_t * __restrict__ x_qs,
                                          const float * __restrict__ x_d,
                                          const int32_t * __restrict__ uniq_eids,
                                          const uint32_t * __restrict__ uniq_tmask,
                                          const uint8_t * __restrict__ uniq_slots,
                                          const int32_t * __restrict__ d_n_uniq,
                                          const float * __restrict__ sc_gate_arr,
                                          const float * __restrict__ sc_up_arr,
                                          float sc_gate_scalar, float sc_up_scalar,
                                          float sc_gate_shexp, float sc_up_shexp,
                                          int32_t * __restrict__ out_qs,
                                          float * __restrict__ out_d,
                                          int64_t M_exp, int64_t M_sh, int64_t M_stride,
                                          int64_t K, int n_tokens, int n_expert_used, size_t exp_byte_stride) {
    // Grid: (M_stride/32, n_entries + 1), Block: (32, 8). u==0 is Shared Expert; u=1..n_uniq are unique routed experts!
    const int u = (int) blockIdx.y;
    const bool is_sh = (u == 0);
    if (!is_sh) {
        const int nu = d_n_uniq[0];
        if (u > nu) return;
    }
    const int64_t blk_m = blockIdx.x;
    const int64_t M_cur = is_sh ? M_sh : M_exp;
    if (blk_m * 32 >= M_cur) return;

    const int e = is_sh ? 0 : uniq_eids[u - 1];
    const uint32_t tmask = is_sh ? ((1u << n_tokens) - 1u) : uniq_tmask[u - 1];
    int act_tok[MAX_T];
    int n_act = 0;
    {
        uint32_t m = tmask;
        while (m && n_act < MAX_T) {
            const int t = __ffs(m) - 1;
            act_tok[n_act++] = t;
            m &= (m - 1u);
        }
    }
    if (n_act == 0) return;

    const int64_t n_blocks_k = K / 32;
    const int64_t xq_stride  = K / 4;
    const int64_t xd_stride  = K / 32;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int ti   = warp >> 2;
    const int kw   = warp & 3;
    const int r    = lane & 15;
    const int half = lane >> 4;
    const int64_t tile = blk_m * 2 + ti;
    const int64_t row  = tile * 16 + r;

    const uint8_t * wg_e = is_sh ? W_gate_shexp : (W_gate_exps + (size_t) e * exp_byte_stride);
    const uint8_t * wu_e = is_sh ? W_up_shexp   : (W_up_exps   + (size_t) e * exp_byte_stride);
    const bool use_e8 = is_sh ? shexp_is_e8 : routed_is_e8;

    float acc_g[MAX_T];
    float acc_u[MAX_T];
#pragma unroll
    for (int a = 0; a < MAX_T; ++a) { acc_g[a] = 0.0f; acc_u[a] = 0.0f; }

    if (row < M_cur) {
        if (use_e8) {
            const int sh0 = half * 16;
            const int sh1 = half * 16 + 8;
            for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
                const uint8_t * tbg = wg_e + tb_off;
                const uint8_t * tbu = wu_e + tb_off;
                const float wdg = dev_ue4m3_to_f32(tbg[128 + r]);
                const float wdu = dev_ue4m3_to_f32(tbu[128 + r]);
                const uint32_t sg = ((const uint32_t *) tbg)[r], ig_w = ((const uint32_t *) (tbg + 64))[r];
                const uint32_t su = ((const uint32_t *) tbu)[r], iu_w = ((const uint32_t *) (tbu + 64))[r];
                const int2 vg0 = dev_rocme8_unpack8((uint8_t) ((sg >> sh0) & 0xFFu), (uint8_t) ((ig_w >> sh0) & 0xFFu));
                const int2 vg1 = dev_rocme8_unpack8((uint8_t) ((sg >> sh1) & 0xFFu), (uint8_t) ((ig_w >> sh1) & 0xFFu));
                const int2 vu0 = dev_rocme8_unpack8((uint8_t) ((su >> sh0) & 0xFFu), (uint8_t) ((iu_w >> sh0) & 0xFFu));
                const int2 vu1 = dev_rocme8_unpack8((uint8_t) ((su >> sh1) & 0xFFu), (uint8_t) ((iu_w >> sh1) & 0xFFu));
                for (int a = 0; a < n_act; ++a) {
                    const int tok = act_tok[a];
                    const float dx = x_d[(int64_t) tok * xd_stride + bk];
                    const int32_t * xq = x_qs + (int64_t) tok * xq_stride + bk * 8 + half * 4;
                    const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
                    int ig = dev_sdot4(vg0.x, x0, 0); ig = dev_sdot4(vg0.y, x1, ig);
                    ig     = dev_sdot4(vg1.x, x2, ig); ig = dev_sdot4(vg1.y, x3, ig);
                    int iu = dev_sdot4(vu0.x, x0, 0); iu = dev_sdot4(vu0.y, x1, iu);
                    iu     = dev_sdot4(vu1.x, x2, iu); iu = dev_sdot4(vu1.y, x3, iu);
                    acc_g[a] += (wdg * dx) * (float) ig;
                    acc_u[a] += (wdu * dx) * (float) iu;
                }
            }
        } else {
            for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const uint8_t * tbg = wg_e + tb_off;
                const uint8_t * tbu = wu_e + tb_off;
                const float wdg = dev_ue4m3_to_f32(tbg[256 + r]);
                const float wdu = dev_ue4m3_to_f32(tbu[256 + r]);
                const uint32_t * qg32 = (const uint32_t *) tbg;
                const uint32_t * qu32 = (const uint32_t *) tbu;
                const int w0 = half * 2;
                const int w1 = w0 + 1;
                const int2 vg0 = dev_rocmi4_unpack_nibbles(qg32[w0 * 16 + r]);
                const int2 vg1 = dev_rocmi4_unpack_nibbles(qg32[w1 * 16 + r]);
                const int2 vu0 = dev_rocmi4_unpack_nibbles(qu32[w0 * 16 + r]);
                const int2 vu1 = dev_rocmi4_unpack_nibbles(qu32[w1 * 16 + r]);
                for (int a = 0; a < n_act; ++a) {
                    const int tok = act_tok[a];
                    const float dx = x_d[(int64_t) tok * xd_stride + bk];
                    const int32_t * xq = x_qs + (int64_t) tok * xq_stride + bk * 8;
                    const int32_t xl0 = xq[w0], xh0 = xq[w0 + 4];
                    const int32_t xl1 = xq[w1], xh1 = xq[w1 + 4];
                    int ig = dev_sdot4(vg0.x, xl0, 0); ig = dev_sdot4(vg0.y, xh0, ig);
                    ig     = dev_sdot4(vg1.x, xl1, ig); ig = dev_sdot4(vg1.y, xh1, ig);
                    int iu = dev_sdot4(vu0.x, xl0, 0); iu = dev_sdot4(vu0.y, xh0, iu);
                    iu     = dev_sdot4(vu1.x, xl1, iu); iu = dev_sdot4(vu1.y, xh1, iu);
                    acc_g[a] += (wdg * dx) * (float) ig;
                    acc_u[a] += (wdu * dx) * (float) iu;
                }
            }
        }
    }

    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    const float e8_mul = use_e8 ? ROCME8_SCALE_SHIFT : 1.0f;
    const float scg = (is_sh ? sc_gate_shexp : (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar)) * e8_mul;
    const float scu = (is_sh ? sc_up_shexp   : (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar))   * e8_mul;
    const int wb = (lane >> 4) * 4;
    const int rl = lane & 15;

    for (int a = 0; a < n_act; ++a) {
        s_g[warp][lane] = acc_g[a];
        s_u[warp][lane] = acc_u[a];
        __syncthreads();
        if (warp == 0) {
            const float gv = ((s_g[wb+0][rl] + s_g[wb+0][rl+16]) + (s_g[wb+1][rl] + s_g[wb+1][rl+16]) +
                              (s_g[wb+2][rl] + s_g[wb+2][rl+16]) + (s_g[wb+3][rl] + s_g[wb+3][rl+16])) * scg;
            const float uv = ((s_u[wb+0][rl] + s_u[wb+0][rl+16]) + (s_u[wb+1][rl] + s_u[wb+1][rl+16]) +
                              (s_u[wb+2][rl] + s_u[wb+2][rl+16]) + (s_u[wb+3][rl] + s_u[wb+3][rl+16])) * scu;
            const float val = (gv / (1.0f + __expf(-gv))) * uv;
            const int tok   = act_tok[a];
            const int slot  = is_sh ? n_expert_used : (int) uniq_slots[(u - 1) * 16 + tok];
            const int hslot = tok * (n_expert_used + 1) + slot;
            const int64_t qblk = (int64_t) hslot * (M_stride / 32) + blk_m;
            dev_warp_quant_f32_to_q8(val, lane, out_qs + qblk * 8, out_d + qblk);
        }
        __syncthreads();
    }
}

// Fused MoE Gate+Up+SiLU -> Direct Q8 Output (eliminates moe_inter_gate DRAM + k_quantize_f32_to_q8!)
__global__ void k_moe_t1_gate_up_rocmi4_to_q8(const uint8_t * __restrict__ W_gate,
                                              const uint8_t * __restrict__ W_up,
                                              const int32_t * __restrict__ x_qs,
                                              const float * __restrict__ x_d,
                                              const int32_t * __restrict__ topk_ids,
                                              const float * __restrict__ sc_gate_arr,
                                              const float * __restrict__ sc_up_arr,
                                              float sc_gate_scalar, float sc_up_scalar,
                                              int32_t * __restrict__ out_qs,
                                              float * __restrict__ out_d,
                                              int64_t M, int64_t K, size_t exp_byte_stride) {
    // Grid: (M/32, n_expert_used, n_tokens), Block: (32, 8)
    // Warps 0..3 -> tile0 = 2*blockIdx.x (rows 0..15), Warps 4..7 -> tile1 = 2*blockIdx.x+1 (rows 16..31)
    const int64_t n_blocks_k = K / 32;
    const int64_t blk_m = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..7
    const int     ti    = warp >> 2;   // 0 or 1
    const int     kw    = warp & 3;    // 0..3
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t tile  = blk_m * 2 + ti;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const float dg = dev_ue4m3_to_f32(tbg[256 + r]) * dx;
            const float du = dev_ue4m3_to_f32(tbu[256 + r]) * dx;
            const uint32_t * qg32 = (const uint32_t *) tbg;
            const uint32_t * qu32 = (const uint32_t *) tbu;
            const int32_t * xq = xq_t + bk * 8;
            int ig = 0, iu = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 vg = dev_rocmi4_unpack_nibbles(qg32[w * 16 + r]);
                const int2 vu = dev_rocmi4_unpack_nibbles(qu32[w * 16 + r]);
                const int32_t xlo = xq[w];
                const int32_t xhi = xq[w + 4];
                ig = dev_sdot4(vg.x, xlo, ig); ig = dev_sdot4(vg.y, xhi, ig);
                iu = dev_sdot4(vu.x, xlo, iu); iu = dev_sdot4(vu.y, xhi, iu);
            }
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
        const int wb = (lane >> 4) * 4;
        const int rl = lane & 15;
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[wb+0][rl] + s_g[wb+0][rl+16]) + (s_g[wb+1][rl] + s_g[wb+1][rl+16]) +
                          (s_g[wb+2][rl] + s_g[wb+2][rl+16]) + (s_g[wb+3][rl] + s_g[wb+3][rl+16])) * scg;
        const float uv = ((s_u[wb+0][rl] + s_u[wb+0][rl+16]) + (s_u[wb+1][rl] + s_u[wb+1][rl+16]) +
                          (s_u[wb+2][rl] + s_u[wb+2][rl+16]) + (s_u[wb+3][rl] + s_u[wb+3][rl+16])) * scu;
        const float val = (gv / (1.0f + __expf(-gv))) * uv;
        const int64_t qblk = (int64_t) gslot * (M / 32) + blk_m;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + qblk * 8, out_d + qblk);
    }
}

__global__ void k_moe_t1_gate_up_rocmi4_q8(const uint8_t * __restrict__ W_gate,
                                           const uint8_t * __restrict__ W_up,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           const int32_t * __restrict__ topk_ids,
                                           const float * __restrict__ sc_gate_arr,
                                           const float * __restrict__ sc_up_arr,
                                           float sc_gate_scalar, float sc_up_scalar,
                                           float * __restrict__ out_inter,
                                           int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const float dg = dev_ue4m3_to_f32(tbg[256 + r]) * dx;
            const float du = dev_ue4m3_to_f32(tbu[256 + r]) * dx;
            const uint32_t * qg32 = (const uint32_t *) tbg;
            const uint32_t * qu32 = (const uint32_t *) tbu;
            const int32_t * xq = xq_t + bk * 8;
            int ig = 0, iu = 0;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 vg = dev_rocmi4_unpack_nibbles(qg32[w * 16 + r]);
                const int2 vu = dev_rocmi4_unpack_nibbles(qu32[w * 16 + r]);
                const int32_t xlo = xq[w];
                const int32_t xhi = xq[w + 4];
                ig = dev_sdot4(vg.x, xlo, ig); ig = dev_sdot4(vg.y, xhi, ig);
                iu = dev_sdot4(vu.x, xlo, iu); iu = dev_sdot4(vu.y, xhi, iu);
            }
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) gslot * M + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// ZERO-ATOMIC 8-Warp Q4_0_ROCMI4 MoE Down (1 warp per expert, ZERO hipMemsetAsync, ZERO atomicAdd!)
__global__ void k_moe_t1_down_rocmi4_q8(const uint8_t * __restrict__ W_down,
                                        const int32_t * __restrict__ h_qs,
                                        const float * __restrict__ h_d,
                                        const int32_t * __restrict__ topk_ids,
                                        const float * __restrict__ topk_weights,
                                        const float * __restrict__ sc_down_arr,
                                        float sc_down_scalar,
                                        float * __restrict__ Y_out,
                                        int64_t M, int64_t K, int n_expert_used, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     tok   = (int) blockIdx.z;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..7
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    float acc_tot = 0.0f;
    if (row < M) {
        for (int slot = warp; slot < n_expert_used; slot += 8) {
            const int gslot = tok * n_expert_used + slot;
            const int e     = topk_ids[gslot];
            const float ew  = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * topk_weights[gslot];
            const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;
            const int32_t * xq_e = h_qs   + (int64_t) gslot * (K / 4);
            const float *   xd_e = h_d    + (int64_t) gslot * (K / 32);
            float acc_e = 0.0f;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t * tb = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const float d = dev_ue4m3_to_f32(tb[256 + r]) * xd_e[bk];
                const uint32_t * q32 = (const uint32_t *) tb;
                const int32_t * xq = xq_e + bk * 8;
                int isum = 0;
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                    isum = dev_sdot4(v.x, xq[w],     isum);
                    isum = dev_sdot4(v.y, xq[w + 4], isum);
                }
                acc_e += d * (float) isum;
            }
            acc_tot += acc_e * ew;
        }
    }
    __shared__ float s_acc[8][32];
    s_acc[warp][lane] = acc_tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc[w][r] + s_acc[w][r + 16];
        Y_out[(int64_t) tok * M + row] = tot;
    }
}

// Fused MoE Gate+Up+SiLU -> Direct Q8 Output for Q2_0_ROCME8 (ZERO intermediate F32 DRAM!)
__global__ void k_moe_t1_gate_up_rocme8_to_q8(const uint8_t * __restrict__ W_gate,
                                              const uint8_t * __restrict__ W_up,
                                              const int32_t * __restrict__ x_qs,
                                              const float * __restrict__ x_d,
                                              const int32_t * __restrict__ topk_ids,
                                              const float * __restrict__ sc_gate_arr,
                                              const float * __restrict__ sc_up_arr,
                                              float sc_gate_scalar, float sc_up_scalar,
                                              int32_t * __restrict__ out_qs,
                                              float * __restrict__ out_d,
                                              int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t blk_m = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     ti    = warp >> 2;
    const int     kw    = warp & 3;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int     sh0   = half * 16;
    const int     sh1   = half * 16 + 8;
    const int64_t tile  = blk_m * 2 + ti;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const float dg = dev_ue4m3_to_f32(tbg[128 + r]) * dx;
            const float du = dev_ue4m3_to_f32(tbu[128 + r]) * dx;
            const uint32_t sg = ((const uint32_t *) tbg)[r], ig_w = ((const uint32_t *) (tbg + 64))[r];
            const uint32_t su = ((const uint32_t *) tbu)[r], iu_w = ((const uint32_t *) (tbu + 64))[r];
            const int2 vg0 = dev_rocme8_unpack8((uint8_t) ((sg >> sh0) & 0xFFu), (uint8_t) ((ig_w >> sh0) & 0xFFu));
            const int2 vg1 = dev_rocme8_unpack8((uint8_t) ((sg >> sh1) & 0xFFu), (uint8_t) ((ig_w >> sh1) & 0xFFu));
            const int2 vu0 = dev_rocme8_unpack8((uint8_t) ((su >> sh0) & 0xFFu), (uint8_t) ((iu_w >> sh0) & 0xFFu));
            const int2 vu1 = dev_rocme8_unpack8((uint8_t) ((su >> sh1) & 0xFFu), (uint8_t) ((iu_w >> sh1) & 0xFFu));
            const int32_t * xq = xq_t + bk * 8 + half * 4;
            const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int ig = dev_sdot4(vg0.x, x0, 0); ig = dev_sdot4(vg0.y, x1, ig);
            ig     = dev_sdot4(vg1.x, x2, ig); ig = dev_sdot4(vg1.y, x3, ig);
            int iu = dev_sdot4(vu0.x, x0, 0); iu = dev_sdot4(vu0.y, x1, iu);
            iu     = dev_sdot4(vu1.x, x2, iu); iu = dev_sdot4(vu1.y, x3, iu);
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
        const int wb = (lane >> 4) * 4;
        const int rl = lane & 15;
        const float scg = (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar) * ROCME8_SCALE_SHIFT;
        const float scu = (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar)   * ROCME8_SCALE_SHIFT;
        const float gv = ((s_g[wb+0][rl] + s_g[wb+0][rl+16]) + (s_g[wb+1][rl] + s_g[wb+1][rl+16]) +
                          (s_g[wb+2][rl] + s_g[wb+2][rl+16]) + (s_g[wb+3][rl] + s_g[wb+3][rl+16])) * scg;
        const float uv = ((s_u[wb+0][rl] + s_u[wb+0][rl+16]) + (s_u[wb+1][rl] + s_u[wb+1][rl+16]) +
                          (s_u[wb+2][rl] + s_u[wb+2][rl+16]) + (s_u[wb+3][rl] + s_u[wb+3][rl+16])) * scu;
        const float val = (gv / (1.0f + __expf(-gv))) * uv;
        const int64_t qblk = (int64_t) gslot * (M / 32) + blk_m;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + qblk * 8, out_d + qblk);
    }
}

__global__ void k_moe_t1_gate_up_rocme8_q8(const uint8_t * __restrict__ W_gate,
                                           const uint8_t * __restrict__ W_up,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           const int32_t * __restrict__ topk_ids,
                                           const float * __restrict__ sc_gate_arr,
                                           const float * __restrict__ sc_up_arr,
                                           float sc_gate_scalar, float sc_up_scalar,
                                           float * __restrict__ out_inter,
                                           int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int     sh0   = half * 16;
    const int     sh1   = half * 16 + 8;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const float dg = dev_ue4m3_to_f32(tbg[128 + r]) * dx;
            const float du = dev_ue4m3_to_f32(tbu[128 + r]) * dx;
            const uint32_t sg = ((const uint32_t *) tbg)[r], ig_w = ((const uint32_t *) (tbg + 64))[r];
            const uint32_t su = ((const uint32_t *) tbu)[r], iu_w = ((const uint32_t *) (tbu + 64))[r];
            const int2 vg0 = dev_rocme8_unpack8((uint8_t) ((sg >> sh0) & 0xFFu), (uint8_t) ((ig_w >> sh0) & 0xFFu));
            const int2 vg1 = dev_rocme8_unpack8((uint8_t) ((sg >> sh1) & 0xFFu), (uint8_t) ((ig_w >> sh1) & 0xFFu));
            const int2 vu0 = dev_rocme8_unpack8((uint8_t) ((su >> sh0) & 0xFFu), (uint8_t) ((iu_w >> sh0) & 0xFFu));
            const int2 vu1 = dev_rocme8_unpack8((uint8_t) ((su >> sh1) & 0xFFu), (uint8_t) ((iu_w >> sh1) & 0xFFu));
            const int32_t * xq = xq_t + bk * 8 + half * 4;
            const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int ig = dev_sdot4(vg0.x, x0, 0); ig = dev_sdot4(vg0.y, x1, ig);
            ig     = dev_sdot4(vg1.x, x2, ig); ig = dev_sdot4(vg1.y, x3, ig);
            int iu = dev_sdot4(vu0.x, x0, 0); iu = dev_sdot4(vu0.y, x1, iu);
            iu     = dev_sdot4(vu1.x, x2, iu); iu = dev_sdot4(vu1.y, x3, iu);
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar) * ROCME8_SCALE_SHIFT;
        const float scu = (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar)   * ROCME8_SCALE_SHIFT;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) gslot * M + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

__global__ void k_moe_t1_down_rocme8_q8(const uint8_t * __restrict__ W_down,
                                        const int32_t * __restrict__ h_qs,
                                        const float * __restrict__ h_d,
                                        const int32_t * __restrict__ topk_ids,
                                        const float * __restrict__ topk_weights,
                                        const float * __restrict__ sc_down_arr,
                                        float sc_down_scalar,
                                        float * __restrict__ Y_out,
                                        int64_t M, int64_t K, int n_expert_used, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     tok   = (int) blockIdx.z;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int     sh0   = half * 16;
    const int     sh1   = half * 16 + 8;
    const int64_t row   = tile * 16 + r;

    float acc_tot = 0.0f;
    if (row < M) {
        for (int slot = warp; slot < n_expert_used; slot += 8) {
            const int gslot = tok * n_expert_used + slot;
            const int e     = topk_ids[gslot];
            const float ew  = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * ROCME8_SCALE_SHIFT * topk_weights[gslot];
            const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;
            const int32_t * xq_e = h_qs   + (int64_t) gslot * (K / 4);
            const float *   xd_e = h_d    + (int64_t) gslot * (K / 32);
            float acc_e = 0.0f;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t * tb = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
                const uint32_t sv  = ((const uint32_t *) tb)[r];
                const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
                const float d      = dev_ue4m3_to_f32(tb[128 + r]) * xd_e[bk];
                const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
                const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
                const int32_t * xq = xq_e + bk * 8 + half * 4;
                int isum = dev_sdot4(v0.x, xq[0], 0);
                isum     = dev_sdot4(v0.y, xq[1], isum);
                isum     = dev_sdot4(v1.x, xq[2], isum);
                isum     = dev_sdot4(v1.y, xq[3], isum);
                acc_e += d * (float) isum;
            }
            acc_tot += acc_e * ew;
        }
    }
    __shared__ float s_acc[8][32];
    s_acc[warp][lane] = acc_tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc[w][r] + s_acc[w][r + 16];
        Y_out[(int64_t) tok * M + row] = tot;
    }
}

__global__ void k_moe_t1_gate_up_rocmfp2_to_q8(const uint8_t * __restrict__ W_gate,
                                               const uint8_t * __restrict__ W_up,
                                               const int32_t * __restrict__ x_qs,
                                               const float * __restrict__ x_d,
                                               const int32_t * __restrict__ topk_ids,
                                               const float * __restrict__ sc_gate_arr,
                                               const float * __restrict__ sc_up_arr,
                                               float sc_gate_scalar, float sc_up_scalar,
                                               int32_t * __restrict__ out_qs,
                                               float * __restrict__ out_d,
                                               int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t blk_m = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     ti    = warp >> 2;
    const int     kw    = warp & 3;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t tile  = blk_m * 2 + ti;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = kw; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const uint16_t eg = ((const uint16_t *) (tbg + 128))[r];
            const uint16_t eu = ((const uint16_t *) (tbu + 128))[r];
            const float dg = dev_ue4m3_to_f32((uint8_t) ((eg >> (8 * half)) & 0xFFu)) * dx;
            const float du = dev_ue4m3_to_f32((uint8_t) ((eu >> (8 * half)) & 0xFFu)) * dx;
            const uint32_t qg = ((const uint32_t *) tbg)[half * 16 + r];
            const uint32_t qu = ((const uint32_t *) tbu)[half * 16 + r];
            const int32_t * xq = xq_t + bk * 8 + half * 4;
            const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int ig = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qg & 0xFFu)), x0, 0);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qg >> 8) & 0xFFu)), x1, ig);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qg >> 16) & 0xFFu)), x2, ig);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qg >> 24)), x3, ig);
            int iu = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qu & 0xFFu)), x0, 0);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qu >> 8) & 0xFFu)), x1, iu);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qu >> 16) & 0xFFu)), x2, iu);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qu >> 24)), x3, iu);
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
        const int wb = (lane >> 4) * 4;
        const int rl = lane & 15;
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[wb+0][rl] + s_g[wb+0][rl+16]) + (s_g[wb+1][rl] + s_g[wb+1][rl+16]) +
                          (s_g[wb+2][rl] + s_g[wb+2][rl+16]) + (s_g[wb+3][rl] + s_g[wb+3][rl+16])) * scg;
        const float uv = ((s_u[wb+0][rl] + s_u[wb+0][rl+16]) + (s_u[wb+1][rl] + s_u[wb+1][rl+16]) +
                          (s_u[wb+2][rl] + s_u[wb+2][rl+16]) + (s_u[wb+3][rl] + s_u[wb+3][rl+16])) * scu;
        const float val = (gv / (1.0f + __expf(-gv))) * uv;
        const int64_t qblk = (int64_t) gslot * (M / 32) + blk_m;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + qblk * 8, out_d + qblk);
    }
}

__global__ void k_moe_t1_gate_up_rocmfp2_q8(const uint8_t * __restrict__ W_gate,
                                            const uint8_t * __restrict__ W_up,
                                            const int32_t * __restrict__ x_qs,
                                            const float * __restrict__ x_d,
                                            const int32_t * __restrict__ topk_ids,
                                            const float * __restrict__ sc_gate_arr,
                                            const float * __restrict__ sc_up_arr,
                                            float sc_gate_scalar, float sc_up_scalar,
                                            float * __restrict__ out_inter,
                                            int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     slot  = (int) blockIdx.y;
    const int     tok   = (int) blockIdx.z;
    const int     gslot = tok * (int) gridDim.y + slot;
    const int     e     = topk_ids[gslot];
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int32_t * xq_t = x_qs   + (int64_t) tok * (K / 4);
    const float *   xd_t = x_d    + (int64_t) tok * (K / 32);
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dx = xd_t[bk];
            const uint16_t eg = ((const uint16_t *) (tbg + 128))[r];
            const uint16_t eu = ((const uint16_t *) (tbu + 128))[r];
            const float dg = dev_ue4m3_to_f32((uint8_t) ((eg >> (8 * half)) & 0xFFu)) * dx;
            const float du = dev_ue4m3_to_f32((uint8_t) ((eu >> (8 * half)) & 0xFFu)) * dx;
            const uint32_t qg = ((const uint32_t *) tbg)[half * 16 + r];
            const uint32_t qu = ((const uint32_t *) tbu)[half * 16 + r];
            const int32_t * xq = xq_t + bk * 8 + half * 4;
            const int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int ig = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qg & 0xFFu)), x0, 0);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qg >> 8) & 0xFFu)), x1, ig);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qg >> 16) & 0xFFu)), x2, ig);
            ig     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qg >> 24)), x3, ig);
            int iu = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qu & 0xFFu)), x0, 0);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qu >> 8) & 0xFFu)), x1, iu);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qu >> 16) & 0xFFu)), x2, iu);
            iu     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qu >> 24)), x3, iu);
            acc_g += dg * (float) ig;
            acc_u += du * (float) iu;
        }
    }
    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        const float gv = ((s_g[0][r] + s_g[0][r + 16]) + (s_g[1][r] + s_g[1][r + 16]) +
                          (s_g[2][r] + s_g[2][r + 16]) + (s_g[3][r] + s_g[3][r + 16])) * scg;
        const float uv = ((s_u[0][r] + s_u[0][r + 16]) + (s_u[1][r] + s_u[1][r + 16]) +
                          (s_u[2][r] + s_u[2][r + 16]) + (s_u[3][r] + s_u[3][r + 16])) * scu;
        out_inter[(int64_t) gslot * M + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

__global__ void k_moe_t1_down_rocmfp2_q8(const uint8_t * __restrict__ W_down,
                                         const int32_t * __restrict__ h_qs,
                                         const float * __restrict__ h_d,
                                         const int32_t * __restrict__ topk_ids,
                                         const float * __restrict__ topk_weights,
                                         const float * __restrict__ sc_down_arr,
                                         float sc_down_scalar,
                                         float * __restrict__ Y_out,
                                         int64_t M, int64_t K, int n_expert_used, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile  = blockIdx.x;
    const int     tok   = (int) blockIdx.z;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t row   = tile * 16 + r;

    float acc_tot = 0.0f;
    if (row < M) {
        for (int slot = warp; slot < n_expert_used; slot += 8) {
            const int gslot = tok * n_expert_used + slot;
            const int e     = topk_ids[gslot];
            const float ew  = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * topk_weights[gslot];
            const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;
            const int32_t * xq_e = h_qs   + (int64_t) gslot * (K / 4);
            const float *   xd_e = h_d    + (int64_t) gslot * (K / 32);
            float acc_e = 0.0f;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t * tb = wd_e + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 10);
                const uint32_t qw  = ((const uint32_t *) tb)[half * 16 + r];
                const uint16_t ev  = ((const uint16_t *) (tb + 128))[r];
                const float d      = dev_ue4m3_to_f32((uint8_t) ((ev >> (8 * half)) & 0xFFu)) * xd_e[bk];
                const int32_t * xq = xq_e + bk * 8 + half * 4;
                int isum = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qw & 0xFFu)), xq[0], 0);
                isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qw >> 8) & 0xFFu)), xq[1], isum);
                isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) ((qw >> 16) & 0xFFu)), xq[2], isum);
                isum     = dev_sdot4(dev_rocmfp2_unpack4((uint8_t) (qw >> 24)), xq[3], isum);
                acc_e += d * (float) isum;
            }
            acc_tot += acc_e * ew;
        }
    }
    __shared__ float s_acc[8][32];
    s_acc[warp][lane] = acc_tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc[w][r] + s_acc[w][r + 16];
        Y_out[(int64_t) tok * M + row] = tot;
    }
}

// One-Launch Grouped MoE Prefill & Spec Verify (TN=4 tokens per tile sharing unpacked weights 4x in registers!).
template <uint32_t k_bits>
__device__ __forceinline__ void dev_trellis_dot128_q8_4tok(const uint32_t * __restrict__ blk,
                                                           const int32_t * __restrict__ xq_base,
                                                           const float * __restrict__ xd_base,
                                                           int64_t q_stride, int64_t d_stride,
                                                           int half, int cnt,
                                                           float acc_out[4]) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    if constexpr (k_bits == 4u) {
        const uint32_t wbase = (uint32_t) (half * 16);
        uint32_t w0 = blk[wbase * 16u];
        uint32_t w1 = blk[(wbase + 1u) * 16u];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int isum[4] = { 0, 0, 0, 0 };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t wi = wbase + (uint32_t) (sb * 4 + i);
                const uint32_t w2 = (wi + 2u < nwords) ? blk[(wi + 2u) * 16u] : 0u;
                const int32_t p0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w1, w0, 22u));
                const int32_t p1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w2, w1, 6u));
                const int q0 = sb * 8 + i * 2;
                if (cnt > 0) { isum[0] = dev_sdot4(p0, xq_base[0 * q_stride + q0], isum[0]); isum[0] = dev_sdot4(p1, xq_base[0 * q_stride + q0 + 1], isum[0]); }
                if (cnt > 1) { isum[1] = dev_sdot4(p0, xq_base[1 * q_stride + q0], isum[1]); isum[1] = dev_sdot4(p1, xq_base[1 * q_stride + q0 + 1], isum[1]); }
                if (cnt > 2) { isum[2] = dev_sdot4(p0, xq_base[2 * q_stride + q0], isum[2]); isum[2] = dev_sdot4(p1, xq_base[2 * q_stride + q0 + 1], isum[2]); }
                if (cnt > 3) { isum[3] = dev_sdot4(p0, xq_base[3 * q_stride + q0], isum[3]); isum[3] = dev_sdot4(p1, xq_base[3 * q_stride + q0 + 1], isum[3]); }
                w0 = w1; w1 = w2;
            }
            if (cnt > 0) acc_out[0] += (float) isum[0] * xd_base[0 * d_stride + sb];
            if (cnt > 1) acc_out[1] += (float) isum[1] * xd_base[1 * d_stride + sb];
            if (cnt > 2) acc_out[2] += (float) isum[2] * xd_base[2 * d_stride + sb];
            if (cnt > 3) acc_out[3] += (float) isum[3] * xd_base[3 * d_stride + sb];
        }
    } else {
        const uint32_t p0_init = (32u - 14u + k_bits) + (uint32_t) (half * 128) * k_bits;
        uint32_t cur_wi = p0_init >> 5;
        uint32_t w0 = blk[cur_wi * 16u];
        uint32_t w1 = (cur_wi + 1u < nwords) ? blk[(cur_wi + 1u) * 16u] : 0u;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int isum[4] = { 0, 0, 0, 0 };
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint32_t p  = p0_init + (uint32_t) ((sb * 8 + q) * 4) * k_bits;
                const uint32_t wi = p >> 5;
                const uint32_t sh = p & 31u;
                if (wi != cur_wi) {
                    w0 = (wi == cur_wi + 1u) ? w1 : blk[wi * 16u];
                    w1 = (wi + 1u < nwords) ? blk[(wi + 1u) * 16u] : 0u;
                    cur_wi = wi;
                }
                const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
                const int32_t pv = dev_trellis_pack4<k_bits>(bits);
                const int qo = sb * 8 + q;
                if (cnt > 0) isum[0] = dev_sdot4(pv, xq_base[0 * q_stride + qo], isum[0]);
                if (cnt > 1) isum[1] = dev_sdot4(pv, xq_base[1 * q_stride + qo], isum[1]);
                if (cnt > 2) isum[2] = dev_sdot4(pv, xq_base[2 * q_stride + qo], isum[2]);
                if (cnt > 3) isum[3] = dev_sdot4(pv, xq_base[3 * q_stride + qo], isum[3]);
            }
            if (cnt > 0) acc_out[0] += (float) isum[0] * xd_base[0 * d_stride + sb];
            if (cnt > 1) acc_out[1] += (float) isum[1] * xd_base[1 * d_stride + sb];
            if (cnt > 2) acc_out[2] += (float) isum[2] * xd_base[2 * d_stride + sb];
            if (cnt > 3) acc_out[3] += (float) isum[3] * xd_base[3 * d_stride + sb];
        }
    }
}

template <uint32_t k_bits>
__global__ void k_moe_grouped_gate_up_trellis_q8(const uint32_t * __restrict__ W_gate,
                                                 const uint32_t * __restrict__ W_up,
                                                 const int32_t * __restrict__ x_qs,
                                                 const float * __restrict__ x_d,
                                                 const int32_t * __restrict__ tile_desc,
                                                 const float * __restrict__ sc_gate_arr,
                                                 const float * __restrict__ sc_up_arr,
                                                 float sc_gate_scalar, float sc_up_scalar,
                                                 float * __restrict__ out_inter,
                                                 int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile_m = blockIdx.x;
    const int     td     = (int) blockIdx.y;
    const int     e      = tile_desc[td * 3 + 0];
    const int     ent0   = tile_desc[td * 3 + 1];
    const int     cnt    = tile_desc[td * 3 + 2];
    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     r      = lane & 15;
    const int     half   = lane >> 4;
    const int64_t row    = tile_m * 16 + r;

    const uint32_t * wg_e = W_gate + (size_t) e * exp_u32_stride;
    const uint32_t * wu_e = W_up   + (size_t) e * exp_u32_stride;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float ag[4] = { 0, 0, 0, 0 };
    float au[4] = { 0, 0, 0, 0 };
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t blk_off = ((size_t) tile_m * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
            const uint32_t * bg = wg_e + blk_off;
            const uint32_t * bu = wu_e + blk_off;
            const float dg = dev_fp16_bits_to_f32((uint16_t) (bg[0] & 0xFFFFu));
            const float du = dev_fp16_bits_to_f32((uint16_t) (bu[0] & 0xFFFFu));
            const int32_t * xq = x_qs + (int64_t) ent0 * q_stride + bk * 64 + half * 32;
            const float *   xd = x_d  + (int64_t) ent0 * d_stride + bk * 8  + half * 4;
            float tg[4] = { 0, 0, 0, 0 };
            float tu[4] = { 0, 0, 0, 0 };
            dev_trellis_dot128_q8_4tok<k_bits>(bg, xq, xd, q_stride, d_stride, half, cnt, tg);
            dev_trellis_dot128_q8_4tok<k_bits>(bu, xq, xd, q_stride, d_stride, half, cnt, tu);
            for (int t = 0; t < 4; ++t) { ag[t] += dg * tg[t]; au[t] += du * tu[t]; }
        }
    }
    __shared__ float sg[4][4][32];
    __shared__ float su[4][4][32];
    for (int t = 0; t < 4; ++t) { sg[t][warp][lane] = ag[t]; su[t][warp][lane] = au[t]; }
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        for (int t = 0; t < cnt; ++t) {
            const float gv = ((sg[t][0][r] + sg[t][0][r + 16]) + (sg[t][1][r] + sg[t][1][r + 16]) +
                              (sg[t][2][r] + sg[t][2][r + 16]) + (sg[t][3][r] + sg[t][3][r + 16])) * scg;
            const float uv = ((su[t][0][r] + su[t][0][r + 16]) + (su[t][1][r] + su[t][1][r + 16]) +
                              (su[t][2][r] + su[t][2][r + 16]) + (su[t][3][r] + su[t][3][r + 16])) * scu;
            out_inter[(int64_t) (ent0 + t) * M + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

template <uint32_t k_bits>
__global__ void k_moe_grouped_down_trellis_q8(const uint32_t * __restrict__ W_down,
                                              const int32_t * __restrict__ h_qs,
                                              const float * __restrict__ h_d,
                                              const int32_t * __restrict__ tile_desc,
                                              const float * __restrict__ sc_down_arr,
                                              float sc_down_scalar,
                                              float * __restrict__ out_buf,
                                              int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int64_t n_blocks_k = K / 256;
    const int64_t tile_m = blockIdx.x;
    const int     td     = (int) blockIdx.y;
    const int     e      = tile_desc[td * 3 + 0];
    const int     ent0   = tile_desc[td * 3 + 1];
    const int     cnt    = tile_desc[td * 3 + 2];
    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     r      = lane & 15;
    const int     half   = lane >> 4;
    const int64_t row    = tile_m * 16 + r;

    const uint32_t * wd_e = W_down + (size_t) e * exp_u32_stride;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float ao[4] = { 0, 0, 0, 0 };
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint32_t * blk = wd_e + ((size_t) tile_m * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
            const float d = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
            const int32_t * xq = h_qs + (int64_t) ent0 * q_stride + bk * 64 + half * 32;
            const float *   xd = h_d  + (int64_t) ent0 * d_stride + bk * 8  + half * 4;
            float to[4] = { 0, 0, 0, 0 };
            dev_trellis_dot128_q8_4tok<k_bits>(blk, xq, xd, q_stride, d_stride, half, cnt, to);
            for (int t = 0; t < 4; ++t) ao[t] += d * to[t];
        }
    }
    __shared__ float so[4][4][32];
    for (int t = 0; t < 4; ++t) so[t][warp][lane] = ao[t];
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
        for (int t = 0; t < cnt; ++t) {
            const float ov = ((so[t][0][r] + so[t][0][r + 16]) + (so[t][1][r] + so[t][1][r + 16]) +
                              (so[t][2][r] + so[t][2][r + 16]) + (so[t][3][r] + so[t][3][r + 16])) * scd;
            out_buf[(int64_t) (ent0 + t) * M + row] = ov;
        }
    }
}

__global__ void k_moe_grouped_gate_up_rocmi4_q8(const uint8_t * __restrict__ W_gate,
                                                const uint8_t * __restrict__ W_up,
                                                const int32_t * __restrict__ x_qs,
                                                const float * __restrict__ x_d,
                                                const int32_t * __restrict__ tile_desc,
                                                const float * __restrict__ sc_gate_arr,
                                                const float * __restrict__ sc_up_arr,
                                                float sc_gate_scalar, float sc_up_scalar,
                                                float * __restrict__ out_inter,
                                                int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile_m = blockIdx.x;
    const int     td     = (int) blockIdx.y;
    const int     e      = tile_desc[td * 3 + 0];
    const int     ent0   = tile_desc[td * 3 + 1];
    const int     cnt    = tile_desc[td * 3 + 2];
    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     r      = lane & 15;
    const int     half   = lane >> 4;
    const int64_t row    = tile_m * 16 + r;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float ag[4] = { 0, 0, 0, 0 };
    float au[4] = { 0, 0, 0, 0 };
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const size_t tb_off = ((size_t) tile_m * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const uint8_t * tbg = wg_e + tb_off;
            const uint8_t * tbu = wu_e + tb_off;
            const float dg = dev_ue4m3_to_f32(tbg[256 + r]);
            const float du = dev_ue4m3_to_f32(tbu[256 + r]);
            const uint32_t * qg32 = (const uint32_t *) tbg;
            const uint32_t * qu32 = (const uint32_t *) tbu;
            const int32_t * xq = x_qs + (int64_t) ent0 * q_stride + bk * 8;
            const float *   xd = x_d  + (int64_t) ent0 * d_stride + bk;
            int ig[4] = { 0, 0, 0, 0 };
            int iu[4] = { 0, 0, 0, 0 };
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 vg = dev_rocmi4_unpack_nibbles(qg32[w * 16 + r]);
                const int2 vu = dev_rocmi4_unpack_nibbles(qu32[w * 16 + r]);
                for (int t = 0; t < cnt; ++t) {
                    const int32_t xlo = xq[t * q_stride + w];
                    const int32_t xhi = xq[t * q_stride + w + 4];
                    ig[t] = dev_sdot4(vg.x, xlo, ig[t]); ig[t] = dev_sdot4(vg.y, xhi, ig[t]);
                    iu[t] = dev_sdot4(vu.x, xlo, iu[t]); iu[t] = dev_sdot4(vu.y, xhi, iu[t]);
                }
            }
            for (int t = 0; t < cnt; ++t) {
                const float dxt = xd[t * d_stride];
                ag[t] += dg * dxt * (float) ig[t];
                au[t] += du * dxt * (float) iu[t];
            }
        }
    }
    __shared__ float sg[4][4][32];
    __shared__ float su[4][4][32];
    for (int t = 0; t < 4; ++t) { sg[t][warp][lane] = ag[t]; su[t][warp][lane] = au[t]; }
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
        const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
        for (int t = 0; t < cnt; ++t) {
            const float gv = ((sg[t][0][r] + sg[t][0][r + 16]) + (sg[t][1][r] + sg[t][1][r + 16]) +
                              (sg[t][2][r] + sg[t][2][r + 16]) + (sg[t][3][r] + sg[t][3][r + 16])) * scg;
            const float uv = ((su[t][0][r] + su[t][0][r + 16]) + (su[t][1][r] + su[t][1][r + 16]) +
                              (su[t][2][r] + su[t][2][r + 16]) + (su[t][3][r] + su[t][3][r + 16])) * scu;
            out_inter[(int64_t) (ent0 + t) * M + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

__global__ void k_moe_grouped_down_rocmi4_q8(const uint8_t * __restrict__ W_down,
                                             const int32_t * __restrict__ h_qs,
                                             const float * __restrict__ h_d,
                                             const int32_t * __restrict__ tile_desc,
                                             const float * __restrict__ sc_down_arr,
                                             float sc_down_scalar,
                                             float * __restrict__ out_buf,
                                             int64_t M, int64_t K, size_t exp_byte_stride) {
    const int64_t n_blocks_k = K / 32;
    const int64_t tile_m = blockIdx.x;
    const int     td     = (int) blockIdx.y;
    const int     e      = tile_desc[td * 3 + 0];
    const int     ent0   = tile_desc[td * 3 + 1];
    const int     cnt    = tile_desc[td * 3 + 2];
    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     r      = lane & 15;
    const int     half   = lane >> 4;
    const int64_t row    = tile_m * 16 + r;

    const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float ao[4] = { 0, 0, 0, 0 };
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            const uint8_t * tb = wd_e + ((size_t) tile_m * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
            const float d = dev_ue4m3_to_f32(tb[256 + r]);
            const uint32_t * q32 = (const uint32_t *) tb;
            const int32_t * xq = h_qs + (int64_t) ent0 * q_stride + bk * 8;
            const float *   xd = h_d  + (int64_t) ent0 * d_stride + bk;
            int io[4] = { 0, 0, 0, 0 };
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                for (int t = 0; t < cnt; ++t) {
                    io[t] = dev_sdot4(v.x, xq[t * q_stride + w],     io[t]);
                    io[t] = dev_sdot4(v.y, xq[t * q_stride + w + 4], io[t]);
                }
            }
            for (int t = 0; t < cnt; ++t) ao[t] += d * xd[t * d_stride] * (float) io[t];
        }
    }
    __shared__ float so[4][4][32];
    for (int t = 0; t < 4; ++t) so[t][warp][lane] = ao[t];
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
        for (int t = 0; t < cnt; ++t) {
            const float ov = ((so[t][0][r] + so[t][0][r + 16]) + (so[t][1][r] + so[t][1][r + 16]) +
                              (so[t][2][r] + so[t][2][r + 16]) + (so[t][3][r] + so[t][3][r + 16])) * scd;
            out_buf[(int64_t) (ent0 + t) * M + row] = ov;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. MoE Router Softmax+TopK, Token-Sorted Gather & Weighted Scatter-Add
// -----------------------------------------------------------------------------

// Parallel Wave32 MoE Softmax + Top-K (32x faster than single-thread loop! Supports up to 512 experts!).
__global__ void k_moe_topk_softmax(const float * __restrict__ router_logits,
                                   int32_t * __restrict__ topk_ids,
                                   float * __restrict__ topk_weights,
                                   int32_t * __restrict__ expert_counts,
                                   int n_tokens, int n_experts, int k, bool norm_prob,
                                   const float * __restrict__ x_norm = nullptr,
                                   const float * __restrict__ w_router_shexp = nullptr,
                                   float * __restrict__ shexp_gate_out = nullptr,
                                   int64_t d_model = 0,
                                   const float * __restrict__ exp_probs_b = nullptr,
                                   bool use_sigmoid = false,
                                   float routed_scaling_factor = 1.0f) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const int lane = threadIdx.x; // 0..31
    if (blockIdx.y == 1) {
        float gval = 1.0f;
        if (w_router_shexp && x_norm && d_model > 0) {
            const float4 * x4 = (const float4 *) (x_norm + (int64_t) tok * d_model);
            const float4 * w4 = (const float4 *) w_router_shexp;
            const int64_t d4  = d_model / 4;
            float dot = 0.0f;
            for (int64_t c = lane; c < d4; c += WAVE_SIZE) {
                const float4 xv = x4[c], wv = w4[c];
                dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
            }
            dot = dev_warp_reduce_sum(dot);
            gval = 1.0f / (1.0f + __expf(-dot));
        }
        if (lane == 0 && shexp_gate_out) shexp_gate_out[tok] = gval;
        return;
    }
    const float * lr = router_logits + (int64_t) tok * n_experts;

    float v[16];     // Unbiased routing probability (softmax or sigmoid)
    float s_sel[16]; // Selection score for top-k (v[j] + exp_probs_b[e] when sigmoid+bias)
    int   n_own = 0;
    if (use_sigmoid) {
        for (int e = lane; e < n_experts; e += WAVE_SIZE) {
            const float p = 1.0f / (1.0f + expf(-lr[e]));
            v[n_own]     = p;
            s_sel[n_own] = exp_probs_b ? (p + exp_probs_b[e]) : p;
            ++n_own;
        }
    } else {
        float mx = -1e30f;
        for (int e = lane; e < n_experts; e += WAVE_SIZE) {
            const float x = lr[e];
            v[n_own++] = x;
            mx = fmaxf(mx, x);
        }
        mx = __shfl(dev_warp_reduce_max(mx), 0, WAVE_SIZE);

        float sum_e = 0.0f;
        for (int j = 0; j < n_own; ++j) {
            v[j] = expf(v[j] - mx);
            sum_e += v[j];
        }
        sum_e = __shfl(dev_warp_reduce_sum(sum_e), 0, WAVE_SIZE);
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int j = 0; j < n_own; ++j) {
            v[j] *= inv_s;
            s_sel[j] = v[j];
        }
    }

    int   best_id[16];
    float best_v[16];
    for (int i = 0; i < k; ++i) {
        float lv = -1e30f;
        float lp = 0.0f;
        int   li = 1000000;
        int   lj = -1;
        for (int j = 0; j < n_own; ++j) {
            const int eid = lane + j * WAVE_SIZE;
            if (s_sel[j] > lv || (s_sel[j] == lv && eid < li)) {
                lv = s_sel[j];
                lp = v[j];
                li = eid;
                lj = j;
            }
        }
        float bv = lv;
        float bp = lp;
        int   bi = li;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, WAVE_SIZE);
            const float op = __shfl_down(bp, off, WAVE_SIZE);
            const int   oi = __shfl_down(bi, off, WAVE_SIZE);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bp = op; bi = oi; }
        }
        bi = __shfl(bi, 0, WAVE_SIZE);
        bp = __shfl(bp, 0, WAVE_SIZE);
        if (lj >= 0 && li == bi) s_sel[lj] = -2e30f;
        if (lane == 0) {
            best_id[i] = bi;
            best_v[i]  = bp;
        }
    }

    if (lane == 0) {
        float w_sum = 0.0f;
        for (int i = 0; i < k; ++i) w_sum += best_v[i];
        const float denom   = use_sigmoid ? (w_sum + 1e-20f) : w_sum;
        const float w_scale = (norm_prob && denom > 0.0f) ? (routed_scaling_factor / denom) : routed_scaling_factor;
        for (int i = 0; i < k; ++i) {
            topk_ids[tok * k + i]     = best_id[i];
            topk_weights[tok * k + i] = best_v[i] * w_scale;
            if (expert_counts) atomicAdd(&expert_counts[best_id[i]], 1);
        }
    }
}

__global__ void k_moe_gather_tokens(const float * __restrict__ X,
                                    const int32_t * __restrict__ sorted_idx,
                                    float * __restrict__ gathered,
                                    int n_entries, int k, int d_model) {
    const int entry = blockIdx.y;
    const int c     = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= n_entries || c >= d_model) return;
    const int tok = sorted_idx[entry] / k;
    gathered[(int64_t) entry * d_model + c] = X[(int64_t) tok * d_model + c];
}

__global__ void k_moe_scatter_add(const float * __restrict__ expert_out,
                                  const int32_t * __restrict__ sorted_idx,
                                  const float * __restrict__ topk_weights,
                                  float * __restrict__ Y,
                                  int n_entries, int k, int d_model) {
    const int entry = blockIdx.y;
    const int c     = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= n_entries || c >= d_model) return;
    const int packed = sorted_idx[entry];
    const int tok    = packed / k;
    const float w    = topk_weights[packed];
    atomicAdd(&Y[(int64_t) tok * d_model + c], expert_out[(int64_t) entry * d_model + c] * w);
}

// Non-atomic token-centric MoE weighted reduction (ZERO atomicAdd, ZERO hipMemsetAsync, 100% coalesced float4!)
__global__ void k_moe_reduce_tokens(const float * __restrict__ expert_out,
                                    const int32_t * __restrict__ inv_idx,
                                    const float * __restrict__ topk_weights,
                                    float * __restrict__ Y,
                                    int n_tokens, int k, int d_model) {
    const int tok = blockIdx.y;
    const int c4  = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4  = d_model / 4;
    if (tok >= n_tokens || c4 >= d4) return;
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    const int base = tok * k;
    for (int s = 0; s < k; ++s) {
        const int entry = inv_idx[base + s];
        const float w   = topk_weights[base + s];
        const float4 v  = ((const float4 *) (expert_out + (size_t) entry * (size_t) d_model))[c4];
        ax += v.x * w; ay += v.y * w; az += v.z * w; aw += v.w * w;
    }
    ((float4 *) (Y + (size_t) tok * (size_t) d_model))[c4] = make_float4(ax, ay, az, aw);
}

__global__ void k_moe_reduce_tokens_bf16(const uint16_t * __restrict__ expert_out_bf16,
                                         const int32_t * __restrict__ inv_idx,
                                         const float * __restrict__ topk_weights,
                                         float * __restrict__ Y,
                                         int n_tokens, int k, int d_model) {
    const int tok = blockIdx.y;
    const int c8  = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int d8  = d_model >> 3;
    if (tok >= n_tokens) return;

    __shared__ int32_t s_ent[32];
    __shared__ float   s_w[32];
    const int base = tok * k;
    if ((int) threadIdx.x < k && (int) threadIdx.x < 32) {
        s_ent[threadIdx.x] = inv_idx[base + threadIdx.x];
        s_w[threadIdx.x]   = topk_weights[base + threadIdx.x];
    }
    __syncthreads();
    if (c8 >= d8) return;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int s = 0; s < k; ++s) {
        const int   entry = (s < 32) ? s_ent[s] : inv_idx[base + s];
        const float w     = (s < 32) ? s_w[s]   : topk_weights[base + s];
        const uint4 v     = ((const uint4 *) (expert_out_bf16 + (size_t) entry * (size_t) d_model))[c8];
        a0 += dev_bf16_bits_to_f32((uint16_t) (v.x & 0xFFFFu)) * w;
        a1 += dev_bf16_bits_to_f32((uint16_t) (v.x >> 16))     * w;
        a2 += dev_bf16_bits_to_f32((uint16_t) (v.y & 0xFFFFu)) * w;
        a3 += dev_bf16_bits_to_f32((uint16_t) (v.y >> 16))     * w;
        a4 += dev_bf16_bits_to_f32((uint16_t) (v.z & 0xFFFFu)) * w;
        a5 += dev_bf16_bits_to_f32((uint16_t) (v.z >> 16))     * w;
        a6 += dev_bf16_bits_to_f32((uint16_t) (v.w & 0xFFFFu)) * w;
        a7 += dev_bf16_bits_to_f32((uint16_t) (v.w >> 16))     * w;
    }
    float4 * dst4 = (float4 *) (Y + (size_t) tok * (size_t) d_model);
    dst4[c8 * 2 + 0] = make_float4(a0, a1, a2, a3);
    dst4[c8 * 2 + 1] = make_float4(a4, a5, a6, a7);
}

// -----------------------------------------------------------------------------
// 6b. Native RDNA4 (gfx1201) Zero-Dequant Fused W4xQ8 INT8-WMMA MoE Kernels!
//     Eliminates 64 GB BF16 dequant, pack/unpack, AND intermediate gate/up DRAM!
// -----------------------------------------------------------------------------
using rfp_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using rfp_i32x8 = int32_t __attribute__((ext_vector_type(8)));
using rfp_f32x8 = float   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ rfp_i32x8 dev_wmma_i8_16x16x16(rfp_i32x2 a, rfp_i32x2 b, rfp_i32x8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    return c;
#endif
}

// -----------------------------------------------------------------------------
// 6a. Sprint 4A: Native RDNA4 INT8-WMMA Single-Pass T=2..16 Spec-Verify GEMM,
//     Split-K GEMM, Fused HC_up+Mix+Q8, and GPU-Side Expert-Deduped MoE!
// -----------------------------------------------------------------------------
// Native RDNA4 v_wmma_i32_16x16x16_iu8 Single-Pass T=2..16 GEMMs for Preswizzled Q6_K & Q4_T!
// ZERO inner-loop __syncthreads() (private per-warp sXq[NW][16][9]), reads weights ONCE across all T<=16 tokens!
template <int NW>
__global__ void k_wmma_i8_gemm_q6k_swiz_t16(const uint8_t * __restrict__ W,
                                            const int32_t * __restrict__ x_qs,
                                            const float * __restrict__ x_d,
                                            float * __restrict__ y,
                                            int64_t M, int64_t K, int64_t n_tokens,
                                            float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int     warp       = threadIdx.y;
    const int64_t tile       = (int64_t) blockIdx.x * NW + warp;
    if (tile * 16 >= M) return;
    const int     lane       = threadIdx.x;
    const int     r          = lane & 15;
    const int     h          = lane >> 4;
    const int     bn         = lane >> 1;
    const int     c4         = (lane & 1) * 4;

    __shared__ int32_t sXq[NW][16][9];
    __shared__ float   sXd[NW][16];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 210);

    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const uint8_t * tb    = w_tile + (size_t) bk * (16 * 210);
        const uint32_t * ql32 = (const uint32_t *) tb;
        const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
        const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
        const float d_l       = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t sc_lo = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi = sc32[(2 * n + 1) * 16 + r];
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const int64_t q8_blk = bk * 8 + n * 4 + qg;
                if (bn < n_tokens) {
                    *((uint4 *) (&sXq[warp][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + q8_blk * 8 + c4));
                    if ((lane & 1) == 0) sXd[warp][bn] = x_d[(size_t) bn * d_stride + q8_blk];
                } else {
                    *((uint4 *) (&sXq[warp][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
                    if ((lane & 1) == 0) sXd[warp][bn] = 0.0f;
                }
                asm volatile("" ::: "memory");
                __builtin_amdgcn_wave_barrier();

                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0    = (qg & 1) * 16;
                const float ds0_l   = d_l * (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float ds1_l   = d_l * (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0     = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0     = 8 * n;
                const int ql_sh     = (qg >= 2) ? 4 : 0;
                const int qh_sh     = qg * 2;
                const int q0        = h * 2;

                rfp_i32x2 a0 = {
                    dev_q6k_unpack4(ql32[(ql_w0 + q0)     * 16 + r], qh32[(qh_w0 + q0)     * 16 + r], ql_sh, qh_sh),
                    dev_q6k_unpack4(ql32[(ql_w0 + q0 + 1) * 16 + r], qh32[(qh_w0 + q0 + 1) * 16 + r], ql_sh, qh_sh)
                };
                rfp_i32x2 a1 = {
                    dev_q6k_unpack4(ql32[(ql_w0 + 4 + q0)     * 16 + r], qh32[(qh_w0 + 4 + q0)     * 16 + r], ql_sh, qh_sh),
                    dev_q6k_unpack4(ql32[(ql_w0 + 4 + q0 + 1) * 16 + r], qh32[(qh_w0 + 4 + q0 + 1) * 16 + r], ql_sh, qh_sh)
                };
                rfp_i32x2 b0 = { sXq[warp][r][q0],     sXq[warp][r][q0 + 1] };
                rfp_i32x2 b1 = { sXq[warp][r][4 + q0], sXq[warp][r][5 + q0] };
                const float dx = sXd[warp][r];

                rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a0, b0, z);
                rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a1, b1, z);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s0 = __shfl(ds0_l, h * 8 + i, WAVE_SIZE);
                    const float s1 = __shfl(ds1_l, h * 8 + i, WAVE_SIZE);
                    acc[i] += (s0 * (float) p0[i] + s1 * (float) p1[i]) * dx;
                }
            }
        }
    }

    if (r < n_tokens) {
        const int64_t row0 = tile * 16 + h * 8;
        float * dst = y + (size_t) r * (size_t) M + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                if (accumulate) dst[i] += acc[i] * scale_w;
                else dst[i] = acc[i] * scale_w;
            }
        }
    }
}

template <int NW>
__global__ void k_wmma_i8_gemm_q4t_swiz_t16(const uint32_t * __restrict__ W,
                                            const int32_t * __restrict__ x_qs,
                                            const float * __restrict__ x_d,
                                            float * __restrict__ y,
                                            int64_t M, int64_t K, int64_t n_tokens,
                                            float scale_w, bool accumulate) {
    constexpr uint32_t nwords = 33u;
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int     warp       = threadIdx.y;
    const int64_t tile       = (int64_t) blockIdx.x * NW + warp;
    if (tile * 16 >= M) return;
    const int     lane       = threadIdx.x;
    const int     r          = lane & 15;
    const int     h          = lane >> 4;
    const int     bn         = lane >> 1;
    const int     c4         = (lane & 1) * 4;

    __shared__ int32_t sXq[NW][16][9];
    __shared__ float   sXd[NW][16];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const uint32_t * blk = W + ((tile * n_blocks_k + bk) * nwords) * 16 + r;
        const float d_l = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int64_t q8_blk = bk * 8 + sb;
            if (bn < n_tokens) {
                *((uint4 *) (&sXq[warp][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + q8_blk * 8 + c4));
                if ((lane & 1) == 0) sXd[warp][bn] = x_d[(size_t) bn * d_stride + q8_blk];
            } else {
                *((uint4 *) (&sXq[warp][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
                if ((lane & 1) == 0) sXd[warp][bn] = 0.0f;
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            const uint32_t wi_lo = (uint32_t) (sb * 4 + h);
            const uint32_t wi_hi = (uint32_t) (sb * 4 + 2 + h);
            const uint32_t wl0 = blk[wi_lo * 16u];
            const uint32_t wl1 = blk[(wi_lo + 1u) * 16u];
            const uint32_t wl2 = (wi_lo + 2u < nwords) ? blk[(wi_lo + 2u) * 16u] : 0u;
            const uint32_t wh0 = blk[wi_hi * 16u];
            const uint32_t wh1 = blk[(wi_hi + 1u) * 16u];
            const uint32_t wh2 = (wi_hi + 2u < nwords) ? blk[(wi_hi + 2u) * 16u] : 0u;
            rfp_i32x2 a_lo = {
                dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wl1, wl0, 22u)),
                dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wl2, wl1, 6u))
            };
            rfp_i32x2 a_hi = {
                dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wh1, wh0, 22u)),
                dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wh2, wh1, 6u))
            };
            rfp_i32x2 b_lo = { sXq[warp][r][h * 2 + 0],     sXq[warp][r][h * 2 + 1] };
            rfp_i32x2 b_hi = { sXq[warp][r][4 + h * 2 + 0], sXq[warp][r][4 + h * 2 + 1] };
            const float dx = sXd[warp][r];
            rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += __shfl(d_l, h * 8 + i, WAVE_SIZE) * dx * (float) p[i];
            }
        }
    }

    if (r < n_tokens) {
        const int64_t row0 = tile * 16 + h * 8;
        float * dst = y + (size_t) r * (size_t) M + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                if (accumulate) dst[i] += acc[i] * scale_w;
                else dst[i] = acc[i] * scale_w;
            }
        }
    }
}

// Split-K Preswizzled Q6_K T=1 GEMV & T=2..16 WMMA GEMM (for Fused w_ssm_out / w_o + HC Combine!)
__global__ void k_gemv_q6k_swiz_splitk_t1(const uint8_t * __restrict__ W,
                                          const int32_t * __restrict__ x_qs,
                                          const float * __restrict__ x_d,
                                          float * __restrict__ split_buf,
                                          int64_t M, int64_t K, int SK) {
    const int64_t n_blocks_k = K / 256;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     n    = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;

    float acc = 0.0f;
    if (row < M) {
        for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
            const uint8_t * tb    = W + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d         = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
            const uint32_t sc_lo  = sc32[(2 * n + 0) * 16 + r];
            const uint32_t sc_hi  = sc32[(2 * n + 1) * 16 + r];
            const int32_t * xq_n  = x_qs + bk * 64 + n * 32;
            const float *   xd_n  = x_d  + bk * 8  + n * 4;
            float bsum = 0.0f;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                const int sc_sh0    = (qg & 1) * 16;
                const float sc0     = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                const float sc1     = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                const int ql_w0     = 16 * n + ((qg & 1) ? 8 : 0);
                const int qh_w0     = 8 * n;
                const int ql_sh     = (qg >= 2) ? 4 : 0;
                const int qh_sh     = qg * 2;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0 + q)     * 16 + r], qh32[(qh_w0 + q)     * 16 + r], ql_sh, qh_sh);
                    const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0 + 4 + q) * 16 + r], qh32[(qh_w0 + 4 + q) * 16 + r], ql_sh, qh_sh);
                    s0 = dev_sdot4(w0, xq_n[qg * 8 + q],     s0);
                    s1 = dev_sdot4(w1, xq_n[qg * 8 + 4 + q], s1);
                }
                bsum += xd_n[qg] * (sc0 * (float) s0 + sc1 * (float) s1);
            }
            acc += d * bsum;
        }
    }
    __shared__ float smem[4][32];
    smem[warp][lane] = acc;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        split_buf[(int64_t) sk * M + row] =
            (smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16]) +
            (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16]);
    }
}

__global__ void k_wmma_i8_gemm_q6k_swiz_splitk_t16(const uint8_t * __restrict__ W,
                                                   const int32_t * __restrict__ x_qs,
                                                   const float * __restrict__ x_d,
                                                   float * __restrict__ split_buf,
                                                   int64_t M, int64_t K, int64_t n_tokens, int SK) {
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int64_t tile       = blockIdx.x;
    const int     sk         = (int) blockIdx.y;
    const int     lane       = threadIdx.x;
    const int     warp       = threadIdx.y; // 0..3
    const int     r          = lane & 15;
    const int     h          = lane >> 4;
    const int     bn         = lane >> 1;
    const int     c4         = (lane & 1) * 4;
    const int64_t bk_beg     = (n_blocks_k * sk) / SK;
    const int64_t bk_end     = (n_blocks_k * (sk + 1)) / SK;

    __shared__ int32_t sXq[4][16][9];
    __shared__ float   sXd[4][16];
    __shared__ float   sOut[4][16][16];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * (16 * 210);

    if (tile * 16 < M) {
        for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
            const uint8_t * tb    = w_tile + (size_t) bk * (16 * 210);
            const uint32_t * ql32 = (const uint32_t *) tb;
            const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
            const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
            const float d_l       = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t sc_lo = sc32[(2 * n + 0) * 16 + r];
                const uint32_t sc_hi = sc32[(2 * n + 1) * 16 + r];
#pragma unroll
                for (int qg = 0; qg < 4; ++qg) {
                    const int64_t q8_blk = bk * 8 + n * 4 + qg;
                    if (bn < n_tokens) {
                        *((uint4 *) (&sXq[warp][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + q8_blk * 8 + c4));
                        if ((lane & 1) == 0) sXd[warp][bn] = x_d[(size_t) bn * d_stride + q8_blk];
                    } else {
                        *((uint4 *) (&sXq[warp][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
                        if ((lane & 1) == 0) sXd[warp][bn] = 0.0f;
                    }
                    asm volatile("" ::: "memory");
                    __builtin_amdgcn_wave_barrier();

                    const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                    const int sc_sh0    = (qg & 1) * 16;
                    const float ds0_l   = d_l * (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                    const float ds1_l   = d_l * (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                    const int ql_w0     = 16 * n + ((qg & 1) ? 8 : 0);
                    const int qh_w0     = 8 * n;
                    const int ql_sh     = (qg >= 2) ? 4 : 0;
                    const int qh_sh     = qg * 2;
                    const int q0        = h * 2;

                    rfp_i32x2 a0 = {
                        dev_q6k_unpack4(ql32[(ql_w0 + q0)     * 16 + r], qh32[(qh_w0 + q0)     * 16 + r], ql_sh, qh_sh),
                        dev_q6k_unpack4(ql32[(ql_w0 + q0 + 1) * 16 + r], qh32[(qh_w0 + q0 + 1) * 16 + r], ql_sh, qh_sh)
                    };
                    rfp_i32x2 a1 = {
                        dev_q6k_unpack4(ql32[(ql_w0 + 4 + q0)     * 16 + r], qh32[(qh_w0 + 4 + q0)     * 16 + r], ql_sh, qh_sh),
                        dev_q6k_unpack4(ql32[(ql_w0 + 4 + q0 + 1) * 16 + r], qh32[(qh_w0 + 4 + q0 + 1) * 16 + r], ql_sh, qh_sh)
                    };
                    rfp_i32x2 b0 = { sXq[warp][r][q0],     sXq[warp][r][q0 + 1] };
                    rfp_i32x2 b1 = { sXq[warp][r][4 + q0], sXq[warp][r][5 + q0] };
                    const float dx = sXd[warp][r];

                    rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a0, b0, z);
                    rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a1, b1, z);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s0 = __shfl(ds0_l, h * 8 + i, WAVE_SIZE);
                        const float s1 = __shfl(ds1_l, h * 8 + i, WAVE_SIZE);
                        acc[i] += (s0 * (float) p0[i] + s1 * (float) p1[i]) * dx;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) sOut[warp][r][h * 8 + i] = acc[i];
    __syncthreads();

    if (tile * 16 < M) {
        for (int t = warp; t < n_tokens; t += 4) {
            if (lane < 16 && tile * 16 + lane < M) {
                const float tot = sOut[0][t][lane] + sOut[1][t][lane] + sOut[2][t][lane] + sOut[3][t][lane];
                split_buf[((int64_t) t * SK + sk) * M + tile * 16 + lane] = tot;
            }
        }
    }
}

__device__ __forceinline__ void dev_rocmfp6_load_wmma(const uint8_t * tb, int r, int h,
                                                      rfp_i32x2 & a_lo, rfp_i32x2 & a_hi,
                                                      float & dw0_l, float & dw1_l) {
    const uint32_t * q32 = (const uint32_t *) tb;
    const uint16_t ev    = ((const uint16_t *) (tb + 384))[r];
    dw0_l = dev_ue4m3_to_f32((uint8_t) (ev & 0xFFu));
    dw1_l = dev_ue4m3_to_f32((uint8_t) (ev >> 8));
    if (h == 0) {
        const uint32_t w0 = q32[0 * 16 + r];
        const uint32_t w1 = q32[1 * 16 + r];
        const uint32_t u0 = q32[3 * 16 + r];
        const uint32_t u1 = q32[4 * 16 + r];
        a_lo = { dev_rocmfp6_unpack4(w0 & 0xFFFFFFu),
                 dev_rocmfp6_unpack4((w0 >> 24) | ((w1 & 0xFFFFu) << 8)) };
        a_hi = { dev_rocmfp6_unpack4(u0 & 0xFFFFFFu),
                 dev_rocmfp6_unpack4((u0 >> 24) | ((u1 & 0xFFFFu) << 8)) };
    } else {
        const uint32_t w1 = q32[1 * 16 + r];
        const uint32_t w2 = q32[2 * 16 + r];
        const uint32_t u1 = q32[4 * 16 + r];
        const uint32_t u2 = q32[5 * 16 + r];
        a_lo = { dev_rocmfp6_unpack4((w1 >> 16) | ((w2 & 0xFFu) << 16)),
                 dev_rocmfp6_unpack4(w2 >> 8) };
        a_hi = { dev_rocmfp6_unpack4((u1 >> 16) | ((u2 & 0xFFu) << 16)),
                 dev_rocmfp6_unpack4(u2 >> 8) };
    }
}

// WTYPE: 0 = Q4_0_ROCMI4 (16*17 B), 1 = Q8_0 (16*34 B), 2 = Q6_0_ROCMFPX (16*26 B, per-16 UE4M3 scales)
template <int WTYPE, int NW>
__global__ void k_wmma_i8_gemm_swiz_t16(const uint8_t * __restrict__ W,
                                        const int32_t * __restrict__ x_qs,
                                        const float * __restrict__ x_d,
                                        float * __restrict__ y,
                                        int64_t M, int64_t K, int64_t n_tokens,
                                        float scale_w, bool accumulate) {
    // Grid: ((tiles_m + NW - 1) / NW, 1), Block: (32, NW) -> NW warps load NW K-blocks at once!
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int64_t tile = (int64_t) blockIdx.x * NW + threadIdx.y;
    const int     lane = threadIdx.x;
    const int     r    = lane & 15;
    const int     h    = lane >> 4;
    const int     tid  = threadIdx.y * 32 + lane;
    constexpr size_t tile_bytes = (WTYPE == 1) ? (16 * 34) : ((WTYPE == 2) ? (16 * 26) : (16 * 17));

    __shared__ int32_t sXq[NW][16][9];
    __shared__ float   sXd[NW][16];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * tile_bytes;

    const int kb  = tid >> 5;       // 0..NW-1
    const int loc = tid & 31;       // 0..31
    const int bn  = loc >> 1;       // 0..15 token
    const int c4  = (loc & 1) * 4;  // 0 or 4

    for (int64_t bk0 = 0; bk0 < n_blocks_k; bk0 += NW) {
        if (bk0 + kb < n_blocks_k && bn < n_tokens) {
            *((uint4 *) (&sXq[kb][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + (bk0 + kb) * 8 + c4));
            if ((loc & 1) == 0) sXd[kb][bn] = x_d[(size_t) bn * d_stride + (bk0 + kb)];
        } else {
            *((uint4 *) (&sXq[kb][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
            if ((loc & 1) == 0) sXd[kb][bn] = 0.0f;
        }
        __syncthreads();

        if (tile * 16 < M) {
#pragma unroll
            for (int kk = 0; kk < NW; ++kk) {
                if (bk0 + kk < n_blocks_k) {
                    rfp_i32x2 b_lo = { sXq[kk][r][h * 2 + 0], sXq[kk][r][h * 2 + 1] };
                    rfp_i32x2 b_hi = { sXq[kk][r][4 + h * 2 + 0], sXq[kk][r][4 + h * 2 + 1] };
                    const float dx = sXd[kk][r];
                    const uint8_t * tb = w_tile + (size_t) (bk0 + kk) * tile_bytes;
                    if constexpr (WTYPE == 2) {
                        rfp_i32x2 a_lo, a_hi;
                        float dw0_l, dw1_l;
                        dev_rocmfp6_load_wmma(tb, r, h, a_lo, a_hi, dw0_l, dw1_l);
                        rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_lo, b_lo, z);
                        rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a_hi, b_hi, z);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float dw0 = __shfl(dw0_l, h * 8 + i, WAVE_SIZE);
                            const float dw1 = __shfl(dw1_l, h * 8 + i, WAVE_SIZE);
                            acc[i] += dx * (dw0 * (float) p0[i] + dw1 * (float) p1[i]);
                        }
                    } else {
                        const uint32_t * q32 = (const uint32_t *) tb;
                        float dw_l;
                        rfp_i32x2 a_lo, a_hi;
                        if constexpr (WTYPE == 1) {
                            dw_l = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
                            a_lo = { (int32_t) q32[(h * 2 + 0) * 16 + r], (int32_t) q32[(h * 2 + 1) * 16 + r] };
                            a_hi = { (int32_t) q32[(4 + h * 2 + 0) * 16 + r], (int32_t) q32[(4 + h * 2 + 1) * 16 + r] };
                        } else {
                            dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                            const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                            const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                            a_lo = { v0.x, v1.x };
                            a_hi = { v0.y, v1.y };
                        }
                        rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                            acc[i] += (dw * dx) * (float) p[i];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tile * 16 < M && r < n_tokens) {
        const int64_t row0 = tile * 16 + h * 8;
        float * dst = y + (size_t) r * (size_t) M + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                if (accumulate) dst[i] += acc[i] * scale_w;
                else dst[i] = acc[i] * scale_w;
            }
        }
    }
}

// High-occupancy 4-warp K-parallel RDNA4 INT8-WMMA GEMM for T=2..16 & mid-M (256..8192):
// Grid: (tiles_m, 1), Block: (32, 4) -> 4x more waves/CU than NW=2, ZERO __syncthreads() in K-loop!
template <int WTYPE>
__global__ void k_wmma_i8_gemm_swiz_k4_t16(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ y,
                                           int64_t M, int64_t K, int64_t n_tokens,
                                           float scale_w, bool accumulate) {
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int64_t tile = blockIdx.x;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y; // 0..3
    const int     r    = lane & 15;
    const int     h    = lane >> 4;
    constexpr size_t tile_bytes = (WTYPE == 1) ? (16 * 34) : ((WTYPE == 2) ? (16 * 26) : (16 * 17));

    __shared__ int32_t sXq[4][16][9];
    __shared__ float   sXd[4][16];
    __shared__ float   sRed[4][16][17];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * tile_bytes;
    const int bn = lane >> 1;
    const int c4 = (lane & 1) * 4;

    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (bn < n_tokens) {
            *((uint4 *) (&sXq[warp][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + bk * 8 + c4));
            if ((lane & 1) == 0) sXd[warp][bn] = x_d[(size_t) bn * d_stride + bk];
        } else {
            *((uint4 *) (&sXq[warp][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
            if ((lane & 1) == 0) sXd[warp][bn] = 0.0f;
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        rfp_i32x2 b_lo = { sXq[warp][r][h * 2 + 0], sXq[warp][r][h * 2 + 1] };
        rfp_i32x2 b_hi = { sXq[warp][r][4 + h * 2 + 0], sXq[warp][r][4 + h * 2 + 1] };
        const float dx = sXd[warp][r];
        const uint8_t * tb = w_tile + (size_t) bk * tile_bytes;
        if constexpr (WTYPE == 2) {
            rfp_i32x2 a_lo, a_hi;
            float dw0_l, dw1_l;
            dev_rocmfp6_load_wmma(tb, r, h, a_lo, a_hi, dw0_l, dw1_l);
            rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_lo, b_lo, z);
            rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a_hi, b_hi, z);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw0 = __shfl(dw0_l, h * 8 + i, WAVE_SIZE);
                const float dw1 = __shfl(dw1_l, h * 8 + i, WAVE_SIZE);
                acc[i] += dx * (dw0 * (float) p0[i] + dw1 * (float) p1[i]);
            }
        } else {
            const uint32_t * q32 = (const uint32_t *) tb;
            float dw_l;
            rfp_i32x2 a_lo, a_hi;
            if constexpr (WTYPE == 1) {
                dw_l = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
                a_lo = { (int32_t) q32[(h * 2 + 0) * 16 + r], (int32_t) q32[(h * 2 + 1) * 16 + r] };
                a_hi = { (int32_t) q32[(4 + h * 2 + 0) * 16 + r], (int32_t) q32[(4 + h * 2 + 1) * 16 + r] };
            } else {
                dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                a_lo = { v0.x, v1.x };
                a_hi = { v0.y, v1.y };
            }
            rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                acc[i] += (dw * dx) * (float) p[i];
            }
        }
    }

    if (r < n_tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sRed[warp][r][h * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0 && r < n_tokens) {
        const int64_t row0 = tile * 16 + h * 8;
        float * dst = y + (size_t) r * (size_t) M + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                const int col = h * 8 + i;
                const float v = ((sRed[0][r][col] + sRed[1][r][col]) + (sRed[2][r][col] + sRed[3][r][col])) * scale_w;
                if (accumulate) dst[i] += v;
                else dst[i] = v;
            }
        }
    }
}

template <int WTYPE>
__global__ void k_wmma_i8_gemm_swiz_splitk_t16(const uint8_t * __restrict__ W,
                                               const int32_t * __restrict__ x_qs,
                                               const float * __restrict__ x_d,
                                               float * __restrict__ split_buf,
                                               int64_t M, int64_t K, int64_t n_tokens, int SK) {
    // Grid: (tiles_m, SK), Block: (32, 4) -> 4 warps/block with private per-warp sXq (ZERO __syncthreads in K-loop!)
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y; // 0..3
    const int     r    = lane & 15;
    const int     h    = lane >> 4;
    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    constexpr size_t tile_bytes = (WTYPE == 1) ? (16 * 34) : ((WTYPE == 2) ? (16 * 26) : (16 * 17));

    __shared__ int32_t sXq[4][16][9];
    __shared__ float   sXd[4][16];
    __shared__ float   sRed[4][16][17];

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const uint8_t * w_tile = W + (size_t) tile * (size_t) n_blocks_k * tile_bytes;
    const int bn = lane >> 1;
    const int c4 = (lane & 1) * 4;

    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
        if (bn < n_tokens) {
            *((uint4 *) (&sXq[warp][bn][c4])) = *((const uint4 *) (x_qs + (size_t) bn * q_stride + bk * 8 + c4));
            if ((lane & 1) == 0) sXd[warp][bn] = x_d[(size_t) bn * d_stride + bk];
        } else {
            *((uint4 *) (&sXq[warp][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
            if ((lane & 1) == 0) sXd[warp][bn] = 0.0f;
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        rfp_i32x2 b_lo = { sXq[warp][r][h * 2 + 0], sXq[warp][r][h * 2 + 1] };
        rfp_i32x2 b_hi = { sXq[warp][r][4 + h * 2 + 0], sXq[warp][r][4 + h * 2 + 1] };
        const float dx = sXd[warp][r];
        const uint8_t * tb = w_tile + (size_t) bk * tile_bytes;
        if constexpr (WTYPE == 2) {
            rfp_i32x2 a_lo, a_hi;
            float dw0_l, dw1_l;
            dev_rocmfp6_load_wmma(tb, r, h, a_lo, a_hi, dw0_l, dw1_l);
            rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_lo, b_lo, z);
            rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a_hi, b_hi, z);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw0 = __shfl(dw0_l, h * 8 + i, WAVE_SIZE);
                const float dw1 = __shfl(dw1_l, h * 8 + i, WAVE_SIZE);
                acc[i] += dx * (dw0 * (float) p0[i] + dw1 * (float) p1[i]);
            }
        } else {
            const uint32_t * q32 = (const uint32_t *) tb;
            float dw_l;
            rfp_i32x2 a_lo, a_hi;
            if constexpr (WTYPE == 1) {
                dw_l = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
                a_lo = { (int32_t) q32[(h * 2 + 0) * 16 + r], (int32_t) q32[(h * 2 + 1) * 16 + r] };
                a_hi = { (int32_t) q32[(4 + h * 2 + 0) * 16 + r], (int32_t) q32[(4 + h * 2 + 1) * 16 + r] };
            } else {
                dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                a_lo = { v0.x, v1.x };
                a_hi = { v0.y, v1.y };
            }
            rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                acc[i] += (dw * dx) * (float) p[i];
            }
        }
    }

    if (r < n_tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sRed[warp][r][h * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0 && r < n_tokens) {
        const int64_t row0 = tile * 16 + h * 8;
        float * dst = split_buf + ((int64_t) r * SK + sk) * M + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                const int col = h * 8 + i;
                dst[i] = (sRed[0][r][col] + sRed[1][r][col]) + (sRed[2][r][col] + sRed[3][r][col]);
            }
        }
    }
}

template <int WTYPE, int LR_DIM = 256>
__global__ void k_wmma_i8_hc_reduce_up_mix_q8_t16(const float * __restrict__ split_buf,
                                                  const uint8_t * __restrict__ W_up,
                                                  const float * __restrict__ xn,
                                                  float * __restrict__ inject,
                                                  float * __restrict__ out_mixed,
                                                  int32_t * __restrict__ out_qs,
                                                  float * __restrict__ out_d,
                                                  int64_t d_model, bool has_inject,
                                                  int64_t n_tokens, int SK,
                                                  float scale_dn, float scale_up, float scale_inj) {
    // Grid: (d_model / 32), Block: (32, 8) -> 8 warps = 2 warps per HC stream c (HALF VGPRs, 2x occupancy!)
    constexpr int hc = 4;
    constexpr int lr_dim = LR_DIM;
    constexpr int n_blocks_k = LR_DIM / 32;
    constexpr size_t tile_bytes = (WTYPE == 1) ? (16 * 34) : ((WTYPE == 2) ? (16 * 26) : (16 * 17));
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int     lane  = threadIdx.x; // 0..31
    const int     warp  = threadIdx.y; // 0..7
    const int     r     = lane & 15;
    const int     h     = lane >> 4;
    const int64_t tot_dn     = lr_dim + (has_inject ? hc : 0);
    const float   sc_dn_eff  = scale_dn  * 0.25f;
    const float   sc_inj_eff = scale_inj * 0.25f;

    __shared__ int32_t sLoQ[n_blocks_k][16][9];
    __shared__ float   sLoD[n_blocks_k][16];
    __shared__ float   sMix[4][16][32];

    // Phase 1: All 8 warps evenly split all (kb, tok) pairs (zero warp imbalance for LR_DIM=320!)
    const int total_pairs = n_blocks_k * (int) n_tokens;
    for (int pair = warp; pair < total_pairs; pair += 8) {
        const int kb  = pair % n_blocks_k;
        const int tok = pair / n_blocks_k;
        const int i   = kb * 32 + lane;
        float acc = 0.0f;
        for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + i];
        const float v  = acc * sc_dn_eff;
        const float sv = v / (1.0f + __expf(-v));
        dev_warp_quant_f32_to_q8(sv, lane, &sLoQ[kb][tok][0], &sLoD[kb][tok]);
    }
    const int zero_pairs = n_blocks_k * (16 - (int) n_tokens);
    for (int pair = warp; pair < zero_pairs; pair += 8) {
        const int kb  = pair % n_blocks_k;
        const int tok = (int) n_tokens + pair / n_blocks_k;
        if (lane < 8) sLoQ[kb][tok][lane] = 0;
        if (lane == 0) sLoD[kb][tok] = 0.0f;
    }
    if (has_inject && blk_d == 0 && warp == 0 && lane < hc) {
        for (int tok = 0; tok < n_tokens; ++tok) {
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + (lr_dim + lane)];
            inject[tok * hc + lane] = acc * sc_inj_eff;
        }
    }
    __syncthreads();

    // Phase 2: 8 warps -> stream c = warp >> 1 (0..3), half-tile ht = warp & 1 (0 or 1)!
    const int c  = warp >> 1;
    const int ht = warp & 1;
    const int64_t tm = (int64_t) c * (d_model / 16) + blk_d * 2 + ht;
    const uint8_t * wt = W_up + (size_t) tm * (size_t) n_blocks_k * tile_bytes;
    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

#pragma unroll
    for (int k = 0; k < n_blocks_k; ++k) {
        rfp_i32x2 b_lo = { sLoQ[k][r][h * 2 + 0], sLoQ[k][r][h * 2 + 1] };
        rfp_i32x2 b_hi = { sLoQ[k][r][4 + h * 2 + 0], sLoQ[k][r][4 + h * 2 + 1] };
        const float dx = sLoD[k][r];
        const uint8_t * tb = wt + (size_t) k * tile_bytes;
        if constexpr (WTYPE == 2) {
            rfp_i32x2 a_lo, a_hi;
            float dw0_l, dw1_l;
            dev_rocmfp6_load_wmma(tb, r, h, a_lo, a_hi, dw0_l, dw1_l);
            rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_lo, b_lo, z);
            rfp_i32x8 p1 = dev_wmma_i8_16x16x16(a_hi, b_hi, z);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw0 = __shfl(dw0_l, h * 8 + i, WAVE_SIZE);
                const float dw1 = __shfl(dw1_l, h * 8 + i, WAVE_SIZE);
                acc[i] += dx * (dw0 * (float) p0[i] + dw1 * (float) p1[i]);
            }
        } else {
            const uint32_t * q32 = (const uint32_t *) tb;
            float dw_l;
            rfp_i32x2 a_lo, a_hi;
            if constexpr (WTYPE == 1) {
                dw_l = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r]);
                a_lo = { (int32_t) q32[(h * 2 + 0) * 16 + r], (int32_t) q32[(h * 2 + 1) * 16 + r] };
                a_hi = { (int32_t) q32[(4 + h * 2 + 0) * 16 + r], (int32_t) q32[(4 + h * 2 + 1) * 16 + r] };
            } else {
                dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                a_lo = { v0.x, v1.x };
                a_hi = { v0.y, v1.y };
            }
            rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                acc[i] += (dw * dx) * (float) p[i];
            }
        }
    }

    if (r < n_tokens) {
        const float * xn_row = xn + ((int64_t) r * hc + c) * d_model + d0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = ht * 16 + h * 8 + i;
            sMix[c][r][col] = xn_row[col] / (1.0f + __expf(-(acc[i] * scale_up)));
        }
    }
    __syncthreads();

    // Phase 3: Warps 0..7 reduce across c=0..3 for tok = warp, warp+8 (< n_tokens)!
    const int64_t nblk_d = d_model / 32;
    for (int tok = warp; tok < n_tokens; tok += 8) {
        const float v = (sMix[0][tok][lane] + sMix[1][tok][lane] +
                         sMix[2][tok][lane] + sMix[3][tok][lane]) * 0.25f;
        out_mixed[(size_t) tok * (size_t) d_model + d0 + lane] = v;
        const int64_t bid = (int64_t) tok * nblk_d + blk_d;
        dev_warp_quant_f32_to_q8(v, lane, out_qs + bid * 8, out_d + bid);
    }
}

// 100% GPU-Side Zero-Sync Expert Deduplicator for T=2..16 Speculative Verification (HIP-Graph capturable!).
__global__ void k_moe_dedup_t16(const int32_t * __restrict__ topk_ids,
                                int32_t * __restrict__ d_n_uniq,
                                int32_t * __restrict__ tile_desc,
                                int32_t * __restrict__ slot_map,
                                int n_tokens, int k_used) {
    if (threadIdx.x != 0) return;
    int32_t  u_eid[128];
    uint32_t u_mask[128];
    int nu = 0;
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int sl = 0; sl < k_used; ++sl) {
            const int32_t e = topk_ids[tok * k_used + sl];
            int u = -1;
            for (int j = 0; j < nu; ++j) {
                if (u_eid[j] == e) { u = j; break; }
            }
            if (u < 0) {
                u = nu++;
                u_eid[u]  = e;
                u_mask[u] = 0u;
                for (int t2 = 0; t2 < 16; ++t2) slot_map[u * 16 + t2] = -1;
            }
            u_mask[u] |= (1u << tok);
            slot_map[u * 16 + tok] = sl;
        }
    }
    d_n_uniq[0] = nu;
    for (int u = 0; u < nu; ++u) {
        tile_desc[u * 2 + 0] = u_eid[u];
        tile_desc[u * 2 + 1] = (int32_t) u_mask[u];
    }
}

// GPU-Side Deduped T=2..16 Gate+Up+SiLU (+ Shared Expert ONCE!) using sdot4 (cnt=1) & INT8-WMMA (cnt>=2)!
__global__ void k_moe_t16_gate_up_dedup_rocmi4(const uint8_t * __restrict__ W_gate,
                                               const uint8_t * __restrict__ W_up,
                                               const uint8_t * __restrict__ W_gate_sh,
                                               const uint8_t * __restrict__ W_up_sh,
                                               const int32_t * __restrict__ x_qs,
                                               const float * __restrict__ x_d,
                                               const int32_t * __restrict__ d_n_uniq,
                                               const int32_t * __restrict__ tile_desc,
                                               const int32_t * __restrict__ slot_map,
                                               const float * __restrict__ sc_gate_arr,
                                               const float * __restrict__ sc_up_arr,
                                               float sc_gate_scalar, float sc_up_scalar,
                                               float sc_gate_sh, float sc_up_sh,
                                               float * __restrict__ out_inter,
                                               int64_t d_ff, int64_t d_model,
                                               int n_tokens, int k_used, int max_u,
                                               size_t exp_byte_stride) {
    // Grid: (d_ff / 32, max_u + 1), Block: (32, 2)
    const int u = (int) blockIdx.y;
    const bool is_sh = (u == max_u);
    if (!is_sh && u >= d_n_uniq[0]) return;

    const int e = is_sh ? 0 : tile_desc[u * 2 + 0];
    const uint32_t mask = is_sh ? ((1u << n_tokens) - 1u) : (uint32_t) tile_desc[u * 2 + 1];
    const int cnt = __popc(mask);
    const int n_slots = k_used + 1;
    const int64_t tile = (int64_t) blockIdx.x * 2 + threadIdx.y;
    const int     lane = threadIdx.x;
    const int     r    = lane & 15;
    const int     h    = lane >> 4;
    const int64_t n_blocks_k = d_model / 32;
    const int64_t q_stride   = d_model / 4;
    const int64_t d_stride   = d_model / 32;

    const uint8_t * wg_e = is_sh ? W_gate_sh : (W_gate + (size_t) e * exp_byte_stride);
    const uint8_t * wu_e = is_sh ? W_up_sh   : (W_up   + (size_t) e * exp_byte_stride);
    const float scg = is_sh ? sc_gate_sh : (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar);
    const float scu = is_sh ? sc_up_sh   : (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar);
    const size_t t_base = (size_t) tile * (size_t) n_blocks_k * (16 * 17);

    if (cnt == 1) {
        // Ultra-fast zero-LDS 1-token sdot4 path (identical efficiency to T=1!).
        const int tok = __ffs(mask) - 1;
        const int sl  = is_sh ? k_used : slot_map[u * 16 + tok];
        const int32_t * xq_t = x_qs + (size_t) tok * q_stride;
        const float *   xd_t = x_d  + (size_t) tok * d_stride;
        float ag = 0.0f, au = 0.0f;
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const float dx = xd_t[bk];
            const int32_t xq0 = xq_t[bk * 8 + h * 2 + 0];
            const int32_t xq1 = xq_t[bk * 8 + h * 2 + 1];
            const int32_t xq4 = xq_t[bk * 8 + h * 2 + 4];
            const int32_t xq5 = xq_t[bk * 8 + h * 2 + 5];
            const size_t off = t_base + (size_t) bk * (16 * 17);
            {
                const uint8_t * tb = wg_e + off;
                const uint32_t * q32 = (const uint32_t *) tb;
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                int s = dev_sdot4(v0.x, xq0, 0);
                s = dev_sdot4(v0.y, xq4, s);
                s = dev_sdot4(v1.x, xq1, s);
                s = dev_sdot4(v1.y, xq5, s);
                ag += (dev_ue4m3_to_f32(tb[256 + r]) * dx) * (float) s;
            }
            {
                const uint8_t * tb = wu_e + off;
                const uint32_t * q32 = (const uint32_t *) tb;
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                int s = dev_sdot4(v0.x, xq0, 0);
                s = dev_sdot4(v0.y, xq4, s);
                s = dev_sdot4(v1.x, xq1, s);
                s = dev_sdot4(v1.y, xq5, s);
                au += (dev_ue4m3_to_f32(tb[256 + r]) * dx) * (float) s;
            }
        }
        ag = (ag + __shfl_xor(ag, 16, WAVE_SIZE)) * scg;
        au = (au + __shfl_xor(au, 16, WAVE_SIZE)) * scu;
        if (h == 0) {
            out_inter[((size_t) tok * (size_t) n_slots + (size_t) sl) * (size_t) d_ff + tile * 16 + r] =
                (ag / (1.0f + __expf(-ag))) * au;
        }
        return;
    }

    // cnt >= 2: Single weight pass INT8-WMMA across ALL active tokens for this expert (and Shared Expert!).
    __shared__ int32_t sTok[16];
    __shared__ int32_t sXq[2][16][9];
    __shared__ float   sXd[2][16];
    const int tid = threadIdx.y * 32 + lane;
    if (tid == 0) {
        int idx = 0;
        uint32_t m = mask;
        while (m) {
            const int tk = __ffs(m) - 1;
            sTok[idx++] = tk;
            m &= (m - 1u);
        }
        while (idx < 16) sTok[idx++] = -1;
    }
    __syncthreads();

    rfp_f32x8 cg = {0,0,0,0,0,0,0,0};
    rfp_f32x8 cu = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

    for (int64_t bk0 = 0; bk0 < n_blocks_k; bk0 += 2) {
        const int kb  = tid >> 5;
        const int loc = tid & 31;
        const int bn  = loc >> 1;
        const int c4  = (loc & 1) * 4;
        const int tok = sTok[bn];
        if (bk0 + kb < n_blocks_k && tok >= 0) {
            *((uint4 *) (&sXq[kb][bn][c4])) = *((const uint4 *) (x_qs + (size_t) tok * q_stride + (bk0 + kb) * 8 + c4));
            if ((loc & 1) == 0) sXd[kb][bn] = x_d[(size_t) tok * d_stride + (bk0 + kb)];
        } else {
            *((uint4 *) (&sXq[kb][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
            if ((loc & 1) == 0) sXd[kb][bn] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            if (bk0 + kk < n_blocks_k) {
                rfp_i32x2 b_lo = { sXq[kk][r][h * 2 + 0], sXq[kk][r][h * 2 + 1] };
                rfp_i32x2 b_hi = { sXq[kk][r][4 + h * 2 + 0], sXq[kk][r][4 + h * 2 + 1] };
                const float dx = sXd[kk][r];
                const size_t off = t_base + (size_t) (bk0 + kk) * (16 * 17);
                {
                    const uint8_t * tb = wg_e + off;
                    const float dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                    const uint32_t * q32 = (const uint32_t *) tb;
                    const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                    const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                    rfp_i32x2 a_lo = { v0.x, v1.x }, a_hi = { v0.y, v1.y };
                    rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
                    for (int i = 0; i < 8; ++i) cg[i] += (__shfl(dw_l, h * 8 + i, WAVE_SIZE) * dx) * (float) p[i];
                }
                {
                    const uint8_t * tb = wu_e + off;
                    const float dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                    const uint32_t * q32 = (const uint32_t *) tb;
                    const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                    const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                    rfp_i32x2 a_lo = { v0.x, v1.x }, a_hi = { v0.y, v1.y };
                    rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
                    for (int i = 0; i < 8; ++i) cu[i] += (__shfl(dw_l, h * 8 + i, WAVE_SIZE) * dx) * (float) p[i];
                }
            }
        }
        __syncthreads();
    }

    if (r < cnt) {
        const int tok = sTok[r];
        const int sl  = is_sh ? k_used : slot_map[u * 16 + tok];
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gv = cg[i] * scg;
            o[i] = (gv / (1.0f + __expf(-gv))) * (cu[i] * scu);
        }
        float4 * dst4 = (float4 *) (out_inter + ((size_t) tok * (size_t) n_slots + (size_t) sl) * (size_t) d_ff + tile * 16 + h * 8);
        dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
        dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
}

// GPU-Side Deduped T=2..16 Down Proj (+ Shared Expert ONCE!) using sdot4 (cnt=1) & INT8-WMMA (cnt>=2)!
__global__ void k_moe_t16_down_dedup_rocmi4(const uint8_t * __restrict__ W_down,
                                            const uint8_t * __restrict__ W_down_sh,
                                            const int32_t * __restrict__ h_qs,
                                            const float * __restrict__ h_d,
                                            const int32_t * __restrict__ d_n_uniq,
                                            const int32_t * __restrict__ tile_desc,
                                            const int32_t * __restrict__ slot_map,
                                            const float * __restrict__ sc_down_arr,
                                            float sc_down_scalar, float sc_down_sh,
                                            float * __restrict__ out_buf,
                                            int64_t d_model, int64_t d_ff,
                                            int n_tokens, int k_used, int max_u,
                                            size_t exp_byte_stride) {
    // Grid: (d_model / 32, max_u + 1), Block: (32, 2)
    const int u = (int) blockIdx.y;
    const bool is_sh = (u == max_u);
    if (!is_sh && u >= d_n_uniq[0]) return;

    const int e = is_sh ? 0 : tile_desc[u * 2 + 0];
    const uint32_t mask = is_sh ? ((1u << n_tokens) - 1u) : (uint32_t) tile_desc[u * 2 + 1];
    const int cnt = __popc(mask);
    const int n_slots = k_used + 1;
    const int64_t tile = (int64_t) blockIdx.x * 2 + threadIdx.y;
    const int     lane = threadIdx.x;
    const int     r    = lane & 15;
    const int     h    = lane >> 4;
    const int64_t n_blocks_k = d_ff / 32;
    const int64_t q_stride   = d_ff / 4;
    const int64_t d_stride   = d_ff / 32;

    const uint8_t * wd_e = is_sh ? W_down_sh : (W_down + (size_t) e * exp_byte_stride);
    const float scd = is_sh ? sc_down_sh : (sc_down_arr ? sc_down_arr[e] : sc_down_scalar);
    const size_t t_base = (size_t) tile * (size_t) n_blocks_k * (16 * 17);

    if (cnt == 1) {
        const int tok = __ffs(mask) - 1;
        const int sl  = is_sh ? k_used : slot_map[u * 16 + tok];
        const size_t ent = (size_t) tok * (size_t) n_slots + (size_t) sl;
        const int32_t * hq_t = h_qs + ent * q_stride;
        const float *   hd_t = h_d  + ent * d_stride;
        float acc = 0.0f;
        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tb = wd_e + t_base + (size_t) bk * (16 * 17);
            const uint32_t * q32 = (const uint32_t *) tb;
            const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
            const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
            int s = dev_sdot4(v0.x, hq_t[bk * 8 + h * 2 + 0], 0);
            s = dev_sdot4(v0.y, hq_t[bk * 8 + h * 2 + 4], s);
            s = dev_sdot4(v1.x, hq_t[bk * 8 + h * 2 + 1], s);
            s = dev_sdot4(v1.y, hq_t[bk * 8 + h * 2 + 5], s);
            acc += (dev_ue4m3_to_f32(tb[256 + r]) * hd_t[bk]) * (float) s;
        }
        acc = (acc + __shfl_xor(acc, 16, WAVE_SIZE)) * scd;
        if (h == 0) {
            out_buf[ent * (size_t) d_model + tile * 16 + r] = acc;
        }
        return;
    }

    __shared__ int32_t sEnt[16];
    __shared__ int32_t sXq[2][16][9];
    __shared__ float   sXd[2][16];
    const int tid = threadIdx.y * 32 + lane;
    if (tid == 0) {
        int idx = 0;
        uint32_t m = mask;
        while (m) {
            const int tk = __ffs(m) - 1;
            const int sl = is_sh ? k_used : slot_map[u * 16 + tk];
            sEnt[idx++] = tk * n_slots + sl;
            m &= (m - 1u);
        }
        while (idx < 16) sEnt[idx++] = -1;
    }
    __syncthreads();

    rfp_f32x8 acc = {0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

    for (int64_t bk0 = 0; bk0 < n_blocks_k; bk0 += 2) {
        const int kb  = tid >> 5;
        const int loc = tid & 31;
        const int bn  = loc >> 1;
        const int c4  = (loc & 1) * 4;
        const int ent = sEnt[bn];
        if (bk0 + kb < n_blocks_k && ent >= 0) {
            *((uint4 *) (&sXq[kb][bn][c4])) = *((const uint4 *) (h_qs + (size_t) ent * q_stride + (bk0 + kb) * 8 + c4));
            if ((loc & 1) == 0) sXd[kb][bn] = h_d[(size_t) ent * d_stride + (bk0 + kb)];
        } else {
            *((uint4 *) (&sXq[kb][bn][c4])) = make_uint4(0u, 0u, 0u, 0u);
            if ((loc & 1) == 0) sXd[kb][bn] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            if (bk0 + kk < n_blocks_k) {
                rfp_i32x2 b_lo = { sXq[kk][r][h * 2 + 0], sXq[kk][r][h * 2 + 1] };
                rfp_i32x2 b_hi = { sXq[kk][r][4 + h * 2 + 0], sXq[kk][r][4 + h * 2 + 1] };
                const float dx = sXd[kk][r];
                const uint8_t * tb = wd_e + t_base + (size_t) (bk0 + kk) * (16 * 17);
                const float dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const uint32_t * q32 = (const uint32_t *) tb;
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 0) * 16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h * 2 + 1) * 16 + r]);
                rfp_i32x2 a_lo = { v0.x, v1.x }, a_hi = { v0.y, v1.y };
                rfp_i32x8 p = dev_wmma_i8_16x16x16(a_hi, b_hi, dev_wmma_i8_16x16x16(a_lo, b_lo, z));
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += (__shfl(dw_l, h * 8 + i, WAVE_SIZE) * dx) * (float) p[i];
            }
        }
        __syncthreads();
    }

    if (r < cnt) {
        const size_t ent = (size_t) sEnt[r];
        float4 * dst4 = (float4 *) (out_buf + ent * (size_t) d_model + tile * 16 + h * 8);
        dst4[0] = make_float4(acc[0] * scd, acc[1] * scd, acc[2] * scd, acc[3] * scd);
        dst4[1] = make_float4(acc[4] * scd, acc[5] * scd, acc[6] * scd, acc[7] * scd);
    }
}

__global__ void k_moe_reduce_t16_shexp(const float * __restrict__ expert_out,
                                       const float * __restrict__ topk_weights,
                                       const float * __restrict__ shexp_gate,
                                       float * __restrict__ Y,
                                       int n_tokens, int k_used, int64_t d_model) {
    const int tok = (int) blockIdx.y;
    const int64_t c4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4 = d_model / 4;
    if (tok >= n_tokens || c4 >= d4) return;
    const int n_slots = k_used + 1;
    const float4 * base4 = (const float4 *) (expert_out + (size_t) tok * (size_t) n_slots * (size_t) d_model);
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    for (int sl = 0; sl < k_used; ++sl) {
        const float w = topk_weights[tok * k_used + sl];
        const float4 v = base4[(size_t) sl * (size_t) d4 + c4];
        ax += v.x * w; ay += v.y * w; az += v.z * w; aw += v.w * w;
    }
    const float wsh = shexp_gate[tok];
    const float4 vs = base4[(size_t) k_used * (size_t) d4 + c4];
    ax += vs.x * wsh; ay += vs.y * wsh; az += vs.z * wsh; aw += vs.w * wsh;
    ((float4 *) (Y + (size_t) tok * (size_t) d_model))[c4] = make_float4(ax, ay, az, aw);
}

// 100% GPU-Side Zero-Sync MoE Prefix-Sum + 64-Token Tile Descriptor Builder + Scatter Sort!
__global__ void k_moe_prefix_and_tiles(const int32_t * __restrict__ expert_counts,
                                       int32_t * __restrict__ expert_offs,
                                       int32_t * __restrict__ cur_off,
                                       int32_t * __restrict__ tile_desc,
                                       int32_t * __restrict__ d_n_tiles,
                                       int n_experts) {
    // Block: (512) -> supports up to 512 experts with ZERO host sync!
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..15

    const int32_t c_e  = (tid < n_experts) ? expert_counts[tid] : 0;
    const int32_t nt_e = (c_e + 63) >> 6;

    // Warp inclusive prefix scan for both c_e and nt_e
    int32_t w_c  = c_e;
    int32_t w_nt = nt_e;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t oc  = __shfl_up(w_c,  d, WAVE_SIZE);
        const int32_t ont = __shfl_up(w_nt, d, WAVE_SIZE);
        if (lane >= d) { w_c += oc; w_nt += ont; }
    }

    __shared__ int32_t s_wc[16], s_wnt[16];
    if (lane == 31) { s_wc[warp] = w_c; s_wnt[warp] = w_nt; }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 16) ? s_wc[lane] : 0;
        int32_t bnt = (lane < 16) ? s_wnt[lane] : 0;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int32_t oc  = __shfl_up(bc,  d, WAVE_SIZE);
            const int32_t ont = __shfl_up(bnt, d, WAVE_SIZE);
            if (lane >= d) { bc += oc; bnt += ont; }
        }
        if (lane < 16) {
            s_wc[lane]  = bc  - s_wc[lane];
            s_wnt[lane] = bnt - s_wnt[lane];
        }
    }
    __syncthreads();

    const int32_t off_e  = (w_c  - c_e)  + s_wc[warp];
    const int32_t toff_e = (w_nt - nt_e) + s_wnt[warp];

    if (tid < n_experts) {
        expert_offs[tid] = off_e;
        cur_off[tid]     = off_e;
        for (int j = 0; j < nt_e; ++j) {
            const int td = toff_e + j;
            tile_desc[td * 3 + 0] = tid;
            tile_desc[td * 3 + 1] = off_e + j * 64;
            tile_desc[td * 3 + 2] = min(64, c_e - j * 64);
        }
        if (tid == n_experts - 1) {
            expert_offs[n_experts] = off_e + c_e;
            d_n_tiles[0]           = toff_e + nt_e;
        }
    }
}

__global__ void k_moe_scatter_sort(const int32_t * __restrict__ topk_ids,
                                   int32_t * __restrict__ cur_off,
                                   int32_t * __restrict__ sorted_idx,
                                   int32_t * __restrict__ inv_idx,
                                   int n_entries) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_entries) return;
    const int e   = topk_ids[i];
    const int dst = atomicAdd(&cur_off[e], 1);
    sorted_idx[dst] = i;
    inv_idx[i]      = dst;
}

// 4-Warp (128 thr) BK=2 Zero-Sync INT8-WMMA Gate+Up+SiLU (+ Fused Direct Q8 Epilogue!)
// 1 warp unpacks W ONCE and reuses across all 4 N-tiles (64 tokens) -> 2x fewer weight unpacks & shuffles!
template <bool fuse_q8>
__global__ void k_wmma_i8_moe_gate_up_rocmi4(const uint8_t * __restrict__ W_gate,
                                                                    const uint8_t * __restrict__ W_up,
                                                                    const int32_t * __restrict__ x_qs,
                                                                    const float * __restrict__ x_d,
                                                                    const int32_t * __restrict__ sorted_idx,
                                                                    const int32_t * __restrict__ tile_desc,
                                                                    const int32_t * __restrict__ d_n_tiles,
                                                                    const float * __restrict__ sc_gate_arr,
                                                                    const float * __restrict__ sc_up_arr,
                                                                    float sc_gate_scalar, float sc_up_scalar,
                                                                    float * __restrict__ out_inter,
                                                                    int32_t * __restrict__ out_qs,
                                                                    float * __restrict__ out_d,
                                                                    int64_t M, int64_t K, int k_used, size_t exp_byte_stride) {
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2]; // 1..64
    const int warp = (int) threadIdx.y;     // 0..3
    const int lane = (int) threadIdx.x;     // 0..31
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm   = (int) blockIdx.x * 4 + warp;
    const int tid  = warp * 32 + lane;      // 0..127
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;

    __shared__ int32_t sTok[64];
    __shared__ union {
        struct { int32_t q[2][64][9]; float d[2][64]; } x;
        float out[16][65];
    } smem;

    if (tid < 64) sTok[tid] = (tid < cnt) ? (sorted_idx[ent0 + tid] / k_used) : -1;
    __syncthreads();

    rfp_f32x8 cg0={0,0,0,0,0,0,0,0}, cg1={0,0,0,0,0,0,0,0}, cg2={0,0,0,0,0,0,0,0}, cg3={0,0,0,0,0,0,0,0};
    rfp_f32x8 cu0={0,0,0,0,0,0,0,0}, cu1={0,0,0,0,0,0,0,0}, cu2={0,0,0,0,0,0,0,0}, cu3={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

    const int bn_ld  = tid >> 1;      // 0..63
    const int c4_ld  = (tid & 1) * 4; // 0 or 4
    const int tok_ld = sTok[bn_ld];
    const bool has1  = (cnt > 16);
    const bool has2  = (cnt > 32);
    const bool has3  = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; bk += 2) {
        if (tok_ld >= 0) {
            const int32_t * xp0 = x_qs + (size_t) tok_ld * q_stride + bk * 8 + c4_ld;
            *((uint4 *) (&smem.x.q[0][bn_ld][c4_ld])) = *((const uint4 *) (xp0));
            *((uint4 *) (&smem.x.q[1][bn_ld][c4_ld])) = *((const uint4 *) (xp0 + 8));
            if (c4_ld == 0) {
                const float * dp0 = x_d + (size_t) tok_ld * n_blocks_k + bk;
                smem.x.d[0][bn_ld] = dp0[0];
                smem.x.d[1][bn_ld] = dp0[1];
            }
        } else {
            *((uint4 *) (&smem.x.q[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            *((uint4 *) (&smem.x.q[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            if (c4_ld == 0) { smem.x.d[0][bn_ld] = 0.0f; smem.x.d[1][bn_ld] = 0.0f; }
        }
        __syncthreads();

#pragma nounroll
        for (int kb = 0; kb < 2; ++kb) {
            const rfp_i32x2 b0_lo = { smem.x.q[kb][0*16+r][h*2+0], smem.x.q[kb][0*16+r][h*2+1] };
            const rfp_i32x2 b0_hi = { smem.x.q[kb][0*16+r][4+h*2+0], smem.x.q[kb][0*16+r][4+h*2+1] };
            const rfp_i32x2 b1_lo = { smem.x.q[kb][1*16+r][h*2+0], smem.x.q[kb][1*16+r][h*2+1] };
            const rfp_i32x2 b1_hi = { smem.x.q[kb][1*16+r][4+h*2+0], smem.x.q[kb][1*16+r][4+h*2+1] };
            const rfp_i32x2 b2_lo = { smem.x.q[kb][2*16+r][h*2+0], smem.x.q[kb][2*16+r][h*2+1] };
            const rfp_i32x2 b2_hi = { smem.x.q[kb][2*16+r][4+h*2+0], smem.x.q[kb][2*16+r][4+h*2+1] };
            const rfp_i32x2 b3_lo = { smem.x.q[kb][3*16+r][h*2+0], smem.x.q[kb][3*16+r][h*2+1] };
            const rfp_i32x2 b3_hi = { smem.x.q[kb][3*16+r][4+h*2+0], smem.x.q[kb][3*16+r][4+h*2+1] };
            const float dx0 = smem.x.d[kb][0*16+r], dx1 = smem.x.d[kb][1*16+r];
            const float dx2 = smem.x.d[kb][2*16+r], dx3 = smem.x.d[kb][3*16+r];
            const size_t tb_off = ((size_t) tm * (size_t) n_blocks_k + (size_t) (bk + kb)) * (16 * 17);

            auto do_w = [&](const uint8_t * Wp, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                const uint8_t * tb = Wp + tb_off;
                const float dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const uint32_t * q32 = (const uint32_t *) tb;
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h*2+0)*16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h*2+1)*16 + r]);
                const rfp_i32x2 a_lo = { v0.x, v1.x }, a_hi = { v0.y, v1.y };
                const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                    a0[i] += (dw * dx0) * (float) p0[i];
                    if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                    if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                    if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                }
            };
            do_w(wg_e, cg0, cg1, cg2, cg3);
            do_w(wu_e, cu0, cu1, cu2, cu3);
        }
        __syncthreads();
    }

    const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
    const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;

    if constexpr (fuse_q8) {
        const int64_t q_out_stride = M / 4;
        const int64_t d_out_stride = M / 32;
        const int64_t blk_b32_base = (int64_t) blockIdx.x * 2;
        const int col0 = warp * 16 + h * 8;
        auto emit_q8_nt = [&](int nt, rfp_f32x8 g, rfp_f32x8 u) {
            if (nt * 16 >= cnt) return;
            if (nt * 16 + r < cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = g[i] * scg;
                    smem.out[r][col0 + i] = (gv / (1.0f + __expf(-gv))) * (u[i] * scu);
                }
            }
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int blk_idx = iter * 4 + warp; // 0..31 (16 tokens x 2 b32)
                const int t_loc   = blk_idx >> 1;
                const int b32     = blk_idx & 1;
                const int c_off   = nt * 16 + t_loc;
                if (c_off < cnt) {
                    const float v = smem.out[t_loc][b32 * 32 + lane];
                    const size_t ent = (size_t) (ent0 + c_off);
                    const int64_t dst_b32 = blk_b32_base + b32;
                    dev_warp_quant_f32_to_q8(v, lane,
                        out_qs + ent * q_out_stride + dst_b32 * 8,
                        out_d  + ent * d_out_stride + dst_b32);
                }
            }
            __syncthreads();
        };
        emit_q8_nt(0, cg0, cu0);
        emit_q8_nt(1, cg1, cu1);
        emit_q8_nt(2, cg2, cu2);
        emit_q8_nt(3, cg3, cu3);
    } else {
        const int64_t row0 = (int64_t) tm * 16 + h * 8;
        auto store_nt = [&](int nt, rfp_f32x8 g, rfp_f32x8 u) {
            const int c_off = nt * 16 + r;
            if (c_off < cnt) {
                float o[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = g[i] * scg;
                    o[i] = (gv / (1.0f + __expf(-gv))) * (u[i] * scu);
                }
                float4 * dst4 = (float4 *) (out_inter + (size_t) (ent0 + c_off) * (size_t) M + row0);
                dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
                dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
            }
        };
        store_nt(0, cg0, cu0); store_nt(1, cg1, cu1);
        store_nt(2, cg2, cu2); store_nt(3, cg3, cu3);
    }
}

__global__ void k_wmma_i8_moe_down_rocmi4(const uint8_t * __restrict__ W_down,
                                                                 const int32_t * __restrict__ h_qs,
                                                                 const float * __restrict__ h_d,
                                                                 const int32_t * __restrict__ tile_desc,
                                                                 const int32_t * __restrict__ d_n_tiles,
                                                                 const float * __restrict__ sc_down_arr,
                                                                 float sc_down_scalar,
                                                                 uint16_t * __restrict__ out_bf16,
                                                                 int64_t M, int64_t K, size_t exp_byte_stride) {
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2];
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm0  = ((int) blockIdx.x * 4 + warp) * 2;
    const int tid  = warp * 32 + lane;
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;

    __shared__ int32_t sXq[2][64][9];
    __shared__ float   sXd[2][64];

    rfp_f32x8 c00={0,0,0,0,0,0,0,0}, c01={0,0,0,0,0,0,0,0}, c02={0,0,0,0,0,0,0,0}, c03={0,0,0,0,0,0,0,0};
    rfp_f32x8 c10={0,0,0,0,0,0,0,0}, c11={0,0,0,0,0,0,0,0}, c12={0,0,0,0,0,0,0,0}, c13={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const int bn_ld = tid >> 1;
    const int c4_ld = (tid & 1) * 4;
    const bool has1 = (cnt > 16);
    const bool has2 = (cnt > 32);
    const bool has3 = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; bk += 2) {
        if (bn_ld < cnt) {
            const size_t ent = (size_t) (ent0 + bn_ld);
            const int32_t * hp0 = h_qs + ent * q_stride + bk * 8 + c4_ld;
            *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = *((const uint4 *) (hp0));
            *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = *((const uint4 *) (hp0 + 8));
            if (c4_ld == 0) {
                const float * dp0 = h_d + ent * n_blocks_k + bk;
                sXd[0][bn_ld] = dp0[0];
                sXd[1][bn_ld] = dp0[1];
            }
        } else {
            *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            if (c4_ld == 0) { sXd[0][bn_ld] = 0.0f; sXd[1][bn_ld] = 0.0f; }
        }
        __syncthreads();

#pragma nounroll
        for (int kb = 0; kb < 2; ++kb) {
            const rfp_i32x2 b0_lo = { sXq[kb][0*16+r][h*2+0], sXq[kb][0*16+r][h*2+1] };
            const rfp_i32x2 b0_hi = { sXq[kb][0*16+r][4+h*2+0], sXq[kb][0*16+r][4+h*2+1] };
            const rfp_i32x2 b1_lo = { sXq[kb][1*16+r][h*2+0], sXq[kb][1*16+r][h*2+1] };
            const rfp_i32x2 b1_hi = { sXq[kb][1*16+r][4+h*2+0], sXq[kb][1*16+r][4+h*2+1] };
            const rfp_i32x2 b2_lo = { sXq[kb][2*16+r][h*2+0], sXq[kb][2*16+r][h*2+1] };
            const rfp_i32x2 b2_hi = { sXq[kb][2*16+r][4+h*2+0], sXq[kb][2*16+r][4+h*2+1] };
            const rfp_i32x2 b3_lo = { sXq[kb][3*16+r][h*2+0], sXq[kb][3*16+r][h*2+1] };
            const rfp_i32x2 b3_hi = { sXq[kb][3*16+r][4+h*2+0], sXq[kb][3*16+r][4+h*2+1] };
            const float dx0 = sXd[kb][0*16+r], dx1 = sXd[kb][1*16+r];
            const float dx2 = sXd[kb][2*16+r], dx3 = sXd[kb][3*16+r];

            auto do_mtile = [&](int tm, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                const uint8_t * tb = wd_e + ((size_t) tm * (size_t) n_blocks_k + (size_t) (bk + kb)) * (16 * 17);
                const float dw_l = dev_ue4m3_to_f32(tb[256 + r]);
                const uint32_t * q32 = (const uint32_t *) tb;
                const int2 v0 = dev_rocmi4_unpack_nibbles(q32[(h*2+0)*16 + r]);
                const int2 v1 = dev_rocmi4_unpack_nibbles(q32[(h*2+1)*16 + r]);
                const rfp_i32x2 a_lo = { v0.x, v1.x }, a_hi = { v0.y, v1.y };
                const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                    a0[i] += (dw * dx0) * (float) p0[i];
                    if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                    if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                    if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                }
            };
            do_mtile(tm0 + 0, c00, c01, c02, c03);
            do_mtile(tm0 + 1, c10, c11, c12, c13);
        }
        __syncthreads();
    }

    const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
    auto store_m = [&](int tm, int nt, rfp_f32x8 v) {
        const int c_off = nt * 16 + r;
        if (c_off < cnt) {
            uint2 * dst2 = (uint2 *) (out_bf16 + (size_t) (ent0 + c_off) * (size_t) M + (int64_t) tm * 16 + h * 8);
            const uint32_t w0 = (uint32_t) dev_f32_to_bf16_bits(v[0]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[1]*scd) << 16);
            const uint32_t w1 = (uint32_t) dev_f32_to_bf16_bits(v[2]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[3]*scd) << 16);
            const uint32_t w2 = (uint32_t) dev_f32_to_bf16_bits(v[4]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[5]*scd) << 16);
            const uint32_t w3 = (uint32_t) dev_f32_to_bf16_bits(v[6]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[7]*scd) << 16);
            dst2[0] = make_uint2(w0, w1);
            dst2[1] = make_uint2(w2, w3);
        }
    };
    store_m(tm0+0, 0, c00); store_m(tm0+0, 1, c01); store_m(tm0+0, 2, c02); store_m(tm0+0, 3, c03);
    store_m(tm0+1, 0, c10); store_m(tm0+1, 1, c11); store_m(tm0+1, 2, c12); store_m(tm0+1, 3, c13);
}

// Native RDNA4 (gfx1201) Zero-Sync INT8-WMMA Gate+Up+SiLU for Q2_0_ROCME8 (2.25 bpw, 1-to-1 group->WMMA mapping!).
template <bool fuse_q8>
__global__ void k_wmma_i8_moe_gate_up_rocme8(const uint8_t * __restrict__ W_gate,
                                             const uint8_t * __restrict__ W_up,
                                             const int32_t * __restrict__ x_qs,
                                             const float * __restrict__ x_d,
                                             const int32_t * __restrict__ sorted_idx,
                                             const int32_t * __restrict__ tile_desc,
                                             const int32_t * __restrict__ d_n_tiles,
                                             const float * __restrict__ sc_gate_arr,
                                             const float * __restrict__ sc_up_arr,
                                             float sc_gate_scalar, float sc_up_scalar,
                                             float * __restrict__ out_inter,
                                             int32_t * __restrict__ out_qs,
                                             float * __restrict__ out_d,
                                             int64_t M, int64_t K, int k_used, size_t exp_byte_stride) {
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2];
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm   = (int) blockIdx.x * 4 + warp;
    const int tid  = warp * 32 + lane;
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int sh_lo = h * 8;
    const int sh_hi = (h + 2) * 8;

    const uint8_t * wg_e = W_gate + (size_t) e * exp_byte_stride;
    const uint8_t * wu_e = W_up   + (size_t) e * exp_byte_stride;

    __shared__ int32_t sTok[64];
    __shared__ union {
        struct { int32_t q[2][64][9]; float d[2][64]; } x;
        float out[16][65];
    } smem;

    if (tid < 64) sTok[tid] = (tid < cnt) ? (sorted_idx[ent0 + tid] / k_used) : -1;
    __syncthreads();

    rfp_f32x8 cg0={0,0,0,0,0,0,0,0}, cg1={0,0,0,0,0,0,0,0}, cg2={0,0,0,0,0,0,0,0}, cg3={0,0,0,0,0,0,0,0};
    rfp_f32x8 cu0={0,0,0,0,0,0,0,0}, cu1={0,0,0,0,0,0,0,0}, cu2={0,0,0,0,0,0,0,0}, cu3={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};

    const int bn_ld  = tid >> 1;
    const int c4_ld  = (tid & 1) * 4;
    const int tok_ld = sTok[bn_ld];
    const bool has1  = (cnt > 16);
    const bool has2  = (cnt > 32);
    const bool has3  = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; bk += 2) {
        if (tok_ld >= 0) {
            const int32_t * xp0 = x_qs + (size_t) tok_ld * q_stride + bk * 8 + c4_ld;
            *((uint4 *) (&smem.x.q[0][bn_ld][c4_ld])) = *((const uint4 *) (xp0));
            *((uint4 *) (&smem.x.q[1][bn_ld][c4_ld])) = *((const uint4 *) (xp0 + 8));
            if (c4_ld == 0) {
                const float * dp0 = x_d + (size_t) tok_ld * n_blocks_k + bk;
                smem.x.d[0][bn_ld] = dp0[0];
                smem.x.d[1][bn_ld] = dp0[1];
            }
        } else {
            *((uint4 *) (&smem.x.q[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            *((uint4 *) (&smem.x.q[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            if (c4_ld == 0) { smem.x.d[0][bn_ld] = 0.0f; smem.x.d[1][bn_ld] = 0.0f; }
        }
        __syncthreads();

#pragma nounroll
        for (int kb = 0; kb < 2; ++kb) {
            const rfp_i32x2 b0_lo = { smem.x.q[kb][0*16+r][h*2+0], smem.x.q[kb][0*16+r][h*2+1] };
            const rfp_i32x2 b0_hi = { smem.x.q[kb][0*16+r][4+h*2+0], smem.x.q[kb][0*16+r][4+h*2+1] };
            const rfp_i32x2 b1_lo = { smem.x.q[kb][1*16+r][h*2+0], smem.x.q[kb][1*16+r][h*2+1] };
            const rfp_i32x2 b1_hi = { smem.x.q[kb][1*16+r][4+h*2+0], smem.x.q[kb][1*16+r][4+h*2+1] };
            const rfp_i32x2 b2_lo = { smem.x.q[kb][2*16+r][h*2+0], smem.x.q[kb][2*16+r][h*2+1] };
            const rfp_i32x2 b2_hi = { smem.x.q[kb][2*16+r][4+h*2+0], smem.x.q[kb][2*16+r][4+h*2+1] };
            const rfp_i32x2 b3_lo = { smem.x.q[kb][3*16+r][h*2+0], smem.x.q[kb][3*16+r][h*2+1] };
            const rfp_i32x2 b3_hi = { smem.x.q[kb][3*16+r][4+h*2+0], smem.x.q[kb][3*16+r][4+h*2+1] };
            const float dx0 = smem.x.d[kb][0*16+r], dx1 = smem.x.d[kb][1*16+r];
            const float dx2 = smem.x.d[kb][2*16+r], dx3 = smem.x.d[kb][3*16+r];
            const size_t tb_off = ((size_t) tm * (size_t) n_blocks_k + (size_t) (bk + kb)) * (16 * 9);

            auto do_w = [&](const uint8_t * Wp, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                const uint8_t * tb = Wp + tb_off;
                const uint32_t sv  = ((const uint32_t *) tb)[r];
                const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
                const float dw_l   = dev_ue4m3_to_f32(tb[128 + r]);
                const int2 vlo = dev_rocme8_unpack8((uint8_t) ((sv >> sh_lo) & 0xFFu), (uint8_t) ((iv >> sh_lo) & 0xFFu));
                const int2 vhi = dev_rocme8_unpack8((uint8_t) ((sv >> sh_hi) & 0xFFu), (uint8_t) ((iv >> sh_hi) & 0xFFu));
                const rfp_i32x2 a_lo = { vlo.x, vlo.y }, a_hi = { vhi.x, vhi.y };
                const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                    a0[i] += (dw * dx0) * (float) p0[i];
                    if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                    if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                    if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                }
            };
            do_w(wg_e, cg0, cg1, cg2, cg3);
            do_w(wu_e, cu0, cu1, cu2, cu3);
        }
        __syncthreads();
    }

    const float scg = (sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar) * ROCME8_SCALE_SHIFT;
    const float scu = (sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar)   * ROCME8_SCALE_SHIFT;

    if constexpr (fuse_q8) {
        const int64_t q_out_stride = M / 4;
        const int64_t d_out_stride = M / 32;
        const int64_t blk_b32_base = (int64_t) blockIdx.x * 2;
        const int col0 = warp * 16 + h * 8;
        auto emit_q8_nt = [&](int nt, rfp_f32x8 g, rfp_f32x8 u) {
            if (nt * 16 >= cnt) return;
            if (nt * 16 + r < cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = g[i] * scg;
                    smem.out[r][col0 + i] = (gv / (1.0f + __expf(-gv))) * (u[i] * scu);
                }
            }
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int blk_idx = iter * 4 + warp;
                const int t_loc   = blk_idx >> 1;
                const int b32     = blk_idx & 1;
                const int c_off   = nt * 16 + t_loc;
                if (c_off < cnt) {
                    const float v = smem.out[t_loc][b32 * 32 + lane];
                    const size_t ent = (size_t) (ent0 + c_off);
                    const int64_t dst_b32 = blk_b32_base + b32;
                    dev_warp_quant_f32_to_q8(v, lane,
                        out_qs + ent * q_out_stride + dst_b32 * 8,
                        out_d  + ent * d_out_stride + dst_b32);
                }
            }
            __syncthreads();
        };
        emit_q8_nt(0, cg0, cu0);
        emit_q8_nt(1, cg1, cu1);
        emit_q8_nt(2, cg2, cu2);
        emit_q8_nt(3, cg3, cu3);
    } else {
        const int64_t row0 = (int64_t) tm * 16 + h * 8;
        auto store_nt = [&](int nt, rfp_f32x8 g, rfp_f32x8 u) {
            const int c_off = nt * 16 + r;
            if (c_off < cnt) {
                float o[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = g[i] * scg;
                    o[i] = (gv / (1.0f + __expf(-gv))) * (u[i] * scu);
                }
                float4 * dst4 = (float4 *) (out_inter + (size_t) (ent0 + c_off) * (size_t) M + row0);
                dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
                dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
            }
        };
        store_nt(0, cg0, cu0); store_nt(1, cg1, cu1);
        store_nt(2, cg2, cu2); store_nt(3, cg3, cu3);
    }
}

__global__ void k_wmma_i8_moe_down_rocme8(const uint8_t * __restrict__ W_down,
                                          const int32_t * __restrict__ h_qs,
                                          const float * __restrict__ h_d,
                                          const int32_t * __restrict__ tile_desc,
                                          const int32_t * __restrict__ d_n_tiles,
                                          const float * __restrict__ sc_down_arr,
                                          float sc_down_scalar,
                                          uint16_t * __restrict__ out_bf16,
                                          int64_t M, int64_t K, size_t exp_byte_stride) {
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2];
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm0  = ((int) blockIdx.x * 4 + warp) * 2;
    const int tid  = warp * 32 + lane;
    const int64_t n_blocks_k = K / 32;
    const int64_t q_stride   = K / 4;
    const int sh_lo = h * 8;
    const int sh_hi = (h + 2) * 8;
    const uint8_t * wd_e = W_down + (size_t) e * exp_byte_stride;

    __shared__ int32_t sXq[2][64][9];
    __shared__ float   sXd[2][64];

    rfp_f32x8 c00={0,0,0,0,0,0,0,0}, c01={0,0,0,0,0,0,0,0}, c02={0,0,0,0,0,0,0,0}, c03={0,0,0,0,0,0,0,0};
    rfp_f32x8 c10={0,0,0,0,0,0,0,0}, c11={0,0,0,0,0,0,0,0}, c12={0,0,0,0,0,0,0,0}, c13={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const int bn_ld = tid >> 1;
    const int c4_ld = (tid & 1) * 4;
    const bool has1 = (cnt > 16);
    const bool has2 = (cnt > 32);
    const bool has3 = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; bk += 2) {
        if (bn_ld < cnt) {
            const size_t ent = (size_t) (ent0 + bn_ld);
            const int32_t * hp0 = h_qs + ent * q_stride + bk * 8 + c4_ld;
            *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = *((const uint4 *) (hp0));
            *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = *((const uint4 *) (hp0 + 8));
            if (c4_ld == 0) {
                const float * dp0 = h_d + ent * n_blocks_k + bk;
                sXd[0][bn_ld] = dp0[0];
                sXd[1][bn_ld] = dp0[1];
            }
        } else {
            *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
            if (c4_ld == 0) { sXd[0][bn_ld] = 0.0f; sXd[1][bn_ld] = 0.0f; }
        }
        __syncthreads();

#pragma nounroll
        for (int kb = 0; kb < 2; ++kb) {
            const rfp_i32x2 b0_lo = { sXq[kb][0*16+r][h*2+0], sXq[kb][0*16+r][h*2+1] };
            const rfp_i32x2 b0_hi = { sXq[kb][0*16+r][4+h*2+0], sXq[kb][0*16+r][4+h*2+1] };
            const rfp_i32x2 b1_lo = { sXq[kb][1*16+r][h*2+0], sXq[kb][1*16+r][h*2+1] };
            const rfp_i32x2 b1_hi = { sXq[kb][1*16+r][4+h*2+0], sXq[kb][1*16+r][4+h*2+1] };
            const rfp_i32x2 b2_lo = { sXq[kb][2*16+r][h*2+0], sXq[kb][2*16+r][h*2+1] };
            const rfp_i32x2 b2_hi = { sXq[kb][2*16+r][4+h*2+0], sXq[kb][2*16+r][4+h*2+1] };
            const rfp_i32x2 b3_lo = { sXq[kb][3*16+r][h*2+0], sXq[kb][3*16+r][h*2+1] };
            const rfp_i32x2 b3_hi = { sXq[kb][3*16+r][4+h*2+0], sXq[kb][3*16+r][4+h*2+1] };
            const float dx0 = sXd[kb][0*16+r], dx1 = sXd[kb][1*16+r];
            const float dx2 = sXd[kb][2*16+r], dx3 = sXd[kb][3*16+r];

            auto do_mtile = [&](int tm, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                const uint8_t * tb = wd_e + ((size_t) tm * (size_t) n_blocks_k + (size_t) (bk + kb)) * (16 * 9);
                const uint32_t sv  = ((const uint32_t *) tb)[r];
                const uint32_t iv  = ((const uint32_t *) (tb + 64))[r];
                const float dw_l   = dev_ue4m3_to_f32(tb[128 + r]);
                const int2 vlo = dev_rocme8_unpack8((uint8_t) ((sv >> sh_lo) & 0xFFu), (uint8_t) ((iv >> sh_lo) & 0xFFu));
                const int2 vhi = dev_rocme8_unpack8((uint8_t) ((sv >> sh_hi) & 0xFFu), (uint8_t) ((iv >> sh_hi) & 0xFFu));
                const rfp_i32x2 a_lo = { vlo.x, vlo.y }, a_hi = { vhi.x, vhi.y };
                const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dw = __shfl(dw_l, h * 8 + i, WAVE_SIZE);
                    a0[i] += (dw * dx0) * (float) p0[i];
                    if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                    if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                    if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                }
            };
            do_mtile(tm0 + 0, c00, c01, c02, c03);
            do_mtile(tm0 + 1, c10, c11, c12, c13);
        }
        __syncthreads();
    }

    const float scd = (sc_down_arr ? sc_down_arr[e] : sc_down_scalar) * ROCME8_SCALE_SHIFT;
    auto store_m = [&](int tm, int nt, rfp_f32x8 v) {
        const int c_off = nt * 16 + r;
        if (c_off < cnt) {
            uint2 * dst2 = (uint2 *) (out_bf16 + (size_t) (ent0 + c_off) * (size_t) M + (int64_t) tm * 16 + h * 8);
            const uint32_t w0 = (uint32_t) dev_f32_to_bf16_bits(v[0]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[1]*scd) << 16);
            const uint32_t w1 = (uint32_t) dev_f32_to_bf16_bits(v[2]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[3]*scd) << 16);
            const uint32_t w2 = (uint32_t) dev_f32_to_bf16_bits(v[4]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[5]*scd) << 16);
            const uint32_t w3 = (uint32_t) dev_f32_to_bf16_bits(v[6]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[7]*scd) << 16);
            dst2[0] = make_uint2(w0, w1);
            dst2[1] = make_uint2(w2, w3);
        }
    };
    store_m(tm0+0, 0, c00); store_m(tm0+0, 1, c01); store_m(tm0+0, 2, c02); store_m(tm0+0, 3, c03);
    store_m(tm0+1, 0, c10); store_m(tm0+1, 1, c11); store_m(tm0+1, 2, c12); store_m(tm0+1, 3, c13);
}

template <uint32_t k_bits>
__global__ void k_wmma_i8_moe_gate_up_trellis(const uint32_t * __restrict__ W_gate,
                                                                     const uint32_t * __restrict__ W_up,
                                                                     const int32_t * __restrict__ x_qs,
                                                                     const float * __restrict__ x_d,
                                                                     const int32_t * __restrict__ sorted_idx,
                                                                     const int32_t * __restrict__ tile_desc,
                                                                     const int32_t * __restrict__ d_n_tiles,
                                                                     const float * __restrict__ sc_gate_arr,
                                                                     const float * __restrict__ sc_up_arr,
                                                                     float sc_gate_scalar, float sc_up_scalar,
                                                                     float * __restrict__ out_inter,
                                                                     int64_t M, int64_t K, int k_used, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2];
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm   = (int) blockIdx.x * 4 + warp;
    const int tid  = warp * 32 + lane;
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;

    const uint32_t * wg_e = W_gate + (size_t) e * exp_u32_stride;
    const uint32_t * wu_e = W_up   + (size_t) e * exp_u32_stride;

    __shared__ int32_t sTok[64];
    __shared__ int32_t sXq[2][64][9];
    __shared__ float   sXd[2][64];
    if (tid < 64) sTok[tid] = (tid < cnt) ? (sorted_idx[ent0 + tid] / k_used) : -1;
    __syncthreads();

    rfp_f32x8 cg0={0,0,0,0,0,0,0,0}, cg1={0,0,0,0,0,0,0,0}, cg2={0,0,0,0,0,0,0,0}, cg3={0,0,0,0,0,0,0,0};
    rfp_f32x8 cu0={0,0,0,0,0,0,0,0}, cu1={0,0,0,0,0,0,0,0}, cu2={0,0,0,0,0,0,0,0}, cu3={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const int bn_ld  = tid >> 1;
    const int c4_ld  = (tid & 1) * 4;
    const int tok_ld = sTok[bn_ld];
    const bool has1  = (cnt > 16), has2 = (cnt > 32), has3 = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const size_t blk_off = ((size_t) tm * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
        const uint32_t * bg = wg_e + blk_off;
        const uint32_t * bu = wu_e + blk_off;
        const float dg_l = dev_fp16_bits_to_f32((uint16_t) (bg[0] & 0xFFFFu));
        const float du_l = dev_fp16_bits_to_f32((uint16_t) (bu[0] & 0xFFFFu));

        for (int sb = 0; sb < 8; sb += 2) {
            const int64_t sk = bk * 8 + sb;
            if (tok_ld >= 0) {
                const int32_t * xp0 = x_qs + (size_t) tok_ld * q_stride + sk * 8 + c4_ld;
                *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = *((const uint4 *) (xp0));
                *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = *((const uint4 *) (xp0 + 8));
                if (c4_ld == 0) {
                    const float * dp0 = x_d + (size_t) tok_ld * d_stride + sk;
                    sXd[0][bn_ld] = dp0[0]; sXd[1][bn_ld] = dp0[1];
                }
            } else {
                *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
                *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
                if (c4_ld == 0) { sXd[0][bn_ld] = 0.0f; sXd[1][bn_ld] = 0.0f; }
            }
            __syncthreads();

#pragma nounroll
            for (int kb = 0; kb < 2; ++kb) {
                const rfp_i32x2 b0_lo = { sXq[kb][0*16+r][h*2+0], sXq[kb][0*16+r][h*2+1] }, b0_hi = { sXq[kb][0*16+r][4+h*2+0], sXq[kb][0*16+r][4+h*2+1] };
                const rfp_i32x2 b1_lo = { sXq[kb][1*16+r][h*2+0], sXq[kb][1*16+r][h*2+1] }, b1_hi = { sXq[kb][1*16+r][4+h*2+0], sXq[kb][1*16+r][4+h*2+1] };
                const rfp_i32x2 b2_lo = { sXq[kb][2*16+r][h*2+0], sXq[kb][2*16+r][h*2+1] }, b2_hi = { sXq[kb][2*16+r][4+h*2+0], sXq[kb][2*16+r][4+h*2+1] };
                const rfp_i32x2 b3_lo = { sXq[kb][3*16+r][h*2+0], sXq[kb][3*16+r][h*2+1] }, b3_hi = { sXq[kb][3*16+r][4+h*2+0], sXq[kb][3*16+r][4+h*2+1] };
                const float dx0 = sXd[kb][0*16+r], dx1 = sXd[kb][1*16+r], dx2 = sXd[kb][2*16+r], dx3 = sXd[kb][3*16+r];
                const uint32_t j0 = (uint32_t) ((sb + kb) * 32 + h * 8);
                const uint32_t j1 = (uint32_t) ((sb + kb) * 32 + 16 + h * 8);
                auto do_t = [&](const uint32_t * bp, float dl, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                    const rfp_i32x2 a_lo = { dev_trellis_unpack4_at<k_bits, true>(bp, j0), dev_trellis_unpack4_at<k_bits, true>(bp, j0 + 4u) };
                    const rfp_i32x2 a_hi = { dev_trellis_unpack4_at<k_bits, true>(bp, j1), dev_trellis_unpack4_at<k_bits, true>(bp, j1 + 4u) };
                    const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                    const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                    const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                    const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float dw = __shfl(dl, h * 8 + i, WAVE_SIZE);
                        a0[i] += (dw * dx0) * (float) p0[i];
                        if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                        if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                        if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                    }
                };
                do_t(bg, dg_l, cg0, cg1, cg2, cg3);
                do_t(bu, du_l, cu0, cu1, cu2, cu3);
            }
            __syncthreads();
        }
    }

    const float scg = sc_gate_arr ? sc_gate_arr[e] : sc_gate_scalar;
    const float scu = sc_up_arr   ? sc_up_arr[e]   : sc_up_scalar;
    const int64_t row0 = (int64_t) tm * 16 + h * 8;
    auto store_nt = [&](int nt, rfp_f32x8 g, rfp_f32x8 u) {
        const int c_off = nt * 16 + r;
        if (c_off < cnt) {
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gv = g[i] * scg;
                o[i] = (gv / (1.0f + __expf(-gv))) * (u[i] * scu);
            }
            float4 * dst4 = (float4 *) (out_inter + (size_t) (ent0 + c_off) * (size_t) M + row0);
            dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
            dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
        }
    };
    store_nt(0, cg0, cu0); store_nt(1, cg1, cu1); store_nt(2, cg2, cu2); store_nt(3, cg3, cu3);
}

template <uint32_t k_bits>
__global__ void k_wmma_i8_moe_down_trellis(const uint32_t * __restrict__ W_down,
                                                                  const int32_t * __restrict__ h_qs,
                                                                  const float * __restrict__ h_d,
                                                                  const int32_t * __restrict__ tile_desc,
                                                                  const int32_t * __restrict__ d_n_tiles,
                                                                  const float * __restrict__ sc_down_arr,
                                                                  float sc_down_scalar,
                                                                  uint16_t * __restrict__ out_bf16,
                                                                  int64_t M, int64_t K, size_t exp_u32_stride) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const int td = (int) blockIdx.y;
    if (d_n_tiles && td >= d_n_tiles[0]) return;
    const int e    = tile_desc[td * 3 + 0];
    const int ent0 = tile_desc[td * 3 + 1];
    const int cnt  = tile_desc[td * 3 + 2];
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int r    = lane & 15;
    const int h    = lane >> 4;
    const int tm0  = ((int) blockIdx.x * 4 + warp) * 2;
    const int tid  = warp * 32 + lane;
    const int64_t n_blocks_k = K / 256;
    const int64_t q_stride   = K / 4;
    const int64_t d_stride   = K / 32;
    const uint32_t * wd_e = W_down + (size_t) e * exp_u32_stride;

    __shared__ int32_t sXq[2][64][9];
    __shared__ float   sXd[2][64];

    rfp_f32x8 c00={0,0,0,0,0,0,0,0}, c01={0,0,0,0,0,0,0,0}, c02={0,0,0,0,0,0,0,0}, c03={0,0,0,0,0,0,0,0};
    rfp_f32x8 c10={0,0,0,0,0,0,0,0}, c11={0,0,0,0,0,0,0,0}, c12={0,0,0,0,0,0,0,0}, c13={0,0,0,0,0,0,0,0};
    const rfp_i32x8 z = {0,0,0,0,0,0,0,0};
    const int bn_ld = tid >> 1;
    const int c4_ld = (tid & 1) * 4;
    const bool has1 = (cnt > 16), has2 = (cnt > 32), has3 = (cnt > 48);

    for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
        const uint32_t * b0 = wd_e + ((size_t) (tm0 + 0) * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
        const uint32_t * b1 = wd_e + ((size_t) (tm0 + 1) * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
        const float d0_l = dev_fp16_bits_to_f32((uint16_t) (b0[0] & 0xFFFFu));
        const float d1_l = dev_fp16_bits_to_f32((uint16_t) (b1[0] & 0xFFFFu));

        for (int sb = 0; sb < 8; sb += 2) {
            const int64_t sk = bk * 8 + sb;
            if (bn_ld < cnt) {
                const size_t ent = (size_t) (ent0 + bn_ld);
                const int32_t * hp0 = h_qs + ent * q_stride + sk * 8 + c4_ld;
                *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = *((const uint4 *) (hp0));
                *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = *((const uint4 *) (hp0 + 8));
                if (c4_ld == 0) {
                    const float * dp0 = h_d + ent * d_stride + sk;
                    sXd[0][bn_ld] = dp0[0]; sXd[1][bn_ld] = dp0[1];
                }
            } else {
                *((uint4 *) (&sXq[0][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
                *((uint4 *) (&sXq[1][bn_ld][c4_ld])) = make_uint4(0u, 0u, 0u, 0u);
                if (c4_ld == 0) { sXd[0][bn_ld] = 0.0f; sXd[1][bn_ld] = 0.0f; }
            }
            __syncthreads();

#pragma nounroll
            for (int kb = 0; kb < 2; ++kb) {
                const rfp_i32x2 b0_lo = { sXq[kb][0*16+r][h*2+0], sXq[kb][0*16+r][h*2+1] }, b0_hi = { sXq[kb][0*16+r][4+h*2+0], sXq[kb][0*16+r][4+h*2+1] };
                const rfp_i32x2 b1_lo = { sXq[kb][1*16+r][h*2+0], sXq[kb][1*16+r][h*2+1] }, b1_hi = { sXq[kb][1*16+r][4+h*2+0], sXq[kb][1*16+r][4+h*2+1] };
                const rfp_i32x2 b2_lo = { sXq[kb][2*16+r][h*2+0], sXq[kb][2*16+r][h*2+1] }, b2_hi = { sXq[kb][2*16+r][4+h*2+0], sXq[kb][2*16+r][4+h*2+1] };
                const rfp_i32x2 b3_lo = { sXq[kb][3*16+r][h*2+0], sXq[kb][3*16+r][h*2+1] }, b3_hi = { sXq[kb][3*16+r][4+h*2+0], sXq[kb][3*16+r][4+h*2+1] };
                const float dx0 = sXd[kb][0*16+r], dx1 = sXd[kb][1*16+r], dx2 = sXd[kb][2*16+r], dx3 = sXd[kb][3*16+r];
                const uint32_t j0 = (uint32_t) ((sb + kb) * 32 + h * 8);
                const uint32_t j1 = (uint32_t) ((sb + kb) * 32 + 16 + h * 8);
                auto do_m = [&](const uint32_t * bp, float dl, rfp_f32x8 & a0, rfp_f32x8 & a1, rfp_f32x8 & a2, rfp_f32x8 & a3) {
                    const rfp_i32x2 a_lo = { dev_trellis_unpack4_at<k_bits, true>(bp, j0), dev_trellis_unpack4_at<k_bits, true>(bp, j0 + 4u) };
                    const rfp_i32x2 a_hi = { dev_trellis_unpack4_at<k_bits, true>(bp, j1), dev_trellis_unpack4_at<k_bits, true>(bp, j1 + 4u) };
                    const rfp_i32x8 p0 = dev_wmma_i8_16x16x16(a_hi, b0_hi, dev_wmma_i8_16x16x16(a_lo, b0_lo, z));
                    const rfp_i32x8 p1 = has1 ? dev_wmma_i8_16x16x16(a_hi, b1_hi, dev_wmma_i8_16x16x16(a_lo, b1_lo, z)) : z;
                    const rfp_i32x8 p2 = has2 ? dev_wmma_i8_16x16x16(a_hi, b2_hi, dev_wmma_i8_16x16x16(a_lo, b2_lo, z)) : z;
                    const rfp_i32x8 p3 = has3 ? dev_wmma_i8_16x16x16(a_hi, b3_hi, dev_wmma_i8_16x16x16(a_lo, b3_lo, z)) : z;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float dw = __shfl(dl, h * 8 + i, WAVE_SIZE);
                        a0[i] += (dw * dx0) * (float) p0[i];
                        if (has1) a1[i] += (dw * dx1) * (float) p1[i];
                        if (has2) a2[i] += (dw * dx2) * (float) p2[i];
                        if (has3) a3[i] += (dw * dx3) * (float) p3[i];
                    }
                };
                do_m(b0, d0_l, c00, c01, c02, c03);
                do_m(b1, d1_l, c10, c11, c12, c13);
            }
            __syncthreads();
        }
    }

    const float scd = sc_down_arr ? sc_down_arr[e] : sc_down_scalar;
    auto store_m = [&](int tm, int nt, rfp_f32x8 v) {
        const int c_off = nt * 16 + r;
        if (c_off < cnt) {
            uint2 * dst2 = (uint2 *) (out_bf16 + (size_t) (ent0 + c_off) * (size_t) M + (int64_t) tm * 16 + h * 8);
            const uint32_t w0 = (uint32_t) dev_f32_to_bf16_bits(v[0]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[1]*scd) << 16);
            const uint32_t w1 = (uint32_t) dev_f32_to_bf16_bits(v[2]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[3]*scd) << 16);
            const uint32_t w2 = (uint32_t) dev_f32_to_bf16_bits(v[4]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[5]*scd) << 16);
            const uint32_t w3 = (uint32_t) dev_f32_to_bf16_bits(v[6]*scd) | ((uint32_t) dev_f32_to_bf16_bits(v[7]*scd) << 16);
            dst2[0] = make_uint2(w0, w1);
            dst2[1] = make_uint2(w2, w3);
        }
    };
    store_m(tm0+0, 0, c00); store_m(tm0+0, 1, c01); store_m(tm0+0, 2, c02); store_m(tm0+0, 3, c03);
    store_m(tm0+1, 0, c10); store_m(tm0+1, 1, c11); store_m(tm0+1, 2, c12); store_m(tm0+1, 3, c13);
}

// -----------------------------------------------------------------------------
// 7. Hyper-Connections (Qwen4/DSV4), Merged GDN Splits, Shared-Expert Gate, Argmax
// -----------------------------------------------------------------------------

__global__ void k_hc_init(const float * __restrict__ embd, float * __restrict__ res_hc,
                          int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t tok = blockIdx.y;
    const int64_t d   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || d >= d_model) return;
    const float v = embd[tok * d_model + d];
    float * dst = res_hc + tok * (int64_t) hc * d_model;
    for (int c = 0; c < hc; ++c) dst[c * d_model + d] = v;
}

__global__ void k_hc_norm(const float * __restrict__ res_hc, const float * __restrict__ w_norm,
                          float * __restrict__ xn, int64_t d_model, int hc, float eps) {
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const float4 * src4 = (const float4 *) (res_hc + (tok * hc + c) * d_model);
    const float4 * wn4  = (const float4 *) (w_norm + c * d_model);
    float4 *       dst4 = (float4 *)       (xn     + (tok * hc + c) * d_model);
    const int64_t d4 = d_model / 4;

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = src4[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float red[32];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = src4[i];
        const float4 w = wn4[i];
        dst4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
}

__global__ void k_hc_split_silu(const float * __restrict__ lo_inj,
                                float * __restrict__ lo, float * __restrict__ inject,
                                int64_t n_tokens, int64_t lr_dim, int hc, bool has_inject, float inj_ratio) {
    const int64_t tok = blockIdx.y;
    const int64_t i   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = lr_dim + (has_inject ? hc : 0);
    if (tok >= n_tokens || i >= tot) return;
    const float sc = 1.0f / (float) hc;
    const float v  = lo_inj[tok * tot + i] * sc;
    if (i < lr_dim) {
        lo[tok * lr_dim + i] = v / (1.0f + __expf(-v));
    } else if (has_inject) {
        inject[tok * hc + (i - lr_dim)] = v * inj_ratio;
    }
}

__global__ void k_hc_pre_mix(const float * __restrict__ xn, const float * __restrict__ gate,
                             float * __restrict__ mixed, int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t tok = blockIdx.y;
    const int64_t i4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4  = d_model / 4;
    if (tok >= n_tokens || i4 >= d4) return;
    const float4 * xt = (const float4 *) (xn   + tok * hc * d_model);
    const float4 * gt = (const float4 *) (gate + tok * hc * d_model);
    float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
    for (int c = 0; c < hc; ++c) {
        const float4 xv = xt[c * d4 + i4];
        const float4 gv = gt[c * d4 + i4];
        ax += xv.x / (1.0f + __expf(-gv.x));
        ay += xv.y / (1.0f + __expf(-gv.y));
        az += xv.z / (1.0f + __expf(-gv.z));
        aw += xv.w / (1.0f + __expf(-gv.w));
    }
    const float inv_hc = 1.0f / (float) hc;
    ((float4 *) (mixed + tok * d_model))[i4] = make_float4(ax * inv_hc, ay * inv_hc, az * inv_hc, aw * inv_hc);
}

__global__ void k_hc_norm_bf16(const float * __restrict__ res_hc, const float * __restrict__ w_norm,
                               uint16_t * __restrict__ xn_bf16, int64_t d_model, int hc, float eps) {
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const float4 * src4 = (const float4 *) (res_hc + (tok * hc + c) * d_model);
    const float4 * wn4  = (const float4 *) (w_norm + c * d_model);
    uint2 *        dst2 = (uint2 *)        (xn_bf16 + (tok * hc + c) * d_model);
    const int64_t d4 = d_model / 4;

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = src4[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float red[32];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = src4[i];
        const float4 w = wn4[i];
        const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(v.x * inv * w.x)
                          | ((uint32_t) dev_f32_to_bf16_bits(v.y * inv * w.y) << 16);
        const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(v.z * inv * w.z)
                          | ((uint32_t) dev_f32_to_bf16_bits(v.w * inv * w.w) << 16);
        dst2[i] = make_uint2(lo, hi);
    }
}

__global__ void k_hc_split_silu_bf16(const float * __restrict__ lo_inj,
                                     uint16_t * __restrict__ lo_bf16, float * __restrict__ inject,
                                     int64_t n_tokens, int64_t lr_dim, int hc, bool has_inject, float inj_ratio) {
    const int64_t tok = blockIdx.y;
    const int64_t i   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = lr_dim + (has_inject ? hc : 0);
    if (tok >= n_tokens || i >= tot) return;
    const float sc = 1.0f / (float) hc;
    const float v  = lo_inj[tok * tot + i] * sc;
    if (i < lr_dim) {
        lo_bf16[tok * lr_dim + i] = dev_f32_to_bf16_bits(v / (1.0f + __expf(-v)));
    } else if (has_inject) {
        inject[tok * hc + (i - lr_dim)] = v * inj_ratio;
    }
}

__global__ void k_hc_pre_mix_bf16(const uint16_t * __restrict__ xn_bf16, const uint16_t * __restrict__ gate_bf16,
                                  float * __restrict__ mixed, uint16_t * __restrict__ mixed_bf16,
                                  int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t tok = blockIdx.y;
    const int64_t i4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4  = d_model / 4;
    if (tok >= n_tokens || i4 >= d4) return;
    const uint2 * xt = (const uint2 *) (xn_bf16   + tok * hc * d_model);
    const uint2 * gt = (const uint2 *) (gate_bf16 + tok * hc * d_model);
    float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
    for (int c = 0; c < hc; ++c) {
        const uint2 xv = xt[c * d4 + i4];
        const uint2 gv = gt[c * d4 + i4];
        ax += dev_bf16_bits_to_f32((uint16_t) (xv.x & 0xFFFFu)) / (1.0f + __expf(-dev_bf16_bits_to_f32((uint16_t) (gv.x & 0xFFFFu))));
        ay += dev_bf16_bits_to_f32((uint16_t) (xv.x >> 16))     / (1.0f + __expf(-dev_bf16_bits_to_f32((uint16_t) (gv.x >> 16))));
        az += dev_bf16_bits_to_f32((uint16_t) (xv.y & 0xFFFFu)) / (1.0f + __expf(-dev_bf16_bits_to_f32((uint16_t) (gv.y & 0xFFFFu))));
        aw += dev_bf16_bits_to_f32((uint16_t) (xv.y >> 16))     / (1.0f + __expf(-dev_bf16_bits_to_f32((uint16_t) (gv.y >> 16))));
    }
    const float inv_hc = 1.0f / (float) hc;
    if (mixed_bf16) {
        const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(ax * inv_hc) | ((uint32_t) dev_f32_to_bf16_bits(ay * inv_hc) << 16);
        const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(az * inv_hc) | ((uint32_t) dev_f32_to_bf16_bits(aw * inv_hc) << 16);
        ((uint2 *) (mixed_bf16 + tok * d_model))[i4] = make_uint2(lo, hi);
    } else {
        ((float4 *) (mixed + tok * d_model))[i4] = make_float4(ax * inv_hc, ay * inv_hc, az * inv_hc, aw * inv_hc);
    }
}

// ============================================================================================================
// FUSED RDNA4 BF16-WMMA HC UP-PROJECTION + SIGMOID PRE-MIX KERNEL (hc == 4, BM=32, BN=64, 4 warps!)
// Eliminates 100% of gate_bf16 HBM traffic (5.36 GB on 2x TP, 10.7 GB on 1x GPU) + k_hc_pre_mix_bf16!
// Exact 16.0 KB unioned LDS -> 4 blocks/CU (16 waves/CU), ~92 VGPRs (0 spill)!
// ============================================================================================================
__global__ void k_hc_up_pre_mix_wmma_bf16(const uint16_t * __restrict__ W_up_bf16,
                                          const uint16_t * __restrict__ lo_bf16,
                                          const uint16_t * __restrict__ xn_bf16,
                                          float * __restrict__ mixed,
                                          uint16_t * __restrict__ mixed_bf16,
                                          int64_t n_tokens, int64_t d_model, int64_t lr_dim, float sc_up) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t d0   = (int64_t) blockIdx.x * 32;
    const int64_t t0   = (int64_t) blockIdx.y * 64;
    const int     lane = (int) threadIdx.x; // 0..31
    const int     warp = (int) threadIdx.y; // 0..3 -> stream c = warp!
    const int     tid  = warp * 32 + lane;  // 0..127
    const int     r    = lane & 15;         // 0..15
    const int     h    = lane >> 4;         // 0 or 1

    const rfp_f32x8_wy z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint4        z4 = make_uint4(0u, 0u, 0u, 0u);

    rfp_f32x8_wy g0[4], g1[4];
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) { g0[tn] = z8; g1[tn] = z8; }

    __shared__ union {
        uint16_t lo[64][64];        // 8,192 B (XOR swizzled by (row & 7) * 8)
        float    red[4][4][32][8];  // 16,384 B ([c][tn][lane][i])
    } s_buf;

    const int c8 = (tid & 7) * 8;
    const int r0 = tid >> 3; // 0..15
    const int sw_r = (r & 7) * 8;
    const uint16_t * w_row0 = W_up_bf16 + ((size_t) warp * (size_t) d_model + (size_t) (d0 +      r)) * (size_t) lr_dim;
    const uint16_t * w_row1 = W_up_bf16 + ((size_t) warp * (size_t) d_model + (size_t) (d0 + 16 + r)) * (size_t) lr_dim;

    for (int64_t k0 = 0; k0 < lr_dim; k0 += 64) {
        // Cooperative load of lo_bf16[t0..t0+63, k0..k0+63] into XOR-swizzled s_buf.lo (4 uint4s/thread)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rr = it * 16 + r0;
            const int64_t tk = t0 + rr;
            const uint4 v = (tk < n_tokens) ? *((const uint4 *) (lo_bf16 + (size_t) tk * (size_t) lr_dim + k0 + c8)) : z4;
            *((uint4 *) (&s_buf.lo[rr][c8 ^ ((rr & 7) * 8)])) = v;
        }
        __syncthreads();

#pragma nounroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k_off = kt * 16 + h * 8;
            const rfp_bf16x8 wf0 = __builtin_bit_cast(rfp_bf16x8, *((const uint4 *) (w_row0 + k0 + k_off)));
            const rfp_bf16x8 wf1 = __builtin_bit_cast(rfp_bf16x8, *((const uint4 *) (w_row1 + k0 + k_off)));
            const int k_sw = k_off ^ sw_r;
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                const rfp_bf16x8 bf = __builtin_bit_cast(rfp_bf16x8, *((const uint4 *) (&s_buf.lo[tn * 16 + r][k_sw])));
                g0[tn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf0, bf, g0[tn]);
                g1[tn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf1, bf, g1[tn]);
            }
        }
        __syncthreads();
    }

    auto epilogue_dm = [&](const rfp_f32x8_wy (&g)[4], int64_t d_off) {
#pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            const int64_t tk = t0 + tn * 16 + r;
            float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vb = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tk < n_tokens) {
                const uint4 xv = *((const uint4 *) (xn_bf16 + ((size_t) tk * 4 + (size_t) warp) * (size_t) d_model + d_off));
                va = make_float4(
                    dev_bf16_bits_to_f32((uint16_t) (xv.x & 0xFFFFu)) / (1.0f + __expf(-g[tn][0] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.x >> 16))     / (1.0f + __expf(-g[tn][1] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.y & 0xFFFFu)) / (1.0f + __expf(-g[tn][2] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.y >> 16))     / (1.0f + __expf(-g[tn][3] * sc_up)));
                vb = make_float4(
                    dev_bf16_bits_to_f32((uint16_t) (xv.z & 0xFFFFu)) / (1.0f + __expf(-g[tn][4] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.z >> 16))     / (1.0f + __expf(-g[tn][5] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.w & 0xFFFFu)) / (1.0f + __expf(-g[tn][6] * sc_up)),
                    dev_bf16_bits_to_f32((uint16_t) (xv.w >> 16))     / (1.0f + __expf(-g[tn][7] * sc_up)));
            }
            float4 * rp = (float4 *) (&s_buf.red[warp][tn][lane][0]);
            rp[0] = va;
            rp[1] = vb;
        }
        __syncthreads();

        // Warp w reduces c = 0..3 for token-tile tn = w and writes coalesced 128-bit/256-bit output!
        const int64_t tk = t0 + warp * 16 + r;
        if (tk < n_tokens) {
            const float4 * r0p = (const float4 *) (&s_buf.red[0][warp][lane][0]);
            const float4 * r1p = (const float4 *) (&s_buf.red[1][warp][lane][0]);
            const float4 * r2p = (const float4 *) (&s_buf.red[2][warp][lane][0]);
            const float4 * r3p = (const float4 *) (&s_buf.red[3][warp][lane][0]);
            const float4 a0 = r0p[0], a1 = r1p[0], a2 = r2p[0], a3 = r3p[0];
            const float4 b0 = r0p[1], b1 = r1p[1], b2 = r2p[1], b3 = r3p[1];
            const float4 sa = make_float4((a0.x+a1.x+a2.x+a3.x)*0.25f, (a0.y+a1.y+a2.y+a3.y)*0.25f,
                                          (a0.z+a1.z+a2.z+a3.z)*0.25f, (a0.w+a1.w+a2.w+a3.w)*0.25f);
            const float4 sb = make_float4((b0.x+b1.x+b2.x+b3.x)*0.25f, (b0.y+b1.y+b2.y+b3.y)*0.25f,
                                          (b0.z+b1.z+b2.z+b3.z)*0.25f, (b0.w+b1.w+b2.w+b3.w)*0.25f);
            if (mixed_bf16) {
                *((uint4 *) (mixed_bf16 + (size_t) tk * (size_t) d_model + d_off)) = make_uint4(
                    (uint32_t) dev_f32_to_bf16_bits(sa.x) | ((uint32_t) dev_f32_to_bf16_bits(sa.y) << 16),
                    (uint32_t) dev_f32_to_bf16_bits(sa.z) | ((uint32_t) dev_f32_to_bf16_bits(sa.w) << 16),
                    (uint32_t) dev_f32_to_bf16_bits(sb.x) | ((uint32_t) dev_f32_to_bf16_bits(sb.y) << 16),
                    (uint32_t) dev_f32_to_bf16_bits(sb.z) | ((uint32_t) dev_f32_to_bf16_bits(sb.w) << 16));
            } else {
                float4 * op = (float4 *) (mixed + (size_t) tk * (size_t) d_model + d_off);
                op[0] = sa;
                op[1] = sb;
            }
        }
        __syncthreads();
    };

    epilogue_dm(g0, d0 + h * 8);
    epilogue_dm(g1, d0 + 16 + h * 8);
#endif
}

// Mega-Fused Decode/Verify HC Kernels (T=1..16, Q4_0_ROCMI4 & Q8_0):
// 1. RMSNorm(res_hc) -> xn (F32) + direct Q8 output (eliminates k_quantize_f32_to_q8!)
__global__ void k_hc_norm_to_q8(const float * __restrict__ res_hc, const float * __restrict__ w_norm,
                                float * __restrict__ xn, int32_t * __restrict__ q8_qs, float * __restrict__ q8_d,
                                int64_t d_model, int hc, float eps) {
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const int64_t row_off = (tok * hc + c) * d_model;
    const float * src = res_hc + row_off;
    const float * wn  = w_norm + c * d_model;
    float *       dst = xn     + row_off;
    const int64_t nblk = d_model / 32;
    const int64_t blk_base = (tok * hc + c) * nblk;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    float s = 0.0f;
    for (int64_t b = warp; b < nblk; b += 8) {
        const float v = src[b * 32 + lane];
        s += v * v;
    }
    __shared__ float red[8];
    s = dev_warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t b = warp; b < nblk; b += 8) {
        const int64_t i = b * 32 + lane;
        const float val = src[i] * inv * wn[i];
        dst[i] = val;
        dev_warp_quant_f32_to_q8(val, lane, q8_qs + (blk_base + b) * 8, q8_d + (blk_base + b));
    }
}

// 2. Reduce Split-K HC_down partials -> inject + SiLU(lo) -> direct Q8 output!
__global__ void k_hc_reduce_split_silu_q8(const float * __restrict__ split_buf,
                                          int32_t * __restrict__ lo_qs, float * __restrict__ lo_d,
                                          float * __restrict__ inject,
                                          int64_t lr_dim, int hc, bool has_inject, int SK, float scale_w, float scale_inj) {
    const int64_t tok  = blockIdx.x;
    const int     lane = threadIdx.x; // 0..31
    const int     warp = threadIdx.y; // 0..7
    const int     tid  = warp * 32 + lane;
    const int64_t tot  = lr_dim + (has_inject ? hc : 0);
    const float   sc     = scale_w   / (float) hc;
    const float   sc_inj = scale_inj / (float) hc;
    const int64_t nblk = lr_dim / 32;
    const int64_t bbase = tok * nblk;

    for (int64_t b = warp; b < nblk; b += 8) {
        const int64_t i = b * 32 + lane;
        float acc = 0.0f;
        for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot + i];
        const float v = acc * sc;
        const float sv = v / (1.0f + __expf(-v));
        dev_warp_quant_f32_to_q8(sv, lane, lo_qs + (bbase + b) * 8, lo_d + (bbase + b));
    }
    if (has_inject && tid < hc) {
        float acc = 0.0f;
        for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot + (lr_dim + tid)];
        inject[tok * hc + tid] = acc * sc_inj;
    }
}

// 3. Fused HC_up + Sigmoid Pre-Mix + Direct Q8 Output for next layer (ZERO gate DRAM, ZERO hc_pre_mix, ZERO quant!)
template <bool is_q8, bool multi_t>
__global__ void k_hc_up_pre_mix_q8(const uint8_t * __restrict__ W_up,
                                   const int32_t * __restrict__ lo_qs,
                                   const float * __restrict__ lo_d,
                                   const float * __restrict__ xn,
                                   float * __restrict__ out_mixed,
                                   int32_t * __restrict__ out_qs,
                                   float * __restrict__ out_d,
                                   int64_t d_model, int64_t K_up, int hc, int64_t n_tokens, float scale_up) {
    // Grid: (d_model/32, multi_t ? (n_tokens+3)/4 : n_tokens), Block: (32, 4)
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int64_t t0    = multi_t ? ((int64_t) blockIdx.y * 4) : (int64_t) blockIdx.y;
    const int     nt    = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..3 -> handles channels c = warp, warp+4, ...
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t n_blocks_k = K_up / 32;
    const int64_t q_stride   = K_up / 4;
    const int64_t d_stride   = K_up / 32;
    constexpr size_t tile_bytes = is_q8 ? (16 * 34) : (16 * 17);

    float ml0 = 0.f, ml1 = 0.f, ml2 = 0.f, ml3 = 0.f;
    float mh0 = 0.f, mh1 = 0.f, mh2 = 0.f, mh3 = 0.f;

    for (int c = warp; c < hc; c += 4) {
        const int64_t tile_lo = (c * d_model + d0) / 16;
        const int64_t tile_hi = tile_lo + 1;
        float gl0 = 0.f, gl1 = 0.f, gl2 = 0.f, gl3 = 0.f;
        float gh0 = 0.f, gh1 = 0.f, gh2 = 0.f, gh3 = 0.f;

        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tbl = W_up + ((size_t) tile_lo * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint8_t * tbh = W_up + ((size_t) tile_hi * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint32_t * ql32 = (const uint32_t *) tbl;
            const uint32_t * qh32 = (const uint32_t *) tbh;
            const float dwl = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tbl + 512))[r])
                                    : dev_ue4m3_to_f32(tbl[256 + r]);
            const float dwh = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tbh + 512))[r])
                                    : dev_ue4m3_to_f32(tbh[256 + r]);
            const int32_t * xq_b = lo_qs + t0 * q_stride + bk * 8;
            const float *   xd_b = lo_d  + t0 * d_stride + bk;
            int sl0 = 0, sl1 = 0, sl2 = 0, sl3 = 0;
            int sh0 = 0, sh1 = 0, sh2 = 0, sh3 = 0;
            if constexpr (is_q8) {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int w = half * 4 + wi;
                    const int32_t qvl = (int32_t) ql32[w * 16 + r];
                    const int32_t qvh = (int32_t) qh32[w * 16 + r];
                    const int32_t x0 = xq_b[w];
                    sl0 = dev_sdot4(qvl, x0, sl0); sh0 = dev_sdot4(qvh, x0, sh0);
                    if constexpr (multi_t) {
                        if (nt > 1) { const int32_t x1 = xq_b[1 * q_stride + w]; sl1 = dev_sdot4(qvl, x1, sl1); sh1 = dev_sdot4(qvh, x1, sh1); }
                        if (nt > 2) { const int32_t x2 = xq_b[2 * q_stride + w]; sl2 = dev_sdot4(qvl, x2, sl2); sh2 = dev_sdot4(qvh, x2, sh2); }
                        if (nt > 3) { const int32_t x3 = xq_b[3 * q_stride + w]; sl3 = dev_sdot4(qvl, x3, sl3); sh3 = dev_sdot4(qvh, x3, sh3); }
                    }
                }
            } else {
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 vl = dev_rocmi4_unpack_nibbles(ql32[w * 16 + r]);
                    const int2 vh = dev_rocmi4_unpack_nibbles(qh32[w * 16 + r]);
                    const int32_t x0a = xq_b[w], x0b = xq_b[w + 4];
                    sl0 = dev_sdot4(vl.x, x0a, sl0); sl0 = dev_sdot4(vl.y, x0b, sl0);
                    sh0 = dev_sdot4(vh.x, x0a, sh0); sh0 = dev_sdot4(vh.y, x0b, sh0);
                    if constexpr (multi_t) {
                        if (nt > 1) {
                            const int32_t xa = xq_b[1 * q_stride + w], xb = xq_b[1 * q_stride + w + 4];
                            sl1 = dev_sdot4(vl.x, xa, sl1); sl1 = dev_sdot4(vl.y, xb, sl1);
                            sh1 = dev_sdot4(vh.x, xa, sh1); sh1 = dev_sdot4(vh.y, xb, sh1);
                        }
                        if (nt > 2) {
                            const int32_t xa = xq_b[2 * q_stride + w], xb = xq_b[2 * q_stride + w + 4];
                            sl2 = dev_sdot4(vl.x, xa, sl2); sl2 = dev_sdot4(vl.y, xb, sl2);
                            sh2 = dev_sdot4(vh.x, xa, sh2); sh2 = dev_sdot4(vh.y, xb, sh2);
                        }
                        if (nt > 3) {
                            const int32_t xa = xq_b[3 * q_stride + w], xb = xq_b[3 * q_stride + w + 4];
                            sl3 = dev_sdot4(vl.x, xa, sl3); sl3 = dev_sdot4(vl.y, xb, sl3);
                            sh3 = dev_sdot4(vh.x, xa, sh3); sh3 = dev_sdot4(vh.y, xb, sh3);
                        }
                    }
                }
            }
            const float dx0 = xd_b[0];
            gl0 += dwl * dx0 * (float) sl0; gh0 += dwh * dx0 * (float) sh0;
            if constexpr (multi_t) {
                if (nt > 1) { const float dx1 = xd_b[1 * d_stride]; gl1 += dwl * dx1 * (float) sl1; gh1 += dwh * dx1 * (float) sh1; }
                if (nt > 2) { const float dx2 = xd_b[2 * d_stride]; gl2 += dwl * dx2 * (float) sl2; gh2 += dwh * dx2 * (float) sh2; }
                if (nt > 3) { const float dx3 = xd_b[3 * d_stride]; gl3 += dwl * dx3 * (float) sl3; gh3 += dwh * dx3 * (float) sh3; }
            }
        }
        // Reduce half=0 and half=1 in 1 shuffle!
        gl0 = (gl0 + __shfl_xor(gl0, 16, WAVE_SIZE)) * scale_up;
        gh0 = (gh0 + __shfl_xor(gh0, 16, WAVE_SIZE)) * scale_up;
        if constexpr (multi_t) {
            if (nt > 1) { gl1 = (gl1 + __shfl_xor(gl1, 16, WAVE_SIZE)) * scale_up; gh1 = (gh1 + __shfl_xor(gh1, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 2) { gl2 = (gl2 + __shfl_xor(gl2, 16, WAVE_SIZE)) * scale_up; gh2 = (gh2 + __shfl_xor(gh2, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 3) { gl3 = (gl3 + __shfl_xor(gl3, 16, WAVE_SIZE)) * scale_up; gh3 = (gh3 + __shfl_xor(gh3, 16, WAVE_SIZE)) * scale_up; }
        }
        if (half == 0) {
            const float * x0p = xn + ((t0 + 0) * hc + c) * d_model + d0;
            ml0 += x0p[r] / (1.0f + __expf(-gl0)); mh0 += x0p[16 + r] / (1.0f + __expf(-gh0));
            if constexpr (multi_t) {
                if (nt > 1) { const float * xp = xn + ((t0 + 1) * hc + c) * d_model + d0; ml1 += xp[r] / (1.0f + __expf(-gl1)); mh1 += xp[16 + r] / (1.0f + __expf(-gh1)); }
                if (nt > 2) { const float * xp = xn + ((t0 + 2) * hc + c) * d_model + d0; ml2 += xp[r] / (1.0f + __expf(-gl2)); mh2 += xp[16 + r] / (1.0f + __expf(-gh2)); }
                if (nt > 3) { const float * xp = xn + ((t0 + 3) * hc + c) * d_model + d0; ml3 += xp[r] / (1.0f + __expf(-gl3)); mh3 += xp[16 + r] / (1.0f + __expf(-gh3)); }
            }
        }
    }

    constexpr int NT_MAX = multi_t ? 4 : 1;
    __shared__ float s_mix[NT_MAX][4][32];
    if (half == 0) {
        s_mix[0][warp][r] = ml0; s_mix[0][warp][16 + r] = mh0;
        if constexpr (multi_t) {
            if (nt > 1) { s_mix[1][warp][r] = ml1; s_mix[1][warp][16 + r] = mh1; }
            if (nt > 2) { s_mix[2][warp][r] = ml2; s_mix[2][warp][16 + r] = mh2; }
            if (nt > 3) { s_mix[3][warp][r] = ml3; s_mix[3][warp][16 + r] = mh3; }
        }
    }
    __syncthreads();
    if (warp < nt) {
        const int ti = warp;
        const float val = (s_mix[ti][0][lane] + s_mix[ti][1][lane] + s_mix[ti][2][lane] + s_mix[ti][3][lane]) * (1.0f / (float) hc);
        out_mixed[(t0 + ti) * d_model + d0 + lane] = val;
        const int64_t out_blk = (t0 + ti) * (d_model / 32) + blk_d;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + out_blk * 8, out_d + out_blk);
    }
}

template <bool multi_t>
__global__ void k_hc_up_pre_mix_rocme8_q8(const uint8_t * __restrict__ W_up,
                                          const int32_t * __restrict__ lo_qs,
                                          const float * __restrict__ lo_d,
                                          const float * __restrict__ xn,
                                          float * __restrict__ out_mixed,
                                          int32_t * __restrict__ out_qs,
                                          float * __restrict__ out_d,
                                          int64_t d_model, int64_t K_up, int hc, int64_t n_tokens, float scale_up) {
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int64_t t0    = multi_t ? ((int64_t) blockIdx.y * 4) : (int64_t) blockIdx.y;
    const int     nt    = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int     sh0   = half * 16;
    const int     sh1   = half * 16 + 8;
    const int64_t n_blocks_k = K_up / 32;
    const int64_t q_stride   = K_up / 4;
    const int64_t d_stride   = K_up / 32;

    float ml0 = 0.f, ml1 = 0.f, ml2 = 0.f, ml3 = 0.f;
    float mh0 = 0.f, mh1 = 0.f, mh2 = 0.f, mh3 = 0.f;

    for (int c = warp; c < hc; c += 4) {
        const int64_t tile_lo = (c * d_model + d0) / 16;
        const int64_t tile_hi = tile_lo + 1;
        float gl0 = 0.f, gl1 = 0.f, gl2 = 0.f, gl3 = 0.f;
        float gh0 = 0.f, gh1 = 0.f, gh2 = 0.f, gh3 = 0.f;

        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tbl = W_up + ((size_t) tile_lo * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const uint8_t * tbh = W_up + ((size_t) tile_hi * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
            const float dwl = dev_ue4m3_to_f32(tbl[128 + r]);
            const float dwh = dev_ue4m3_to_f32(tbh[128 + r]);
            const uint32_t sl = ((const uint32_t *) tbl)[r], il = ((const uint32_t *) (tbl + 64))[r];
            const uint32_t sh = ((const uint32_t *) tbh)[r], ih = ((const uint32_t *) (tbh + 64))[r];
            const int2 vl0 = dev_rocme8_unpack8((uint8_t) ((sl >> sh0) & 0xFFu), (uint8_t) ((il >> sh0) & 0xFFu));
            const int2 vl1 = dev_rocme8_unpack8((uint8_t) ((sl >> sh1) & 0xFFu), (uint8_t) ((il >> sh1) & 0xFFu));
            const int2 vh0 = dev_rocme8_unpack8((uint8_t) ((sh >> sh0) & 0xFFu), (uint8_t) ((ih >> sh0) & 0xFFu));
            const int2 vh1 = dev_rocme8_unpack8((uint8_t) ((sh >> sh1) & 0xFFu), (uint8_t) ((ih >> sh1) & 0xFFu));
            const int32_t * xq_b = lo_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = lo_d  + t0 * d_stride + bk;
            auto d2 = [](const int2 & a, const int2 & b, const int32_t * xp) {
                int s = dev_sdot4(a.x, xp[0], 0);
                s = dev_sdot4(a.y, xp[1], s);
                s = dev_sdot4(b.x, xp[2], s);
                return dev_sdot4(b.y, xp[3], s);
            };
            const float dx0 = xd_b[0];
            gl0 += dwl * dx0 * (float) d2(vl0, vl1, xq_b);
            gh0 += dwh * dx0 * (float) d2(vh0, vh1, xq_b);
            if constexpr (multi_t) {
                if (nt > 1) { const float dx = xd_b[1*d_stride]; gl1 += dwl * dx * (float) d2(vl0, vl1, xq_b + 1*q_stride); gh1 += dwh * dx * (float) d2(vh0, vh1, xq_b + 1*q_stride); }
                if (nt > 2) { const float dx = xd_b[2*d_stride]; gl2 += dwl * dx * (float) d2(vl0, vl1, xq_b + 2*q_stride); gh2 += dwh * dx * (float) d2(vh0, vh1, xq_b + 2*q_stride); }
                if (nt > 3) { const float dx = xd_b[3*d_stride]; gl3 += dwl * dx * (float) d2(vl0, vl1, xq_b + 3*q_stride); gh3 += dwh * dx * (float) d2(vh0, vh1, xq_b + 3*q_stride); }
            }
        }
        gl0 = (gl0 + __shfl_xor(gl0, 16, WAVE_SIZE)) * scale_up;
        gh0 = (gh0 + __shfl_xor(gh0, 16, WAVE_SIZE)) * scale_up;
        if constexpr (multi_t) {
            if (nt > 1) { gl1 = (gl1 + __shfl_xor(gl1, 16, WAVE_SIZE)) * scale_up; gh1 = (gh1 + __shfl_xor(gh1, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 2) { gl2 = (gl2 + __shfl_xor(gl2, 16, WAVE_SIZE)) * scale_up; gh2 = (gh2 + __shfl_xor(gh2, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 3) { gl3 = (gl3 + __shfl_xor(gl3, 16, WAVE_SIZE)) * scale_up; gh3 = (gh3 + __shfl_xor(gh3, 16, WAVE_SIZE)) * scale_up; }
        }
        if (half == 0) {
            const float * x0p = xn + ((t0 + 0) * hc + c) * d_model + d0;
            ml0 += x0p[r] / (1.0f + __expf(-gl0)); mh0 += x0p[16 + r] / (1.0f + __expf(-gh0));
            if constexpr (multi_t) {
                if (nt > 1) { const float * xp = xn + ((t0 + 1) * hc + c) * d_model + d0; ml1 += xp[r] / (1.0f + __expf(-gl1)); mh1 += xp[16 + r] / (1.0f + __expf(-gh1)); }
                if (nt > 2) { const float * xp = xn + ((t0 + 2) * hc + c) * d_model + d0; ml2 += xp[r] / (1.0f + __expf(-gl2)); mh2 += xp[16 + r] / (1.0f + __expf(-gh2)); }
                if (nt > 3) { const float * xp = xn + ((t0 + 3) * hc + c) * d_model + d0; ml3 += xp[r] / (1.0f + __expf(-gl3)); mh3 += xp[16 + r] / (1.0f + __expf(-gh3)); }
            }
        }
    }

    constexpr int NT_MAX = multi_t ? 4 : 1;
    __shared__ float s_mix[NT_MAX][4][32];
    if (half == 0) {
        s_mix[0][warp][r] = ml0; s_mix[0][warp][16 + r] = mh0;
        if constexpr (multi_t) {
            if (nt > 1) { s_mix[1][warp][r] = ml1; s_mix[1][warp][16 + r] = mh1; }
            if (nt > 2) { s_mix[2][warp][r] = ml2; s_mix[2][warp][16 + r] = mh2; }
            if (nt > 3) { s_mix[3][warp][r] = ml3; s_mix[3][warp][16 + r] = mh3; }
        }
    }
    __syncthreads();
    if (warp < nt) {
        const int ti = warp;
        const float val = (s_mix[ti][0][lane] + s_mix[ti][1][lane] + s_mix[ti][2][lane] + s_mix[ti][3][lane]) * (1.0f / (float) hc);
        out_mixed[(t0 + ti) * d_model + d0 + lane] = val;
        const int64_t out_blk = (t0 + ti) * (d_model / 32) + blk_d;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + out_blk * 8, out_d + out_blk);
    }
}

template <bool multi_t>
__global__ void k_hc_up_pre_mix_rocmfp6_q8(const uint8_t * __restrict__ W_up,
                                           const int32_t * __restrict__ lo_qs,
                                           const float * __restrict__ lo_d,
                                           const float * __restrict__ xn,
                                           float * __restrict__ out_mixed,
                                           int32_t * __restrict__ out_qs,
                                           float * __restrict__ out_d,
                                           int64_t d_model, int64_t K_up, int hc, int64_t n_tokens, float scale_up) {
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int64_t t0    = multi_t ? ((int64_t) blockIdx.y * 4) : (int64_t) blockIdx.y;
    const int     nt    = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y;
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t n_blocks_k = K_up / 32;
    const int64_t q_stride   = K_up / 4;
    const int64_t d_stride   = K_up / 32;

    float ml0 = 0.f, ml1 = 0.f, ml2 = 0.f, ml3 = 0.f;
    float mh0 = 0.f, mh1 = 0.f, mh2 = 0.f, mh3 = 0.f;

    for (int c = warp; c < hc; c += 4) {
        const int64_t tile_lo = (c * d_model + d0) / 16;
        const int64_t tile_hi = tile_lo + 1;
        float gl0 = 0.f, gl1 = 0.f, gl2 = 0.f, gl3 = 0.f;
        float gh0 = 0.f, gh1 = 0.f, gh2 = 0.f, gh3 = 0.f;

        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tbl   = W_up + ((size_t) tile_lo * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint8_t * tbh   = W_up + ((size_t) tile_hi * (size_t) n_blocks_k + (size_t) bk) * (16 * 26);
            const uint32_t * ql32 = (const uint32_t *) tbl;
            const uint32_t * qh32 = (const uint32_t *) tbh;
            const uint16_t evl    = ((const uint16_t *) (tbl + 384))[r];
            const uint16_t evh    = ((const uint16_t *) (tbh + 384))[r];
            const float dwl       = dev_ue4m3_to_f32((uint8_t) ((evl >> (8 * half)) & 0xFFu));
            const float dwh       = dev_ue4m3_to_f32((uint8_t) ((evh >> (8 * half)) & 0xFFu));
            const uint32_t wl0 = ql32[(half * 3 + 0) * 16 + r], wl1 = ql32[(half * 3 + 1) * 16 + r], wl2 = ql32[(half * 3 + 2) * 16 + r];
            const uint32_t wh0 = qh32[(half * 3 + 0) * 16 + r], wh1 = qh32[(half * 3 + 1) * 16 + r], wh2 = qh32[(half * 3 + 2) * 16 + r];
            const int32_t pl0 = dev_rocmfp6_unpack4(wl0 & 0xFFFFFFu);
            const int32_t pl1 = dev_rocmfp6_unpack4((wl0 >> 24) | ((wl1 & 0xFFFFu) << 8));
            const int32_t pl2 = dev_rocmfp6_unpack4((wl1 >> 16) | ((wl2 & 0xFFu) << 16));
            const int32_t pl3 = dev_rocmfp6_unpack4(wl2 >> 8);
            const int32_t ph0 = dev_rocmfp6_unpack4(wh0 & 0xFFFFFFu);
            const int32_t ph1 = dev_rocmfp6_unpack4((wh0 >> 24) | ((wh1 & 0xFFFFu) << 8));
            const int32_t ph2 = dev_rocmfp6_unpack4((wh1 >> 16) | ((wh2 & 0xFFu) << 16));
            const int32_t ph3 = dev_rocmfp6_unpack4(wh2 >> 8);
            const int32_t * xq_b = lo_qs + t0 * q_stride + bk * 8 + half * 4;
            const float *   xd_b = lo_d  + t0 * d_stride + bk;
            auto d4 = [](int32_t a0, int32_t a1, int32_t a2, int32_t a3, const int32_t * xp) {
                int s = dev_sdot4(a0, xp[0], 0);
                s = dev_sdot4(a1, xp[1], s);
                s = dev_sdot4(a2, xp[2], s);
                return dev_sdot4(a3, xp[3], s);
            };
            const float dx0 = xd_b[0];
            gl0 += dwl * dx0 * (float) d4(pl0, pl1, pl2, pl3, xq_b);
            gh0 += dwh * dx0 * (float) d4(ph0, ph1, ph2, ph3, xq_b);
            if constexpr (multi_t) {
                if (nt > 1) { const float dx = xd_b[1*d_stride]; gl1 += dwl * dx * (float) d4(pl0, pl1, pl2, pl3, xq_b + 1*q_stride); gh1 += dwh * dx * (float) d4(ph0, ph1, ph2, ph3, xq_b + 1*q_stride); }
                if (nt > 2) { const float dx = xd_b[2*d_stride]; gl2 += dwl * dx * (float) d4(pl0, pl1, pl2, pl3, xq_b + 2*q_stride); gh2 += dwh * dx * (float) d4(ph0, ph1, ph2, ph3, xq_b + 2*q_stride); }
                if (nt > 3) { const float dx = xd_b[3*d_stride]; gl3 += dwl * dx * (float) d4(pl0, pl1, pl2, pl3, xq_b + 3*q_stride); gh3 += dwh * dx * (float) d4(ph0, ph1, ph2, ph3, xq_b + 3*q_stride); }
            }
        }
        gl0 = (gl0 + __shfl_xor(gl0, 16, WAVE_SIZE)) * scale_up;
        gh0 = (gh0 + __shfl_xor(gh0, 16, WAVE_SIZE)) * scale_up;
        if constexpr (multi_t) {
            if (nt > 1) { gl1 = (gl1 + __shfl_xor(gl1, 16, WAVE_SIZE)) * scale_up; gh1 = (gh1 + __shfl_xor(gh1, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 2) { gl2 = (gl2 + __shfl_xor(gl2, 16, WAVE_SIZE)) * scale_up; gh2 = (gh2 + __shfl_xor(gh2, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 3) { gl3 = (gl3 + __shfl_xor(gl3, 16, WAVE_SIZE)) * scale_up; gh3 = (gh3 + __shfl_xor(gh3, 16, WAVE_SIZE)) * scale_up; }
        }
        if (half == 0) {
            const float * x0p = xn + ((t0 + 0) * hc + c) * d_model + d0;
            ml0 += x0p[r] / (1.0f + __expf(-gl0)); mh0 += x0p[16 + r] / (1.0f + __expf(-gh0));
            if constexpr (multi_t) {
                if (nt > 1) { const float * xp = xn + ((t0 + 1) * hc + c) * d_model + d0; ml1 += xp[r] / (1.0f + __expf(-gl1)); mh1 += xp[16 + r] / (1.0f + __expf(-gh1)); }
                if (nt > 2) { const float * xp = xn + ((t0 + 2) * hc + c) * d_model + d0; ml2 += xp[r] / (1.0f + __expf(-gl2)); mh2 += xp[16 + r] / (1.0f + __expf(-gh2)); }
                if (nt > 3) { const float * xp = xn + ((t0 + 3) * hc + c) * d_model + d0; ml3 += xp[r] / (1.0f + __expf(-gl3)); mh3 += xp[16 + r] / (1.0f + __expf(-gh3)); }
            }
        }
    }

    constexpr int NT_MAX = multi_t ? 4 : 1;
    __shared__ float s_mix[NT_MAX][4][32];
    if (half == 0) {
        s_mix[0][warp][r] = ml0; s_mix[0][warp][16 + r] = mh0;
        if constexpr (multi_t) {
            if (nt > 1) { s_mix[1][warp][r] = ml1; s_mix[1][warp][16 + r] = mh1; }
            if (nt > 2) { s_mix[2][warp][r] = ml2; s_mix[2][warp][16 + r] = mh2; }
            if (nt > 3) { s_mix[3][warp][r] = ml3; s_mix[3][warp][16 + r] = mh3; }
        }
    }
    __syncthreads();
    if (warp < nt) {
        const int ti = warp;
        const float val = (s_mix[ti][0][lane] + s_mix[ti][1][lane] + s_mix[ti][2][lane] + s_mix[ti][3][lane]) * (1.0f / (float) hc);
        out_mixed[(t0 + ti) * d_model + d0 + lane] = val;
        const int64_t out_blk = (t0 + ti) * (d_model / 32) + blk_d;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + out_blk * 8, out_d + out_blk);
    }
}

// 3b. ULTRA-FUSED HC_reduce_split_silu + HC_up + Sigmoid Pre-Mix + Direct Q8 Output!
//     Eliminates k_hc_reduce_split_silu_q8 AND keeps hc_lo Q8 100% in LDS (ZERO DRAM traffic for hc_lo!).
template <bool is_q8, bool multi_t>
__global__ void k_hc_reduce_up_mix_q8(const float * __restrict__ split_buf,
                                      const uint8_t * __restrict__ W_up,
                                      const float * __restrict__ xn,
                                      float * __restrict__ inject,
                                      float * __restrict__ out_mixed,
                                      int32_t * __restrict__ out_qs,
                                      float * __restrict__ out_d,
                                      int64_t d_model, int64_t lr_dim, int hc, bool has_inject,
                                      int64_t n_tokens, int SK, float scale_dn, float scale_up, float scale_inj) {
    // Grid: (d_model/32, multi_t ? (n_tokens+3)/4 : 1), Block: (32, 4)
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int64_t t0    = multi_t ? ((int64_t) blockIdx.y * 4) : 0;
    const int     nt    = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane  = threadIdx.x;
    const int     warp  = threadIdx.y; // 0..3
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t n_blocks_k = lr_dim / 32;
    const int64_t tot_dn     = lr_dim + (has_inject ? hc : 0);
    const float   sc_dn_eff  = scale_dn  / (float) hc;
    const float   sc_inj_eff = scale_inj / (float) hc;
    constexpr int NT_MAX     = multi_t ? 4 : 1;
    constexpr size_t tile_bytes = is_q8 ? (16 * 34) : (16 * 17);

    // Phase 1: Reduce Split-K partials -> SiLU -> Q8 directly in LDS (supports lr_dim <= 256!)
    __shared__ int32_t s_lo_qs[NT_MAX][64];
    __shared__ float   s_lo_d[NT_MAX][8];
    for (int ti = 0; ti < nt; ++ti) {
        const int64_t tok = t0 + ti;
        for (int b = warp; b < (int) n_blocks_k; b += 4) {
            const int i = b * 32 + lane;
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + i];
            const float v  = acc * sc_dn_eff;
            const float sv = v / (1.0f + __expf(-v));
            dev_warp_quant_f32_to_q8(sv, lane, &s_lo_qs[ti][b * 8], &s_lo_d[ti][b]);
        }
        if (has_inject && blk_d == 0 && warp == 0 && lane < hc) {
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + (lr_dim + lane)];
            inject[tok * hc + lane] = acc * sc_inj_eff;
        }
    }
    __syncthreads();

    // Phase 2: HC_up + Sigmoid Pre-Mix reading s_lo_qs / s_lo_d from LDS!
    float ml0 = 0.f, ml1 = 0.f, ml2 = 0.f, ml3 = 0.f;
    float mh0 = 0.f, mh1 = 0.f, mh2 = 0.f, mh3 = 0.f;
    for (int c = warp; c < hc; c += 4) {
        const int64_t tile_lo = (c * d_model + d0) / 16;
        const int64_t tile_hi = tile_lo + 1;
        float gl0 = 0.f, gl1 = 0.f, gl2 = 0.f, gl3 = 0.f;
        float gh0 = 0.f, gh1 = 0.f, gh2 = 0.f, gh3 = 0.f;

        for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t * tbl = W_up + ((size_t) tile_lo * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint8_t * tbh = W_up + ((size_t) tile_hi * (size_t) n_blocks_k + (size_t) bk) * tile_bytes;
            const uint32_t * ql32 = (const uint32_t *) tbl;
            const uint32_t * qh32 = (const uint32_t *) tbh;
            const float dwl = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tbl + 512))[r])
                                    : dev_ue4m3_to_f32(tbl[256 + r]);
            const float dwh = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tbh + 512))[r])
                                    : dev_ue4m3_to_f32(tbh[256 + r]);
            int sl0 = 0, sl1 = 0, sl2 = 0, sl3 = 0;
            int sh0 = 0, sh1 = 0, sh2 = 0, sh3 = 0;
            if constexpr (is_q8) {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int w = half * 4 + wi;
                    const int32_t qvl = (int32_t) ql32[w * 16 + r];
                    const int32_t qvh = (int32_t) qh32[w * 16 + r];
                    const int32_t x0 = s_lo_qs[0][bk * 8 + w];
                    sl0 = dev_sdot4(qvl, x0, sl0); sh0 = dev_sdot4(qvh, x0, sh0);
                    if constexpr (multi_t) {
                        if (nt > 1) { const int32_t x1 = s_lo_qs[1][bk * 8 + w]; sl1 = dev_sdot4(qvl, x1, sl1); sh1 = dev_sdot4(qvh, x1, sh1); }
                        if (nt > 2) { const int32_t x2 = s_lo_qs[2][bk * 8 + w]; sl2 = dev_sdot4(qvl, x2, sl2); sh2 = dev_sdot4(qvh, x2, sh2); }
                        if (nt > 3) { const int32_t x3 = s_lo_qs[3][bk * 8 + w]; sl3 = dev_sdot4(qvl, x3, sl3); sh3 = dev_sdot4(qvh, x3, sh3); }
                    }
                }
            } else {
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 vl = dev_rocmi4_unpack_nibbles(ql32[w * 16 + r]);
                    const int2 vh = dev_rocmi4_unpack_nibbles(qh32[w * 16 + r]);
                    const int32_t x0a = s_lo_qs[0][bk * 8 + w], x0b = s_lo_qs[0][bk * 8 + w + 4];
                    sl0 = dev_sdot4(vl.x, x0a, sl0); sl0 = dev_sdot4(vl.y, x0b, sl0);
                    sh0 = dev_sdot4(vh.x, x0a, sh0); sh0 = dev_sdot4(vh.y, x0b, sh0);
                    if constexpr (multi_t) {
                        if (nt > 1) {
                            const int32_t xa = s_lo_qs[1][bk * 8 + w], xb = s_lo_qs[1][bk * 8 + w + 4];
                            sl1 = dev_sdot4(vl.x, xa, sl1); sl1 = dev_sdot4(vl.y, xb, sl1);
                            sh1 = dev_sdot4(vh.x, xa, sh1); sh1 = dev_sdot4(vh.y, xb, sh1);
                        }
                        if (nt > 2) {
                            const int32_t xa = s_lo_qs[2][bk * 8 + w], xb = s_lo_qs[2][bk * 8 + w + 4];
                            sl2 = dev_sdot4(vl.x, xa, sl2); sl2 = dev_sdot4(vl.y, xb, sl2);
                            sh2 = dev_sdot4(vh.x, xa, sh2); sh2 = dev_sdot4(vh.y, xb, sh2);
                        }
                        if (nt > 3) {
                            const int32_t xa = s_lo_qs[3][bk * 8 + w], xb = s_lo_qs[3][bk * 8 + w + 4];
                            sl3 = dev_sdot4(vl.x, xa, sl3); sl3 = dev_sdot4(vl.y, xb, sl3);
                            sh3 = dev_sdot4(vh.x, xa, sh3); sh3 = dev_sdot4(vh.y, xb, sh3);
                        }
                    }
                }
            }
            const float dx0 = s_lo_d[0][bk];
            gl0 += dwl * dx0 * (float) sl0; gh0 += dwh * dx0 * (float) sh0;
            if constexpr (multi_t) {
                if (nt > 1) { const float dx1 = s_lo_d[1][bk]; gl1 += dwl * dx1 * (float) sl1; gh1 += dwh * dx1 * (float) sh1; }
                if (nt > 2) { const float dx2 = s_lo_d[2][bk]; gl2 += dwl * dx2 * (float) sl2; gh2 += dwh * dx2 * (float) sh2; }
                if (nt > 3) { const float dx3 = s_lo_d[3][bk]; gl3 += dwl * dx3 * (float) sl3; gh3 += dwh * dx3 * (float) sh3; }
            }
        }
        gl0 = (gl0 + __shfl_xor(gl0, 16, WAVE_SIZE)) * scale_up;
        gh0 = (gh0 + __shfl_xor(gh0, 16, WAVE_SIZE)) * scale_up;
        if constexpr (multi_t) {
            if (nt > 1) { gl1 = (gl1 + __shfl_xor(gl1, 16, WAVE_SIZE)) * scale_up; gh1 = (gh1 + __shfl_xor(gh1, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 2) { gl2 = (gl2 + __shfl_xor(gl2, 16, WAVE_SIZE)) * scale_up; gh2 = (gh2 + __shfl_xor(gh2, 16, WAVE_SIZE)) * scale_up; }
            if (nt > 3) { gl3 = (gl3 + __shfl_xor(gl3, 16, WAVE_SIZE)) * scale_up; gh3 = (gh3 + __shfl_xor(gh3, 16, WAVE_SIZE)) * scale_up; }
        }
        if (half == 0) {
            const float * x0p = xn + ((t0 + 0) * hc + c) * d_model + d0;
            ml0 += x0p[r] / (1.0f + __expf(-gl0)); mh0 += x0p[16 + r] / (1.0f + __expf(-gh0));
            if constexpr (multi_t) {
                if (nt > 1) { const float * xp = xn + ((t0 + 1) * hc + c) * d_model + d0; ml1 += xp[r] / (1.0f + __expf(-gl1)); mh1 += xp[16 + r] / (1.0f + __expf(-gh1)); }
                if (nt > 2) { const float * xp = xn + ((t0 + 2) * hc + c) * d_model + d0; ml2 += xp[r] / (1.0f + __expf(-gl2)); mh2 += xp[16 + r] / (1.0f + __expf(-gh2)); }
                if (nt > 3) { const float * xp = xn + ((t0 + 3) * hc + c) * d_model + d0; ml3 += xp[r] / (1.0f + __expf(-gl3)); mh3 += xp[16 + r] / (1.0f + __expf(-gh3)); }
            }
        }
    }

    __shared__ float s_mix[NT_MAX][4][32];
    if (half == 0) {
        s_mix[0][warp][r] = ml0; s_mix[0][warp][16 + r] = mh0;
        if constexpr (multi_t) {
            if (nt > 1) { s_mix[1][warp][r] = ml1; s_mix[1][warp][16 + r] = mh1; }
            if (nt > 2) { s_mix[2][warp][r] = ml2; s_mix[2][warp][16 + r] = mh2; }
            if (nt > 3) { s_mix[3][warp][r] = ml3; s_mix[3][warp][16 + r] = mh3; }
        }
    }
    __syncthreads();
    if (warp < nt) {
        const int ti = warp;
        const float val = (s_mix[ti][0][lane] + s_mix[ti][1][lane] + s_mix[ti][2][lane] + s_mix[ti][3][lane]) * (1.0f / (float) hc);
        out_mixed[(t0 + ti) * d_model + d0 + lane] = val;
        const int64_t out_blk = (t0 + ti) * (d_model / 32) + blk_d;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + out_blk * 8, out_d + out_blk);
    }
}

// 3c. HIGH-OCCUPANCY 16-WARP (512-thread = 4 waves/SIMD32!) HC_reduce + HC_up + Pre-Mix + Q8 for hc==4, lr_dim==256!
template <bool is_q8, bool multi_t>
__global__ void k_hc_reduce_up_mix_q8_16w(const float * __restrict__ split_buf,
                                          const uint8_t * __restrict__ W_up,
                                          const float * __restrict__ xn,
                                          float * __restrict__ inject,
                                          float * __restrict__ out_mixed,
                                          int32_t * __restrict__ out_qs,
                                          float * __restrict__ out_d,
                                          int64_t d_model, bool has_inject,
                                          int64_t n_tokens, int SK, float scale_dn, float scale_up, float scale_inj) {
    // Grid: (d_model/32, multi_t ? (n_tokens+3)/4 : 1), Block: (32, 16)
    constexpr int hc = 4;
    constexpr int lr_dim = 256;
    constexpr int n_blocks_k = 8;
    const int64_t blk_d = blockIdx.x;
    const int64_t d0    = blk_d * 32;
    const int64_t t0    = multi_t ? ((int64_t) blockIdx.y * 4) : 0;
    const int     nt    = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane  = threadIdx.x; // 0..31
    const int     warp  = threadIdx.y; // 0..15
    const int     r     = lane & 15;
    const int     half  = lane >> 4;
    const int64_t tot_dn     = lr_dim + (has_inject ? hc : 0);
    const float   sc_dn_eff  = scale_dn  * 0.25f;
    const float   sc_inj_eff = scale_inj * 0.25f;
    constexpr int NT_MAX     = multi_t ? 4 : 1;
    constexpr size_t tile_bytes = is_q8 ? (16 * 34) : (16 * 17);

    // Phase 1: Warps 0..7 reduce all 8 K-blocks in 1 parallel step; Warp 8 writes inject!
    __shared__ int32_t s_lo_qs[NT_MAX][64];
    __shared__ float   s_lo_d[NT_MAX][8];
    for (int ti = 0; ti < nt; ++ti) {
        const int64_t tok = t0 + ti;
        if (warp < 8) {
            const int i = warp * 32 + lane;
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + i];
            const float v  = acc * sc_dn_eff;
            const float sv = v / (1.0f + __expf(-v));
            dev_warp_quant_f32_to_q8(sv, lane, &s_lo_qs[ti][warp * 8], &s_lo_d[ti][warp]);
        } else if (has_inject && blk_d == 0 && warp == 8 && lane < hc) {
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) acc += split_buf[(tok * SK + sk) * tot_dn + (lr_dim + lane)];
            inject[tok * hc + lane] = acc * sc_inj_eff;
        }
    }
    __syncthreads();

    // Phase 2: All 16 warps compute (c=0..3, hi_tile=0..1, k_half=0..1) -> 4 waves/SIMD32!
    const int c       = warp >> 2;        // 0..3
    const int hi_tile = (warp >> 1) & 1;  // 0 or 1
    const int k_half  = warp & 1;         // 0 (bk 0..3) or 1 (bk 4..7)
    const int64_t tile = (c * d_model + d0) / 16 + hi_tile;
    const uint8_t * w_tile = W_up + (size_t) tile * (size_t) n_blocks_k * tile_bytes;

    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    const int bk0 = k_half * 4;
#pragma unroll
    for (int bk = bk0; bk < bk0 + 4; ++bk) {
        const uint8_t * tb = w_tile + (size_t) bk * tile_bytes;
        const uint32_t * q32 = (const uint32_t *) tb;
        const float dw = is_q8 ? dev_fp16_bits_to_f32(((const uint16_t *) (tb + 512))[r])
                               : dev_ue4m3_to_f32(tb[256 + r]);
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if constexpr (is_q8) {
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const int w = half * 4 + wi;
                const int32_t qv = (int32_t) q32[w * 16 + r];
                s0 = dev_sdot4(qv, s_lo_qs[0][bk * 8 + w], s0);
                if constexpr (multi_t) {
                    if (nt > 1) s1 = dev_sdot4(qv, s_lo_qs[1][bk * 8 + w], s1);
                    if (nt > 2) s2 = dev_sdot4(qv, s_lo_qs[2][bk * 8 + w], s2);
                    if (nt > 3) s3 = dev_sdot4(qv, s_lo_qs[3][bk * 8 + w], s3);
                }
            }
        } else {
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = half * 2 + wi;
                const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                s0 = dev_sdot4(v.x, s_lo_qs[0][bk * 8 + w], s0); s0 = dev_sdot4(v.y, s_lo_qs[0][bk * 8 + w + 4], s0);
                if constexpr (multi_t) {
                    if (nt > 1) { s1 = dev_sdot4(v.x, s_lo_qs[1][bk * 8 + w], s1); s1 = dev_sdot4(v.y, s_lo_qs[1][bk * 8 + w + 4], s1); }
                    if (nt > 2) { s2 = dev_sdot4(v.x, s_lo_qs[2][bk * 8 + w], s2); s2 = dev_sdot4(v.y, s_lo_qs[2][bk * 8 + w + 4], s2); }
                    if (nt > 3) { s3 = dev_sdot4(v.x, s_lo_qs[3][bk * 8 + w], s3); s3 = dev_sdot4(v.y, s_lo_qs[3][bk * 8 + w + 4], s3); }
                }
            }
        }
        g0 += dw * s_lo_d[0][bk] * (float) s0;
        if constexpr (multi_t) {
            if (nt > 1) g1 += dw * s_lo_d[1][bk] * (float) s1;
            if (nt > 2) g2 += dw * s_lo_d[2][bk] * (float) s2;
            if (nt > 3) g3 += dw * s_lo_d[3][bk] * (float) s3;
        }
    }

    __shared__ float s_g[NT_MAX][4][2][32];
    g0 += __shfl_xor(g0, 16, WAVE_SIZE);
    if (half == 0) s_g[0][c][k_half][hi_tile * 16 + r] = g0;
    if constexpr (multi_t) {
        if (nt > 1) { g1 += __shfl_xor(g1, 16, WAVE_SIZE); if (half == 0) s_g[1][c][k_half][hi_tile * 16 + r] = g1; }
        if (nt > 2) { g2 += __shfl_xor(g2, 16, WAVE_SIZE); if (half == 0) s_g[2][c][k_half][hi_tile * 16 + r] = g2; }
        if (nt > 3) { g3 += __shfl_xor(g3, 16, WAVE_SIZE); if (half == 0) s_g[3][c][k_half][hi_tile * 16 + r] = g3; }
    }
    __syncthreads();

    // Phase 3: Warps 0..nt-1 combine all 4 channels + sigmoid pre-mix + write F32 & Q8!
    if (warp < nt) {
        const int ti = warp;
        const int64_t tok = t0 + ti;
        float acc = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const float gv = (s_g[ti][ch][0][lane] + s_g[ti][ch][1][lane]) * scale_up;
            acc += xn[(tok * 4 + ch) * d_model + d0 + lane] / (1.0f + __expf(-gv));
        }
        const float val = acc * 0.25f;
        out_mixed[tok * d_model + d0 + lane] = val;
        const int64_t out_blk = tok * (d_model / 32) + blk_d;
        dev_warp_quant_f32_to_q8(val, lane, out_qs + out_blk * 8, out_d + out_blk);
    }
}

// 4a. Fused HC Combine + Next Sub-Layer HC RMSNorm -> xn (F32) + Q8 (16 warps/block = 512 threads!)
template <bool is_sk4>
__global__ void k_hc_combine_norm_q8(float * __restrict__ res_hc,
                                     const float * __restrict__ block_or_split,
                                     const float * __restrict__ inject,
                                     const float * __restrict__ w_next_norm,
                                     float * __restrict__ next_xn,
                                     int32_t * __restrict__ q8_qs,
                                     float * __restrict__ q8_d,
                                     int64_t d_model, int hc, float eps, float scale_w) {
    // Grid: (hc, n_tokens), Block: (512) = 16 warps
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const int64_t row_off = (tok * hc + c) * d_model;
    float *       rt  = res_hc  + row_off;
    const float * wn  = w_next_norm + c * d_model;
    float *       dst = next_xn + row_off;
    const int64_t nblk = d_model / 32;
    const int64_t blk_base = (tok * hc + c) * nblk;
    const int nw   = blockDim.x >> 5;   // 16
    const int warp = threadIdx.x >> 5;  // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const float w_inj = inject ? (2.0f / (1.0f + __expf(-inject[tok * hc + c]))) : 1.0f;

    float s = 0.0f;
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        float bo;
        if constexpr (is_sk4) {
            const float * sp_t = block_or_split + (tok * 4) * d_model;
            bo = (sp_t[0 * d_model + i] + sp_t[1 * d_model + i] +
                  sp_t[2 * d_model + i] + sp_t[3 * d_model + i]) * scale_w;
        } else {
            bo = block_or_split[tok * d_model + i];
        }
        const float u = rt[i] + bo * w_inj;
        rt[i] = u;
        s += u * u;
    }
    __shared__ float red[16];
    s = dev_warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? red[lane] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        const float val = rt[i] * inv * wn[i];
        dst[i] = val;
        dev_warp_quant_f32_to_q8(val, lane, q8_qs + (blk_base + b) * 8, q8_d + (blk_base + b));
    }
}

// 4b. Fused Prefill HC Combine + Next Sub-Layer HC RMSNorm -> xn_bf16 (supports both F32 and BF16 block_out!)
template <bool block_is_bf16, bool do_norm>
__global__ void k_hc_combine_norm_bf16(float * __restrict__ res_hc,
                                       const void * __restrict__ block_out_v,
                                       const float * __restrict__ inject,
                                       const float * __restrict__ w_next_norm,
                                       uint16_t * __restrict__ next_xn_bf16,
                                       int64_t d_model, int hc, float eps) {
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const int64_t d4  = d_model / 4;
    float4 *       rt4  = (float4 *) (res_hc + (tok * hc + c) * d_model);
    const float w_inj = inject ? (2.0f / (1.0f + __expf(-inject[tok * hc + c]))) : 1.0f;

    auto load_b = [&](int64_t i) -> float4 {
        if constexpr (block_is_bf16) {
            const uint2 b2 = ((const uint2 *) ((const uint16_t *) block_out_v + tok * d_model))[i];
            return make_float4(dev_bf16_bits_to_f32((uint16_t) (b2.x & 0xFFFFu)),
                               dev_bf16_bits_to_f32((uint16_t) (b2.x >> 16)),
                               dev_bf16_bits_to_f32((uint16_t) (b2.y & 0xFFFFu)),
                               dev_bf16_bits_to_f32((uint16_t) (b2.y >> 16)));
        } else {
            return ((const float4 *) ((const float *) block_out_v + tok * d_model))[i];
        }
    };

    __shared__ float red[32];
    if (d4 <= (int64_t) blockDim.x * 2) {
        const int64_t i0 = threadIdx.x;
        const int64_t i1 = i0 + blockDim.x;
        float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float s = 0.0f;
        if (i0 < d4) {
            const float4 r = rt4[i0];
            const float4 b = load_b(i0);
            u0 = make_float4(r.x + b.x * w_inj, r.y + b.y * w_inj, r.z + b.z * w_inj, r.w + b.w * w_inj);
            rt4[i0] = u0;
            if constexpr (do_norm) s += u0.x * u0.x + u0.y * u0.y + u0.z * u0.z + u0.w * u0.w;
        }
        if (i1 < d4) {
            const float4 r = rt4[i1];
            const float4 b = load_b(i1);
            u1 = make_float4(r.x + b.x * w_inj, r.y + b.y * w_inj, r.z + b.z * w_inj, r.w + b.w * w_inj);
            rt4[i1] = u1;
            if constexpr (do_norm) s += u1.x * u1.x + u1.y * u1.y + u1.z * u1.z + u1.w * u1.w;
        }
        if constexpr (!do_norm) return;
        s = dev_warp_reduce_sum(s);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        if (threadIdx.x < 32) {
            const int nw = blockDim.x >> 5;
            float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
            v = dev_warp_reduce_sum(v);
            if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) d_model + eps);
        }
        __syncthreads();
        const float inv = red[0];
        const float4 * wn4  = (const float4 *) (w_next_norm + c * d_model);
        uint2 *        dst2 = (uint2 *)        (next_xn_bf16 + (tok * hc + c) * d_model);
        if (i0 < d4) {
            const float4 w = wn4[i0];
            const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(u0.x * inv * w.x)
                              | ((uint32_t) dev_f32_to_bf16_bits(u0.y * inv * w.y) << 16);
            const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(u0.z * inv * w.z)
                              | ((uint32_t) dev_f32_to_bf16_bits(u0.w * inv * w.w) << 16);
            dst2[i0] = make_uint2(lo, hi);
        }
        if (i1 < d4) {
            const float4 w = wn4[i1];
            const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(u1.x * inv * w.x)
                              | ((uint32_t) dev_f32_to_bf16_bits(u1.y * inv * w.y) << 16);
            const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(u1.z * inv * w.z)
                              | ((uint32_t) dev_f32_to_bf16_bits(u1.w * inv * w.w) << 16);
            dst2[i1] = make_uint2(lo, hi);
        }
        return;
    }

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 r = rt4[i];
        const float4 b = load_b(i);
        const float4 u = make_float4(r.x + b.x * w_inj, r.y + b.y * w_inj, r.z + b.z * w_inj, r.w + b.w * w_inj);
        rt4[i] = u;
        if constexpr (do_norm) s += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    }
    if constexpr (!do_norm) return;
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const float4 * wn4  = (const float4 *) (w_next_norm + c * d_model);
    uint2 *        dst2 = (uint2 *)        (next_xn_bf16 + (tok * hc + c) * d_model);
    for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 u = rt4[i];
        const float4 w = wn4[i];
        const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(u.x * inv * w.x)
                          | ((uint32_t) dev_f32_to_bf16_bits(u.y * inv * w.y) << 16);
        const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(u.z * inv * w.z)
                          | ((uint32_t) dev_f32_to_bf16_bits(u.w * inv * w.w) << 16);
        dst2[i] = make_uint2(lo, hi);
    }
}

// 4c. Direct PCIe-P2P 2-GPU Fused AllReduce + HC Combine (+ optional next HC RMSNorm -> xn + Q8)!
//     100% HIP-Graph capturable across both GPUs! Uses fixed (r0 + r1) order for bit-identical parity!
template <bool do_norm>
__global__ void k_p2p_hc_combine_norm_q8(const float * __restrict__ self_buf,
                                         const float * __restrict__ peer_buf,
                                         uint32_t * __restrict__ self_sig,
                                         uint32_t * __restrict__ peer_sig,
                                         const uint32_t * __restrict__ d_epoch,
                                         int slot, int rank,
                                         float * __restrict__ res_hc,
                                         const float * __restrict__ inject,
                                         const float * __restrict__ w_next_norm,
                                         float * __restrict__ next_xn,
                                         int32_t * __restrict__ q8_qs,
                                         float * __restrict__ q8_d,
                                         int64_t d_model, int hc, float eps) {
    // Grid: (hc, n_tokens), Block: (512) = 16 warps
    const uint32_t ep = *d_epoch;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(&self_sig[slot], ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(&peer_sig[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const int64_t row_off = (tok * hc + c) * d_model;
    float *       rt  = res_hc + row_off;
    const float * b0  = ((rank == 0) ? self_buf : peer_buf) + tok * d_model;
    const float * b1  = ((rank == 0) ? peer_buf : self_buf) + tok * d_model;
    const int64_t nblk = d_model / 32;
    const int nw   = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float w_inj = inject ? (2.0f / (1.0f + __expf(-inject[tok * hc + c]))) : 1.0f;

    float s = 0.0f;
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        const float bo = b0[i] + b1[i];
        const float u  = rt[i] + bo * w_inj;
        rt[i] = u;
        if constexpr (do_norm) s += u * u;
    }
    if constexpr (!do_norm) return;

    __shared__ float red[16];
    s = dev_warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? red[lane] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const float * wn  = w_next_norm + c * d_model;
    float *       dst = next_xn + row_off;
    const int64_t blk_base = (tok * hc + c) * nblk;
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        const float val = rt[i] * inv * wn[i];
        dst[i] = val;
        dev_warp_quant_f32_to_q8(val, lane, q8_qs + (blk_base + b) * 8, q8_d + (blk_base + b));
    }
}

// 4. Fused Split-K (SK=4) Reduce + HC Combine (ZERO extra kernel, ZERO d_proj_out write/read!)
__global__ void k_hc_combine_sk4(float * __restrict__ res_hc, const float * __restrict__ split_buf,
                                 const float * __restrict__ inject,
                                 int64_t d_model, int hc, float scale_w) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4 = d_model / 4;
    if (i4 >= d4) return;
    const float4 * sp4 = (const float4 *) split_buf;
    const float4 s0 = sp4[0 * d4 + i4];
    const float4 s1 = sp4[1 * d4 + i4];
    const float4 s2 = sp4[2 * d4 + i4];
    const float4 s3 = sp4[3 * d4 + i4];
    const float bx = (s0.x + s1.x + s2.x + s3.x) * scale_w;
    const float by = (s0.y + s1.y + s2.y + s3.y) * scale_w;
    const float bz = (s0.z + s1.z + s2.z + s3.z) * scale_w;
    const float bw = (s0.w + s1.w + s2.w + s3.w) * scale_w;
    float4 * rt = (float4 *) res_hc;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-inject[c]));
        float4 cur = rt[c * d4 + i4];
        cur.x += bx * w; cur.y += by * w; cur.z += bz * w; cur.w += bw * w;
        rt[c * d4 + i4] = cur;
    }
}

__global__ void k_hc_combine(float * __restrict__ res_hc, const float * __restrict__ block_out,
                             const float * __restrict__ inject,
                             int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t tok = blockIdx.y;
    const int64_t i4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4  = d_model / 4;
    if (tok >= n_tokens || i4 >= d4) return;
    const float4 b = ((const float4 *) (block_out + tok * d_model))[i4];
    float4 *      rt = (float4 *) (res_hc + tok * hc * d_model);
    const float * it = inject + tok * hc;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-it[c]));
        float4 cur = rt[c * d4 + i4];
        cur.x += b.x * w; cur.y += b.y * w; cur.z += b.z * w; cur.w += b.w * w;
        rt[c * d4 + i4] = cur;
    }
}

__global__ void k_split_qkv_gate(const float * __restrict__ qkvz, float * __restrict__ qkv, float * __restrict__ z,
                                 int64_t n_tokens, int64_t qkv_dim, int64_t z_dim) {
    const int64_t tok = blockIdx.y;
    const int64_t i   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = qkv_dim + z_dim;
    if (tok >= n_tokens || i >= tot) return;
    const float v = qkvz[tok * tot + i];
    if (i < qkv_dim) qkv[tok * qkv_dim + i] = v;
    else             z[tok * z_dim + (i - qkv_dim)] = v;
}

__global__ void k_split_ba(const float * __restrict__ ba, float * __restrict__ beta, float * __restrict__ alpha,
                           int64_t n_tokens, int64_t n_heads) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || h >= n_heads) return;
    beta[tok * n_heads + h]  = ba[tok * (2 * n_heads) + h];
    alpha[tok * n_heads + h] = ba[tok * (2 * n_heads) + n_heads + h];
}

// Mega-Fused Shared-Expert Kernels (T=1..16, KIND: 0=ROCmI4, 1=Q6_K, 2=Q4_T_ROCMFPX, 3=Q2_0_ROCME8): 8 kernels -> 3 kernels!
template <int KIND, bool multi_t>
__global__ void k_shexp_gate_up_sk(const uint8_t * __restrict__ W_gate,
                                   const uint8_t * __restrict__ W_up,
                                   const int32_t * __restrict__ x_qs,
                                   const float * __restrict__ x_d,
                                   float * __restrict__ split_buf,
                                   int64_t M, int64_t K, int64_t n_tokens, int SK) {
    const int64_t n_blocks_k = (KIND == 0 || KIND == 3) ? (K / 32) : (K / 256);
    const int64_t tile = blockIdx.x;
    const int     sk   = (int) blockIdx.y;
    const int64_t t0   = multi_t ? ((int64_t) blockIdx.z * 4) : 0;
    const int     nt   = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;

    const int64_t bk_beg = (n_blocks_k * sk) / SK;
    const int64_t bk_end = (n_blocks_k * (sk + 1)) / SK;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;

    for (int64_t bk = bk_beg + warp; bk < bk_end; bk += 4) {
        if (row < M) {
            if constexpr (KIND == 0) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const uint8_t * tbg = W_gate + tb_off;
                const uint8_t * tbu = W_up   + tb_off;
                const float dg = dev_ue4m3_to_f32(tbg[256 + r]);
                const float du = dev_ue4m3_to_f32(tbu[256 + r]);
                const uint32_t * qg32 = (const uint32_t *) tbg;
                const uint32_t * qu32 = (const uint32_t *) tbu;
                const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8;
                const float *   xd_b = x_d  + t0 * d_stride + bk;
                int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
                int su0 = 0, su1 = 0, su2 = 0, su3 = 0;
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 vg = dev_rocmi4_unpack_nibbles(qg32[w * 16 + r]);
                    const int2 vu = dev_rocmi4_unpack_nibbles(qu32[w * 16 + r]);
                    const int32_t xa0 = xq_b[w], xb0 = xq_b[w + 4];
                    sg0 = dev_sdot4(vg.x, xa0, sg0); sg0 = dev_sdot4(vg.y, xb0, sg0);
                    su0 = dev_sdot4(vu.x, xa0, su0); su0 = dev_sdot4(vu.y, xb0, su0);
                    if constexpr (multi_t) {
                        if (nt > 1) { const int32_t xa = xq_b[1*q_stride+w], xb = xq_b[1*q_stride+w+4]; sg1 = dev_sdot4(vg.x, xa, sg1); sg1 = dev_sdot4(vg.y, xb, sg1); su1 = dev_sdot4(vu.x, xa, su1); su1 = dev_sdot4(vu.y, xb, su1); }
                        if (nt > 2) { const int32_t xa = xq_b[2*q_stride+w], xb = xq_b[2*q_stride+w+4]; sg2 = dev_sdot4(vg.x, xa, sg2); sg2 = dev_sdot4(vg.y, xb, sg2); su2 = dev_sdot4(vu.x, xa, su2); su2 = dev_sdot4(vu.y, xb, su2); }
                        if (nt > 3) { const int32_t xa = xq_b[3*q_stride+w], xb = xq_b[3*q_stride+w+4]; sg3 = dev_sdot4(vg.x, xa, sg3); sg3 = dev_sdot4(vg.y, xb, sg3); su3 = dev_sdot4(vu.x, xa, su3); su3 = dev_sdot4(vu.y, xb, su3); }
                    }
                }
                const float dx0 = xd_b[0];
                g0 += dg * dx0 * (float) sg0; u0 += du * dx0 * (float) su0;
                if constexpr (multi_t) {
                    if (nt > 1) { const float dx1 = xd_b[1*d_stride]; g1 += dg * dx1 * (float) sg1; u1 += du * dx1 * (float) su1; }
                    if (nt > 2) { const float dx2 = xd_b[2*d_stride]; g2 += dg * dx2 * (float) sg2; u2 += du * dx2 * (float) su2; }
                    if (nt > 3) { const float dx3 = xd_b[3*d_stride]; g3 += dg * dx3 * (float) sg3; u3 += du * dx3 * (float) su3; }
                }
            } else if constexpr (KIND == 3) {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
                const uint8_t * tbg = W_gate + tb_off;
                const uint8_t * tbu = W_up   + tb_off;
                const float dg = dev_ue4m3_to_f32(tbg[128 + r]);
                const float du = dev_ue4m3_to_f32(tbu[128 + r]);
                const uint32_t sg_w = ((const uint32_t *) tbg)[r], ig_w = ((const uint32_t *) (tbg + 64))[r];
                const uint32_t su_w = ((const uint32_t *) tbu)[r], iu_w = ((const uint32_t *) (tbu + 64))[r];
                const int sh0 = half * 16, sh1 = half * 16 + 8;
                const int2 vg0 = dev_rocme8_unpack8((uint8_t) ((sg_w >> sh0) & 0xFFu), (uint8_t) ((ig_w >> sh0) & 0xFFu));
                const int2 vg1 = dev_rocme8_unpack8((uint8_t) ((sg_w >> sh1) & 0xFFu), (uint8_t) ((ig_w >> sh1) & 0xFFu));
                const int2 vu0 = dev_rocme8_unpack8((uint8_t) ((su_w >> sh0) & 0xFFu), (uint8_t) ((iu_w >> sh0) & 0xFFu));
                const int2 vu1 = dev_rocme8_unpack8((uint8_t) ((su_w >> sh1) & 0xFFu), (uint8_t) ((iu_w >> sh1) & 0xFFu));
                const int32_t * xq_b = x_qs + t0 * q_stride + bk * 8 + half * 4;
                const float *   xd_b = x_d  + t0 * d_stride + bk;
                auto d2 = [](const int2 & a, const int2 & b, const int32_t * xp) {
                    int s = dev_sdot4(a.x, xp[0], 0);
                    s = dev_sdot4(a.y, xp[1], s);
                    s = dev_sdot4(b.x, xp[2], s);
                    return dev_sdot4(b.y, xp[3], s);
                };
                const float dx0 = xd_b[0];
                g0 += dg * dx0 * (float) d2(vg0, vg1, xq_b);
                u0 += du * dx0 * (float) d2(vu0, vu1, xq_b);
                if constexpr (multi_t) {
                    if (nt > 1) { const float dx = xd_b[1*d_stride]; g1 += dg * dx * (float) d2(vg0, vg1, xq_b + 1*q_stride); u1 += du * dx * (float) d2(vu0, vu1, xq_b + 1*q_stride); }
                    if (nt > 2) { const float dx = xd_b[2*d_stride]; g2 += dg * dx * (float) d2(vg0, vg1, xq_b + 2*q_stride); u2 += du * dx * (float) d2(vu0, vu1, xq_b + 2*q_stride); }
                    if (nt > 3) { const float dx = xd_b[3*d_stride]; g3 += dg * dx * (float) d2(vg0, vg1, xq_b + 3*q_stride); u3 += du * dx * (float) d2(vu0, vu1, xq_b + 3*q_stride); }
                }
            } else if constexpr (KIND == 2) {
                constexpr uint32_t nwords = 33u;
                const size_t blk_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
                const uint32_t * bg = ((const uint32_t *) W_gate) + blk_off;
                const uint32_t * bu = ((const uint32_t *) W_up)   + blk_off;
                const float dg = dev_fp16_bits_to_f32((uint16_t) (bg[0] & 0xFFFFu));
                const float du = dev_fp16_bits_to_f32((uint16_t) (bu[0] & 0xFFFFu));
                const int32_t * xq_b = x_qs + t0 * q_stride + bk * 64 + half * 32;
                const float *   xd_b = x_d  + t0 * d_stride + bk * 8  + half * 4;
                const uint32_t wbase = (uint32_t) (half * 16);
                uint32_t wg0 = bg[wbase * 16u], wg1 = bg[(wbase + 1u) * 16u];
                uint32_t wu0 = bu[wbase * 16u], wu1 = bu[(wbase + 1u) * 16u];
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
                    int su0 = 0, su1 = 0, su2 = 0, su3 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t wi  = wbase + (uint32_t) (sb * 4 + i);
                        const uint32_t wg2 = (wi + 2u < nwords) ? bg[(wi + 2u) * 16u] : 0u;
                        const uint32_t wu2 = (wi + 2u < nwords) ? bu[(wi + 2u) * 16u] : 0u;
                        const int32_t pg0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wg1, wg0, 22u));
                        const int32_t pg1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wg2, wg1, 6u));
                        const int32_t pu0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wu1, wu0, 22u));
                        const int32_t pu1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(wu2, wu1, 6u));
                        const int q0 = sb * 8 + i * 2;
                        const int32_t xa0 = xq_b[q0], xb0 = xq_b[q0 + 1];
                        sg0 = dev_sdot4(pg0, xa0, sg0); sg0 = dev_sdot4(pg1, xb0, sg0);
                        su0 = dev_sdot4(pu0, xa0, su0); su0 = dev_sdot4(pu1, xb0, su0);
                        if constexpr (multi_t) {
                            if (nt > 1) { const int32_t xa = xq_b[1*q_stride+q0], xb = xq_b[1*q_stride+q0+1]; sg1 = dev_sdot4(pg0, xa, sg1); sg1 = dev_sdot4(pg1, xb, sg1); su1 = dev_sdot4(pu0, xa, su1); su1 = dev_sdot4(pu1, xb, su1); }
                            if (nt > 2) { const int32_t xa = xq_b[2*q_stride+q0], xb = xq_b[2*q_stride+q0+1]; sg2 = dev_sdot4(pg0, xa, sg2); sg2 = dev_sdot4(pg1, xb, sg2); su2 = dev_sdot4(pu0, xa, su2); su2 = dev_sdot4(pu1, xb, su2); }
                            if (nt > 3) { const int32_t xa = xq_b[3*q_stride+q0], xb = xq_b[3*q_stride+q0+1]; sg3 = dev_sdot4(pg0, xa, sg3); sg3 = dev_sdot4(pg1, xb, sg3); su3 = dev_sdot4(pu0, xa, su3); su3 = dev_sdot4(pu1, xb, su3); }
                        }
                        wg0 = wg1; wg1 = wg2; wu0 = wu1; wu1 = wu2;
                    }
                    g0 += dg * (float) sg0 * xd_b[sb]; u0 += du * (float) su0 * xd_b[sb];
                    if constexpr (multi_t) {
                        if (nt > 1) { g1 += dg * (float) sg1 * xd_b[1*d_stride+sb]; u1 += du * (float) su1 * xd_b[1*d_stride+sb]; }
                        if (nt > 2) { g2 += dg * (float) sg2 * xd_b[2*d_stride+sb]; u2 += du * (float) su2 * xd_b[2*d_stride+sb]; }
                        if (nt > 3) { g3 += dg * (float) sg3 * xd_b[3*d_stride+sb]; u3 += du * (float) su3 * xd_b[3*d_stride+sb]; }
                    }
                }
            } else {
                const size_t tb_off = ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
                const uint8_t * tbg = W_gate + tb_off;
                const uint8_t * tbu = W_up   + tb_off;
                const int32_t * xq_b = x_qs + t0 * q_stride + bk * 64 + half * 32;
                const float *   xd_b = x_d  + t0 * d_stride + bk * 8  + half * 4;
                auto eval_q6k = [&](const uint8_t * tb, float & o0, float & o1, float & o2, float & o3) {
                    const uint32_t * ql32 = (const uint32_t *) tb;
                    const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
                    const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
                    const float d = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
                    const uint32_t sc_lo = sc32[(2 * half + 0) * 16 + r];
                    const uint32_t sc_hi = sc32[(2 * half + 1) * 16 + r];
                    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
                    for (int qg = 0; qg < 4; ++qg) {
                        const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                        const int sc_sh0 = (qg & 1) * 16;
                        const float sc0 = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                        const float sc1 = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                        const int ql_w0 = 16 * half + ((qg & 1) ? 8 : 0);
                        const int qh_w0 = 8 * half;
                        const int ql_sh = (qg >= 2) ? 4 : 0;
                        const int qh_sh = qg * 2;
                        int a0=0, c0=0, a1=0, c1=0, a2=0, c2=0, a3=0, c3=0;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0+q)*16+r],   qh32[(qh_w0+q)*16+r],   ql_sh, qh_sh);
                            const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0+4+q)*16+r], qh32[(qh_w0+4+q)*16+r], ql_sh, qh_sh);
                            a0 = dev_sdot4(w0, xq_b[qg*8+q], a0); c0 = dev_sdot4(w1, xq_b[qg*8+4+q], c0);
                            if constexpr (multi_t) {
                                if (nt > 1) { a1 = dev_sdot4(w0, xq_b[1*q_stride+qg*8+q], a1); c1 = dev_sdot4(w1, xq_b[1*q_stride+qg*8+4+q], c1); }
                                if (nt > 2) { a2 = dev_sdot4(w0, xq_b[2*q_stride+qg*8+q], a2); c2 = dev_sdot4(w1, xq_b[2*q_stride+qg*8+4+q], c2); }
                                if (nt > 3) { a3 = dev_sdot4(w0, xq_b[3*q_stride+qg*8+q], a3); c3 = dev_sdot4(w1, xq_b[3*q_stride+qg*8+4+q], c3); }
                            }
                        }
                        b0 += xd_b[qg] * (sc0 * (float) a0 + sc1 * (float) c0);
                        if constexpr (multi_t) {
                            if (nt > 1) b1 += xd_b[1*d_stride+qg] * (sc0 * (float) a1 + sc1 * (float) c1);
                            if (nt > 2) b2 += xd_b[2*d_stride+qg] * (sc0 * (float) a2 + sc1 * (float) c2);
                            if (nt > 3) b3 += xd_b[3*d_stride+qg] * (sc0 * (float) a3 + sc1 * (float) c3);
                        }
                    }
                    o0 += d * b0;
                    if constexpr (multi_t) { if (nt > 1) o1 += d * b1; if (nt > 2) o2 += d * b2; if (nt > 3) o3 += d * b3; }
                };
                eval_q6k(tbg, g0, g1, g2, g3);
                eval_q6k(tbu, u0, u1, u2, u3);
            }
        }
    }

    constexpr int NT_MAX = multi_t ? 4 : 1;
    __shared__ float sg[NT_MAX][4][32];
    __shared__ float su[NT_MAX][4][32];
    sg[0][warp][lane] = g0; su[0][warp][lane] = u0;
    if constexpr (multi_t) {
        if (nt > 1) { sg[1][warp][lane] = g1; su[1][warp][lane] = u1; }
        if (nt > 2) { sg[2][warp][lane] = g2; su[2][warp][lane] = u2; }
        if (nt > 3) { sg[3][warp][lane] = g3; su[3][warp][lane] = u3; }
    }
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        const int64_t up_off = n_tokens * (int64_t) SK * M;
        auto st_t = [&](int ti) {
            const int64_t off = ((t0 + ti) * SK + sk) * M + row;
            split_buf[off] =
                (sg[ti][0][r] + sg[ti][0][r+16]) + (sg[ti][1][r] + sg[ti][1][r+16]) +
                (sg[ti][2][r] + sg[ti][2][r+16]) + (sg[ti][3][r] + sg[ti][3][r+16]);
            split_buf[up_off + off] =
                (su[ti][0][r] + su[ti][0][r+16]) + (su[ti][1][r] + su[ti][1][r+16]) +
                (su[ti][2][r] + su[ti][2][r+16]) + (su[ti][3][r] + su[ti][3][r+16]);
        };
        st_t(0);
        if constexpr (multi_t) {
            if (nt > 1) st_t(1);
            if (nt > 2) st_t(2);
            if (nt > 3) st_t(3);
        }
    }
}

__global__ void k_shexp_reduce_silu_q8(const float * __restrict__ split_buf,
                                       const float * __restrict__ x_norm,
                                       const float * __restrict__ w_router_shexp,
                                       int32_t * __restrict__ h_qs, float * __restrict__ h_d,
                                       float * __restrict__ gate_scalar_out,
                                       int64_t d_ff, int64_t d_model, int64_t n_tokens, int SK,
                                       float sc_gate, float sc_up) {
    // Grid: (d_ff/32 + 1, n_tokens), Block: (32) — ZERO __syncthreads()!
    const int64_t tok  = blockIdx.y;
    const int     lane = threadIdx.x; // 0..31
    const int64_t nblk = d_ff / 32;
    if ((int64_t) blockIdx.x < nblk) {
        const int64_t i = (int64_t) blockIdx.x * 32 + lane;
        const int64_t up_off = n_tokens * (int64_t) SK * d_ff;
        float g = 0.0f, u = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            const int64_t off = (tok * SK + sk) * d_ff + i;
            g += split_buf[off];
            u += split_buf[up_off + off];
        }
        g *= sc_gate; u *= sc_up;
        const float val = (g / (1.0f + __expf(-g))) * u;
        const int64_t qblk = tok * nblk + blockIdx.x;
        dev_warp_quant_f32_to_q8(val, lane, h_qs + qblk * 8, h_d + qblk);
    } else {
        float gval = 1.0f;
        if (w_router_shexp) {
            const float4 * x4 = (const float4 *) (x_norm + tok * d_model);
            const float4 * w4 = (const float4 *) w_router_shexp;
            const int64_t d4  = d_model / 4;
            float dot = 0.0f;
            for (int64_t c = lane; c < d4; c += WAVE_SIZE) {
                const float4 xv = x4[c], wv = w4[c];
                dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
            }
            dot = dev_warp_reduce_sum(dot);
            gval = 1.0f / (1.0f + __expf(-dot));
        }
        if (lane == 0) gate_scalar_out[tok] = gval;
    }
}

// FUSED Shared-Expert Split-K Reduce + SiLU + In-Register Hadamard-256 FWHT + Direct Q8 + Gate Scalar!
__global__ void k_shexp_reduce_silu_fwht_q8(const float * __restrict__ split_buf,
                                            const float * __restrict__ x_norm,
                                            const float * __restrict__ w_router_shexp,
                                            const int8_t * __restrict__ signs_down,
                                            int32_t * __restrict__ h_qs, float * __restrict__ h_d,
                                            float * __restrict__ gate_scalar_out,
                                            int64_t d_ff, int64_t d_model, int64_t n_tokens, int SK,
                                            float sc_gate, float sc_up) {
    // Grid: (d_ff/256 + 1, n_tokens), Block: (32) — ZERO __syncthreads(), ZERO fwht_buf DRAM!
    const int64_t tok  = blockIdx.y;
    const int     lane = threadIdx.x;
    const int64_t n256 = d_ff / 256;
    if ((int64_t) blockIdx.x < n256) {
        const int64_t base   = (int64_t) blockIdx.x * 256 + lane * 8;
        const int64_t up_off = n_tokens * (int64_t) SK * d_ff;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float g = 0.0f, u = 0.0f;
            for (int sk = 0; sk < SK; ++sk) {
                const int64_t off = (tok * SK + sk) * d_ff + base + i;
                g += split_buf[off];
                u += split_buf[up_off + off];
            }
            g *= sc_gate; u *= sc_up;
            const float val = (g / (1.0f + __expf(-g))) * u;
            const float s   = signs_down ? (float) signs_down[base + i] : 1.0f;
            v[i] = val * s;
        }
        auto bfly = [](float & a, float & b) { float t = a + b; b = a - b; a = t; };
        bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
        bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
        bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const bool hi = (lane & mask) != 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float other = __shfl_xor(v[i], mask, WAVE_SIZE);
                v[i] = hi ? (other - v[i]) : (v[i] + other);
            }
        }
        constexpr float inv_sqrt256 = 0.0625f;
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= inv_sqrt256;
            am = fmaxf(am, fabsf(v[i]));
        }
        am = fmaxf(am, __shfl_xor(am, 1, WAVE_SIZE));
        am = fmaxf(am, __shfl_xor(am, 2, WAVE_SIZE));
        const float d   = am / 127.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        uint32_t q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v[i] * inv)));
        }
        const int sb       = lane >> 2;
        const int sub_lane = lane & 3;
        const int64_t g_blk = (tok * n256 + (int64_t) blockIdx.x) * 8 + sb;
        h_qs[g_blk * 8 + sub_lane * 2 + 0] = (int32_t) (q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24));
        h_qs[g_blk * 8 + sub_lane * 2 + 1] = (int32_t) (q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24));
        if (sub_lane == 0) h_d[g_blk] = d;
    } else {
        float gval = 1.0f;
        if (w_router_shexp) {
            const float4 * x4 = (const float4 *) (x_norm + tok * d_model);
            const float4 * w4 = (const float4 *) w_router_shexp;
            const int64_t d4  = d_model / 4;
            float dot = 0.0f;
            for (int64_t c = lane; c < d4; c += WAVE_SIZE) {
                const float4 xv = x4[c], wv = w4[c];
                dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
            }
            dot = dev_warp_reduce_sum(dot);
            gval = 1.0f / (1.0f + __expf(-dot));
        }
        if (lane == 0) gate_scalar_out[tok] = gval;
    }
}

template <int KIND, bool multi_t>
__global__ void k_shexp_down_add(const uint8_t * __restrict__ W_down,
                                 const int32_t * __restrict__ h_qs,
                                 const float * __restrict__ h_d,
                                 const float * __restrict__ gate_scalar,
                                 float * __restrict__ dst,
                                 int64_t M, int64_t K, int64_t n_tokens, float sc_down, bool add_to_dst) {
    const int64_t n_blocks_k = (KIND == 0 || KIND == 3) ? (K / 32) : (K / 256);
    const int64_t tile = blockIdx.x;
    const int64_t t0   = multi_t ? ((int64_t) blockIdx.y * 4) : 0;
    const int     nt   = multi_t ? (int) min((int64_t) 4, n_tokens - t0) : 1;
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     r    = lane & 15;
    const int     half = lane >> 4;
    const int64_t row  = tile * 16 + r;
    const int64_t q_stride = K / 4;
    const int64_t d_stride = K / 32;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int64_t bk = warp; bk < n_blocks_k; bk += 4) {
        if (row < M) {
            if constexpr (KIND == 0) {
                const uint8_t * tb = W_down + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);
                const float dw = dev_ue4m3_to_f32(tb[256 + r]);
                const uint32_t * q32 = (const uint32_t *) tb;
                const int32_t * xq_b = h_qs + t0 * q_stride + bk * 8;
                const float *   xd_b = h_d  + t0 * d_stride + bk;
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = half * 2 + wi;
                    const int2 v = dev_rocmi4_unpack_nibbles(q32[w * 16 + r]);
                    s0 = dev_sdot4(v.x, xq_b[w], s0); s0 = dev_sdot4(v.y, xq_b[w + 4], s0);
                    if constexpr (multi_t) {
                        if (nt > 1) { s1 = dev_sdot4(v.x, xq_b[1*q_stride+w], s1); s1 = dev_sdot4(v.y, xq_b[1*q_stride+w+4], s1); }
                        if (nt > 2) { s2 = dev_sdot4(v.x, xq_b[2*q_stride+w], s2); s2 = dev_sdot4(v.y, xq_b[2*q_stride+w+4], s2); }
                        if (nt > 3) { s3 = dev_sdot4(v.x, xq_b[3*q_stride+w], s3); s3 = dev_sdot4(v.y, xq_b[3*q_stride+w+4], s3); }
                    }
                }
                a0 += dw * xd_b[0] * (float) s0;
                if constexpr (multi_t) {
                    if (nt > 1) a1 += dw * xd_b[1*d_stride] * (float) s1;
                    if (nt > 2) a2 += dw * xd_b[2*d_stride] * (float) s2;
                    if (nt > 3) a3 += dw * xd_b[3*d_stride] * (float) s3;
                }
            } else if constexpr (KIND == 3) {
                const uint8_t * tb = W_down + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 9);
                const float dw = dev_ue4m3_to_f32(tb[128 + r]);
                const uint32_t sv = ((const uint32_t *) tb)[r], iv = ((const uint32_t *) (tb + 64))[r];
                const int sh0 = half * 16, sh1 = half * 16 + 8;
                const int2 v0 = dev_rocme8_unpack8((uint8_t) ((sv >> sh0) & 0xFFu), (uint8_t) ((iv >> sh0) & 0xFFu));
                const int2 v1 = dev_rocme8_unpack8((uint8_t) ((sv >> sh1) & 0xFFu), (uint8_t) ((iv >> sh1) & 0xFFu));
                const int32_t * xq_b = h_qs + t0 * q_stride + bk * 8 + half * 4;
                const float *   xd_b = h_d  + t0 * d_stride + bk;
                auto d2 = [](const int2 & a, const int2 & b, const int32_t * xp) {
                    int s = dev_sdot4(a.x, xp[0], 0);
                    s = dev_sdot4(a.y, xp[1], s);
                    s = dev_sdot4(b.x, xp[2], s);
                    return dev_sdot4(b.y, xp[3], s);
                };
                a0 += dw * xd_b[0] * (float) d2(v0, v1, xq_b);
                if constexpr (multi_t) {
                    if (nt > 1) a1 += dw * xd_b[1*d_stride] * (float) d2(v0, v1, xq_b + 1*q_stride);
                    if (nt > 2) a2 += dw * xd_b[2*d_stride] * (float) d2(v0, v1, xq_b + 2*q_stride);
                    if (nt > 3) a3 += dw * xd_b[3*d_stride] * (float) d2(v0, v1, xq_b + 3*q_stride);
                }
            } else if constexpr (KIND == 2) {
                constexpr uint32_t nwords = 33u;
                const uint32_t * blk = ((const uint32_t *) W_down) + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * nwords * 16 + (size_t) r;
                const float dw = dev_fp16_bits_to_f32((uint16_t) (blk[0] & 0xFFFFu));
                const int32_t * xq_b = h_qs + t0 * q_stride + bk * 64 + half * 32;
                const float *   xd_b = h_d  + t0 * d_stride + bk * 8  + half * 4;
                const uint32_t wbase = (uint32_t) (half * 16);
                uint32_t w0 = blk[wbase * 16u], w1 = blk[(wbase + 1u) * 16u];
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t wi = wbase + (uint32_t) (sb * 4 + i);
                        const uint32_t w2 = (wi + 2u < nwords) ? blk[(wi + 2u) * 16u] : 0u;
                        const int32_t p0 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w1, w0, 22u));
                        const int32_t p1 = dev_trellis_pack4<4u>(__builtin_amdgcn_alignbit(w2, w1, 6u));
                        const int q0 = sb * 8 + i * 2;
                        s0 = dev_sdot4(p0, xq_b[q0], s0); s0 = dev_sdot4(p1, xq_b[q0 + 1], s0);
                        if constexpr (multi_t) {
                            if (nt > 1) { s1 = dev_sdot4(p0, xq_b[1*q_stride+q0], s1); s1 = dev_sdot4(p1, xq_b[1*q_stride+q0+1], s1); }
                            if (nt > 2) { s2 = dev_sdot4(p0, xq_b[2*q_stride+q0], s2); s2 = dev_sdot4(p1, xq_b[2*q_stride+q0+1], s2); }
                            if (nt > 3) { s3 = dev_sdot4(p0, xq_b[3*q_stride+q0], s3); s3 = dev_sdot4(p1, xq_b[3*q_stride+q0+1], s3); }
                        }
                        w0 = w1; w1 = w2;
                    }
                    a0 += dw * (float) s0 * xd_b[sb];
                    if constexpr (multi_t) {
                        if (nt > 1) a1 += dw * (float) s1 * xd_b[1*d_stride+sb];
                        if (nt > 2) a2 += dw * (float) s2 * xd_b[2*d_stride+sb];
                        if (nt > 3) a3 += dw * (float) s3 * xd_b[3*d_stride+sb];
                    }
                }
            } else {
                const uint8_t * tb = W_down + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 210);
                const uint32_t * ql32 = (const uint32_t *) tb;
                const uint32_t * qh32 = (const uint32_t *) (tb + 2048);
                const uint32_t * sc32 = (const uint32_t *) (tb + 3072);
                const float d = dev_fp16_bits_to_f32(((const uint16_t *) (tb + 3328))[r]);
                const uint32_t sc_lo = sc32[(2 * half + 0) * 16 + r];
                const uint32_t sc_hi = sc32[(2 * half + 1) * 16 + r];
                const int32_t * xq_b = h_qs + t0 * q_stride + bk * 64 + half * 32;
                const float *   xd_b = h_d  + t0 * d_stride + bk * 8  + half * 4;
                float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
                for (int qg = 0; qg < 4; ++qg) {
                    const uint32_t sc_w = (qg < 2) ? sc_lo : sc_hi;
                    const int sc_sh0 = (qg & 1) * 16;
                    const float sc0 = (float) (int8_t) ((sc_w >> sc_sh0) & 0xFFu);
                    const float sc1 = (float) (int8_t) ((sc_w >> (sc_sh0 + 8)) & 0xFFu);
                    const int ql_w0 = 16 * half + ((qg & 1) ? 8 : 0);
                    const int qh_w0 = 8 * half;
                    const int ql_sh = (qg >= 2) ? 4 : 0;
                    const int qh_sh = qg * 2;
                    int p0=0, q0=0, p1=0, q1=0, p2=0, q2=0, p3=0, q3=0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int32_t w0 = dev_q6k_unpack4(ql32[(ql_w0+q)*16+r],   qh32[(qh_w0+q)*16+r],   ql_sh, qh_sh);
                        const int32_t w1 = dev_q6k_unpack4(ql32[(ql_w0+4+q)*16+r], qh32[(qh_w0+4+q)*16+r], ql_sh, qh_sh);
                        p0 = dev_sdot4(w0, xq_b[qg*8+q], p0); q0 = dev_sdot4(w1, xq_b[qg*8+4+q], q0);
                        if constexpr (multi_t) {
                            if (nt > 1) { p1 = dev_sdot4(w0, xq_b[1*q_stride+qg*8+q], p1); q1 = dev_sdot4(w1, xq_b[1*q_stride+qg*8+4+q], q1); }
                            if (nt > 2) { p2 = dev_sdot4(w0, xq_b[2*q_stride+qg*8+q], p2); q2 = dev_sdot4(w1, xq_b[2*q_stride+qg*8+4+q], q2); }
                            if (nt > 3) { p3 = dev_sdot4(w0, xq_b[3*q_stride+qg*8+q], p3); q3 = dev_sdot4(w1, xq_b[3*q_stride+qg*8+4+q], q3); }
                        }
                    }
                    b0 += xd_b[qg] * (sc0 * (float) p0 + sc1 * (float) q0);
                    if constexpr (multi_t) {
                        if (nt > 1) b1 += xd_b[1*d_stride+qg] * (sc0 * (float) p1 + sc1 * (float) q1);
                        if (nt > 2) b2 += xd_b[2*d_stride+qg] * (sc0 * (float) p2 + sc1 * (float) q2);
                        if (nt > 3) b3 += xd_b[3*d_stride+qg] * (sc0 * (float) p3 + sc1 * (float) q3);
                    }
                }
                a0 += d * b0;
                if constexpr (multi_t) { if (nt > 1) a1 += d * b1; if (nt > 2) a2 += d * b2; if (nt > 3) a3 += d * b3; }
            }
        }
    }

    constexpr int NT_MAX = multi_t ? 4 : 1;
    __shared__ float smem[NT_MAX][4][32];
    smem[0][warp][lane] = a0;
    if constexpr (multi_t) {
        if (nt > 1) smem[1][warp][lane] = a1;
        if (nt > 2) smem[2][warp][lane] = a2;
        if (nt > 3) smem[3][warp][lane] = a3;
    }
    __syncthreads();
    if (warp == 0 && lane < 16 && row < M) {
        auto wr = [&](int ti) {
            const float tot = ((smem[ti][0][r] + smem[ti][0][r+16]) + (smem[ti][1][r] + smem[ti][1][r+16]) +
                               (smem[ti][2][r] + smem[ti][2][r+16]) + (smem[ti][3][r] + smem[ti][3][r+16]))
                              * (sc_down * gate_scalar[t0 + ti]);
            if (add_to_dst) dst[(t0 + ti) * M + row] += tot;
            else            dst[(t0 + ti) * M + row]  = tot;
        };
        wr(0);
        if constexpr (multi_t) {
            if (nt > 1) wr(1);
            if (nt > 2) wr(2);
            if (nt > 3) wr(3);
        }
    }
}

// Fused Prefill Shared-Expert SiLU * Up * Sigmoid(X @ w_g) -> BF16/F32!
// Exploits linearity: g * (h @ W_down^T) == (g * h) @ W_down^T -> eliminates 5.12 GB scratch_out + gate_add!
template <bool out_bf16>
__global__ void k_shexp_silu_gate_prefill(const float * __restrict__ gu_f32,
                                          const float * __restrict__ x_norm,
                                          const float * __restrict__ w_g,
                                          void * __restrict__ dst_out,
                                          int64_t n_tokens, int64_t d_ff, int64_t d_model,
                                          float sc_g, float sc_u) {
    const int64_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    float g = 1.0f;
    if (w_g != nullptr) {
        const float4 * x4 = (const float4 *) (x_norm + tok * d_model);
        const float4 * w4 = (const float4 *) w_g;
        const int64_t d4  = d_model >> 2;
        float s = 0.0f;
        for (int64_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 xv = x4[i], wv = w4[i];
            s += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
        __shared__ float red[8];
        s = dev_warp_reduce_sum(s);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        if (threadIdx.x < 32) {
            float v = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
            v = dev_warp_reduce_sum(v);
            if (threadIdx.x == 0) red[0] = 1.0f / (1.0f + __expf(-v));
        }
        __syncthreads();
        g = red[0];
    }
    const float * gate_p = gu_f32 + tok * (2 * d_ff);
    const float * up_p   = gate_p + d_ff;
    const float g_sc_u   = g * sc_u;
    for (int64_t i = threadIdx.x; i < d_ff; i += blockDim.x) {
        const float gv = gate_p[i] * sc_g;
        const float v  = (gv / (1.0f + __expf(-gv))) * (up_p[i] * g_sc_u);
        if constexpr (out_bf16) {
            ((uint16_t *) dst_out)[tok * d_ff + i] = dev_f32_to_bf16_bits(v);
        } else {
            ((float *) dst_out)[tok * d_ff + i] = v;
        }
    }
}

__global__ void k_shexp_gate_add(const float * __restrict__ x_norm, const float * __restrict__ w_g,
                                 const float * __restrict__ shexp_out, float * __restrict__ dst,
                                 int64_t n_tokens, int64_t d_model) {
    const int64_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const float * xn = x_norm + tok * d_model;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) s += xn[i] * w_g[i];
    __shared__ float red[32];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) red[0] = 1.0f / (1.0f + expf(-v));
    }
    __syncthreads();
    const float g = red[0];
    const float * so = shexp_out + tok * d_model;
    float *       do_ = dst      + tok * d_model;
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) do_[i] += so[i] * g;
}

__global__ void k_ple_gate_value(const float * __restrict__ key_n,
                                 const float * __restrict__ query_n,
                                 const float * __restrict__ value,
                                 float * __restrict__ gated_out,
                                 int64_t d_model, int hc) {
    const int64_t tok = blockIdx.y;
    const int64_t c   = blockIdx.x;
    const float * kr = key_n   + (tok * hc + c) * d_model;
    const float * qr = query_n + (tok * hc + c) * d_model;
    const float * vr = value   + tok * d_model;
    float *       gr = gated_out + (tok * hc + c) * d_model;

    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) s += kr[i] * qr[i];
    __shared__ float red[32];
    s = dev_warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) {
            const float sv  = v * rsqrtf((float) d_model);
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
            red[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float g = red[0];
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        gr[i] = vr[i] * g;
    }
}

__global__ void k_ple_conv_silu_add(const float * __restrict__ norm_gated,
                                    const float * __restrict__ gated,
                                    const void * __restrict__ conv_w,
                                    int is_f16,
                                    float * __restrict__ conv_state,
                                    float * __restrict__ res_hc,
                                    int64_t n_tokens, int64_t hc_dim, int kern, int dil,
                                    float * __restrict__ conv_state_hist, int max_hist_steps) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const int hist = (kern - 1) * dil;
    float * cs = conv_state + c * hist;
    const int64_t state_stride = hc_dim * hist;
    float w[8];
    if (is_f16) {
        const uint16_t * wp = (const uint16_t *) conv_w + c * kern;
        for (int k = 0; k < kern; ++k) w[k] = dev_fp16_bits_to_f32(wp[k]);
    } else {
        const float * wp = (const float *) conv_w + c * kern;
        for (int k = 0; k < kern; ++k) w[k] = wp[k];
    }

    float ring[16];
    for (int i = 0; i < hist; ++i) ring[i] = cs[i];

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float cur = norm_gated[t * hc_dim + c];
        float acc = cur * w[kern - 1];
        for (int k = 0; k < kern - 1; ++k) {
            const int tap = hist - (kern - 1 - k) * dil;
            acc += ring[tap] * w[k];
        }
        const float co = acc / (1.0f + expf(-acc));
        res_hc[t * hc_dim + c] += gated[t * hc_dim + c] + co;
        for (int i = 0; i < hist - 1; ++i) ring[i] = ring[i + 1];
        if (hist > 0) ring[hist - 1] = cur;
        if (conv_state_hist && t < (int64_t) max_hist_steps) {
            float * hs = conv_state_hist + t * state_stride + c * hist;
            for (int i = 0; i < hist; ++i) hs[i] = ring[i];
        }
    }
    for (int i = 0; i < hist; ++i) cs[i] = ring[i];
}

// MTP [e_norm; h_norm[s]] concatenation across HC streams: [n_tokens * hc, 2 * d_model]
__global__ void k_mtp_eh_concat(const float * __restrict__ e_norm,
                                const float * __restrict__ h_norm,
                                float * __restrict__ eh_out,
                                int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t tok = blockIdx.z;
    const int64_t s   = blockIdx.y;
    const int64_t d   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || s >= hc || d >= d_model) return;
    float * dst = eh_out + (tok * hc + s) * (2 * d_model);
    dst[d]           = e_norm[tok * d_model + d];
    dst[d_model + d] = h_norm[(tok * hc + s) * d_model + d];
}

// Exact inverse of dev_ue4m3_to_f32: subnormals [0..7] = u/1024, normals [8..126] = 2^(e4-8)*(1 + m/8)!
__device__ __forceinline__ uint8_t dev_f32_to_ue4m3(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 240.0f) return 0x7Eu;
    if (x < (1.0f / 128.0f)) {
        int m = __float2int_rn(x * 1024.0f);
        return (uint8_t) max(0, min(8, m));
    }
    uint32_t u = __float_as_uint(x);
    int exp = (int) ((u >> 23) & 0xFFu) - 127; // >= -7
    int e4  = exp + 8;                         // 1..15
    if (e4 > 15) return 0x7Eu;
    int mant = (int) (((u >> 20) & 7u) + ((u >> 19) & 1u));
    if (mant == 8) { mant = 0; ++e4; }
    if (e4 > 15 || (e4 == 15 && mant == 7)) return 0x7Eu;
    return (uint8_t) ((e4 << 3) | mant);
}

// Ultra-fast GPU quantizer: BF16 [n_rows, n_cols] -> AMD_TILE16_SWIZ Q4_0_ROCMI4 (2ms for 248K LM head!).
__global__ void k_quant_bf16_to_rocmi4_swiz(const uint16_t * __restrict__ src_bf16,
                                            uint8_t * __restrict__ dst_swiz,
                                            int64_t n_rows, int64_t n_cols) {
    const int64_t tile = blockIdx.y;
    const int64_t bk   = blockIdx.x;
    const int     r    = threadIdx.x; // 0..15 (row in tile)
    const int64_t row  = tile * 16 + r;
    const int64_t n_blocks_k = n_cols / 32;
    uint8_t * tb = dst_swiz + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * (16 * 17);

    float v[32];
    float amax = 0.0f;
    if (row < n_rows) {
        const uint16_t * sr = src_bf16 + row * n_cols + bk * 32;
        for (int i = 0; i < 32; ++i) {
            v[i] = dev_bf16_bits_to_f32(sr[i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
    } else {
        for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    }
    const uint8_t sc_u8 = dev_f32_to_ue4m3(amax / 7.0f);
    const float d = dev_ue4m3_to_f32(sc_u8);
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    tb[256 + r] = sc_u8;
    uint32_t * q32 = (uint32_t *) tb;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t pack = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qlo = max(-8, min(7, __float2int_rn(v[w * 4 + i]      * inv)));
            const int qhi = max(-8, min(7, __float2int_rn(v[16 + w * 4 + i] * inv)));
            const uint32_t byte = (uint32_t) ((qlo & 0x0F) | ((qhi & 0x0F) << 4));
            pack |= (byte << (8 * i));
        }
        q32[w * 16 + r] = pack;
    }
}

// 64-Block Parallel Argmax & Top-2 for T=1 large vocabularies (saturates all 64 RDNA4 CUs!)
__global__ void k_argmax_f32_part(const float * __restrict__ logits,
                                  float * __restrict__ part_v,
                                  int32_t * __restrict__ part_i,
                                  int64_t vocab) {
    const int64_t n_blocks = gridDim.x;
    const int64_t b = blockIdx.x;
    const int64_t beg = (vocab * b) / n_blocks;
    const int64_t end = (vocab * (b + 1)) / n_blocks;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = (int32_t) i; }
    }
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float ov = __shfl_down(best_v, off, WAVE_SIZE);
        const int32_t oi = __shfl_down(best_i, off, WAVE_SIZE);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if ((threadIdx.x & 31) == 0) { s_v[threadIdx.x >> 5] = best_v; s_i[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float bv = s_v[0]; int32_t bi = s_i[0];
        for (int w = 1; w < nw; ++w) { if (s_v[w] > bv) { bv = s_v[w]; bi = s_i[w]; } }
        part_v[b] = bv; part_i[b] = bi;
    }
}

__global__ void k_argmax_f32_final(const float * __restrict__ part_v,
                                   const int32_t * __restrict__ part_i,
                                   int32_t * __restrict__ out_id,
                                   float * __restrict__ out_val,
                                   int n_parts) {
    float bv = -1e30f; int32_t bi = 0;
    for (int i = threadIdx.x; i < n_parts; i += WAVE_SIZE) {
        if (part_v[i] > bv) { bv = part_v[i]; bi = part_i[i]; }
    }
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, WAVE_SIZE);
        const int32_t oi = __shfl_down(bi, off, WAVE_SIZE);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (threadIdx.x == 0) {
        out_id[0] = bi;
        if (out_val) out_val[0] = bv;
    }
}

__global__ void k_top2_f32_part(const float * __restrict__ logits,
                                float * __restrict__ part_v1, int32_t * __restrict__ part_i1,
                                float * __restrict__ part_v2, int32_t * __restrict__ part_i2,
                                int64_t vocab) {
    const int64_t n_blocks = gridDim.x;
    const int64_t b = blockIdx.x;
    const int64_t beg = (vocab * b) / n_blocks;
    const int64_t end = (vocab * (b + 1)) / n_blocks;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0, i2 = 1;
    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float v = logits[i];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = (int32_t) i; }
        else if (v > v2) { v2 = v; i2 = (int32_t) i; }
    }
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float ov1 = __shfl_down(v1, off, WAVE_SIZE);
        const int32_t oi1 = __shfl_down(i1, off, WAVE_SIZE);
        const float ov2 = __shfl_down(v2, off, WAVE_SIZE);
        const int32_t oi2 = __shfl_down(i2, off, WAVE_SIZE);
        if (ov1 > v1) {
            if (v1 > ov2) { v2 = v1; i2 = i1; } else { v2 = ov2; i2 = oi2; }
            v1 = ov1; i1 = oi1;
        } else if (ov1 > v2) { v2 = ov1; i2 = oi1; }
    }
    __shared__ float s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8], s_i2[8];
    if ((threadIdx.x & 31) == 0) {
        const int w = threadIdx.x >> 5;
        s_v1[w] = v1; s_i1[w] = i1; s_v2[w] = v2; s_i2[w] = i2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float bv1 = s_v1[0], bv2 = s_v2[0];
        int32_t bi1 = s_i1[0], bi2 = s_i2[0];
        for (int w = 1; w < nw; ++w) {
            if (s_v1[w] > bv1) {
                if (bv1 > s_v2[w]) { bv2 = bv1; bi2 = bi1; } else { bv2 = s_v2[w]; bi2 = s_i2[w]; }
                bv1 = s_v1[w]; bi1 = s_i1[w];
            } else if (s_v1[w] > bv2) { bv2 = s_v1[w]; bi2 = s_i1[w]; }
        }
        part_v1[b] = bv1; part_i1[b] = bi1; part_v2[b] = bv2; part_i2[b] = bi2;
    }
}

__global__ void k_top2_f32_final(const float * __restrict__ part_v1, const int32_t * __restrict__ part_i1,
                                 const float * __restrict__ part_v2, const int32_t * __restrict__ part_i2,
                                 int32_t * __restrict__ out_ids2, float * __restrict__ out_vals2,
                                 int n_parts) {
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0, i2 = 1;
    for (int i = threadIdx.x; i < n_parts; i += WAVE_SIZE) {
        const float pv1 = part_v1[i], pv2 = part_v2[i];
        const int32_t pi1 = part_i1[i], pi2 = part_i2[i];
        if (pv1 > v1) {
            if (v1 > pv2) { v2 = v1; i2 = i1; } else { v2 = pv2; i2 = pi2; }
            v1 = pv1; i1 = pi1;
        } else if (pv1 > v2) { v2 = pv1; i2 = pi1; }
    }
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float ov1 = __shfl_down(v1, off, WAVE_SIZE);
        const int32_t oi1 = __shfl_down(i1, off, WAVE_SIZE);
        const float ov2 = __shfl_down(v2, off, WAVE_SIZE);
        const int32_t oi2 = __shfl_down(i2, off, WAVE_SIZE);
        if (ov1 > v1) {
            if (v1 > ov2) { v2 = v1; i2 = i1; } else { v2 = ov2; i2 = oi2; }
            v1 = ov1; i1 = oi1;
        } else if (ov1 > v2) { v2 = ov1; i2 = oi1; }
    }
    if (threadIdx.x == 0) {
        out_ids2[0] = i1; out_ids2[1] = i2;
        if (out_vals2) { out_vals2[0] = v1; out_vals2[1] = v2; }
    }
}

__global__ void k_top2_f32(const float * __restrict__ logits,
                           int32_t * __restrict__ out_ids2,
                           float * __restrict__ out_vals2,
                           int64_t vocab) {
    const int64_t tok = blockIdx.x;
    const float * lr  = logits + tok * vocab;

    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0, i2 = 1;
    for (int64_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = (int32_t) i; }
        else if (v > v2) { v2 = v; i2 = (int32_t) i; }
    }
    __shared__ float   s_v1[32], s_v2[32];
    __shared__ int32_t s_i1[32], s_i2[32];
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float ov1 = __shfl_down(v1, off, WAVE_SIZE);
        const int32_t oi1 = __shfl_down(i1, off, WAVE_SIZE);
        const float ov2 = __shfl_down(v2, off, WAVE_SIZE);
        const int32_t oi2 = __shfl_down(i2, off, WAVE_SIZE);
        if (ov1 > v1) {
            if (v1 > ov2) { v2 = v1; i2 = i1; } else { v2 = ov2; i2 = oi2; }
            v1 = ov1; i1 = oi1;
        } else if (ov1 > v2) {
            v2 = ov1; i2 = oi1;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        const int w = threadIdx.x >> 5;
        s_v1[w] = v1; s_i1[w] = i1; s_v2[w] = v2; s_i2[w] = i2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float bv1 = s_v1[0], bv2 = s_v2[0];
        int32_t bi1 = s_i1[0], bi2 = s_i2[0];
        for (int w = 1; w < nw; ++w) {
            if (s_v1[w] > bv1) {
                if (bv1 > s_v2[w]) { bv2 = bv1; bi2 = bi1; } else { bv2 = s_v2[w]; bi2 = s_i2[w]; }
                bv1 = s_v1[w]; bi1 = s_i1[w];
            } else if (s_v1[w] > bv2) {
                bv2 = s_v1[w]; bi2 = s_i1[w];
            }
        }
        out_ids2[tok * 2 + 0] = bi1;
        out_ids2[tok * 2 + 1] = bi2;
        if (out_vals2) { out_vals2[tok * 2 + 0] = bv1; out_vals2[tok * 2 + 1] = bv2; }
    }
}

__global__ void k_argmax_f32(const float * __restrict__ logits,
                             int32_t * __restrict__ out_ids,
                             float * __restrict__ out_vals,
                             int64_t vocab) {
    const int64_t tok = blockIdx.x;
    const float * lr  = logits + tok * vocab;

    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int64_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = (int32_t) i;
        }
    }

    __shared__ float   s_val[32];
    __shared__ int32_t s_idx[32];

#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        const float   ov = __shfl_down(best_v, offset, WAVE_SIZE);
        const int32_t oi = __shfl_down(best_i, offset, WAVE_SIZE);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        s_val[threadIdx.x >> 5] = best_v;
        s_idx[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float   bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < nw; ++w) {
            if (s_val[w] > bv) { bv = s_val[w]; bi = s_idx[w]; }
        }
        out_ids[tok]  = bi;
        if (out_vals) out_vals[tok] = bv;
    }
}

} // namespace

// -----------------------------------------------------------------------------
// KernelContext Implementation
// -----------------------------------------------------------------------------

bool KernelContext::init(int dev, size_t max_weight_elems, size_t max_act_elems, hipStream_t stream, bool need_fwht) {
    destroy();
    device_id = dev;
    if (hipSetDevice(dev) != hipSuccess) return false;

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        arch_name = prop.gcnArchName;
        auto colon = arch_name.find(':');
        if (colon != std::string::npos) arch_name.resize(colon);
        device_name = prop.name;
        gfx_major = prop.major;
        gfx_minor = prop.minor;
        // Parse gfxNNMM accurately even when HIP reports legacy prop.major/minor.
        if (arch_name.rfind("gfx12", 0) == 0) {
            gfx_major = 12;
            gfx_minor = (arch_name.size() >= 6 && arch_name[5] >= '0' && arch_name[5] <= '9') ? (arch_name[5] - '0') : 0;
        } else if (arch_name.rfind("gfx11", 0) == 0) {
            gfx_major = 11;
            gfx_minor = (arch_name.size() >= 6 && arch_name[5] >= '0' && arch_name[5] <= '9') ? (arch_name[5] - '0') : 0;
        } else if (arch_name.rfind("gfx10", 0) == 0) {
            gfx_major = 10;
            gfx_minor = (arch_name.size() >= 6 && arch_name[5] >= '0' && arch_name[5] <= '9') ? (arch_name[5] - '0') : 3;
        }
        is_gfx12 = (gfx_major == 12);
        is_gfx11 = (gfx_major == 11);
        is_gfx10 = (gfx_major == 10);
        const char * env_uma = std::getenv("ROCMFPX_UMA");
        is_uma = (prop.integrated != 0) || (env_uma && std::atoi(env_uma) != 0);
    }

    if (rocblas_create_handle(&blas) != rocblas_status_success) return false;
    (void) rocblas_set_stream(blas, stream);

    size_t free_vram = 0, tot_vram = 0;
    (void) hipMemGetInfo(&free_vram, &tot_vram);
    const bool tight = (free_vram < 4000ull * 1024 * 1024);
    const size_t want_w  = tight ? (32ull * 1024 * 1024) : (64ull * 1024 * 1024);
    const size_t min_act = tight ? (16ull * 1024 * 1024) : (36ull * 1024 * 1024);
    bf16_weight_elems = std::max<size_t>(max_weight_elems, want_w);
    bf16_act_elems    = std::max<size_t>(max_act_elems, min_act);
    fwht_elems        = need_fwht ? bf16_act_elems : std::min<size_t>(bf16_act_elems, 12ull * 1024 * 1024);

    if (hipMalloc(&bf16_weight_buf, bf16_weight_elems * sizeof(uint16_t)) != hipSuccess) return false;
    if (hipMalloc(&bf16_act_buf,    bf16_act_elems    * sizeof(uint16_t)) != hipSuccess) return false;
    if (hipMalloc(&fwht_buf,        fwht_elems        * sizeof(float))    != hipSuccess) return false;
    const size_t q8_elems = std::max<size_t>(bf16_act_elems, min_act);
    if (hipMalloc(&q8_x_qs, (q8_elems / 4)  * sizeof(int32_t)) != hipSuccess) return false;
    if (hipMalloc(&q8_x_d,  (q8_elems / 32) * sizeof(float))   != hipSuccess) return false;
    if (hipMalloc(&fa_split_m, 64ull * 64 * FA_N_SPLITS * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&fa_split_l, 64ull * 64 * FA_N_SPLITS * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&fa_split_o, 64ull * 64 * FA_N_SPLITS * 256 * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&moe_batch_eids, 512 * sizeof(int32_t)) != hipSuccess) return false;
    if (hipHostMalloc(&moe_batch_eids_h, 512 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) return false;
    if (hipMalloc(&moe_batch_meta_d, 512 * 2 * sizeof(int32_t)) != hipSuccess) return false;
    if (hipHostMalloc(&moe_batch_meta_h, 512 * 2 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) return false;
    if (hipMalloc(&d_splitk_buf, 16ull * 8192 * sizeof(float)) != hipSuccess) return false;

    // Pre-initialize rocBLAS / Tensile BF16 (T,N), (N,N), (N,T), and BF16->BF16 WMMA kernels at load time!
    (void) rocblas_initialize();
    const float one = 1.0f, zero = 0.0f;
    (void) rocblas_gemm_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none,
        16, 16, 256, &one,
        bf16_weight_buf, rocblas_datatype_bf16_r, 256,
        bf16_act_buf,    rocblas_datatype_bf16_r, 256,
        &zero,
        fwht_buf, rocblas_datatype_f32_r, 16,
        fwht_buf, rocblas_datatype_f32_r, 16,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void) rocblas_gemm_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none,
        16, 16, 256, &one,
        bf16_weight_buf, rocblas_datatype_bf16_r, 256,
        bf16_act_buf,    rocblas_datatype_bf16_r, 256,
        &zero,
        bf16_act_buf, rocblas_datatype_bf16_r, 16,
        bf16_act_buf, rocblas_datatype_bf16_r, 16,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void) rocblas_gemm_ex(
        blas, rocblas_operation_none, rocblas_operation_none,
        256, 16, 256, &one,
        bf16_weight_buf, rocblas_datatype_bf16_r, 256,
        bf16_act_buf,    rocblas_datatype_bf16_r, 256,
        &zero,
        fwht_buf, rocblas_datatype_f32_r, 256,
        fwht_buf, rocblas_datatype_f32_r, 256,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void) rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_none, rocblas_operation_transpose,
        128, 128, 64, &one,
        bf16_weight_buf, rocblas_datatype_bf16_r, 128, 8192,
        bf16_act_buf,    rocblas_datatype_bf16_r, 128, 8192,
        &zero,
        fwht_buf, rocblas_datatype_f32_r, 128, 16384,
        fwht_buf, rocblas_datatype_f32_r, 128, 16384,
        2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void) rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_none, rocblas_operation_none,
        128, 64, 64, &one,
        bf16_weight_buf, rocblas_datatype_bf16_r, 128, 8192,
        bf16_act_buf,    rocblas_datatype_bf16_r, 64,  4096,
        &zero,
        bf16_weight_buf + 16384, rocblas_datatype_bf16_r, 128, 8192,
        bf16_weight_buf + 16384, rocblas_datatype_bf16_r, 128, 8192,
        2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void) hipStreamSynchronize(stream);
    return true;
}

bool KernelContext::init_moe(int max_tokens, int max_experts, int max_k, int d_model, int d_ff_exp) {
    if (hipSetDevice(device_id) != hipSuccess) return false;
    const size_t n_ent = (size_t) max_tokens * (size_t) max_k;
    if (hipMalloc(&moe_topk_ids,      n_ent * sizeof(int32_t))                != hipSuccess) return false;
    if (hipMalloc(&moe_topk_weights,  n_ent * sizeof(float))                  != hipSuccess) return false;
    if (hipMalloc(&moe_expert_counts, (size_t) max_experts * sizeof(int32_t)) != hipSuccess) return false;
    if (hipMalloc(&moe_expert_offs,   (size_t) (max_experts + 1) * sizeof(int32_t)) != hipSuccess) return false;
    if (hipMalloc(&moe_sorted_idx,    n_ent * sizeof(int32_t))                != hipSuccess) return false;
    if (hipMalloc(&moe_inv_idx,       n_ent * sizeof(int32_t))                != hipSuccess) return false;
    moe_gathered_bytes = n_ent * (size_t) d_model * sizeof(float);
    moe_gathered_x     = nullptr; // Lazily allocated only if fallback non-WMMA/Host-RAM MoE executes!
    if (hipMalloc(&moe_inter_gate,    n_ent * d_ff_exp * sizeof(float))       != hipSuccess) return false;
    if (hipMalloc(&moe_inter_up,      n_ent * d_ff_exp * sizeof(float))       != hipSuccess) return false;
    if (hipMalloc(&moe_inter_out,     n_ent * d_model * sizeof(float))        != hipSuccess) return false;
    if (hipHostMalloc(&moe_counts_host, (size_t) max_experts * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) return false;
    if (hipHostMalloc(&moe_offs_host,   (size_t) (max_experts + 1) * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) return false;
    moe_stage_bytes = std::max<size_t>((size_t) d_model * (size_t) d_ff_exp * 2, 2ull * 1024 * 1024);
    if (hipMalloc(&moe_stage_g, moe_stage_bytes) != hipSuccess) return false;
    if (hipMalloc(&moe_stage_u, moe_stage_bytes) != hipSuccess) return false;
    if (hipMalloc(&moe_stage_d, moe_stage_bytes) != hipSuccess) return false;
    moe_max_tiles = n_ent + (size_t) max_experts + 64;
    if (hipMalloc(&moe_tile_desc, moe_max_tiles * 3 * sizeof(int32_t)) != hipSuccess) return false;
    if (hipHostMalloc(&moe_tile_desc_host, moe_max_tiles * 3 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) return false;
    return true;
}

void KernelContext::destroy() {
    if (blas) {
        (void) hipSetDevice(device_id);
        (void) rocblas_destroy_handle(blas);
        blas = nullptr;
    }
    auto free_d = [&](auto *& p) { if (p) { (void) hipSetDevice(device_id); (void) hipFree(p); p = nullptr; } };
    auto free_h = [&](auto *& p) { if (p) { (void) hipHostFree(p); p = nullptr; } };
    free_d(bf16_weight_buf);
    free_d(bf16_act_buf);
    free_d(fwht_buf);
    free_d(q8_x_qs);
    free_d(q8_x_d);
    free_d(fa_split_m);
    free_d(fa_split_l);
    free_d(fa_split_o);
    free_d(moe_batch_eids);
    free_h(moe_batch_eids_h);
    free_d(moe_batch_meta_d);
    free_h(moe_batch_meta_h);
    free_d(moe_tile_desc);
    free_h(moe_tile_desc_host);
    free_d(moe_topk_ids);
    free_d(moe_topk_weights);
    free_d(moe_expert_counts);
    free_d(moe_expert_offs);
    free_d(moe_sorted_idx);
    free_d(moe_inv_idx);
    free_d(d_splitk_buf);
    free_d(moe_gathered_x);
    free_d(moe_inter_gate);
    free_d(moe_inter_up);
    free_d(moe_inter_out);
    free_h(moe_counts_host);
    free_h(moe_offs_host);
    free_d(moe_stage_g);
    free_d(moe_stage_u);
    free_d(moe_stage_d);
}

// -----------------------------------------------------------------------------
// Public Kernel Launchers
// -----------------------------------------------------------------------------

void launch_dequant_to_bf16(const void * src, uint16_t * dst_bf16,
                            TensorType type, WeightLayout layout,
                            int64_t n_rows, int64_t n_cols, hipStream_t stream) {
    const bool swiz = (layout == WeightLayout::AMD_TILE16_SWIZ);
    switch (type) {
        case TensorType::Q2_T_ROCMFPX:
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 16);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<2u, true>), grid, blk, 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) n_rows);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<2u, false>), grid, dim3(64), 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        case TensorType::Q3_T_ROCMFPX:
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 16);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<3u, true>), grid, blk, 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) n_rows);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<3u, false>), grid, dim3(64), 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        case TensorType::Q4_T_ROCMFPX:
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 16);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<4u, true>), grid, blk, 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) n_rows);
                hipLaunchKernelGGL((k_dequant_trellis_to_bf16<4u, false>), grid, dim3(64), 0, stream, (const uint32_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        case TensorType::Q4_0_ROCMI4:
        case TensorType::Q4_0_ROCMFP4_FAST: {
            const bool is_fp4 = (type == TensorType::Q4_0_ROCMFP4_FAST);
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 4);
                if (is_fp4) hipLaunchKernelGGL((k_dequant_rocmi4_to_bf16<true, true>),  grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
                else        hipLaunchKernelGGL((k_dequant_rocmi4_to_bf16<true, false>), grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                const uint32_t nb = (uint32_t) (n_cols / 32);
                dim3 grid((nb + 15) / 16, (uint32_t) n_rows);
                dim3 blk(4, 16);
                if (is_fp4) hipLaunchKernelGGL((k_dequant_rocmi4_to_bf16<false, true>),  grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
                else        hipLaunchKernelGGL((k_dequant_rocmi4_to_bf16<false, false>), grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        }
        case TensorType::Q2_0_ROCME8: {
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
                hipLaunchKernelGGL((k_dequant_rocme8_to_bf16<true>), grid, dim3(16, 4), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                const uint32_t nb = (uint32_t) (n_cols / 32);
                hipLaunchKernelGGL((k_dequant_rocme8_to_bf16<false>), dim3((nb + 15) / 16, (uint32_t) n_rows), dim3(4, 16), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        }
        case TensorType::Q2_0_ROCMFPX: {
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
                hipLaunchKernelGGL((k_dequant_rocmfp2_to_bf16<true>), grid, dim3(16, 4), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                const uint32_t nb = (uint32_t) (n_cols / 32);
                hipLaunchKernelGGL((k_dequant_rocmfp2_to_bf16<false>), dim3((nb + 15) / 16, (uint32_t) n_rows), dim3(4, 16), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        }
        case TensorType::Q6_0_ROCMFPX: {
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
                hipLaunchKernelGGL((k_dequant_rocmfp6_to_bf16<true>), grid, dim3(16, 4), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                const uint32_t nb = (uint32_t) (n_cols / 32);
                hipLaunchKernelGGL((k_dequant_rocmfp6_to_bf16<false>), dim3((nb + 15) / 16, (uint32_t) n_rows), dim3(4, 16), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        }
        case TensorType::Q6_K: {
            if (swiz) {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 16);
                hipLaunchKernelGGL(k_dequant_q6k_swiz_to_bf16, grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                dim3 grid((uint32_t) (n_cols / 256), (uint32_t) n_rows);
                hipLaunchKernelGGL(k_dequant_q6k_to_bf16, grid, dim3(64), 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
            return;
        }
        case TensorType::Q8_0:
        case TensorType::Q8_0_ROCMFPX: {
            if (swiz && type == TensorType::Q8_0) {
                dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
                dim3 blk(16, 8);
                hipLaunchKernelGGL(k_dequant_q8_swiz_to_bf16, grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                const uint32_t nb = (uint32_t) (n_cols / 32);
                dim3 grid((nb + 15) / 16, (uint32_t) n_rows);
                dim3 blk(8, 16);
                hipLaunchKernelGGL(k_dequant_q8_to_bf16, grid, blk, 0, stream, (const uint8_t *) src, dst_bf16, n_rows, n_cols, type == TensorType::Q8_0_ROCMFPX);
            }
            return;
        }
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16: {
            const int64_t n = n_rows * n_cols;
            const int kind = (type == TensorType::F32) ? 0 : (type == TensorType::F16 ? 1 : 2);
            hipLaunchKernelGGL(k_convert_to_bf16, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, src, dst_bf16, n, kind);
            return;
        }
        default:
            std::fprintf(stderr, "rocmfpx: unsupported dequant type %u\n", (uint32_t) type);
            return;
    }
}

void launch_f32_to_bf16(const float * src, uint16_t * dst, int64_t n, hipStream_t stream) {
    if ((n & 3) == 0) {
        const int64_t n4 = n / 4;
        hipLaunchKernelGGL(k_convert_f32_to_bf16_vec4, dim3((uint32_t) ((n4 + 255) / 256)), dim3(256), 0, stream,
                           (const float4 *) src, (uint2 *) dst, n4);
    } else {
        hipLaunchKernelGGL(k_convert_to_bf16, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, src, dst, n, 0);
    }
}

__global__ void k_add_bf16_f32acc(const uint16_t * __restrict__ a,
                                  const uint16_t * __restrict__ b,
                                  uint16_t * __restrict__ dst,
                                  int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 av = ((const uint2 *) a)[i];
    const uint2 bv = ((const uint2 *) b)[i];
    const float s0 = dev_bf16_bits_to_f32((uint16_t) (av.x & 0xFFFFu)) + dev_bf16_bits_to_f32((uint16_t) (bv.x & 0xFFFFu));
    const float s1 = dev_bf16_bits_to_f32((uint16_t) (av.x >> 16))     + dev_bf16_bits_to_f32((uint16_t) (bv.x >> 16));
    const float s2 = dev_bf16_bits_to_f32((uint16_t) (av.y & 0xFFFFu)) + dev_bf16_bits_to_f32((uint16_t) (bv.y & 0xFFFFu));
    const float s3 = dev_bf16_bits_to_f32((uint16_t) (av.y >> 16))     + dev_bf16_bits_to_f32((uint16_t) (bv.y >> 16));
    const uint32_t lo = (uint32_t) dev_f32_to_bf16_bits(s0) | ((uint32_t) dev_f32_to_bf16_bits(s1) << 16);
    const uint32_t hi = (uint32_t) dev_f32_to_bf16_bits(s2) | ((uint32_t) dev_f32_to_bf16_bits(s3) << 16);
    ((uint2 *) dst)[i] = make_uint2(lo, hi);
}

void launch_bf16_to_f32(const uint16_t * src, float * dst, int64_t n, hipStream_t stream) {
    hipLaunchKernelGGL(k_bf16_to_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, src, dst, n);
}

void launch_add_bf16_f32acc(const uint16_t * a, const uint16_t * b, uint16_t * dst, int64_t n, hipStream_t stream) {
    const int64_t n4 = n / 4;
    hipLaunchKernelGGL(k_add_bf16_f32acc, dim3((uint32_t) ((n4 + 255) / 256)), dim3(256), 0, stream, a, b, dst, n4);
}

// Contiguous 16B-aligned Q8 packed format: [int8_t qs[n] | float d[n/32]] -> 9/8 = 1.125 B/elem (44% smaller than BF16!)
__global__ void k_f32_to_q8_packed(const float * __restrict__ src, uint8_t * __restrict__ dst_q8, int64_t n) {
    const int64_t nblk = n / 32;
    const int64_t b    = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (b >= nblk) return;
    const int lane = threadIdx.x;
    const float v = src[b * 32 + lane];
    int32_t * qs = (int32_t *) dst_q8;
    float *   d  = (float *) (dst_q8 + n);
    dev_warp_quant_f32_to_q8(v, lane, qs + b * 8, d + b);
}

__global__ void k_q8_packed_to_f32(const uint8_t * __restrict__ src_q8, float * __restrict__ dst, int64_t n) {
    const int64_t nblk = n / 32;
    const int64_t b    = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (b >= nblk) return;
    const int lane = threadIdx.x;
    const int8_t q = ((const int8_t *) src_q8)[b * 32 + lane];
    const float  d = ((const float *) (src_q8 + n))[b];
    dst[b * 32 + lane] = (float) q * d;
}

__global__ void k_add_q8_packed_to_bf16(const uint8_t * __restrict__ a_q8,
                                        const uint8_t * __restrict__ b_q8,
                                        uint16_t * __restrict__ dst_bf16,
                                        int64_t n) {
    const int64_t nblk = n / 32;
    const int64_t b    = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (b >= nblk) return;
    const int lane = threadIdx.x;
    const int8_t qa = ((const int8_t *) a_q8)[b * 32 + lane];
    const int8_t qb = ((const int8_t *) b_q8)[b * 32 + lane];
    const float  da = ((const float *) (a_q8 + n))[b];
    const float  db = ((const float *) (b_q8 + n))[b];
    dst_bf16[b * 32 + lane] = dev_f32_to_bf16_bits((float) qa * da + (float) qb * db);
}

void launch_f32_to_q8_packed(const float * src, uint8_t * dst_q8, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_f32_to_q8_packed, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream, src, dst_q8, n);
}

void launch_q8_packed_to_f32(const uint8_t * src_q8, float * dst, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_q8_packed_to_f32, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream, src_q8, dst, n);
}

void launch_add_q8_packed_to_bf16(const uint8_t * a_q8, const uint8_t * b_q8, uint16_t * dst_bf16, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_add_q8_packed_to_bf16, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream, a_q8, b_q8, dst_bf16, n);
}

// Direct PCIe-Gen5 POSTED-WRITE 2-GPU Q8 Push + Local-Spin Wait/Unpack (ZERO non-posted PCIe reads!)
__global__ void k_p2p_signal_peer(uint32_t * __restrict__ peer_sig, const uint32_t * __restrict__ d_epoch, int slot) {
    __threadfence_system();
    __hip_atomic_store(&peer_sig[slot], *d_epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_p2p_wait_local(uint32_t * __restrict__ local_sig, const uint32_t * __restrict__ d_epoch, int slot) {
    const uint32_t ep = *d_epoch;
    while (__hip_atomic_load(&local_sig[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
        __builtin_amdgcn_s_sleep(1);
    }
}

__global__ void k_add_f32_q8_to_bf16(const float * __restrict__ local_f32,
                                     const uint8_t * __restrict__ local_q8,
                                     uint16_t * __restrict__ dst_bf16,
                                     int64_t n) {
    const int64_t nblk = n / 32;
    const int64_t b    = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (b >= nblk) return;
    const int lane = threadIdx.x;
    const int64_t idx = b * 32 + lane;
    const int8_t q = ((const int8_t *) local_q8)[idx];
    const float  d = ((const float *) (local_q8 + n))[b];
    dst_bf16[idx] = dev_f32_to_bf16_bits(local_f32[idx] + (float) q * d);
}

// 128-Byte Coalesced uint4 PCIe-Gen5 Posted-Write Burst Q8 Packer (32x fewer scale TLPs, 4x fewer qs TLPs!)
__global__ void k_f32_to_q8_packed_burst(const float * __restrict__ src, uint8_t * __restrict__ dst_q8, int64_t n) {
    // Grid: (n / 1024), Block: (32, 8) -> packs 32 Q8-32 blocks (1024B qs + 128B d) in LDS, bursts uint4 over PCIe!
    __shared__ uint4 s_qs[64];
    __shared__ uint4 s_d[8];
    int32_t * sq = (int32_t *) s_qs;
    float *   sd = (float *) s_d;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const int64_t b0 = (int64_t) blockIdx.x * 32;
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int b_loc = rep * 8 + warp;
        const float v = src[(b0 + b_loc) * 32 + lane];
        dev_warp_quant_f32_to_q8(v, lane, sq + b_loc * 8, sd + b_loc);
    }
    __syncthreads();
    const int tid = warp * 32 + lane;
    if (tid < 64) {
        ((uint4 *) dst_q8)[(int64_t) blockIdx.x * 64 + tid] = s_qs[tid];
    } else if (tid < 72) {
        ((uint4 *) (dst_q8 + n))[(int64_t) blockIdx.x * 8 + (tid - 64)] = s_d[tid - 64];
    }
}

void launch_p2p_q8_push(const float * src_f32, uint8_t * peer_q8,
                        uint32_t * peer_sig, const uint32_t * d_epoch,
                        int slot, int64_t n, hipStream_t stream) {
    if ((n % 1024) == 0 && n > 0) {
        hipLaunchKernelGGL(k_f32_to_q8_packed_burst, dim3((uint32_t) (n / 1024)), dim3(32, 8), 0, stream, src_f32, peer_q8, n);
    } else {
        const int64_t nblk = n / 32;
        hipLaunchKernelGGL(k_f32_to_q8_packed, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream, src_f32, peer_q8, n);
    }
    hipLaunchKernelGGL(k_p2p_signal_peer, dim3(1u), dim3(1u), 0, stream, peer_sig, d_epoch, slot);
}

void launch_p2p_wait_unpack_f32(const uint8_t * local_q8, float * dst_f32,
                                uint32_t * local_sig, const uint32_t * d_epoch,
                                int slot, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_p2p_wait_local, dim3(1u), dim3(1u), 0, stream, local_sig, d_epoch, slot);
    hipLaunchKernelGGL(k_q8_packed_to_f32, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream, local_q8, dst_f32, n);
}

void launch_p2p_wait_add_f32_q8_to_bf16(const float * local_f32, const uint8_t * local_q8, uint16_t * dst_bf16,
                                        uint32_t * local_sig, const uint32_t * d_epoch,
                                        int slot, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_p2p_wait_local, dim3(1u), dim3(1u), 0, stream, local_sig, d_epoch, slot);
    hipLaunchKernelGGL(k_add_f32_q8_to_bf16, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                       local_f32, local_q8, dst_bf16, n);
}

void launch_add_f32_q8_to_bf16(const float * local_f32, const uint8_t * local_q8, uint16_t * dst_bf16, int64_t n, hipStream_t stream) {
    const int64_t nblk = n / 32;
    hipLaunchKernelGGL(k_add_f32_q8_to_bf16, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                       local_f32, local_q8, dst_bf16, n);
}

__global__ void k_silu_mul_to_q8(const float * __restrict__ gate,
                                 const float * __restrict__ up,
                                 int32_t * __restrict__ out_qs,
                                 float * __restrict__ out_d,
                                 int64_t nblk) {
    const int64_t b = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (b >= nblk) return;
    const int lane = threadIdx.x;
    const int64_t idx = b * 32 + lane;
    const float g = gate[idx];
    const float v = (g / (1.0f + __expf(-g))) * up[idx];
    dev_warp_quant_f32_to_q8(v, lane, out_qs + b * 8, out_d + b);
}

__global__ void k_add_shexp_scaled_t16(float * __restrict__ Y,
                                       const float * __restrict__ shexp_out,
                                       const float * __restrict__ shexp_gate,
                                       int64_t n_tokens, int64_t d_model) {
    const int64_t tok = blockIdx.y;
    const int64_t c4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t d4  = d_model / 4;
    if (tok >= n_tokens || c4 >= d4) return;
    const float g = shexp_gate[tok];
    float4 * y4 = (float4 *) (Y + tok * d_model);
    const float4 s4 = ((const float4 *) (shexp_out + tok * d_model))[c4];
    float4 cur = y4[c4];
    y4[c4] = make_float4(cur.x + s4.x * g, cur.y + s4.y * g, cur.z + s4.z * g, cur.w + s4.w * g);
}

void launch_fwht256_f32(const float * x, const int8_t * signs, float * y,
                        int64_t n_tokens, int64_t dim, hipStream_t stream) {
    dim3 grid((uint32_t) (dim / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_fwht256_f32, grid, dim3(WAVE_SIZE), 0, stream, x, signs, y, n_tokens, dim);
}

void launch_linear(KernelContext & kctx,
                   const DeviceTensor & W,
                   const float * X_f32,
                   float * Y_f32,
                   int64_t n_tokens,
                   const int8_t * hadamard_signs,
                   hipStream_t stream,
                   bool accumulate,
                   bool reuse_q8) {
    const int64_t K = W.ne[0];
    const int64_t M = W.ne[1];
    const float * X_in = X_f32;

    const int8_t * signs_eff = W.hadamard_signs_dev ? W.hadamard_signs_dev : hadamard_signs;
    const bool swiz_w = (W.layout == WeightLayout::AMD_TILE16_SWIZ);
    const bool q8_fast_path = (n_tokens == 1 || (n_tokens >= 2 && n_tokens <= 16)) && (K % 32 == 0) && (
        ((W.type == TensorType::Q2_T_ROCMFPX || W.type == TensorType::Q3_T_ROCMFPX ||
          W.type == TensorType::Q4_T_ROCMFPX) && swiz_w) ||
        (W.type == TensorType::Q4_0_ROCMI4 && (swiz_w || M <= 64)) ||
        (W.type == TensorType::Q2_0_ROCME8 || W.type == TensorType::Q2_0_ROCMFPX ||
         W.type == TensorType::Q6_0_ROCMFPX) ||
        (W.type == TensorType::Q6_K && (K % 256 == 0)) ||
        (W.type == TensorType::Q8_0 || W.type == TensorType::Q8_0_ROCMFPX));

    // Safely tile along n_tokens whenever activations exceed bf16_act_buf / fwht_buf capacity
    // (e.g., MTP eh_proj at batch=4096 has n_tokens_eff = 4096 * hc(4) = 16384, K = 4096 -> 67.1M > 36M).
    if (!q8_fast_path && n_tokens > 16 && K > 0) {
        const size_t act_cap = (W.has_hadamard && (K % 256 == 0))
                               ? std::min(kctx.bf16_act_elems, kctx.fwht_elems)
                               : kctx.bf16_act_elems;
        if ((size_t) n_tokens * (size_t) K > act_cap) {
            int64_t max_t = std::max<int64_t>(1, (int64_t) (act_cap / (size_t) K));
            if (max_t > 16) max_t = (max_t / 16) * 16;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += max_t) {
                const int64_t nt = std::min(max_t, n_tokens - t0);
                launch_linear(kctx, W, X_f32 + t0 * K, Y_f32 + t0 * M, nt,
                              hadamard_signs, stream, accumulate, false);
            }
            return;
        }
    }

    bool q8_ready = reuse_q8;
    if (W.has_hadamard && (K % 256 == 0)) {
        if (q8_fast_path) {
            if (!reuse_q8) {
                hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (K / 256), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                                   X_f32, signs_eff, kctx.q8_x_qs, kctx.q8_x_d, n_tokens, K);
            }
            q8_ready = true;
        } else {
            if (!reuse_q8) {
                launch_fwht256_f32(X_f32, signs_eff, kctx.fwht_buf, n_tokens, K, stream);
            }
            X_in = kctx.fwht_buf;
        }
    }

    // Fast path 1: T == 1 Preswizzled Direct-Register RDNA4 sudot4 Wave32 GEMV!
    const float sc = W.tensor_scale;
    if (n_tokens == 1) {
        const bool swiz = swiz_w;
        auto quant_x_q8 = [&]() {
            if (q8_ready) return;
            const int64_t nblk = K / 32;
            hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                               X_in, kctx.q8_x_qs, kctx.q8_x_d, nblk);
        };
        const uint32_t tiles_m = (uint32_t) ((M + 15) / 16);
        switch (W.type) {
            case TensorType::Q2_T_ROCMFPX:
                if (swiz) { quant_x_q8(); hipLaunchKernelGGL((k_gemv_trellis_t1_q8<2u>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate); }
                else      hipLaunchKernelGGL((k_gemv_trellis_t1<2u, false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q3_T_ROCMFPX:
                if (swiz) { quant_x_q8(); hipLaunchKernelGGL((k_gemv_trellis_t1_q8<3u>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate); }
                else      hipLaunchKernelGGL((k_gemv_trellis_t1<3u, false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q4_T_ROCMFPX:
                if (swiz) { quant_x_q8(); hipLaunchKernelGGL((k_gemv_trellis_t1_q8<4u>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate); }
                else      hipLaunchKernelGGL((k_gemv_trellis_t1<4u, false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q4_0_ROCMI4:
                if (swiz) {
                    quant_x_q8();
                    if (M >= 4096) {
                        hipLaunchKernelGGL(k_gemv_rocmi4_t1_q8_nosync, dim3((tiles_m + 3) / 4), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else if (M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_rocmi4_t1_q8<8>), dim3(tiles_m), dim3(32, 8), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_rocmi4_t1_q8<4>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                } else if (M <= 64 && (K % 32 == 0)) {
                    quant_x_q8();
                    hipLaunchKernelGGL((k_gemv_rocm_raw_t1_q8<3>), dim3((uint32_t) M), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                } else {
                    hipLaunchKernelGGL((k_gemv_rocmi4_t1<false, false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                }
                return;
            case TensorType::Q2_0_ROCME8:
                quant_x_q8();
                if (swiz) {
                    if (M >= 2048) {
                        hipLaunchKernelGGL(k_gemv_rocme8_t1_q8_nosync, dim3((tiles_m + 3) / 4), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else if (M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_rocme8_t1_q8<8>), dim3(tiles_m), dim3(32, 8), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_rocme8_t1_q8<4>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                } else {
                    hipLaunchKernelGGL((k_gemv_rocm_raw_t1_q8<0>), dim3((uint32_t) M), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                }
                return;
            case TensorType::Q2_0_ROCMFPX:
                quant_x_q8();
                if (swiz) {
                    if (M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_rocmfp2_t1_q8<8>), dim3(tiles_m), dim3(32, 8), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_rocmfp2_t1_q8<4>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                } else {
                    hipLaunchKernelGGL((k_gemv_rocm_raw_t1_q8<1>), dim3((uint32_t) M), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                }
                return;
            case TensorType::Q6_0_ROCMFPX:
                quant_x_q8();
                if (swiz) {
                    if (M >= 2048) {
                        hipLaunchKernelGGL(k_gemv_rocmfp6_t1_q8_nosync, dim3((tiles_m + 3) / 4), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else if (M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_rocmfp6_t1_q8<8>), dim3(tiles_m), dim3(32, 8), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_rocmfp6_t1_q8<4>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                } else {
                    hipLaunchKernelGGL((k_gemv_rocm_raw_t1_q8<2>), dim3((uint32_t) M), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                }
                return;
            case TensorType::Q4_0_ROCMFP4_FAST:
                if (swiz) hipLaunchKernelGGL((k_gemv_rocmi4_t1<true, true>),  dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                else      hipLaunchKernelGGL((k_gemv_rocmi4_t1<false, true>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q6_K:
                quant_x_q8();
                if (swiz && M >= 4096)           hipLaunchKernelGGL(k_gemv_q6k_swiz_t1_q8_nosync, dim3((tiles_m + 3) / 4), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else if (swiz)                   hipLaunchKernelGGL(k_gemv_q6k_swiz_t1_q8, dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else if (M <= 4096 && K >= 2048) hipLaunchKernelGGL((k_gemv_q6k_t1_q8<true>),  dim3((uint32_t) M),             dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else                             hipLaunchKernelGGL((k_gemv_q6k_t1_q8<false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q8_0:
                quant_x_q8();
                if (swiz) {
                    if (M <= 512 && K >= 4096) {
                        hipLaunchKernelGGL((k_gemv_q8_swiz_t1_q8<8>), dim3(tiles_m), dim3(32, 8), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_q8_swiz_t1_q8<4>), dim3(tiles_m), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                } else if (K <= 512)               hipLaunchKernelGGL((k_gemv_q8_t1_k256_q8<false>), dim3((uint32_t) ((M + 15) / 16)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else if (M <= 1024 && K >= 2048) hipLaunchKernelGGL((k_gemv_q8_t1_q8<true,  false>), dim3((uint32_t) M),             dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else                             hipLaunchKernelGGL((k_gemv_q8_t1_q8<false, false>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::Q8_0_ROCMFPX:
                quant_x_q8();
                if (K <= 512)               hipLaunchKernelGGL((k_gemv_q8_t1_k256_q8<true>),  dim3((uint32_t) ((M + 15) / 16)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else if (M <= 1024 && K >= 2048) hipLaunchKernelGGL((k_gemv_q8_t1_q8<true,  true>),  dim3((uint32_t) M),             dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                else                        hipLaunchKernelGGL((k_gemv_q8_t1_q8<false, true>),  dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                return;
            case TensorType::F32:
            case TensorType::F16:
            case TensorType::BF16: {
                if (W.type == TensorType::F32 && M <= 512 && K >= 1024 && (K % 4 == 0)) {
                    hipLaunchKernelGGL(k_gemv_f32_t1_4w, dim3((uint32_t) M), dim3(32, 4), 0, stream, (const float *) W.ptr, X_in, Y_f32, M, K, sc, accumulate);
                } else if ((W.type == TensorType::F16 || W.type == TensorType::BF16) && W.layout == WeightLayout::GGUF_ROW_MAJOR && M <= 256 && (K % 4 == 0)) {
                    if (W.type == TensorType::BF16) {
                        hipLaunchKernelGGL((k_gemm_dense16_tn_4w<true>), dim3((uint32_t) M, 1u), dim3(32, 4), 0, stream, (const uint16_t *) W.ptr, X_in, Y_f32, M, K, 1, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemm_dense16_tn_4w<false>), dim3((uint32_t) M, 1u), dim3(32, 4), 0, stream, (const uint16_t *) W.ptr, X_in, Y_f32, M, K, 1, sc, accumulate);
                    }
                } else {
                    int kind = (W.type == TensorType::F16) ? 1 : (W.type == TensorType::BF16 ? 2 : 0);
                    hipLaunchKernelGGL(k_gemv_dense_t1, dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream, W.ptr, X_in, Y_f32, M, K, kind, sc, accumulate);
                }
                return;
            }
            default:
                break;
        }
    }

    // Fast path 1b: T = 2..16 Speculative Verification Direct Register-Reuse RDNA4 sudot4 GEMM!
    // ZERO local-memory spill TN=4 kernels — reads weights ONCE per 4 tokens, ZERO BF16 dequant!
    if (n_tokens >= 2 && n_tokens <= 16 && (K % 4 == 0)) {
        if (W.type == TensorType::F32) {
            const uint32_t gy = (uint32_t) ((n_tokens + 3) / 4);
            hipLaunchKernelGGL(k_gemm_f32_tn, dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream,
                               (const float *) W.ptr, X_in, Y_f32, M, K, n_tokens, sc, accumulate);
            return;
        }
        if ((W.type == TensorType::F16 || W.type == TensorType::BF16) && W.layout == WeightLayout::GGUF_ROW_MAJOR) {
            const uint32_t gy = (uint32_t) ((n_tokens + 3) / 4);
            if (M <= 256) {
                if (W.type == TensorType::BF16) {
                    hipLaunchKernelGGL((k_gemm_dense16_tn_4w<true>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream,
                                       (const uint16_t *) W.ptr, X_in, Y_f32, M, K, n_tokens, sc, accumulate);
                } else {
                    hipLaunchKernelGGL((k_gemm_dense16_tn_4w<false>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream,
                                       (const uint16_t *) W.ptr, X_in, Y_f32, M, K, n_tokens, sc, accumulate);
                }
            } else if (W.type == TensorType::BF16) {
                hipLaunchKernelGGL((k_gemm_dense16_tn<true>), dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream,
                                   (const uint16_t *) W.ptr, X_in, Y_f32, M, K, n_tokens, sc, accumulate);
            } else {
                hipLaunchKernelGGL((k_gemm_dense16_tn<false>), dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream,
                                   (const uint16_t *) W.ptr, X_in, Y_f32, M, K, n_tokens, sc, accumulate);
            }
            return;
        }
        const bool swiz = (W.layout == WeightLayout::AMD_TILE16_SWIZ);
        const bool tn_ok = (K % 32 == 0) && (
            ((W.type == TensorType::Q2_T_ROCMFPX || W.type == TensorType::Q3_T_ROCMFPX ||
              W.type == TensorType::Q4_T_ROCMFPX) && swiz) ||
            (W.type == TensorType::Q4_0_ROCMI4 && (swiz || M <= 64)) ||
            (W.type == TensorType::Q2_0_ROCME8 || W.type == TensorType::Q2_0_ROCMFPX ||
             W.type == TensorType::Q6_0_ROCMFPX) ||
            (W.type == TensorType::Q6_K && (K % 256 == 0)) ||
            (W.type == TensorType::Q8_0 || W.type == TensorType::Q8_0_ROCMFPX));
        if (tn_ok) {
            if (!q8_ready) {
                const int64_t nblk = (n_tokens * K) / 32;
                hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                                   X_in, kctx.q8_x_qs, kctx.q8_x_d, nblk);
            }
            const uint32_t tiles_m = (uint32_t) ((M + 15) / 16);
            const uint32_t gy = (uint32_t) ((n_tokens + 3) / 4);
            switch (W.type) {
                case TensorType::Q2_T_ROCMFPX:
                    hipLaunchKernelGGL((k_gemm_trellis_tn_q8<2u>), dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q3_T_ROCMFPX:
                    hipLaunchKernelGGL((k_gemm_trellis_tn_q8<3u>), dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q4_T_ROCMFPX:
                    hipLaunchKernelGGL((k_gemm_trellis_tn_q8<4u>), dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint32_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q4_0_ROCMI4:
                    if (!swiz)                          hipLaunchKernelGGL((k_gemm_rocm_raw_tn_q8<3>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (kctx.is_gfx12 && M > 8192) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_t16<0, 4>), dim3((tiles_m + 3) / 4, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (kctx.is_gfx12 && M >= 256) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_k4_t16<0>), dim3(tiles_m, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else                                hipLaunchKernelGGL(k_gemm_rocmi4_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q2_0_ROCME8:
                    if (swiz) hipLaunchKernelGGL(k_gemm_rocme8_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else      hipLaunchKernelGGL((k_gemm_rocm_raw_tn_q8<0>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q2_0_ROCMFPX:
                    if (swiz) hipLaunchKernelGGL(k_gemm_rocmfp2_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else      hipLaunchKernelGGL((k_gemm_rocm_raw_tn_q8<1>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q6_0_ROCMFPX:
                    if (!swiz)                           hipLaunchKernelGGL((k_gemm_rocm_raw_tn_q8<2>), dim3((uint32_t) M, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (kctx.is_gfx12 && M > 8192)  hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_t16<2, 4>), dim3((tiles_m + 3) / 4, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (kctx.is_gfx12 && M >= 256)  hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_k4_t16<2>), dim3(tiles_m, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else                                 hipLaunchKernelGGL(k_gemm_rocmfp6_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q6_K:
                    if (swiz && M >= 65536 && n_tokens >= 5) hipLaunchKernelGGL((k_gemm_q6k_swiz_tn_q8_nosync<8>), dim3((tiles_m + 3) / 4, (uint32_t) ((n_tokens + 7) / 8)), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (swiz && M >= 65536)             hipLaunchKernelGGL((k_gemm_q6k_swiz_tn_q8_nosync<4>), dim3((tiles_m + 3) / 4, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (swiz)                           hipLaunchKernelGGL(k_gemm_q6k_swiz_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else                                     hipLaunchKernelGGL(k_gemm_q6k_tn_q8, dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q8_0:
                    if (kctx.is_gfx12 && swiz && M > 8192)      hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_t16<1, 4>), dim3((tiles_m + 3) / 4, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (kctx.is_gfx12 && swiz && M >= 256) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_k4_t16<1>), dim3(tiles_m, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else if (swiz)                              hipLaunchKernelGGL(k_gemm_q8_swiz_tn_q8, dim3(tiles_m, gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    else                                        hipLaunchKernelGGL((k_gemm_q8_tn_q8<false>), dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                case TensorType::Q8_0_ROCMFPX:
                    hipLaunchKernelGGL((k_gemm_q8_tn_q8<true>), dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                default:
                    break;
            }
        }
    }

    // Fast path 2: T >= 2 (Spec Verify T=4..32 & Prefill T=64..32K):
    // Stream-dequantize W -> BF16 workspace (tiled along M if needed) + rocBLAS BF16 WMMA Tensor-Core GEMM!
    // Column-major view of row-major Y[T, M] = X[T, K] @ W[M, K]^T is:
    //   Y_col[M, T] = W_col[K, M]^T @ X_col[K, T]  =>  rocblas_gemm_ex(T, N, M, T, K, W_bf16, X_bf16, Y_f32)
    launch_f32_to_bf16(X_in, kctx.bf16_act_buf, n_tokens * K, stream);
    const float alpha = sc;
    const float beta  = accumulate ? 1.0f : 0.0f;
    const size_t rb   = row_nbytes(W.type, K);

    int64_t chunk_rows = (W.type == TensorType::BF16 && W.layout == WeightLayout::GGUF_ROW_MAJOR)
                             ? M
                             : (int64_t) (kctx.bf16_weight_elems / (size_t) K);
    if (!(W.type == TensorType::BF16 && W.layout == WeightLayout::GGUF_ROW_MAJOR)) {
        chunk_rows = (chunk_rows / 16) * 16; // preserve tile-16 alignment for AMD_TILE16_SWIZ!
        if (chunk_rows < 16) chunk_rows = 16;
    }

    for (int64_t r0 = 0; r0 < M; r0 += chunk_rows) {
        const int64_t nr = std::min(chunk_rows, M - r0);
        const uint8_t * w_chunk = (const uint8_t *) W.ptr + (size_t) r0 * rb;
        const void * w_bf16 = kctx.bf16_weight_buf;
        if (W.type == TensorType::BF16 && W.layout == WeightLayout::GGUF_ROW_MAJOR) {
            w_bf16 = w_chunk;
        } else {
            launch_dequant_to_bf16(w_chunk, kctx.bf16_weight_buf, W.type, W.layout, nr, K, stream);
        }
        (void) rocblas_set_stream(kctx.blas, stream);
        (void) rocblas_gemm_ex(
            kctx.blas,
            rocblas_operation_transpose,
            rocblas_operation_none,
            (rocblas_int) nr,
            (rocblas_int) n_tokens,
            (rocblas_int) K,
            &alpha,
            w_bf16, rocblas_datatype_bf16_r, (rocblas_int) K,
            kctx.bf16_act_buf, rocblas_datatype_bf16_r, (rocblas_int) K,
            &beta,
            Y_f32 + r0, rocblas_datatype_f32_r, (rocblas_int) M,
            Y_f32 + r0, rocblas_datatype_f32_r, (rocblas_int) M,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0);
    }
}

bool launch_linear_pair_t1(KernelContext & kctx,
                           const DeviceTensor & W1, const DeviceTensor & W2,
                           const float * X_f32, float * Y1, float * Y2,
                           bool reuse_q8, hipStream_t stream) {
    if (W1.type != TensorType::Q4_0_ROCMI4 || W2.type != TensorType::Q4_0_ROCMI4 ||
        W1.layout != WeightLayout::AMD_TILE16_SWIZ || W2.layout != WeightLayout::AMD_TILE16_SWIZ ||
        W1.tier != MemoryTier::VRAM || W2.tier != MemoryTier::VRAM ||
        W1.has_hadamard || W2.has_hadamard || W1.ne[0] != W2.ne[0] || (W1.ne[0] % 32 != 0)) {
        return false;
    }
    const int64_t K = W1.ne[0];
    if (!reuse_q8) {
        const int64_t nblk = K / 32;
        hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }
    const int64_t t1 = (W1.ne[1] + 15) / 16;
    const int64_t t2 = (W2.ne[1] + 15) / 16;
    hipLaunchKernelGGL((k_gemv_rocmi4_pair_t1_q8<8>), dim3((uint32_t) (t1 + t2)), dim3(32, 8), 0, stream,
                       (const uint8_t *) W1.ptr, (const uint8_t *) W2.ptr,
                       kctx.q8_x_qs, kctx.q8_x_d, Y1, Y2, W1.ne[1], W2.ne[1], t1, K,
                       W1.tensor_scale, W2.tensor_scale);
    return true;
}

void launch_fused_gate_up_silu(KernelContext & kctx,
                               const DeviceTensor & W_gate,
                               const DeviceTensor & W_up,
                               const float * X_f32,
                               float * out_f32,
                               float * scratch_up,
                               int64_t n_tokens,
                               const int8_t * hadamard_signs,
                               hipStream_t stream) {
    launch_linear(kctx, W_gate, X_f32, out_f32,    n_tokens, hadamard_signs, stream, false, false);
    const bool reuse = (W_up.has_hadamard == W_gate.has_hadamard) &&
                       (W_gate.type != TensorType::F32 && W_gate.type != TensorType::F16 && W_gate.type != TensorType::BF16);
    launch_linear(kctx, W_up,   X_f32, scratch_up, n_tokens, hadamard_signs, stream, false, reuse);
    launch_mul_silu_f32(out_f32, scratch_up, out_f32, n_tokens * W_gate.ne[1], stream);
}

bool launch_moe_ffn(KernelContext & kctx,
                    const DeviceTensor & W_router,
                    const DeviceTensor & W_gate_exps,
                    const DeviceTensor & W_up_exps,
                    const DeviceTensor & W_down_exps,
                    const float * X_f32,
                    float * Y_f32,
                    int64_t n_tokens,
                    int n_experts,
                    int n_expert_used,
                    const int8_t * hadamard_signs_in,
                    const int8_t * hadamard_signs_down,
                    bool norm_topk_prob,
                    hipStream_t stream,
                    bool reuse_q8,
                    const DeviceTensor * W_gate_shexp,
                    const DeviceTensor * W_up_shexp,
                    const DeviceTensor * W_down_shexp,
                    const float * w_router_shexp,
                    const float * exp_probs_b,
                    bool use_sigmoid,
                    float routed_scaling_factor,
                    float swiglu_limit,
                    int moe_n_group,
                    int moe_topk_group,
                    const float * X_router) {
    const int d_model  = (int) W_gate_exps.ne[0];
    const int d_ff_exp = (int) W_gate_exps.ne[1];
    const int n_entries = (int) n_tokens * n_expert_used;

    // 1. Router projection: reuse moe_inter_gate as router logits [n_tokens, n_experts]
    float * router_logits = kctx.moe_inter_gate;
    launch_linear(kctx, W_router, X_router ? X_router : X_f32, router_logits, n_tokens, nullptr, stream, false);

    const size_t gate_exp_bytes = (size_t) W_gate_exps.ne[1] * row_nbytes(W_gate_exps.type, W_gate_exps.ne[0]);
    const size_t up_exp_bytes   = (size_t) W_up_exps.ne[1]   * row_nbytes(W_up_exps.type,   W_up_exps.ne[0]);
    const size_t down_exp_bytes = (size_t) W_down_exps.ne[1] * row_nbytes(W_down_exps.type, W_down_exps.ne[0]);

    // FAST PATH: 100% GPU-Side Zero-Host-Sync Zero-Atomic Fused MoE (+ optional Shared Expert!) for T=1..16!
    const bool t1_gpu_ok =
        (swiglu_limit <= 0.0f) &&
        (n_tokens >= 1 && n_tokens <= 16) &&
        (W_gate_exps.tier == MemoryTier::VRAM && W_up_exps.tier == MemoryTier::VRAM && W_down_exps.tier == MemoryTier::VRAM) &&
        (W_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ && W_up_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
         W_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ) &&
        (W_gate_exps.type == W_up_exps.type) &&
        (W_gate_exps.type == TensorType::Q2_T_ROCMFPX || W_gate_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_gate_exps.type == TensorType::Q4_T_ROCMFPX || W_gate_exps.type == TensorType::Q4_0_ROCMI4 ||
         W_gate_exps.type == TensorType::Q2_0_ROCME8  || W_gate_exps.type == TensorType::Q2_0_ROCMFPX ||
         (n_tokens == 1 && W_gate_exps.type == TensorType::Q4_0_ROCMFP4_FAST)) &&
        (W_down_exps.type == TensorType::Q2_T_ROCMFPX || W_down_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_down_exps.type == TensorType::Q4_T_ROCMFPX || W_down_exps.type == TensorType::Q4_0_ROCMI4 ||
         W_down_exps.type == TensorType::Q2_0_ROCME8  || W_down_exps.type == TensorType::Q2_0_ROCMFPX ||
         (n_tokens == 1 && W_down_exps.type == TensorType::Q4_0_ROCMFP4_FAST));

    const int d_ff_sh = (W_gate_shexp != nullptr) ? (int) W_gate_shexp->ne[1] : 0;
    const bool routed_gu_sh_ok = (W_gate_exps.type == TensorType::Q4_0_ROCMI4 || W_gate_exps.type == TensorType::Q2_0_ROCME8);
    const bool routed_dn_sh_ok = (W_down_exps.type == TensorType::Q4_0_ROCMI4 || W_down_exps.type == TensorType::Q2_0_ROCME8);
    const bool shexp_type_ok   = (W_gate_shexp != nullptr && W_up_shexp != nullptr && W_down_shexp != nullptr &&
                                  W_gate_shexp->type == W_up_shexp->type && W_gate_shexp->type == W_down_shexp->type &&
                                  (W_gate_shexp->type == TensorType::Q4_0_ROCMI4 || W_gate_shexp->type == TensorType::Q2_0_ROCME8));
    const bool fuse_shexp =
        t1_gpu_ok &&
        (X_router == nullptr) &&
        (W_gate_shexp != nullptr && W_up_shexp != nullptr && W_down_shexp != nullptr) &&
        (W_gate_shexp->ptr != nullptr && W_up_shexp->ptr != nullptr && W_down_shexp->ptr != nullptr) &&
        routed_gu_sh_ok && routed_dn_sh_ok && shexp_type_ok &&
        (W_gate_shexp->tier == MemoryTier::VRAM && W_up_shexp->tier == MemoryTier::VRAM && W_down_shexp->tier == MemoryTier::VRAM) &&
        (W_gate_shexp->layout == WeightLayout::AMD_TILE16_SWIZ && W_up_shexp->layout == WeightLayout::AMD_TILE16_SWIZ &&
         W_down_shexp->layout == WeightLayout::AMD_TILE16_SWIZ) &&
        (!W_gate_exps.has_hadamard && !W_down_exps.has_hadamard &&
         !W_gate_shexp->has_hadamard && !W_up_shexp->has_hadamard && !W_down_shexp->has_hadamard) &&
        (d_ff_sh > 0 && (d_ff_sh % 32 == 0) && W_up_shexp->ne[1] == d_ff_sh &&
         W_down_shexp->ne[0] == d_ff_sh && W_down_shexp->ne[1] == d_model) &&
        (d_ff_exp % 32 == 0) && (d_ff_sh <= 3 * d_ff_exp) && (d_model % 4 == 0) && kctx.d_splitk_buf != nullptr;

    // 2. Parallel Wave32 Softmax/Sigmoid + Top-K (or DeepSeek-V3 group-limited Top-K)
    if (!t1_gpu_ok) {
        (void) hipMemsetAsync(kctx.moe_expert_counts, 0, (size_t) n_experts * sizeof(int32_t), stream);
    }
    const bool use_group_router = (moe_n_group > 1 && moe_topk_group > 0 && moe_topk_group < moe_n_group &&
                                   (n_experts % moe_n_group == 0) && !fuse_shexp);
    if (use_group_router) {
        launch_moe_topk_group_limited(router_logits, kctx.moe_topk_ids, kctx.moe_topk_weights,
                                      t1_gpu_ok ? nullptr : kctx.moe_expert_counts,
                                      (int) n_tokens, n_experts, n_expert_used,
                                      moe_n_group, moe_topk_group, norm_topk_prob,
                                      exp_probs_b, use_sigmoid, routed_scaling_factor, stream);
    } else {
        hipLaunchKernelGGL(k_moe_topk_softmax, dim3((uint32_t) n_tokens, fuse_shexp ? 2u : 1u), dim3(WAVE_SIZE), 0, stream,
                           router_logits, kctx.moe_topk_ids, kctx.moe_topk_weights,
                           t1_gpu_ok ? nullptr : kctx.moe_expert_counts, (int) n_tokens, n_experts, n_expert_used, norm_topk_prob,
                           fuse_shexp ? X_f32 : nullptr,
                           fuse_shexp ? w_router_shexp : nullptr,
                           fuse_shexp ? kctx.d_splitk_buf : nullptr,
                           (int64_t) d_model,
                           exp_probs_b, use_sigmoid, routed_scaling_factor);
    }

    if (t1_gpu_ok) {
        const float * x_in = X_f32;
        const int8_t * s_in = W_gate_exps.hadamard_signs_dev ? W_gate_exps.hadamard_signs_dev : hadamard_signs_in;
        const bool need_fwht_in = (W_gate_exps.has_hadamard && (d_model % 256 == 0));
        int32_t * in_qs = kctx.q8_x_qs;
        float *   in_d  = kctx.q8_x_d;
        if (need_fwht_in) {
            if (W_gate_exps.type == TensorType::Q4_0_ROCMFP4_FAST) {
                launch_fwht256_f32(X_f32, s_in, kctx.fwht_buf, n_tokens, d_model, stream);
                x_in = kctx.fwht_buf;
            } else {
                // FUSED in-register FWHT-256 -> Q8 directly into kctx.q8_x_qs/d (reused for FREE by launch_shexp_fast!)
                hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (d_model / 256), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                                   X_f32, s_in, in_qs, in_d, n_tokens, d_model);
            }
        } else if (!reuse_q8 && W_gate_exps.type != TensorType::Q4_0_ROCMFP4_FAST) {
            const int64_t nblk_in = (n_tokens * d_model) / 32;
            hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_in + 3) / 4)), dim3(32, 4), 0, stream,
                               x_in, in_qs, in_d, nblk_in);
        }

        int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
        float *   h_d  = kctx.moe_inter_out;

        // ULTRA-FUSED PATH: Routed Experts + Shared Expert in 2 launches total (ZERO intermediate F32 DRAM,
        // supports pure ROCmI4, pure ROCME8, AND HYBRID-I4-E8 on single-GPU, symmetric TP, AND asymmetric TP)!
        // For T=2..16: bit-exact deduplicated Gate+Up (1x Shared Expert + unique routed experts) + single-wave Down!
        if (fuse_shexp) {
            const int d_ff_stride = std::max(d_ff_exp, d_ff_sh);
            const bool r_gu_e8 = (W_gate_exps.type == TensorType::Q2_0_ROCME8);
            const bool r_dn_e8 = (W_down_exps.type == TensorType::Q2_0_ROCME8);
            const bool sh_e8   = (W_gate_shexp->type == TensorType::Q2_0_ROCME8);
            static const bool no_dedup_env    = (std::getenv("ROCMFPX_NO_MOE_DEDUP") != nullptr);
            static const bool force_dedup_env = (std::getenv("ROCMFPX_FORCE_MOE_DEDUP") != nullptr);
            // Only deduplicate MoE Gate+Up when expected expert reuse across the verify batch is high
            // (n_entries >= n_experts, e.g., 8-64 expert MoEs where experts are shared across multiple tokens).
            // On ultra-sparse 512-expert MoEs (like Qwen3.8), per-token dispatch avoids the extra dedup barrier
            // and VGPR pressure while L2/Infinity Cache already retains the small shared expert cleanly!
            const bool high_reuse = (n_entries >= n_experts);
            const bool use_dedup_gu =
                (!no_dedup_env && (high_reuse || force_dedup_env) &&
                 n_tokens >= 2 && n_tokens <= 16 && n_experts <= 1024 && n_entries <= 256 &&
                 kctx.moe_batch_eids != nullptr && kctx.moe_batch_meta_d != nullptr &&
                 kctx.moe_expert_offs != nullptr && kctx.moe_tile_desc != nullptr &&
                 kctx.moe_max_tiles * 3 * sizeof(int32_t) >= (size_t) n_entries * 16);

            if (use_dedup_gu) {
                int32_t *  d_uniq_eids  = kctx.moe_batch_eids;
                uint32_t * d_uniq_tmask = (uint32_t *) kctx.moe_expert_offs;
                uint8_t *  d_uniq_slots = (uint8_t *)  kctx.moe_tile_desc;
                int32_t *  d_n_uniq     = kctx.moe_batch_meta_d;

                hipLaunchKernelGGL(k_moe_dedup_t16, dim3(1u), dim3(256u), 0, stream,
                                   kctx.moe_topk_ids, (int) n_tokens, n_experts, n_expert_used,
                                   d_uniq_eids, d_uniq_tmask, d_uniq_slots, d_n_uniq);

                dim3 grid_gu_d((uint32_t) (d_ff_stride / 32), (uint32_t) (n_entries + 1));
                auto dispatch_gu_dedup = [&](auto mt_tag) {
                    constexpr int MT = decltype(mt_tag)::value;
                    auto launch_gu_d = [&](auto r_tag, auto s_tag) {
                        hipLaunchKernelGGL((k_moe_dedup_gate_up_to_q8<decltype(r_tag)::value, decltype(s_tag)::value, MT>),
                            grid_gu_d, dim3(32, 8), 0, stream,
                            (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                            (const uint8_t *) W_gate_shexp->ptr, (const uint8_t *) W_up_shexp->ptr,
                            in_qs, in_d, d_uniq_eids, d_uniq_tmask, d_uniq_slots, d_n_uniq,
                            W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                            W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                            W_gate_shexp->tensor_scale, W_up_shexp->tensor_scale,
                            h_qs, h_d, d_ff_exp, d_ff_sh, d_ff_stride, d_model,
                            (int) n_tokens, n_expert_used, gate_exp_bytes);
                    };
                    if (r_gu_e8 && sh_e8)       launch_gu_d(std::true_type{},  std::true_type{});
                    else if (r_gu_e8 && !sh_e8) launch_gu_d(std::true_type{},  std::false_type{});
                    else if (!r_gu_e8 && sh_e8) launch_gu_d(std::false_type{}, std::true_type{});
                    else                        launch_gu_d(std::false_type{}, std::false_type{});
                };
                if (n_tokens <= 8) dispatch_gu_dedup(std::integral_constant<int, 8>{});
                else               dispatch_gu_dedup(std::integral_constant<int, 16>{});
            } else {
                dim3 grid_gu_sh((uint32_t) (d_ff_stride / 32), (uint32_t) (n_expert_used + 1), (uint32_t) n_tokens);
                auto launch_gu = [&](auto r_tag, auto s_tag) {
                    hipLaunchKernelGGL((k_moe_shexp_gate_up_to_q8<decltype(r_tag)::value, decltype(s_tag)::value>),
                        grid_gu_sh, dim3(32, 8), 0, stream,
                        (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                        (const uint8_t *) W_gate_shexp->ptr, (const uint8_t *) W_up_shexp->ptr,
                        in_qs, in_d, kctx.moe_topk_ids,
                        W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                        W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                        W_gate_shexp->tensor_scale, W_up_shexp->tensor_scale,
                        h_qs, h_d, d_ff_exp, d_ff_sh, d_ff_stride, d_model, n_expert_used, gate_exp_bytes);
                };
                if (r_gu_e8 && sh_e8)       launch_gu(std::true_type{},  std::true_type{});
                else if (r_gu_e8 && !sh_e8) launch_gu(std::true_type{},  std::false_type{});
                else if (!r_gu_e8 && sh_e8) launch_gu(std::false_type{}, std::true_type{});
                else                        launch_gu(std::false_type{}, std::false_type{});
            }

            // Single-wave Down: N_WARPS=11 for 10-expert Qwen3.8 (runs all 10 experts + shexp in 1 parallel wave!),
            // N_WARPS=9 for <=8-expert models, N_WARPS=16 for >10-expert models.
            dim3 grid_dn((uint32_t) (d_model / 16), 1u, (uint32_t) n_tokens);
            auto dispatch_dn = [&](auto nw_tag) {
                constexpr int NW = decltype(nw_tag)::value;
                auto launch_dn = [&](auto r_tag, auto s_tag) {
                    hipLaunchKernelGGL((k_moe_shexp_down_q8<decltype(r_tag)::value, decltype(s_tag)::value, NW>),
                        grid_dn, dim3(32, NW), 0, stream,
                        (const uint8_t *) W_down_exps.ptr, (const uint8_t *) W_down_shexp->ptr,
                        h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                        kctx.d_splitk_buf, W_down_exps.expert_scales_dev,
                        W_down_exps.tensor_scale, W_down_shexp->tensor_scale,
                        Y_f32, d_model, d_ff_exp, d_ff_sh, d_ff_stride, n_expert_used, down_exp_bytes);
                };
                if (r_dn_e8 && sh_e8)       launch_dn(std::true_type{},  std::true_type{});
                else if (r_dn_e8 && !sh_e8) launch_dn(std::true_type{},  std::false_type{});
                else if (!r_dn_e8 && sh_e8) launch_dn(std::false_type{}, std::true_type{});
                else                        launch_dn(std::false_type{}, std::false_type{});
            };
            if (n_expert_used <= 4)       dispatch_dn(std::integral_constant<int, 5>{});
            else if (n_expert_used <= 8)  dispatch_dn(std::integral_constant<int, 9>{});
            else if (n_expert_used <= 10) dispatch_dn(std::integral_constant<int, 11>{});
            else                          dispatch_dn(std::integral_constant<int, 16>{});
            return true;
        }

        const bool fused_gu_q8 = ((W_gate_exps.type == TensorType::Q4_0_ROCMI4 ||
                                   W_gate_exps.type == TensorType::Q2_0_ROCME8 ||
                                   W_gate_exps.type == TensorType::Q2_0_ROCMFPX) &&
                                  W_down_exps.type != TensorType::Q4_0_ROCMFP4_FAST &&
                                  !W_down_exps.has_hadamard && (d_ff_exp % 32 == 0));

        dim3 grid_gu((uint32_t) (d_ff_exp / 16), (uint32_t) n_expert_used, (uint32_t) n_tokens);
        dim3 blk_gu(32, 4);
        if (fused_gu_q8) {
            dim3 grid_gu_q8((uint32_t) (d_ff_exp / 32), (uint32_t) n_expert_used, (uint32_t) n_tokens);
            if (W_gate_exps.type == TensorType::Q2_0_ROCME8) {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocme8_to_q8, grid_gu_q8, dim3(32, 8), 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    h_qs, h_d, d_ff_exp, d_model, gate_exp_bytes);
            } else if (W_gate_exps.type == TensorType::Q2_0_ROCMFPX) {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocmfp2_to_q8, grid_gu_q8, dim3(32, 8), 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    h_qs, h_d, d_ff_exp, d_model, gate_exp_bytes);
            } else {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocmi4_to_q8, grid_gu_q8, dim3(32, 8), 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    h_qs, h_d, d_ff_exp, d_model, gate_exp_bytes);
            }
        } else {
            if (W_gate_exps.type == TensorType::Q2_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_gate_up_trellis_q8<2u>), grid_gu, blk_gu, 0, stream,
                    (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
            } else if (W_gate_exps.type == TensorType::Q3_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_gate_up_trellis_q8<3u>), grid_gu, blk_gu, 0, stream,
                    (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
            } else if (W_gate_exps.type == TensorType::Q4_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_gate_up_trellis_q8<4u>), grid_gu, blk_gu, 0, stream,
                    (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
            } else if (W_gate_exps.type == TensorType::Q4_0_ROCMFP4_FAST) {
                hipLaunchKernelGGL((k_moe_t1_gate_up_rocmi4_swiz<true>), grid_gu, blk_gu, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, x_in, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes);
            } else if (W_gate_exps.type == TensorType::Q2_0_ROCME8) {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocme8_q8, grid_gu, blk_gu, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes);
            } else if (W_gate_exps.type == TensorType::Q2_0_ROCMFPX) {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocmfp2_q8, grid_gu, blk_gu, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes);
            } else {
                hipLaunchKernelGGL(k_moe_t1_gate_up_rocmi4_q8, grid_gu, blk_gu, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, in_qs, in_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes);
            }

            const int8_t * s_dn = W_down_exps.hadamard_signs_dev ? W_down_exps.hadamard_signs_dev : hadamard_signs_down;
            if (W_down_exps.type == TensorType::Q4_0_ROCMFP4_FAST) {
                if (W_down_exps.has_hadamard && (d_ff_exp % 256 == 0)) {
                    launch_fwht256_f32(kctx.moe_inter_gate, s_dn, kctx.fwht_buf, n_entries, d_ff_exp, stream);
                }
            } else if (W_down_exps.has_hadamard && (d_ff_exp % 256 == 0)) {
                // FUSED in-register FWHT-256 -> Q8 (ZERO fwht_buf DRAM, ZERO extra launch!)
                hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (d_ff_exp / 256), (uint32_t) n_entries), dim3(WAVE_SIZE), 0, stream,
                                   kctx.moe_inter_gate, s_dn, h_qs, h_d, n_entries, d_ff_exp);
            } else {
                const int64_t nblk_dn = ((int64_t) n_entries * d_ff_exp) / 32;
                hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_dn + 3) / 4)), dim3(32, 4), 0, stream,
                                   kctx.moe_inter_gate, h_qs, h_d, nblk_dn);
            }
        }

        if (W_down_exps.type == TensorType::Q4_0_ROCMFP4_FAST) {
            (void) hipMemsetAsync(Y_f32, 0, (size_t) n_tokens * d_model * sizeof(float), stream);
            dim3 grid_dn_fp4((uint32_t) (d_model / 16), (uint32_t) n_expert_used, (uint32_t) n_tokens);
            const float * h_down = W_down_exps.has_hadamard ? kctx.fwht_buf : kctx.moe_inter_gate;
            hipLaunchKernelGGL((k_moe_t1_down_rocmi4_swiz<true>), grid_dn_fp4, blk_gu, 0, stream,
                (const uint8_t *) W_down_exps.ptr, h_down, kctx.moe_topk_ids, kctx.moe_topk_weights,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, down_exp_bytes);
        } else {
            // ZERO hipMemsetAsync, ZERO atomicAdd: 8 warps/block sum all active experts in LDS!
            dim3 grid_dn((uint32_t) (d_model / 16), 1u, (uint32_t) n_tokens);
            dim3 blk_dn(32, 8);
            if (W_down_exps.type == TensorType::Q2_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_down_trellis_q8<2u>), grid_dn, blk_dn, 0, stream,
                    (const uint32_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes / 4);
            } else if (W_down_exps.type == TensorType::Q3_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_down_trellis_q8<3u>), grid_dn, blk_dn, 0, stream,
                    (const uint32_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes / 4);
            } else if (W_down_exps.type == TensorType::Q4_T_ROCMFPX) {
                hipLaunchKernelGGL((k_moe_t1_down_trellis_q8<4u>), grid_dn, blk_dn, 0, stream,
                    (const uint32_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes / 4);
            } else if (W_down_exps.type == TensorType::Q2_0_ROCME8) {
                hipLaunchKernelGGL(k_moe_t1_down_rocme8_q8, grid_dn, blk_dn, 0, stream,
                    (const uint8_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes);
            } else if (W_down_exps.type == TensorType::Q2_0_ROCMFPX) {
                hipLaunchKernelGGL(k_moe_t1_down_rocmfp2_q8, grid_dn, blk_dn, 0, stream,
                    (const uint8_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes);
            } else {
                hipLaunchKernelGGL(k_moe_t1_down_rocmi4_q8, grid_dn, blk_dn, 0, stream,
                    (const uint8_t *) W_down_exps.ptr, h_qs, h_d, kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, Y_f32, d_model, d_ff_exp, n_expert_used, down_exp_bytes);
            }
        }
        return false;
    }

    // TIER 4 FAST PATH: 100% GPU-Side Zero-Sync Native RDNA4 (gfx1201) W4xQ8 INT8-WMMA MoE!
    // ZERO hipStreamSynchronize, ZERO CPU sort, ZERO 64GB BF16 weight dequant, ZERO F32 intermediate DRAM!
    const bool is_trellis_gu = (W_gate_exps.type == TensorType::Q2_T_ROCMFPX ||
                                W_gate_exps.type == TensorType::Q3_T_ROCMFPX ||
                                W_gate_exps.type == TensorType::Q4_T_ROCMFPX);
    const bool is_trellis_dn = (W_down_exps.type == TensorType::Q2_T_ROCMFPX ||
                                W_down_exps.type == TensorType::Q3_T_ROCMFPX ||
                                W_down_exps.type == TensorType::Q4_T_ROCMFPX);
    const bool wmma_i8_moe_ok =
        (swiglu_limit <= 0.0f) &&
        kctx.is_gfx12 &&
        (n_tokens >= 17) && (n_experts <= 512) &&
        (kctx.moe_inv_idx != nullptr && kctx.moe_batch_eids != nullptr && kctx.moe_batch_meta_d != nullptr) &&
        (d_ff_exp % 64 == 0) && (d_model % 128 == 0) &&
        (!is_trellis_gu || (d_model % 256 == 0)) &&
        (!is_trellis_dn || (d_ff_exp % 256 == 0)) &&
        (W_gate_exps.tier == MemoryTier::VRAM && W_up_exps.tier == MemoryTier::VRAM && W_down_exps.tier == MemoryTier::VRAM) &&
        (W_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ && W_up_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
         W_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ) &&
        (W_gate_exps.type == W_up_exps.type) &&
        (is_trellis_gu || W_gate_exps.type == TensorType::Q4_0_ROCMI4 || W_gate_exps.type == TensorType::Q2_0_ROCME8) &&
        (is_trellis_dn || W_down_exps.type == TensorType::Q4_0_ROCMI4 || W_down_exps.type == TensorType::Q2_0_ROCME8);

    if (wmma_i8_moe_ok) {
        // 1. 100% GPU Zero-Sync Prefix-Sum + 64-Token Tile Descriptors + Scatter Sort!
        int32_t * d_cur_off = kctx.moe_batch_eids;   // [512] reusable GPU scratch
        int32_t * d_n_tiles = kctx.moe_batch_meta_d; // [1]   reusable GPU scalar
        hipLaunchKernelGGL(k_moe_prefix_and_tiles, dim3(1u), dim3(512u), 0, stream,
                           kctx.moe_expert_counts, kctx.moe_expert_offs, d_cur_off,
                           kctx.moe_tile_desc, d_n_tiles, n_experts);
        hipLaunchKernelGGL(k_moe_scatter_sort, dim3((uint32_t) ((n_entries + 255) / 256)), dim3(256u), 0, stream,
                           kctx.moe_topk_ids, d_cur_off, kctx.moe_sorted_idx, kctx.moe_inv_idx, n_entries);

        // 2. Optional FUSED FWHT-256 + Q8 quantize X_f32 ONCE (ZERO fwht_buf DRAM!)
        const int8_t * s_in = W_gate_exps.hadamard_signs_dev ? W_gate_exps.hadamard_signs_dev : hadamard_signs_in;
        if (W_gate_exps.has_hadamard && (d_model % 256 == 0)) {
            hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (d_model / 256), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                               X_f32, s_in, kctx.q8_x_qs, kctx.q8_x_d, n_tokens, d_model);
        } else {
            const int64_t nblk_in = (n_tokens * d_model) / 32;
            hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_in + 3) / 4)), dim3(32, 4), 0, stream,
                               X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk_in);
        }

        // 3. ONE-LAUNCH Low-VGPR 4x2 Warp-Tiled Gate+Up+SiLU (+ Fused Direct Q8 Epilogue for ROCMI4/ROCME8!)
        const int max_tiles = (n_entries + 63) / 64 + n_experts;
        const bool fuse_gu_q8 = ((W_gate_exps.type == TensorType::Q4_0_ROCMI4 ||
                                  W_gate_exps.type == TensorType::Q2_0_ROCME8) && !W_down_exps.has_hadamard);
        int32_t * h_qs_dn = fuse_gu_q8 ? (int32_t *) kctx.moe_inter_gate : kctx.q8_x_qs;
        float *   h_d_dn  = fuse_gu_q8 ? kctx.moe_inter_up               : kctx.q8_x_d;

        dim3 g_gu((uint32_t) (d_ff_exp / 64), (uint32_t) max_tiles);
        dim3 blk(WAVE_SIZE, 4);
        if (W_gate_exps.type == TensorType::Q4_0_ROCMI4) {
            if (fuse_gu_q8) {
                hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_rocmi4<true>), g_gu, blk, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                    kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                    W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    nullptr, h_qs_dn, h_d_dn, d_ff_exp, d_model, n_expert_used, gate_exp_bytes);
            } else {
                hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_rocmi4<false>), g_gu, blk, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                    kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                    W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, nullptr, nullptr, d_ff_exp, d_model, n_expert_used, gate_exp_bytes);
            }
        } else if (W_gate_exps.type == TensorType::Q2_0_ROCME8) {
            if (fuse_gu_q8) {
                hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_rocme8<true>), g_gu, blk, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                    kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                    W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    nullptr, h_qs_dn, h_d_dn, d_ff_exp, d_model, n_expert_used, gate_exp_bytes);
            } else {
                hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_rocme8<false>), g_gu, blk, 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                    kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                    W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    kctx.moe_inter_gate, nullptr, nullptr, d_ff_exp, d_model, n_expert_used, gate_exp_bytes);
            }
        } else if (W_gate_exps.type == TensorType::Q2_T_ROCMFPX) {
            hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_trellis<2u>), g_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr,
                kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, n_expert_used, gate_exp_bytes / 4);
        } else if (W_gate_exps.type == TensorType::Q3_T_ROCMFPX) {
            hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_trellis<3u>), g_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr,
                kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, n_expert_used, gate_exp_bytes / 4);
        } else {
            hipLaunchKernelGGL((k_wmma_i8_moe_gate_up_trellis<4u>), g_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr,
                kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_sorted_idx, kctx.moe_tile_desc, d_n_tiles,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, n_expert_used, gate_exp_bytes / 4);
        }

        // 4. Optional Down-FWHT + Q8 quantize (SKIPPED completely when fused into Gate+Up!) -> Down INT8-WMMA!
        if (!fuse_gu_q8) {
            const int8_t * s_dn = W_down_exps.hadamard_signs_dev ? W_down_exps.hadamard_signs_dev : hadamard_signs_down;
            if (W_down_exps.has_hadamard && (d_ff_exp % 256 == 0)) {
                hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (d_ff_exp / 256), (uint32_t) n_entries), dim3(WAVE_SIZE), 0, stream,
                                   kctx.moe_inter_gate, s_dn, h_qs_dn, h_d_dn, n_entries, d_ff_exp);
            } else {
                const int64_t nblk_dn = ((int64_t) n_entries * d_ff_exp) / 32;
                hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_dn + 3) / 4)), dim3(32, 4), 0, stream,
                                   kctx.moe_inter_gate, h_qs_dn, h_d_dn, nblk_dn);
            }
        }

        dim3 g_dn((uint32_t) (d_model / 128), (uint32_t) max_tiles);
        uint16_t * moe_out_bf16 = (uint16_t *) kctx.moe_inter_out;
        if (W_down_exps.type == TensorType::Q4_0_ROCMI4) {
            hipLaunchKernelGGL(k_wmma_i8_moe_down_rocmi4, g_dn, blk, 0, stream,
                (const uint8_t *) W_down_exps.ptr, h_qs_dn, h_d_dn, kctx.moe_tile_desc, d_n_tiles,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                moe_out_bf16, d_model, d_ff_exp, down_exp_bytes);
        } else if (W_down_exps.type == TensorType::Q2_0_ROCME8) {
            hipLaunchKernelGGL(k_wmma_i8_moe_down_rocme8, g_dn, blk, 0, stream,
                (const uint8_t *) W_down_exps.ptr, h_qs_dn, h_d_dn, kctx.moe_tile_desc, d_n_tiles,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                moe_out_bf16, d_model, d_ff_exp, down_exp_bytes);
        } else if (W_down_exps.type == TensorType::Q2_T_ROCMFPX) {
            hipLaunchKernelGGL((k_wmma_i8_moe_down_trellis<2u>), g_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, h_qs_dn, h_d_dn, kctx.moe_tile_desc, d_n_tiles,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                moe_out_bf16, d_model, d_ff_exp, down_exp_bytes / 4);
        } else if (W_down_exps.type == TensorType::Q3_T_ROCMFPX) {
            hipLaunchKernelGGL((k_wmma_i8_moe_down_trellis<3u>), g_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, h_qs_dn, h_d_dn, kctx.moe_tile_desc, d_n_tiles,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                moe_out_bf16, d_model, d_ff_exp, down_exp_bytes / 4);
        } else {
            hipLaunchKernelGGL((k_wmma_i8_moe_down_trellis<4u>), g_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, h_qs_dn, h_d_dn, kctx.moe_tile_desc, d_n_tiles,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                moe_out_bf16, d_model, d_ff_exp, down_exp_bytes / 4);
        }

        // 5. Non-atomic 128-bit uint4 token-centric BF16 reduction!
        hipLaunchKernelGGL(k_moe_reduce_tokens_bf16, dim3((uint32_t) ((d_model / 8 + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                           moe_out_bf16, kctx.moe_inv_idx, kctx.moe_topk_weights, Y_f32,
                           (int) n_tokens, n_expert_used, d_model);
        return false;
    }

    // 3. Fallback Token-Sorted Active-Expert Grouped Dispatch (Tier-1 Host RAM or non-swizzled)
    std::vector<int32_t> h_ids((size_t) n_entries);
    (void) hipMemcpyAsync(kctx.moe_counts_host, kctx.moe_expert_counts, (size_t) n_experts * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    (void) hipMemcpyAsync(h_ids.data(), kctx.moe_topk_ids, (size_t) n_entries * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    (void) hipStreamSynchronize(stream);

    int32_t acc = 0;
    for (int e = 0; e < n_experts; ++e) {
        kctx.moe_offs_host[e] = acc;
        acc += kctx.moe_counts_host[e];
    }
    kctx.moe_offs_host[n_experts] = acc;

    std::vector<int32_t> h_sorted((size_t) n_entries);
    std::vector<int32_t> h_inv((size_t) n_entries);
    std::vector<int32_t> cur_off(kctx.moe_offs_host, kctx.moe_offs_host + n_experts);
    for (int i = 0; i < n_entries; ++i) {
        const int e = h_ids[i];
        const int dst_pos = cur_off[e]++;
        h_sorted[dst_pos] = i;
        h_inv[i]          = dst_pos;
    }
    (void) hipMemcpyAsync(kctx.moe_sorted_idx, h_sorted.data(), (size_t) n_entries * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (kctx.moe_inv_idx) {
        (void) hipMemcpyAsync(kctx.moe_inv_idx, h_inv.data(), (size_t) n_entries * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }

    // TIER 3 FAST PATH: Batched-Dequant + BF16 WMMA Tensor-Core MoE for Prefill (T >= 32, >12x faster than scalar sudot4!)
    const bool batch_wmma_ok =
        (swiglu_limit <= 0.0f) &&
        (n_tokens >= 32) &&
        (kctx.fwht_elems >= 36ull * 1024 * 1024) &&
        (W_gate_exps.tier == MemoryTier::VRAM && W_up_exps.tier == MemoryTier::VRAM && W_down_exps.tier == MemoryTier::VRAM) &&
        ((size_t) n_entries * (size_t) d_model <= kctx.bf16_act_elems) &&
        ((size_t) n_entries * (size_t) d_ff_exp <= kctx.bf16_act_elems) &&
        (W_gate_exps.type == TensorType::Q2_T_ROCMFPX || W_gate_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_gate_exps.type == TensorType::Q4_T_ROCMFPX || W_gate_exps.type == TensorType::Q4_0_ROCMI4 ||
         W_gate_exps.type == TensorType::Q2_0_ROCME8  || W_gate_exps.type == TensorType::Q2_0_ROCMFPX ||
         W_gate_exps.type == TensorType::Q4_0_ROCMFP4_FAST) &&
        (W_up_exps.type == W_gate_exps.type) &&
        (W_down_exps.type == TensorType::Q2_T_ROCMFPX || W_down_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_down_exps.type == TensorType::Q4_T_ROCMFPX || W_down_exps.type == TensorType::Q4_0_ROCMI4 ||
         W_down_exps.type == TensorType::Q2_0_ROCME8  || W_down_exps.type == TensorType::Q2_0_ROCMFPX ||
         W_down_exps.type == TensorType::Q4_0_ROCMFP4_FAST);

    if (batch_wmma_ok) {
        auto launch_batch_deq = [&](const DeviceTensor & W, const int32_t * eids_dev, int batch_n,
                                    uint16_t * dst_bf16, int64_t nr, int64_t nc, size_t exp_b, size_t dst_stride) {
            const bool sw = (W.layout == WeightLayout::AMD_TILE16_SWIZ);
            if (W.type == TensorType::Q2_T_ROCMFPX || W.type == TensorType::Q3_T_ROCMFPX || W.type == TensorType::Q4_T_ROCMFPX) {
                if (sw) {
                    dim3 g((uint32_t) (nc / 256), (uint32_t) (nr / 16), (uint32_t) batch_n);
                    dim3 b(16, 16);
                    if (W.type == TensorType::Q2_T_ROCMFPX) hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<2u, true>), g, b, 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                    else if (W.type == TensorType::Q3_T_ROCMFPX) hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<3u, true>), g, b, 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                    else hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<4u, true>), g, b, 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                } else {
                    dim3 g((uint32_t) (nc / 256), (uint32_t) nr, (uint32_t) batch_n);
                    if (W.type == TensorType::Q2_T_ROCMFPX) hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<2u, false>), g, dim3(64), 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                    else if (W.type == TensorType::Q3_T_ROCMFPX) hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<3u, false>), g, dim3(64), 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                    else hipLaunchKernelGGL((k_dequant_experts_trellis_batch_to_bf16<4u, false>), g, dim3(64), 0, stream, (const uint32_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b / 4, dst_stride);
                }
            } else if (W.type == TensorType::Q2_0_ROCME8) {
                if (sw) {
                    dim3 g((uint32_t) (nc / 32), (uint32_t) (nr / 16), (uint32_t) batch_n);
                    hipLaunchKernelGGL((k_dequant_experts_rocme8_batch_to_bf16<true>), g, dim3(16, 4), 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                } else {
                    const uint32_t nb = (uint32_t) (nc / 32);
                    hipLaunchKernelGGL((k_dequant_experts_rocme8_batch_to_bf16<false>), dim3((nb + 15) / 16, (uint32_t) nr, (uint32_t) batch_n), dim3(4, 16), 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                }
            } else if (W.type == TensorType::Q2_0_ROCMFPX) {
                if (sw) {
                    dim3 g((uint32_t) (nc / 32), (uint32_t) (nr / 16), (uint32_t) batch_n);
                    hipLaunchKernelGGL((k_dequant_experts_rocmfp2_batch_to_bf16<true>), g, dim3(16, 4), 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                } else {
                    const uint32_t nb = (uint32_t) (nc / 32);
                    hipLaunchKernelGGL((k_dequant_experts_rocmfp2_batch_to_bf16<false>), dim3((nb + 15) / 16, (uint32_t) nr, (uint32_t) batch_n), dim3(4, 16), 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                }
            } else {
                const bool is_fp4 = (W.type == TensorType::Q4_0_ROCMFP4_FAST);
                if (sw) {
                    dim3 g((uint32_t) (nc / 32), (uint32_t) (nr / 16), (uint32_t) batch_n);
                    dim3 b(16, 4);
                    if (is_fp4) hipLaunchKernelGGL((k_dequant_experts_rocmi4_batch_to_bf16<true, true>),  g, b, 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                    else        hipLaunchKernelGGL((k_dequant_experts_rocmi4_batch_to_bf16<true, false>), g, b, 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                } else {
                    const uint32_t nb = (uint32_t) (nc / 32);
                    dim3 g((nb + 15) / 16, (uint32_t) nr, (uint32_t) batch_n);
                    dim3 b(4, 16);
                    if (is_fp4) hipLaunchKernelGGL((k_dequant_experts_rocmi4_batch_to_bf16<false, true>),  g, b, 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                    else        hipLaunchKernelGGL((k_dequant_experts_rocmi4_batch_to_bf16<false, false>), g, b, 0, stream, (const uint8_t *) W.ptr, eids_dev, W.expert_scales_dev, W.tensor_scale, dst_bf16, nr, nc, exp_b, dst_stride);
                }
            }
        };

        // 1. Apply input FWHT-256 ONCE on X_f32 -> fused gather+BF16 cast (eliminates 256 MB DRAM!)
        const float * X_src = X_f32;
        const int8_t * s_in = W_gate_exps.hadamard_signs_dev ? W_gate_exps.hadamard_signs_dev : hadamard_signs_in;
        if (W_gate_exps.has_hadamard && (d_model % 256 == 0)) {
            launch_fwht256_f32(X_f32, s_in, kctx.fwht_buf, n_tokens, d_model, stream);
            X_src = kctx.fwht_buf;
        }
        hipLaunchKernelGGL(k_moe_gather_to_bf16, dim3((uint32_t) ((d_model / 4 + 255) / 256), (uint32_t) n_entries), dim3(256), 0, stream,
                           X_src, kctx.moe_sorted_idx, kctx.bf16_act_buf, n_entries, n_expert_used, d_model);

        // Sort active experts by token count so every strided-batched WMMA group has <5% padding!
        std::vector<int> act_e;
        act_e.reserve((size_t) n_experts);
        for (int e = 0; e < n_experts; ++e) if (kctx.moe_counts_host[e] > 0) act_e.push_back(e);
        std::sort(act_e.begin(), act_e.end(), [&](int a, int b) { return kctx.moe_counts_host[a] < kctx.moe_counts_host[b]; });

        for (size_t i = 0; i < act_e.size() && i < 512; ++i) {
            const int e = act_e[i];
            kctx.moe_batch_eids_h[i]         = e;
            kctx.moe_batch_meta_h[i * 2 + 0] = kctx.moe_offs_host[e];
            kctx.moe_batch_meta_h[i * 2 + 1] = kctx.moe_counts_host[e];
        }
        (void) hipMemcpyAsync(kctx.moe_batch_eids,   kctx.moe_batch_eids_h, act_e.size() * sizeof(int32_t),     hipMemcpyHostToDevice, stream);
        (void) hipMemcpyAsync(kctx.moe_batch_meta_d, kctx.moe_batch_meta_h, act_e.size() * 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream);

        // Reuse idle fwht_buf (144 MiB = 36M f32) as uniform-stride padded batch buffers!
        uint16_t * pad_x_bf16 = (uint16_t *) kctx.fwht_buf;             // 16M bf16 = 32 MiB
        float *    pad_y_f32  = kctx.fwht_buf + 8ull * 1024 * 1024;     // 28M f32  = 112 MiB
        const size_t pad_x_cap = 16ull * 1024 * 1024;
        const size_t pad_y_cap = 28ull * 1024 * 1024;

        const size_t exp_elems = (size_t) d_ff_exp * (size_t) d_model;
        const int max_b_gu = std::max(1, std::min(32, (int) (kctx.bf16_weight_elems / (2 * exp_elems))));
        const bool need_down_fwht = (W_down_exps.has_hadamard && (d_ff_exp % 256 == 0));
        const float one = 1.0f, zero = 0.0f;
        (void) rocblas_set_stream(kctx.blas, stream);

        // 2. FUSED Gate+Up (M = 2*d_ff_exp) Strided-Batched WMMA + Fused Unpack+SiLU(+BF16)!
        for (size_t i0 = 0; i0 < act_e.size(); ) {
            int bn = (int) std::min<size_t>((size_t) max_b_gu, act_e.size() - i0);
            while (bn > 1) {
                const int mc = kctx.moe_counts_host[act_e[i0 + bn - 1]];
                if ((size_t) bn * (size_t) mc * (size_t) d_model <= pad_x_cap &&
                    (size_t) bn * (size_t) mc * (size_t) (2 * d_ff_exp) <= pad_y_cap) break;
                bn = (bn + 1) / 2;
            }
            const int max_c = kctx.moe_counts_host[act_e[i0 + bn - 1]];
            uint16_t * wg_gu = kctx.bf16_weight_buf;
            launch_batch_deq(W_gate_exps, kctx.moe_batch_eids + i0, bn, wg_gu,             d_ff_exp, d_model, gate_exp_bytes, 2 * exp_elems);
            launch_batch_deq(W_up_exps,   kctx.moe_batch_eids + i0, bn, wg_gu + exp_elems, d_ff_exp, d_model, up_exp_bytes,   2 * exp_elems);

            hipLaunchKernelGGL(k_moe_pack_bf16_padded, dim3((uint32_t) ((d_model / 4 + 255) / 256), (uint32_t) max_c, (uint32_t) bn),
                               dim3(256), 0, stream, kctx.bf16_act_buf, pad_x_bf16, kctx.moe_batch_meta_d + i0 * 2, max_c, d_model);
            (void) rocblas_gemm_strided_batched_ex(
                kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
                2 * d_ff_exp, max_c, d_model, &one,
                wg_gu, rocblas_datatype_bf16_r, d_model, (rocblas_stride) (2 * exp_elems),
                pad_x_bf16, rocblas_datatype_bf16_r, d_model, (rocblas_stride) ((size_t) max_c * (size_t) d_model),
                &zero,
                pad_y_f32, rocblas_datatype_f32_r, 2 * d_ff_exp, (rocblas_stride) ((size_t) max_c * (size_t) (2 * d_ff_exp)),
                pad_y_f32, rocblas_datatype_f32_r, 2 * d_ff_exp, (rocblas_stride) ((size_t) max_c * (size_t) (2 * d_ff_exp)),
                bn, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            if (!need_down_fwht) {
                hipLaunchKernelGGL((k_moe_unpack_gu_silu<true>), dim3((uint32_t) ((d_ff_exp / 4 + 255) / 256), (uint32_t) max_c, (uint32_t) bn),
                                   dim3(256), 0, stream, pad_y_f32, (void *) kctx.moe_inter_gate, kctx.moe_batch_meta_d + i0 * 2, max_c, d_ff_exp);
            } else {
                hipLaunchKernelGGL((k_moe_unpack_gu_silu<false>), dim3((uint32_t) ((d_ff_exp / 4 + 255) / 256), (uint32_t) max_c, (uint32_t) bn),
                                   dim3(256), 0, stream, pad_y_f32, (void *) kctx.moe_inter_gate, kctx.moe_batch_meta_d + i0 * 2, max_c, d_ff_exp);
            }
            i0 += (size_t) bn;
        }

        // 3. Optional Down-FWHT (Trellis Q4_T/Q3_T) -> Fused Down WMMA + Unpack-Scatter-Add directly to Y_f32!
        const uint16_t * h_down_bf16 = (const uint16_t *) kctx.moe_inter_gate;
        if (need_down_fwht) {
            const int8_t * s_dn = W_down_exps.hadamard_signs_dev ? W_down_exps.hadamard_signs_dev : hadamard_signs_down;
            launch_fwht256_f32(kctx.moe_inter_gate, s_dn, kctx.fwht_buf, n_entries, d_ff_exp, stream);
            launch_f32_to_bf16(kctx.fwht_buf, kctx.bf16_act_buf, (int64_t) n_entries * d_ff_exp, stream);
            h_down_bf16 = kctx.bf16_act_buf;
        }

        (void) hipMemsetAsync(Y_f32, 0, (size_t) n_tokens * d_model * sizeof(float), stream);
        const int max_b_dn = std::max(1, std::min(64, (int) (kctx.bf16_weight_elems / exp_elems)));
        for (size_t i0 = 0; i0 < act_e.size(); ) {
            int bn = (int) std::min<size_t>((size_t) max_b_dn, act_e.size() - i0);
            while (bn > 1) {
                const int mc = kctx.moe_counts_host[act_e[i0 + bn - 1]];
                if ((size_t) bn * (size_t) mc * (size_t) d_ff_exp <= pad_x_cap &&
                    (size_t) bn * (size_t) mc * (size_t) d_model  <= pad_y_cap) break;
                bn = (bn + 1) / 2;
            }
            const int max_c = kctx.moe_counts_host[act_e[i0 + bn - 1]];
            launch_batch_deq(W_down_exps, kctx.moe_batch_eids + i0, bn, kctx.bf16_weight_buf, d_model, d_ff_exp, down_exp_bytes, exp_elems);

            hipLaunchKernelGGL(k_moe_pack_bf16_padded, dim3((uint32_t) ((d_ff_exp / 4 + 255) / 256), (uint32_t) max_c, (uint32_t) bn),
                               dim3(256), 0, stream, h_down_bf16, pad_x_bf16, kctx.moe_batch_meta_d + i0 * 2, max_c, d_ff_exp);
            (void) rocblas_gemm_strided_batched_ex(
                kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
                d_model, max_c, d_ff_exp, &one,
                kctx.bf16_weight_buf, rocblas_datatype_bf16_r, d_ff_exp, (rocblas_stride) exp_elems,
                pad_x_bf16, rocblas_datatype_bf16_r, d_ff_exp, (rocblas_stride) ((size_t) max_c * (size_t) d_ff_exp),
                &zero,
                pad_y_f32, rocblas_datatype_f32_r, d_model, (rocblas_stride) ((size_t) max_c * (size_t) d_model),
                pad_y_f32, rocblas_datatype_f32_r, d_model, (rocblas_stride) ((size_t) max_c * (size_t) d_model),
                bn, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            hipLaunchKernelGGL(k_moe_unpack_scatter_add, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) max_c, (uint32_t) bn),
                               dim3(256), 0, stream, pad_y_f32, kctx.moe_sorted_idx, kctx.moe_topk_weights,
                               kctx.moe_batch_meta_d + i0 * 2, Y_f32, max_c, n_expert_used, d_model);
            i0 += (size_t) bn;
        }
        return false;
    }

    // TIER 2 FAST PATH: ONE-LAUNCH Grouped RDNA4 sudot4 MoE for Spec Verify (T = 2..31)!
    const bool grouped_q8_ok =
        (swiglu_limit <= 0.0f) &&
        (W_gate_exps.tier == MemoryTier::VRAM && W_up_exps.tier == MemoryTier::VRAM && W_down_exps.tier == MemoryTier::VRAM) &&
        (W_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ && W_up_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
         W_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ) &&
        (W_gate_exps.type == W_up_exps.type) &&
        (W_gate_exps.type == TensorType::Q2_T_ROCMFPX || W_gate_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_gate_exps.type == TensorType::Q4_T_ROCMFPX || W_gate_exps.type == TensorType::Q4_0_ROCMI4) &&
        (W_down_exps.type == TensorType::Q2_T_ROCMFPX || W_down_exps.type == TensorType::Q3_T_ROCMFPX ||
         W_down_exps.type == TensorType::Q4_T_ROCMFPX || W_down_exps.type == TensorType::Q4_0_ROCMI4);

    if (grouped_q8_ok) {
        // Apply input FWHT-256 ONCE on X_f32 (n_tokens rows) before gather (eliminates 256 redundant FWHTs!).
        const float * X_src = X_f32;
        const int8_t * s_in = W_gate_exps.hadamard_signs_dev ? W_gate_exps.hadamard_signs_dev : hadamard_signs_in;
        if (W_gate_exps.has_hadamard && (d_model % 256 == 0)) {
            launch_fwht256_f32(X_f32, s_in, kctx.fwht_buf, n_tokens, d_model, stream);
            X_src = kctx.fwht_buf;
        }
        if (!kctx.moe_gathered_x && kctx.moe_gathered_bytes > 0) {
            (void) hipMalloc(&kctx.moe_gathered_x, kctx.moe_gathered_bytes);
        }
        hipLaunchKernelGGL(k_moe_gather_tokens, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_entries), dim3(256), 0, stream,
                           X_src, kctx.moe_sorted_idx, kctx.moe_gathered_x, n_entries, n_expert_used, d_model);

        const int64_t nblk_in = ((int64_t) n_entries * d_model) / 32;
        hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_in + 3) / 4)), dim3(32, 4), 0, stream,
                           kctx.moe_gathered_x, kctx.q8_x_qs, kctx.q8_x_d, nblk_in);

        // Build compact 4-token tile descriptor table across all active experts.
        int n_tiles = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c_e = kctx.moe_counts_host[e];
            const int off = kctx.moe_offs_host[e];
            for (int t0 = 0; t0 < c_e; t0 += 4) {
                kctx.moe_tile_desc_host[n_tiles * 3 + 0] = e;
                kctx.moe_tile_desc_host[n_tiles * 3 + 1] = off + t0;
                kctx.moe_tile_desc_host[n_tiles * 3 + 2] = std::min(4, c_e - t0);
                ++n_tiles;
            }
        }
        (void) hipMemcpyAsync(kctx.moe_tile_desc, kctx.moe_tile_desc_host, (size_t) n_tiles * 3 * sizeof(int32_t), hipMemcpyHostToDevice, stream);

        dim3 grid_gu((uint32_t) (d_ff_exp / 16), (uint32_t) n_tiles);
        dim3 blk(32, 4);
        if (W_gate_exps.type == TensorType::Q2_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_gate_up_trellis_q8<2u>), grid_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
        } else if (W_gate_exps.type == TensorType::Q3_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_gate_up_trellis_q8<3u>), grid_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
        } else if (W_gate_exps.type == TensorType::Q4_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_gate_up_trellis_q8<4u>), grid_gu, blk, 0, stream,
                (const uint32_t *) W_gate_exps.ptr, (const uint32_t *) W_up_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes / 4);
        } else {
            hipLaunchKernelGGL(k_moe_grouped_gate_up_rocmi4_q8, grid_gu, blk, 0, stream,
                (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev, W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                kctx.moe_inter_gate, d_ff_exp, d_model, gate_exp_bytes);
        }

        const float * h_down = kctx.moe_inter_gate;
        const int8_t * s_dn = W_down_exps.hadamard_signs_dev ? W_down_exps.hadamard_signs_dev : hadamard_signs_down;
        if (W_down_exps.has_hadamard && (d_ff_exp % 256 == 0)) {
            launch_fwht256_f32(kctx.moe_inter_gate, s_dn, kctx.fwht_buf, n_entries, d_ff_exp, stream);
            h_down = kctx.fwht_buf;
        }
        const int64_t nblk_dn = ((int64_t) n_entries * d_ff_exp) / 32;
        hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk_dn + 3) / 4)), dim3(32, 4), 0, stream,
                           h_down, kctx.q8_x_qs, kctx.q8_x_d, nblk_dn);

        dim3 grid_dn((uint32_t) (d_model / 16), (uint32_t) n_tiles);
        if (W_down_exps.type == TensorType::Q2_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_down_trellis_q8<2u>), grid_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, kctx.moe_inter_out, d_model, d_ff_exp, down_exp_bytes / 4);
        } else if (W_down_exps.type == TensorType::Q3_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_down_trellis_q8<3u>), grid_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, kctx.moe_inter_out, d_model, d_ff_exp, down_exp_bytes / 4);
        } else if (W_down_exps.type == TensorType::Q4_T_ROCMFPX) {
            hipLaunchKernelGGL((k_moe_grouped_down_trellis_q8<4u>), grid_dn, blk, 0, stream,
                (const uint32_t *) W_down_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, kctx.moe_inter_out, d_model, d_ff_exp, down_exp_bytes / 4);
        } else {
            hipLaunchKernelGGL(k_moe_grouped_down_rocmi4_q8, grid_dn, blk, 0, stream,
                (const uint8_t *) W_down_exps.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_tile_desc,
                W_down_exps.expert_scales_dev, W_down_exps.tensor_scale, kctx.moe_inter_out, d_model, d_ff_exp, down_exp_bytes);
        }

        (void) hipMemsetAsync(Y_f32, 0, (size_t) n_tokens * d_model * sizeof(float), stream);
        hipLaunchKernelGGL(k_moe_scatter_add, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_entries), dim3(256), 0, stream,
                           kctx.moe_inter_out, kctx.moe_sorted_idx, kctx.moe_topk_weights, Y_f32,
                           n_entries, n_expert_used, d_model);
        return false;
    }

    // 4. Fallback Token-Sorted Gather + Per-Expert Loop (for non-swizzled or Tier-1 Host RAM offloaded experts)
    if (!kctx.moe_gathered_x && kctx.moe_gathered_bytes > 0) {
        (void) hipMalloc(&kctx.moe_gathered_x, kctx.moe_gathered_bytes);
    }
    hipLaunchKernelGGL(k_moe_gather_tokens, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_entries), dim3(256), 0, stream,
                       X_f32, kctx.moe_sorted_idx, kctx.moe_gathered_x, n_entries, n_expert_used, d_model);

    // 5. Grouped Active-Expert GEMMs (with automatic per-expert Tier-1 HOST_RAM async DMA staging!)
    for (int e = 0; e < n_experts; ++e) {
        const int c_e = kctx.moe_counts_host[e];
        if (c_e == 0) continue;
        const int off = kctx.moe_offs_host[e];

        DeviceTensor wg = W_gate_exps; wg.ne[2] = 1; wg.ptr = (uint8_t *) W_gate_exps.ptr + (size_t) e * gate_exp_bytes;
        DeviceTensor wu = W_up_exps;   wu.ne[2] = 1; wu.ptr = (uint8_t *) W_up_exps.ptr   + (size_t) e * up_exp_bytes;
        DeviceTensor wd = W_down_exps; wd.ne[2] = 1; wd.ptr = (uint8_t *) W_down_exps.ptr + (size_t) e * down_exp_bytes;
        if (wg.tier == MemoryTier::HOST_RAM && kctx.moe_stage_g && gate_exp_bytes <= kctx.moe_stage_bytes) {
            (void) hipMemcpyAsync(kctx.moe_stage_g, wg.ptr, gate_exp_bytes, hipMemcpyHostToDevice, stream);
            wg.ptr = kctx.moe_stage_g; wg.tier = MemoryTier::VRAM;
        }
        if (wu.tier == MemoryTier::HOST_RAM && kctx.moe_stage_u && up_exp_bytes <= kctx.moe_stage_bytes) {
            (void) hipMemcpyAsync(kctx.moe_stage_u, wu.ptr, up_exp_bytes, hipMemcpyHostToDevice, stream);
            wu.ptr = kctx.moe_stage_u; wu.tier = MemoryTier::VRAM;
        }
        if (wd.tier == MemoryTier::HOST_RAM && kctx.moe_stage_d && down_exp_bytes <= kctx.moe_stage_bytes) {
            (void) hipMemcpyAsync(kctx.moe_stage_d, wd.ptr, down_exp_bytes, hipMemcpyHostToDevice, stream);
            wd.ptr = kctx.moe_stage_d; wd.tier = MemoryTier::VRAM;
        }
        if (W_gate_exps.expert_scales_host) wg.tensor_scale = W_gate_exps.expert_scales_host[e];
        if (W_up_exps.expert_scales_host)   wu.tensor_scale = W_up_exps.expert_scales_host[e];
        if (W_down_exps.expert_scales_host) wd.tensor_scale = W_down_exps.expert_scales_host[e];

        const float * x_e = kctx.moe_gathered_x + (int64_t) off * d_model;
        float *       g_e = kctx.moe_inter_gate + (int64_t) off * d_ff_exp;
        float *       u_e = kctx.moe_inter_up   + (int64_t) off * d_ff_exp;
        float *       o_e = kctx.moe_inter_out  + (int64_t) off * d_model;

        if (swiglu_limit > 0.0f) {
            launch_linear(kctx, wg, x_e, g_e, c_e, hadamard_signs_in, stream, false);
            launch_linear(kctx, wu, x_e, u_e, c_e, hadamard_signs_in, stream, false);
            launch_swiglu_clamped_f32(g_e, u_e, g_e, (int64_t) c_e * d_ff_exp, swiglu_limit, stream);
        } else {
            launch_fused_gate_up_silu(kctx, wg, wu, x_e, g_e, u_e, c_e, hadamard_signs_in, stream);
        }
        launch_linear(kctx, wd, g_e, o_e, c_e, hadamard_signs_down, stream, false);
    }

    // 6. Weighted Scatter-Add back to Y_f32
    (void) hipMemsetAsync(Y_f32, 0, (size_t) n_tokens * d_model * sizeof(float), stream);
    hipLaunchKernelGGL(k_moe_scatter_add, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_entries), dim3(256), 0, stream,
                       kctx.moe_inter_out, kctx.moe_sorted_idx, kctx.moe_topk_weights, Y_f32,
                       n_entries, n_expert_used, d_model);
    return false;
}

void launch_embed_lookup(const DeviceTensor & embd, const int32_t * token_ids_dev,
                         float * out_f32, int64_t n_tokens, hipStream_t stream) {
    const int64_t dim = embd.ne[0];
    dim3 grid((uint32_t) ((dim + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_embed_lookup, grid, dim3(256), 0, stream,
                       embd.ptr, token_ids_dev, out_f32, n_tokens, dim, (uint32_t) embd.type);
}

void launch_rmsnorm(const float * x, const float * w, float * y,
                    int64_t n_tokens, int64_t dim, float eps, bool add_one, hipStream_t stream) {
    hipLaunchKernelGGL(k_rmsnorm, dim3((uint32_t) n_tokens), dim3(256), 0, stream, x, w, y, dim, eps, add_one);
}

void launch_add_f32(const float * a, const float * b, float * out, int64_t n, hipStream_t stream) {
    hipLaunchKernelGGL(k_add_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, a, b, out, n);
}

void launch_mul_silu_f32(const float * gate, const float * up, float * out, int64_t n, hipStream_t stream) {
    hipLaunchKernelGGL(k_mul_silu_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, gate, up, out, n);
}

void launch_mul_sigmoid_f32(const float * x, const float * gate, float * out, int64_t n, hipStream_t stream) {
    hipLaunchKernelGGL(k_mul_sigmoid_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, x, gate, out, n);
}

void launch_split_qg(const float * qg, float * q, float * g,
                     int64_t n_tokens, int64_t n_head, int64_t head_dim, hipStream_t stream) {
    dim3 grid((uint32_t) ((head_dim + 63) / 64), (uint32_t) n_head, (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_split_qg, grid, dim3(64), 0, stream, qg, q, g, n_tokens, n_head, head_dim);
}

void launch_head_rmsnorm(float * x, const float * w,
                         int64_t n_tokens, int64_t n_heads, int64_t head_dim, float eps, hipStream_t stream,
                         bool add_one) {
    hipLaunchKernelGGL(k_head_rmsnorm, dim3((uint32_t) (n_tokens * n_heads)), dim3(128), 0, stream, x, w, n_heads, head_dim, eps, add_one);
}

void launch_rope_and_kv_store(float * q, float * k, const float * v,
                              uint16_t * k_cache, uint16_t * v_cache,
                              int64_t n_tokens, int64_t pos_start,
                              int64_t n_head, int64_t n_head_kv,
                              int64_t head_dim, int64_t rope_dim, float freq_base,
                              int64_t max_seq, hipStream_t stream,
                              const int32_t * d_pos,
                              const float * q_norm_w, const float * k_norm_w, float norm_eps,
                              bool kv_ring) {
    dim3 grid((uint32_t) std::max(n_head, n_head_kv), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_rope_and_kv_store, grid, dim3(128), 0, stream,
                       q, k, v, k_cache, v_cache, n_tokens, pos_start, d_pos,
                       n_head, n_head_kv, head_dim, rope_dim, freq_base, max_seq,
                       q_norm_w, k_norm_w, norm_eps, kv_ring);
}

void launch_rope_and_kv_store_q8(float * q, float * k, const float * v,
                                 int8_t * k_q, uint16_t * k_s,
                                 int8_t * v_q, uint16_t * v_s,
                                 int64_t n_tokens, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim, int64_t rope_dim, float freq_base,
                                 int64_t max_seq, hipStream_t stream,
                                 const int32_t * d_pos,
                                 const float * q_norm_w, const float * k_norm_w, float norm_eps) {
    dim3 grid((uint32_t) std::max(n_head, n_head_kv), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_rope_and_kv_store_q8, grid, dim3(128), 0, stream,
                       q, k, v, k_q, k_s, v_q, v_s, n_tokens, pos_start, d_pos,
                       n_head, n_head_kv, head_dim, rope_dim, freq_base, max_seq,
                       q_norm_w, k_norm_w, norm_eps);
}

template <bool KV_IS_Q8>
static void dispatch_fa2_wmma_d256(const float * q,
                                   const void * k_data, const uint16_t * k_scales,
                                   const void * v_data, const uint16_t * v_scales,
                                   float * out, int64_t n_tokens, int64_t pos_start,
                                   int64_t n_head, int64_t n_head_kv, int64_t gqa,
                                   int64_t max_seq, float scale, hipStream_t stream,
                                   KernelContext * kctx) {
    const size_t  q_el   = (size_t) n_tokens * (size_t) n_head * 256;
    const bool    pack_q = (kctx != nullptr && q_el <= kctx->bf16_act_elems);
    const void *  q_in   = (const void *) q;
    if (pack_q) {
        hipLaunchKernelGGL(k_fa2_pack_q_f16_d256, dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                           q, kctx->bf16_act_buf, n_tokens, n_head, n_head_kv);
        q_in = (const void *) kctx->bf16_act_buf;
    }
    const int64_t n_q_blks  = (n_tokens * gqa + 127) / 128;
    const int64_t base_blks = n_q_blks * n_head_kv;
    const int64_t max_slots = 64 * 64 * FA_N_SPLITS;
    int n_splits = 1;
    if (kctx != nullptr && kctx->fa_split_o != nullptr && pos_start >= 1024 && base_blks < 64) {
        if (base_blks * 16 <= 128 && (n_tokens * n_head * 16 <= max_slots) && pos_start >= 2048) {
            n_splits = 16;
        } else if (base_blks * 8 <= 128 && (n_tokens * n_head * 8 <= max_slots)) {
            n_splits = 8;
        } else if (n_tokens * n_head * 4 <= max_slots) {
            n_splits = 4;
        }
    }
    dim3 grid((uint32_t) n_q_blks, (uint32_t) n_head_kv, (uint32_t) n_splits);
    dim3 blk(WAVE_SIZE, 8);
    float * sm = (n_splits > 1) ? kctx->fa_split_m : nullptr;
    float * sl = (n_splits > 1) ? kctx->fa_split_l : nullptr;
    float * so = (n_splits > 1) ? kctx->fa_split_o : nullptr;
    auto launch_fa2 = [&](auto gqa_tag) {
        constexpr int G = decltype(gqa_tag)::value;
        if (pack_q) {
            hipLaunchKernelGGL((k_fa2_wmma_f16_d256<G, true, KV_IS_Q8>), grid, blk, 0, stream,
                               q_in, k_data, k_scales, v_data, v_scales, out, pos_start, n_tokens, n_head, max_seq, scale,
                               n_splits, sm, sl, so);
        } else {
            hipLaunchKernelGGL((k_fa2_wmma_f16_d256<G, false, KV_IS_Q8>), grid, blk, 0, stream,
                               q_in, k_data, k_scales, v_data, v_scales, out, pos_start, n_tokens, n_head, max_seq, scale,
                               n_splits, sm, sl, so);
        }
    };
    if (gqa == 16)      launch_fa2(std::integral_constant<int, 16>{});
    else if (gqa == 12) launch_fa2(std::integral_constant<int, 12>{});
    else if (gqa == 8)  launch_fa2(std::integral_constant<int, 8>{});
    else if (gqa == 6)  launch_fa2(std::integral_constant<int, 6>{});
    else if (gqa == 4)  launch_fa2(std::integral_constant<int, 4>{});
    else if (gqa == 2)  launch_fa2(std::integral_constant<int, 2>{});
    else                launch_fa2(std::integral_constant<int, 1>{});

    if (n_splits == 16) {
        hipLaunchKernelGGL((k_flash_attention_split_reduce_n<16>),
                           dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(256), 0, stream,
                           sm, sl, so, out, n_head, 256);
    } else if (n_splits == 8) {
        hipLaunchKernelGGL((k_flash_attention_split_reduce_n<8>),
                           dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(256), 0, stream,
                           sm, sl, so, out, n_head, 256);
    } else if (n_splits == 4) {
        hipLaunchKernelGGL((k_flash_attention_split_reduce_n<4>),
                           dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(256), 0, stream,
                           sm, sl, so, out, n_head, 256);
    }
}

template <bool KV_IS_Q8>
static void dispatch_gqa_splitkv_d256(const float * q,
                                      const void * k_data, const uint16_t * k_scales,
                                      const void * v_data, const uint16_t * v_scales,
                                      float * out, int64_t n_tokens, int64_t pos_start,
                                      int64_t n_head, int64_t n_head_kv, int64_t gqa,
                                      int64_t max_seq, float scale, hipStream_t stream,
                                      const int32_t * d_pos, KernelContext * kctx) {
    // 128 splits when n_head_kv == 1 and single TB tile (2 blocks/CU = 16-24 waves/CU on 2x TP!),
    // 64 splits for multi-TB verify (T=7..16 -> 128-256 blocks across 64 CUs!) or n_head_kv >= 2.
    const int64_t max_slots = 64 * 64 * FA_N_SPLITS;
    const bool use_128 = (n_head_kv == 1 && n_tokens <= 6 && (n_tokens * n_head * 128 <= max_slots));
    const bool use_64  = (!use_128 && (n_tokens * n_head * 64 <= max_slots));
    const bool use_32  = (!use_128 && !use_64 && (n_tokens * n_head * 32 <= max_slots));
    auto run_gqa = [&](auto gqa_tag) {
        constexpr int G = decltype(gqa_tag)::value;
        constexpr int N_WARPS = (G < 8) ? 8 : G;
        auto run_ns = [&](auto ns_tag) {
            constexpr int NS = decltype(ns_tag)::value;
            auto run_tb = [&](auto tb_tag) {
                constexpr int TB = decltype(tb_tag)::value;
                dim3 grid((uint32_t) n_head_kv, (uint32_t) ((n_tokens + TB - 1) / TB), (uint32_t) NS);
                dim3 blk(WAVE_SIZE, N_WARPS);
                hipLaunchKernelGGL((k_flash_attention_gqa_splitkv_t<G, TB, KV_IS_Q8>), grid, blk, 0, stream,
                                   q, k_data, k_scales, v_data, v_scales,
                                   kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o,
                                   n_tokens, pos_start, d_pos, n_head, max_seq, scale, NS);
                hipLaunchKernelGGL((k_flash_attention_split_reduce_n<NS>),
                                   dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(256), 0, stream,
                                   kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o, out, n_head, 256);
            };
            if (n_tokens == 1)      run_tb(std::integral_constant<int, 1>{});
            else if (n_tokens <= 4) run_tb(std::integral_constant<int, 4>{});
            else if (n_tokens <= 6) run_tb(std::integral_constant<int, 6>{});
            else                    run_tb(std::integral_constant<int, 4>{});
        };
        if (use_128)     run_ns(std::integral_constant<int, 128>{});
        else if (use_64) run_ns(std::integral_constant<int, 64>{});
        else if (use_32) run_ns(std::integral_constant<int, 32>{});
        else             run_ns(std::integral_constant<int, 16>{});
    };
    if (gqa == 16)      run_gqa(std::integral_constant<int, 16>{});
    else if (gqa == 12) run_gqa(std::integral_constant<int, 12>{});
    else if (gqa == 8)  run_gqa(std::integral_constant<int, 8>{});
    else if (gqa == 6)  run_gqa(std::integral_constant<int, 6>{});
    else                run_gqa(std::integral_constant<int, 4>{});
}

void launch_flash_attention(const float * q, const uint16_t * k_cache, const uint16_t * v_cache,
                            float * out, int64_t n_tokens, int64_t pos_start,
                            int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                            int64_t max_seq, float scale, hipStream_t stream,
                            const int32_t * d_pos, KernelContext * kctx) {
    // 0. TRUE FUSED RDNA4 8-Warp NATIVE FP16-WMMA FlashAttention-2 Prefill (BQ=128, BKV=64, D=256, GQA-16/12/8/6/4/2/1!)
    const int64_t gqa = n_head / n_head_kv;
    if (kctx != nullptr && kctx->is_gfx12 &&
        n_tokens >= 17 && d_pos == nullptr && head_dim == 256 &&
        (gqa == 16 || gqa == 12 || gqa == 8 || gqa == 6 || gqa == 4 || gqa == 2 || gqa == 1)) {
        dispatch_fa2_wmma_d256<false>(q, k_cache, nullptr, v_cache, nullptr, out,
                                      n_tokens, pos_start, n_head, n_head_kv, gqa, max_seq, scale, stream, kctx);
        return;
    }

    // 1. Native RDNA4 BF16 WMMA FlashAttention-2 Prefill (T >= 64, 68+ TFLOPS, unlimited 64K/128K+ context!)
    // Causal upper-triangle skipping (up to 2x fewer FLOPs!) + Online-Softmax KV-tiling (constant O(1) scratch VRAM!)
    const int64_t kv_len = pos_start + n_tokens;
    const size_t  q_elems  = (size_t) n_tokens * (size_t) n_head * (size_t) head_dim;
    const size_t  kv_elems = (size_t) kv_len * (size_t) head_dim;
    const int64_t kv_blk   = 4096;
    const size_t  kv_tile_elems = (size_t) kv_blk * (size_t) head_dim;
    if (n_tokens >= 64 && kctx != nullptr && d_pos == nullptr && kctx->d_splitk_buf != nullptr &&
        (q_elems + 2 * kv_tile_elems) <= kctx->bf16_act_elems) {
        uint16_t * Q_bf16 = kctx->bf16_act_buf;
        const bool full_kv_fits = (q_elems + 2 * kv_elems) <= kctx->bf16_act_elems;
        uint16_t * K_bf16_buf = Q_bf16 + q_elems;
        uint16_t * V_bf16_buf = K_bf16_buf + (full_kv_fits ? kv_elems : kv_tile_elems);

        hipLaunchKernelGGL(k_fa_q_to_bf16, dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(128), 0, stream,
                           q, Q_bf16, n_tokens, n_head, n_head_kv, head_dim);

        // Scratch layout inside bf16_weight_buf (>= 36M uint16s):
        // [0..16M): S_f32 (8M floats), [16M..24M): P_bf16 (8M bf16),
        // [24M..26M): O_acc_f32 (1M floats), [26M..28M): O_blk_f32 (1M floats).
        float *    S_f32     = (float *) kctx->bf16_weight_buf;
        uint16_t * P_bf16    = kctx->bf16_weight_buf + 16ull * 1024 * 1024;
        float *    O_acc_f32 = (float *) (kctx->bf16_weight_buf + 24ull * 1024 * 1024);
        float *    O_blk_f32 = (float *) (kctx->bf16_weight_buf + 26ull * 1024 * 1024);
        float *    m_acc     = kctx->d_splitk_buf;
        float *    l_acc     = kctx->d_splitk_buf + 4096;
        float *    m_blk     = kctx->d_splitk_buf + 8192;
        float *    l_blk     = kctx->d_splitk_buf + 12288;

        const int64_t max_s_elems = 8ll * 1024 * 1024;
        const int64_t max_o_elems = 1ll * 1024 * 1024;
        int64_t q_blk_max = std::min({
            max_s_elems / std::max<int64_t>(1, gqa * kv_blk),
            max_o_elems / std::max<int64_t>(1, gqa * head_dim),
            (int64_t) (4096 / std::max<int64_t>(1, gqa))
        });
        if (q_blk_max < 1) q_blk_max = 1;

        const float zero = 0.0f, one = 1.0f;
        (void) rocblas_set_stream(kctx->blas, stream);

        for (int64_t h_kv = 0; h_kv < n_head_kv; ++h_kv) {
            const uint16_t * Kh_f16 = k_cache + h_kv * max_seq * head_dim;
            const uint16_t * Vh_f16 = v_cache + h_kv * max_seq * head_dim;
            if (full_kv_fits) {
                hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((kv_elems + 255) / 256)), dim3(256), 0, stream, Kh_f16, K_bf16_buf, (int64_t) kv_elems);
                hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((kv_elems + 255) / 256)), dim3(256), 0, stream, Vh_f16, V_bf16_buf, (int64_t) kv_elems);
            }
            for (int64_t q0 = 0; q0 < n_tokens; q0 += q_blk_max) {
                const int64_t qb     = std::min(q_blk_max, n_tokens - q0);
                const int64_t M_q    = qb * gqa;
                const int64_t kv_lim = std::min(kv_len, pos_start + q0 + qb);
                const uint16_t * Qb  = Q_bf16 + (h_kv * n_tokens + q0) * gqa * head_dim;

                if (kv_lim <= kv_blk) {
                    // Single KV block fast path: causal-cropped GEMM + 1-pass softmax + ZERO online merge!
                    const uint16_t * Kb = K_bf16_buf;
                    const uint16_t * Vb = V_bf16_buf;
                    if (!full_kv_fits) {
                        const int64_t ne = kv_lim * head_dim;
                        hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((ne + 255) / 256)), dim3(256), 0, stream, Kh_f16, K_bf16_buf, ne);
                        hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((ne + 255) / 256)), dim3(256), 0, stream, Vh_f16, V_bf16_buf, ne);
                    }
                    (void) rocblas_gemm_ex(kctx->blas, rocblas_operation_transpose, rocblas_operation_none,
                                           (rocblas_int) kv_lim, (rocblas_int) M_q, (rocblas_int) head_dim, &scale,
                                           Kb, rocblas_datatype_bf16_r, (rocblas_int) head_dim,
                                           Qb, rocblas_datatype_bf16_r, (rocblas_int) head_dim, &zero,
                                           S_f32, rocblas_datatype_f32_r, (rocblas_int) kv_lim,
                                           S_f32, rocblas_datatype_f32_r, (rocblas_int) kv_lim,
                                           rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    hipLaunchKernelGGL(k_fa_causal_softmax_bf16, dim3((uint32_t) M_q), dim3(256), 0, stream,
                                       S_f32, P_bf16, M_q, kv_lim, gqa, pos_start, q0);
                    (void) rocblas_gemm_ex(kctx->blas, rocblas_operation_none, rocblas_operation_none,
                                           (rocblas_int) head_dim, (rocblas_int) M_q, (rocblas_int) kv_lim, &one,
                                           Vb, rocblas_datatype_bf16_r, (rocblas_int) head_dim,
                                           P_bf16, rocblas_datatype_bf16_r, (rocblas_int) kv_lim, &zero,
                                           O_acc_f32, rocblas_datatype_f32_r, (rocblas_int) head_dim,
                                           O_acc_f32, rocblas_datatype_f32_r, (rocblas_int) head_dim,
                                           rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    hipLaunchKernelGGL(k_fa_scatter_o, dim3((uint32_t) gqa, (uint32_t) qb), dim3(128), 0, stream,
                                       O_acc_f32, out, q0, qb, h_kv, n_head, gqa, head_dim);
                } else {
                    // Multi-block FlashAttention-2 Online-Softmax KV loop (handles 8K / 20K / 32K / 64K / 128K+!)
                    for (int64_t k0 = 0; k0 < kv_lim; k0 += kv_blk) {
                        const int64_t kb = std::min(kv_blk, kv_lim - k0);
                        const uint16_t * Kb = full_kv_fits ? (K_bf16_buf + k0 * head_dim) : K_bf16_buf;
                        const uint16_t * Vb = full_kv_fits ? (V_bf16_buf + k0 * head_dim) : V_bf16_buf;
                        if (!full_kv_fits) {
                            const int64_t ne = kb * head_dim;
                            hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((ne + 255) / 256)), dim3(256), 0, stream,
                                               Kh_f16 + k0 * head_dim, K_bf16_buf, ne);
                            hipLaunchKernelGGL(k_fa_f16_to_bf16, dim3((uint32_t) ((ne + 255) / 256)), dim3(256), 0, stream,
                                               Vh_f16 + k0 * head_dim, V_bf16_buf, ne);
                        }
                        (void) rocblas_gemm_ex(kctx->blas, rocblas_operation_transpose, rocblas_operation_none,
                                               (rocblas_int) kb, (rocblas_int) M_q, (rocblas_int) head_dim, &scale,
                                               Kb, rocblas_datatype_bf16_r, (rocblas_int) head_dim,
                                               Qb, rocblas_datatype_bf16_r, (rocblas_int) head_dim, &zero,
                                               S_f32, rocblas_datatype_f32_r, (rocblas_int) kb,
                                               S_f32, rocblas_datatype_f32_r, (rocblas_int) kb,
                                               rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        hipLaunchKernelGGL(k_fa_online_softmax_bf16, dim3((uint32_t) M_q), dim3(256), 0, stream,
                                           S_f32, P_bf16, (k0 == 0 ? m_acc : m_blk), (k0 == 0 ? l_acc : l_blk),
                                           M_q, kb, gqa, pos_start, q0, k0);
                        float * O_dst = (k0 == 0) ? O_acc_f32 : O_blk_f32;
                        (void) rocblas_gemm_ex(kctx->blas, rocblas_operation_none, rocblas_operation_none,
                                               (rocblas_int) head_dim, (rocblas_int) M_q, (rocblas_int) kb, &one,
                                               Vb, rocblas_datatype_bf16_r, (rocblas_int) head_dim,
                                               P_bf16, rocblas_datatype_bf16_r, (rocblas_int) kb, &zero,
                                               O_dst, rocblas_datatype_f32_r, (rocblas_int) head_dim,
                                               O_dst, rocblas_datatype_f32_r, (rocblas_int) head_dim,
                                               rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        if (k0 > 0) {
                            hipLaunchKernelGGL(k_fa_online_merge, dim3((uint32_t) M_q), dim3(128), 0, stream,
                                               m_acc, l_acc, O_acc_f32, m_blk, l_blk, O_blk_f32, M_q, head_dim);
                        }
                    }
                    hipLaunchKernelGGL(k_fa_scatter_o_norm, dim3((uint32_t) gqa, (uint32_t) qb), dim3(128), 0, stream,
                                       O_acc_f32, l_acc, out, q0, qb, h_kv, n_head, gqa, head_dim);
                }
            }
        }
        return;
    }

    // 2a. GQA-4/6/8/12/16 Grouped Batched-T Split-KV FlashAttention (D=256)
    if (kctx != nullptr && kctx->fa_split_o != nullptr && n_tokens <= 16 &&
        head_dim == 256 && (gqa == 16 || gqa == 12 || gqa == 8 || gqa == 6 || gqa == 4) && n_head <= 64) {
        dispatch_gqa_splitkv_d256<false>(q, k_cache, nullptr, v_cache, nullptr, out,
                                         n_tokens, pos_start, n_head, n_head_kv, gqa, max_seq, scale, stream, d_pos, kctx);
        return;
    }

    // 2b. GQA-16 Grouped Batched-T Split-KV FlashAttention (D=128, e.g. MiniCPM5-15B-A2.5B -> 16x less KV BW!)
    if (kctx != nullptr && kctx->fa_split_o != nullptr && n_tokens <= 16 &&
        head_dim == 128 && gqa == 16 && n_head <= 64) {
        const int64_t max_slots = 64 * 64 * FA_N_SPLITS;
        const bool use_64  = (n_tokens * n_head * 64 <= max_slots);
        auto run_ns = [&](auto ns_tag) {
            constexpr int NS = decltype(ns_tag)::value;
            auto run_tb = [&](auto tb_tag) {
                constexpr int TB = decltype(tb_tag)::value;
                dim3 grid((uint32_t) n_head_kv, (uint32_t) ((n_tokens + TB - 1) / TB), (uint32_t) NS);
                dim3 blk(WAVE_SIZE, 8);
                hipLaunchKernelGGL((k_flash_attention_gqa16_splitkv_d128<NS, TB>), grid, blk, 0, stream,
                                   q, k_cache, v_cache, kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o,
                                   n_tokens, pos_start, d_pos, n_head, max_seq, scale);
                hipLaunchKernelGGL((k_flash_attention_split_reduce_n<NS>),
                                   dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(128), 0, stream,
                                   kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o, out, n_head, 128);
            };
            if (n_tokens == 1) run_tb(std::integral_constant<int, 1>{});
            else               run_tb(std::integral_constant<int, 4>{});
        };
        if (use_64) run_ns(std::integral_constant<int, 64>{});
        else        run_ns(std::integral_constant<int, 32>{});
        return;
    }

    // 2. High-Bandwidth Split-KV uint4 Decode & Spec Verify Attention (T < 64, 100% HIP-Graph capturable!).
    if (kctx != nullptr && kctx->fa_split_o != nullptr && n_tokens <= 64 && n_head <= 64 && head_dim <= 256) {
        dim3 grid((uint32_t) n_head, (uint32_t) n_tokens, (uint32_t) FA_N_SPLITS);
        dim3 blk(WAVE_SIZE, 8);
        hipLaunchKernelGGL(k_flash_attention_splitkv, grid, blk, 0, stream,
                           q, k_cache, v_cache, kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o,
                           pos_start, d_pos, n_head, n_head_kv, head_dim, max_seq, scale);
        hipLaunchKernelGGL(k_flash_attention_split_reduce, dim3((uint32_t) n_head, (uint32_t) n_tokens),
                           dim3((uint32_t) std::min<int64_t>(head_dim, 256)), 0, stream,
                           kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o, out, n_head, head_dim);
        return;
    }

    dim3 grid((uint32_t) n_head, (uint32_t) n_tokens);
    dim3 blk(WAVE_SIZE, 8);
    hipLaunchKernelGGL(k_flash_attention, grid, blk, 0, stream,
                       q, k_cache, v_cache, out, pos_start, d_pos, n_head, n_head_kv, head_dim, max_seq, scale);
}

void launch_flash_attention_q8(const float * q,
                               const int8_t * k_q, const uint16_t * k_s,
                               const int8_t * v_q, const uint16_t * v_s,
                               float * out, int64_t n_tokens, int64_t pos_start,
                               int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                               int64_t max_seq, float scale, hipStream_t stream,
                               const int32_t * d_pos, KernelContext * kctx) {
    const int64_t gqa = n_head / n_head_kv;
    if (kctx != nullptr && kctx->is_gfx12 &&
        n_tokens >= 17 && d_pos == nullptr && head_dim == 256 &&
        (gqa == 16 || gqa == 12 || gqa == 8 || gqa == 6 || gqa == 4 || gqa == 2 || gqa == 1)) {
        dispatch_fa2_wmma_d256<true>(q, k_q, k_s, v_q, v_s, out,
                                     n_tokens, pos_start, n_head, n_head_kv, gqa, max_seq, scale, stream, kctx);
        return;
    }
    if (kctx != nullptr && kctx->fa_split_o != nullptr && n_tokens <= 16 &&
        head_dim == 256 && (gqa == 16 || gqa == 12 || gqa == 8 || gqa == 6 || gqa == 4) && n_head <= 64) {
        dispatch_gqa_splitkv_d256<true>(q, k_q, k_s, v_q, v_s, out,
                                        n_tokens, pos_start, n_head, n_head_kv, gqa, max_seq, scale, stream, d_pos, kctx);
        return;
    }
    // RDNA4 small-T fallback with Q8_0 KV
    if (kctx != nullptr && kctx->is_gfx12 &&
        d_pos == nullptr && head_dim == 256 &&
        (gqa == 16 || gqa == 12 || gqa == 8 || gqa == 6 || gqa == 4 || gqa == 2 || gqa == 1)) {
        dispatch_fa2_wmma_d256<true>(q, k_q, k_s, v_q, v_s, out,
                                     n_tokens, pos_start, n_head, n_head_kv, gqa, max_seq, scale, stream, kctx);
        return;
    }
    // Portable Wave32 fallback (RDNA2/RDNA3/Strix/Halo/Gorgon and arbitrary head_dim)
    dim3 grid((uint32_t) n_head, (uint32_t) n_tokens);
    dim3 blk(WAVE_SIZE, 8);
    hipLaunchKernelGGL(k_flash_attention_q8_fallback, grid, blk, 0, stream,
                       q, k_q, k_s, v_q, v_s, out, pos_start, d_pos, n_head, n_head_kv, head_dim, max_seq, scale);
}

void launch_ssm_conv1d_silu(const float * qkv_mixed, const float * conv_w,
                            float * conv_state, float * conv_out,
                            int64_t n_tokens, int64_t conv_dim, int64_t d_conv, hipStream_t stream,
                            float * conv_state_hist, int max_hist_steps, int64_t qkv_stride,
                            int64_t l2_n_k_heads, int64_t l2_head_dim, float l2_eps) {
    const int64_t st = (qkv_stride > 0) ? qkv_stride : conv_dim;
    if (n_tokens >= 32 && conv_state_hist == nullptr && (conv_dim % 128 == 0)) {
        hipLaunchKernelGGL(k_ssm_conv1d_silu_prefill, dim3((uint32_t) (conv_dim / 128), (uint32_t) n_tokens), dim3(128), 0, stream,
                           qkv_mixed, conv_w, conv_state, conv_out, n_tokens, conv_dim, d_conv, st,
                           (l2_head_dim == 128) ? l2_n_k_heads : 0, l2_eps);
        hipLaunchKernelGGL(k_ssm_conv_state_update, dim3((uint32_t) ((conv_dim + 255) / 256)), dim3(256), 0, stream,
                           qkv_mixed, conv_state, n_tokens, conv_dim, d_conv, st);
        return;
    }
    if (l2_n_k_heads > 0 && l2_head_dim == 128 && (conv_dim % 128 == 0)) {
        hipLaunchKernelGGL(k_ssm_conv1d_silu_l2norm, dim3((uint32_t) (conv_dim / 128)), dim3(128), 0, stream,
                           qkv_mixed, conv_w, conv_state, conv_out, n_tokens, conv_dim, d_conv, st,
                           l2_n_k_heads, l2_eps, conv_state_hist, max_hist_steps);
        return;
    }
    hipLaunchKernelGGL(k_ssm_conv1d_silu, dim3((uint32_t) ((conv_dim + 255) / 256)), dim3(256), 0, stream,
                       qkv_mixed, conv_w, conv_state, conv_out, n_tokens, conv_dim, d_conv, st, conv_state_hist, max_hist_steps);
}

void launch_gdn_gates(const float * alpha, const float * beta,
                      const float * ssm_dt, const float * ssm_a,
                      float * out_g, float * out_beta,
                      int64_t n_tokens, int64_t n_v_heads, hipStream_t stream,
                      bool interleaved_ba, float alpha_ratio) {
    const int64_t tot = n_tokens * n_v_heads;
    hipLaunchKernelGGL(k_gdn_gates, dim3((uint32_t) ((tot + 255) / 256)), dim3(256), 0, stream,
                       alpha, beta, ssm_dt, ssm_a, out_g, out_beta, n_tokens, n_v_heads, interleaved_ba, alpha_ratio);
}

bool launch_gdn_ba_gates_t1(KernelContext & kctx, const DeviceTensor & W_ba,
                            const float * X_norm, const float * ssm_dt, const float * ssm_a,
                            float * out_g, float * out_beta, int64_t n_v_heads,
                            bool reuse_q8, hipStream_t stream, int64_t n_tokens, float alpha_scale) {
    const int64_t K = W_ba.ne[0], M = W_ba.ne[1];
    if (n_tokens < 1 || n_tokens > 16 ||
        M != 2 * n_v_heads || (K % 32 != 0) || W_ba.tier != MemoryTier::VRAM ||
        W_ba.layout != WeightLayout::AMD_TILE16_SWIZ || W_ba.has_hadamard ||
        (W_ba.type != TensorType::Q4_0_ROCMI4 && W_ba.type != TensorType::Q8_0 && W_ba.type != TensorType::Q6_0_ROCMFPX) ||
        kctx.d_splitk_buf == nullptr || (size_t) n_tokens * 16 * (size_t) M > 16ull * 8192) {
        return false;
    }
    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * K) / 32;
        hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_norm, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }
    const uint32_t tiles_m = (uint32_t) ((M + 15) / 16);
    const uint32_t gz = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
    if (n_tokens >= 2 && kctx.is_gfx12) {
        if (W_ba.type == TensorType::Q8_0)             hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<1>), dim3(tiles_m, 16u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
        else if (W_ba.type == TensorType::Q6_0_ROCMFPX) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<2>), dim3(tiles_m, 16u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
        else                                            hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<0>), dim3(tiles_m, 16u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
    } else if (W_ba.type == TensorType::Q6_0_ROCMFPX) {
        if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<false>), dim3(tiles_m, 16u, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, 16);
        else               hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<true>),  dim3(tiles_m, 16u, gz), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
    } else if (W_ba.type == TensorType::Q8_0) {
        if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<true,  false>), dim3(tiles_m, 16u, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, 16);
        else               hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<true,  true>),  dim3(tiles_m, 16u, gz), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
    } else {
        if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<false, false>), dim3(tiles_m, 16u, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, 16);
        else               hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<false, true>),  dim3(tiles_m, 16u, gz), dim3(32, 4), 0, stream, (const uint8_t *) W_ba.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, 16);
    }
    const float scale_b = W_ba.tensor_scale;
    const float scale_a = (alpha_scale > 0.0f) ? alpha_scale : scale_b;
    hipLaunchKernelGGL(k_gdn_gates_sk16, dim3((uint32_t) ((n_v_heads + 31) / 32), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                       kctx.d_splitk_buf, ssm_dt, ssm_a, out_g, out_beta, n_v_heads, scale_b, scale_a);
    return true;
}

void launch_gdn_step(const float * conv_out, const float * g_in, const float * beta_in,
                     float * ssm_state, float * out,
                     int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads,
                     int64_t head_dim, float eps, hipStream_t stream,
                     float * ssm_state_hist, int max_hist_steps,
                     KernelContext * kctx, bool qk_already_normed) {
    // Pre-normalize Q (with 1/sqrt(head_dim)) and K in-place once per (tok, head) unless already fused into conv1d!
    if (!qk_already_normed) {
        hipLaunchKernelGGL(k_gdn_l2_norm_qk, dim3((uint32_t) (2 * n_k_heads), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                           const_cast<float *>(conv_out), n_tokens, n_k_heads, n_v_heads, head_dim, eps);
    }

    // FAST PATH: 100% WMMA Tensor-Core Chunked WY GDN (C = 64, ZERO O(C^2*D) scalar loops! RDNA4 gfx12)
    if (kctx != nullptr && kctx->is_gfx12 && ssm_state_hist == nullptr && head_dim == 128 && n_tokens >= 64 &&
        n_v_heads <= 64 && n_k_heads <= n_v_heads &&
        kctx->bf16_weight_elems >= 33ull * 1024 * 1024 &&
        kctx->bf16_act_elems    >= 33ull * 1024 * 1024 &&
        kctx->fwht_elems        >= 24ull * 1024 * 1024) {
        const int64_t super_max = std::max<int64_t>(64, ((int64_t) (8ull * 1024 * 1024 / ((size_t) n_v_heads * 64 * 128))) * 64);
        const int64_t conv_dim  = 2 * n_k_heads * head_dim + n_v_heads * head_dim;
        const float one = 1.0f, zero = 0.0f;
        (void) rocblas_set_stream(kctx->blas, stream);

        for (int64_t t_off = 0; t_off < n_tokens; t_off += super_max) {
            const int64_t nt       = std::min(super_max, n_tokens - t_off);
            const int64_t n_chunks = (nt + 63) / 64;
            const size_t  blk_v    = (size_t) n_chunks * (size_t) n_v_heads * 64 * 128;
            const size_t  blk_k    = (size_t) n_chunks * (size_t) n_k_heads * 64 * 128;
            const size_t  mat_v    = (size_t) n_chunks * (size_t) n_v_heads * 64 * 64;
            const size_t  mat_k    = (size_t) n_chunks * (size_t) n_k_heads * 64 * 64;

            uint16_t * W_bf16       = kctx->bf16_weight_buf;
            uint16_t * K_end_bf16   = W_bf16     + blk_v;
            uint16_t * Q_dec_bf16   = K_end_bf16 + blk_v;
            uint16_t * V_new_bf16   = Q_dec_bf16 + blk_v;
            uint16_t * S_bf16       = V_new_bf16 + blk_v;

            uint16_t * L_intra_bf16 = kctx->bf16_act_buf;
            uint16_t * T_inv_bf16   = L_intra_bf16 + mat_v;
            uint16_t * K_bf16       = T_inv_bf16   + mat_v;
            uint16_t * Q_bf16       = K_bf16       + blk_k;
            uint16_t * K_w_bf16     = Q_bf16       + blk_k;
            uint16_t * V_b_bf16     = K_w_bf16     + blk_v;

            float * U_f32       = kctx->fwht_buf;
            float * Tmp_f32     = U_f32       + blk_v;
            float * O_inter_f32 = Tmp_f32     + (size_t) n_v_heads * 64 * 128;
            float * G_cum_f32   = O_inter_f32 + blk_v;
            float * Beta_f32    = G_cum_f32   + (size_t) n_chunks * (size_t) n_v_heads * 64;
            float * KK_f32      = Beta_f32    + (size_t) n_chunks * (size_t) n_v_heads * 64;
            float * QK_f32      = KK_f32      + mat_k;

            // 1. Pack Q, K, K_w, K_end, Q_dec, V_b + cumulative G_cum!
            hipLaunchKernelGGL(k_gdn_wy_pack_qkv, dim3((uint32_t) n_v_heads, (uint32_t) n_chunks), dim3(128), 0, stream,
                               conv_out + t_off * conv_dim, g_in + t_off * n_v_heads, beta_in + t_off * n_v_heads,
                               K_bf16, Q_bf16, K_w_bf16, K_end_bf16, Q_dec_bf16, V_b_bf16,
                               G_cum_f32, Beta_f32, nt, n_k_heads, n_v_heads);

            // 2. WMMA Batched KK^T and QK^T across all (n_chunks * n_k_heads)!
            (void) rocblas_gemm_strided_batched_ex(
                kctx->blas, rocblas_operation_transpose, rocblas_operation_none,
                64, 64, 128, &one,
                K_bf16, rocblas_datatype_bf16_r, 128, 8192,
                K_bf16, rocblas_datatype_bf16_r, 128, 8192,
                &zero,
                KK_f32, rocblas_datatype_f32_r, 64, 4096,
                KK_f32, rocblas_datatype_f32_r, 64, 4096,
                (rocblas_int) (n_chunks * n_k_heads), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) rocblas_gemm_strided_batched_ex(
                kctx->blas, rocblas_operation_transpose, rocblas_operation_none,
                64, 64, 128, &one,
                K_bf16, rocblas_datatype_bf16_r, 128, 8192,
                Q_bf16, rocblas_datatype_bf16_r, 128, 8192,
                &zero,
                QK_f32, rocblas_datatype_f32_r, 64, 4096,
                QK_f32, rocblas_datatype_f32_r, 64, 4096,
                (rocblas_int) (n_chunks * n_k_heads), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

            // 3. 4-Warp Block-Recursive 16x16 WMMA Inversion (5 syncs instead of 126!)
            hipLaunchKernelGGL(k_gdn_wy_invert_and_mask, dim3((uint32_t) n_v_heads, (uint32_t) n_chunks), dim3(WAVE_SIZE, 4), 0, stream,
                               KK_f32, QK_f32, G_cum_f32, Beta_f32, T_inv_bf16, L_intra_bf16,
                               nt, n_k_heads, n_v_heads);

            // 4. WMMA Batched W = T_inv @ K_w (DIRECT BF16 output — ZERO f32->bf16 pass!) AND U = T_inv @ V_b!
            (void) rocblas_gemm_strided_batched_ex(
                kctx->blas, rocblas_operation_none, rocblas_operation_none,
                128, 64, 64, &one,
                K_w_bf16,   rocblas_datatype_bf16_r, 128, 8192,
                T_inv_bf16, rocblas_datatype_bf16_r, 64,  4096,
                &zero,
                W_bf16, rocblas_datatype_bf16_r, 128, 8192,
                W_bf16, rocblas_datatype_bf16_r, 128, 8192,
                (rocblas_int) (n_chunks * n_v_heads), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

            (void) rocblas_gemm_strided_batched_ex(
                kctx->blas, rocblas_operation_none, rocblas_operation_none,
                128, 64, 64, &one,
                V_b_bf16,   rocblas_datatype_bf16_r, 128, 8192,
                T_inv_bf16, rocblas_datatype_bf16_r, 64,  4096,
                &zero,
                U_f32, rocblas_datatype_f32_r, 128, 8192,
                U_f32, rocblas_datatype_f32_r, 128, 8192,
                (rocblas_int) (n_chunks * n_v_heads), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

            // 5. PERSISTENT SINGLE-KERNEL INLINE gfx1201 BF16-WMMA INTER-CHUNK STATE SCAN (NW=8, 1 block/head, uint4 Step D!)
            hipLaunchKernelGGL((k_gdn_wy_scan_wmma<8>), dim3((uint32_t) n_v_heads, 1u), dim3(WAVE_SIZE, 8), 0, stream,
                               W_bf16, Q_dec_bf16, K_end_bf16, U_f32, G_cum_f32,
                               V_new_bf16, O_inter_f32, ssm_state, nt, n_chunks, n_v_heads);

            // 6. ONE-LAUNCH Intra-Chunk Output WMMA across ALL (n_chunks * n_v_heads) blocks!
            (void) rocblas_gemm_strided_batched_ex(
                kctx->blas, rocblas_operation_none, rocblas_operation_none,
                128, 64, 64, &one,
                V_new_bf16, rocblas_datatype_bf16_r, 128, 8192,
                L_intra_bf16, rocblas_datatype_bf16_r, 64, 4096,
                &one,
                O_inter_f32, rocblas_datatype_f32_r, 128, 8192,
                O_inter_f32, rocblas_datatype_f32_r, 128, 8192,
                (rocblas_int) (n_chunks * n_v_heads), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

            hipLaunchKernelGGL(k_gdn_wy_scatter_out, dim3((uint32_t) n_v_heads, (uint32_t) nt), dim3(32), 0, stream,
                               O_inter_f32, out + t_off * n_v_heads * 128, nt, n_v_heads);
        }
        return;
    }

    dim3 grid((uint32_t) n_v_heads, (uint32_t) ((head_dim + 7) / 8));
    dim3 blk(WAVE_SIZE, 8);
    hipLaunchKernelGGL(k_gdn_step, grid, blk, 0, stream,
                       conv_out, g_in, beta_in, ssm_state, out,
                       n_tokens, n_k_heads, n_v_heads, head_dim, eps, ssm_state_hist, max_hist_steps);
}

void launch_gated_rmsnorm(const float * x, const float * w, const float * z, float * out,
                          int64_t n_tokens, int64_t n_heads, int64_t head_dim, float eps,
                          bool use_sigmoid_gate, hipStream_t stream,
                          int64_t z_stride, KernelContext * q8_kctx) {
    const int64_t zs = (z_stride > 0) ? z_stride : (n_heads * head_dim);
    if (q8_kctx != nullptr && head_dim == 128) {
        hipLaunchKernelGGL(k_gated_rmsnorm_q8_hd128, dim3((uint32_t) (n_tokens * n_heads)), dim3(WAVE_SIZE), 0, stream,
                           x, w, z, out, q8_kctx->q8_x_qs, q8_kctx->q8_x_d, n_heads, zs, eps, use_sigmoid_gate);
        return;
    }
    hipLaunchKernelGGL(k_gated_rmsnorm, dim3((uint32_t) (n_tokens * n_heads)), dim3(128), 0, stream,
                       x, w, z, out, n_heads, head_dim, zs, eps, use_sigmoid_gate);
}

void launch_hc_init(const float * embd, float * res_hc, int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    dim3 grid((uint32_t) ((d_model + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_init, grid, dim3(256), 0, stream, embd, res_hc, n_tokens, d_model, hc);
}

void launch_hc_norm(const float * res_hc, const float * w_norm, float * xn,
                    int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream) {
    dim3 grid((uint32_t) hc, (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_norm, grid, dim3(256), 0, stream, res_hc, w_norm, xn, d_model, hc, eps);
}

void launch_hc_split_silu(const float * lo_inj, float * lo, float * inject,
                          int64_t n_tokens, int64_t lr_dim, int hc, bool has_inject, hipStream_t stream,
                          float inj_ratio) {
    const int64_t tot = lr_dim + (has_inject ? hc : 0);
    dim3 grid((uint32_t) ((tot + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_split_silu, grid, dim3(256), 0, stream, lo_inj, lo, inject, n_tokens, lr_dim, hc, has_inject, inj_ratio);
}

void launch_hc_pre_mix(const float * xn, const float * gate, float * mixed,
                       int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    dim3 grid((uint32_t) ((d_model / 4 + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_pre_mix, grid, dim3(256), 0, stream, xn, gate, mixed, n_tokens, d_model, hc);
}

void launch_hc_combine(float * res_hc, const float * block_out, const float * inject,
                       int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    dim3 grid((uint32_t) ((d_model / 4 + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_combine, grid, dim3(256), 0, stream, res_hc, block_out, inject, n_tokens, d_model, hc);
}

bool launch_hc_mix_fast(KernelContext & kctx, const float * res_hc,
                        const DeviceTensor & w_norm, const DeviceTensor & w_down, const DeviceTensor & w_up,
                        bool has_inject, int64_t n_tokens, int64_t d_model, int hc, int64_t lr_dim, float eps,
                        float * d_hc_xn, float * d_hc_lo_inj, float * d_hc_lo, float * d_hc_inject,
                        float * d_hc_gate, float * out_mixed, hipStream_t stream,
                        bool norm_q8_ready, bool norm_bf16_ready, uint16_t * out_mixed_bf16,
                        const DeviceTensor * w_inject, float inj_scale) {
    const int64_t K_dn = w_down.ne[0], M_dn = w_down.ne[1];
    const int64_t K_up = w_up.ne[0],   M_up = w_up.ne[1];
    const bool sep_inject = (!has_inject && w_inject != nullptr && w_inject->ptr != nullptr);
    const float inj_ratio = (inj_scale > 0.0f && w_down.tensor_scale != 0.0f) ? (inj_scale / w_down.tensor_scale) : 1.0f;

    // 1. ULTRA-FUSED Decode & Spec-Verify HC Path (T=1..16, Q4_0_ROCMI4, Q8_0, Q6_0_ROCMFPX, & Q2_0_ROCME8 swiz):
    //    2-3 kernels when norm_q8_ready, uniform SK=7 for bit-exact T=1 vs T=2..16 parity!
    const bool dn_ok = (w_down.layout == WeightLayout::AMD_TILE16_SWIZ && !w_down.has_hadamard &&
                        (w_down.type == TensorType::Q4_0_ROCMI4 || w_down.type == TensorType::Q8_0 ||
                         w_down.type == TensorType::Q6_0_ROCMFPX || w_down.type == TensorType::Q2_0_ROCME8));
    const bool up_ok = (w_up.layout == WeightLayout::AMD_TILE16_SWIZ && !w_up.has_hadamard &&
                        (w_up.type == TensorType::Q4_0_ROCMI4 || w_up.type == TensorType::Q8_0 ||
                         w_up.type == TensorType::Q6_0_ROCMFPX || w_up.type == TensorType::Q2_0_ROCME8));
    if (n_tokens >= 1 && n_tokens <= 16 && dn_ok && up_ok &&
        (d_model % 32 == 0) && (lr_dim % 32 == 0) && (K_dn == hc * d_model) && (K_up == lr_dim) &&
        kctx.d_splitk_buf != nullptr) {
        const int SK = 7; // 17-20 tiles * 7 = 119-140 blocks saturating all 64 CUs!
        if ((size_t) n_tokens * (size_t) SK * (size_t) M_dn <= 16ull * 8192) {
            if (!norm_q8_ready) {
                hipLaunchKernelGGL(k_hc_norm_to_q8, dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(256), 0, stream,
                                   res_hc, (const float *) w_norm.ptr, d_hc_xn, kctx.q8_x_qs, kctx.q8_x_d, d_model, hc, eps);
            }
            if (sep_inject) {
                DeviceTensor wi = *w_inject;
                wi.tensor_scale /= (float) hc;
                launch_linear(kctx, wi, d_hc_xn, d_hc_inject, n_tokens, nullptr, stream, false, !wi.has_hadamard);
            }

            const uint32_t tiles_dn = (uint32_t) ((M_dn + 15) / 16);
            const float dn_e8_mul  = (w_down.type == TensorType::Q2_0_ROCME8) ? ROCME8_SCALE_SHIFT : 1.0f;
            const float sc_dn_eff  = w_down.tensor_scale * dn_e8_mul;
            const float sc_inj_eff = (inj_scale > 0.0f) ? (inj_scale * dn_e8_mul) : sc_dn_eff;
            const float sc_up_eff  = (w_up.type == TensorType::Q2_0_ROCME8)   ? (w_up.tensor_scale * ROCME8_SCALE_SHIFT) : w_up.tensor_scale;
            if (w_down.type == TensorType::Q2_0_ROCME8) {
                const uint32_t gz_dn = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
                if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_rocme8_swiz_splitk_tn<false>), dim3(tiles_dn, (uint32_t) SK, 1u),    dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, 1, SK);
                else               hipLaunchKernelGGL((k_gemv_rocme8_swiz_splitk_tn<true>),  dim3(tiles_dn, (uint32_t) SK, gz_dn), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
            } else if (n_tokens >= 2 && kctx.is_gfx12) {
                // 4-warp Zero-Sync-Loop INT8-WMMA Split-K w_down + 8-warp WMMA HC_up+Mix+Q8 (supports lr_dim=256 & 320, I4/Q8/FP6)!
                if (w_down.type == TensorType::Q8_0)              hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<1>), dim3(tiles_dn, (uint32_t) SK), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
                else if (w_down.type == TensorType::Q6_0_ROCMFPX) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<2>), dim3(tiles_dn, (uint32_t) SK), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
                else                                              hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<0>), dim3(tiles_dn, (uint32_t) SK), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
                if (hc == 4 && (lr_dim == 256 || lr_dim == 320) && w_up.type != TensorType::Q2_0_ROCME8) {
                    auto run_wmma_hc = [&](auto lr_tag) {
                        constexpr int LRD = decltype(lr_tag)::value;
                        if (w_up.type == TensorType::Q8_0)              hipLaunchKernelGGL((k_wmma_i8_hc_reduce_up_mix_q8_t16<1, LRD>), dim3((uint32_t) (d_model / 32)), dim3(32, 8), 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                        else if (w_up.type == TensorType::Q6_0_ROCMFPX) hipLaunchKernelGGL((k_wmma_i8_hc_reduce_up_mix_q8_t16<2, LRD>), dim3((uint32_t) (d_model / 32)), dim3(32, 8), 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                        else                                            hipLaunchKernelGGL((k_wmma_i8_hc_reduce_up_mix_q8_t16<0, LRD>), dim3((uint32_t) (d_model / 32)), dim3(32, 8), 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                    };
                    if (lr_dim == 256) run_wmma_hc(std::integral_constant<int, 256>{});
                    else               run_wmma_hc(std::integral_constant<int, 320>{});
                    return true;
                }
            } else if (w_down.type == TensorType::Q6_0_ROCMFPX) {
                const uint32_t gz_dn = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
                if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<false>), dim3(tiles_dn, (uint32_t) SK, 1u),    dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, 1, SK);
                else               hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<true>),  dim3(tiles_dn, (uint32_t) SK, gz_dn), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
            } else if (n_tokens >= 2) {
                const uint32_t gz_dn = (uint32_t) ((n_tokens + 3) / 4);
                if (w_down.type == TensorType::Q8_0) hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<true,  true>), dim3(tiles_dn, (uint32_t) SK, gz_dn), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
                else                                 hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<false, true>), dim3(tiles_dn, (uint32_t) SK, gz_dn), dim3(32, 4), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, n_tokens, SK);
            } else {
                if (w_down.type == TensorType::Q8_0) hipLaunchKernelGGL((k_gemv_swiz_splitk_t1_8w<true>),  dim3(tiles_dn, (uint32_t) SK), dim3(32, 8), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, SK);
                else                                 hipLaunchKernelGGL((k_gemv_swiz_splitk_t1_8w<false>), dim3(tiles_dn, (uint32_t) SK), dim3(32, 8), 0, stream, (const uint8_t *) w_down.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M_dn, K_dn, SK);
            }

            const uint32_t gz = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
            dim3 blk(32, 4);
            dim3 g_up((uint32_t) (d_model / 32), gz);
            const bool up_is_i4_q8 = (w_up.type == TensorType::Q4_0_ROCMI4 || w_up.type == TensorType::Q8_0);
            if (hc == 4 && lr_dim == 256 && up_is_i4_q8) {
                // HIGH-OCCUPANCY 16-warp (512-thread = 4 waves/SIMD32!) LDS-fused Reduce + SiLU + HC_up + Pre-Mix + Q8!
                dim3 blk16(32, 16);
                if (w_up.type == TensorType::Q8_0) {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_reduce_up_mix_q8_16w<true,  false>), g_up, blk16, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                    else               hipLaunchKernelGGL((k_hc_reduce_up_mix_q8_16w<true,  true>),  g_up, blk16, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                } else {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_reduce_up_mix_q8_16w<false, false>), g_up, blk16, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                    else               hipLaunchKernelGGL((k_hc_reduce_up_mix_q8_16w<false, true>),  g_up, blk16, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                }
            } else if (lr_dim <= 256 && up_is_i4_q8) {
                // Fused LDS-resident Reduce + SiLU + HC_up + Pre-Mix + Q8 (ZERO lo_qs DRAM, ZERO extra kernel!)
                if (w_up.type == TensorType::Q8_0) {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_reduce_up_mix_q8<true,  false>), g_up, blk, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, lr_dim, hc, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                    else               hipLaunchKernelGGL((k_hc_reduce_up_mix_q8<true,  true>),  g_up, blk, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, lr_dim, hc, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                } else {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_reduce_up_mix_q8<false, false>), g_up, blk, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, lr_dim, hc, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                    else               hipLaunchKernelGGL((k_hc_reduce_up_mix_q8<false, true>),  g_up, blk, 0, stream, kctx.d_splitk_buf, (const uint8_t *) w_up.ptr, d_hc_xn, d_hc_inject, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, lr_dim, hc, has_inject, n_tokens, SK, sc_dn_eff, sc_up_eff, sc_inj_eff);
                }
            } else {
                int32_t * lo_qs = kctx.q8_x_qs + 65536;
                float *   lo_d  = kctx.q8_x_d  + 8192;
                hipLaunchKernelGGL(k_hc_reduce_split_silu_q8, dim3((uint32_t) n_tokens), dim3(32, 8), 0, stream,
                                   kctx.d_splitk_buf, lo_qs, lo_d, d_hc_inject, lr_dim, hc, has_inject, SK, sc_dn_eff, sc_inj_eff);
                if (w_up.type == TensorType::Q2_0_ROCME8) {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_up_pre_mix_rocme8_q8<false>), g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                    else               hipLaunchKernelGGL((k_hc_up_pre_mix_rocme8_q8<true>),  g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                } else if (w_up.type == TensorType::Q6_0_ROCMFPX) {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_up_pre_mix_rocmfp6_q8<false>), g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                    else               hipLaunchKernelGGL((k_hc_up_pre_mix_rocmfp6_q8<true>),  g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                } else if (w_up.type == TensorType::Q8_0) {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_up_pre_mix_q8<true,  false>), g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                    else               hipLaunchKernelGGL((k_hc_up_pre_mix_q8<true,  true>),  g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                } else {
                    if (n_tokens == 1) hipLaunchKernelGGL((k_hc_up_pre_mix_q8<false, false>), g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                    else               hipLaunchKernelGGL((k_hc_up_pre_mix_q8<false, true>),  g_up, blk, 0, stream, (const uint8_t *) w_up.ptr, lo_qs, lo_d, d_hc_xn, out_mixed, kctx.q8_x_qs, kctx.q8_x_d, d_model, K_up, hc, n_tokens, sc_up_eff);
                }
            }
            return true;
        }
    }

    // 2. Prefill BF16-fused HC path (eliminates f32->bf16 passes + halves xn & gate DRAM = saves 18+ GB!)
    if (n_tokens >= 32 && !w_down.has_hadamard && !w_up.has_hadamard &&
        (!sep_inject || !w_inject->has_hadamard) &&
        (size_t) M_dn * (size_t) K_dn <= kctx.bf16_weight_elems &&
        (size_t) M_up * (size_t) K_up <= kctx.bf16_weight_elems) {
        uint16_t * xn_bf16   = (uint16_t *) d_hc_xn;
        uint16_t * lo_bf16   = (uint16_t *) d_hc_lo;
        uint16_t * gate_bf16 = (uint16_t *) d_hc_gate;

        if (!norm_bf16_ready) {
            hipLaunchKernelGGL(k_hc_norm_bf16, dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(256), 0, stream,
                               res_hc, (const float *) w_norm.ptr, xn_bf16, d_model, hc, eps);
        }

        const float sc_dn = w_down.tensor_scale, sc_up = w_up.tensor_scale, zero = 0.0f;
        (void) rocblas_set_stream(kctx.blas, stream);
        if (sep_inject) {
            const int64_t M_inj = w_inject->ne[1], K_inj = w_inject->ne[0];
            const float sc_inj = w_inject->tensor_scale / (float) hc;
            const void * wi_bf16 = (w_inject->type == TensorType::BF16 && w_inject->layout == WeightLayout::GGUF_ROW_MAJOR)
                                   ? w_inject->ptr : (void *) kctx.bf16_weight_buf;
            if (wi_bf16 == kctx.bf16_weight_buf) {
                launch_dequant_to_bf16(w_inject->ptr, kctx.bf16_weight_buf, w_inject->type, w_inject->layout, M_inj, K_inj, stream);
            }
            (void) rocblas_gemm_ex(
                kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
                (rocblas_int) M_inj, (rocblas_int) n_tokens, (rocblas_int) K_inj, &sc_inj,
                wi_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_inj,
                xn_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_inj, &zero,
                d_hc_inject, rocblas_datatype_f32_r, (rocblas_int) M_inj,
                d_hc_inject, rocblas_datatype_f32_r, (rocblas_int) M_inj,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }

        const void * wd_bf16 = (w_down.type == TensorType::BF16 && w_down.layout == WeightLayout::GGUF_ROW_MAJOR)
                               ? w_down.ptr : (void *) kctx.bf16_weight_buf;
        if (wd_bf16 == kctx.bf16_weight_buf) {
            launch_dequant_to_bf16(w_down.ptr, kctx.bf16_weight_buf, w_down.type, w_down.layout, M_dn, K_dn, stream);
        }
        (void) rocblas_gemm_ex(
            kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
            (rocblas_int) M_dn, (rocblas_int) n_tokens, (rocblas_int) K_dn, &sc_dn,
            wd_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_dn,
            xn_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_dn, &zero,
            d_hc_lo_inj, rocblas_datatype_f32_r, (rocblas_int) M_dn,
            d_hc_lo_inj, rocblas_datatype_f32_r, (rocblas_int) M_dn,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

        const int64_t tot = lr_dim + (has_inject ? hc : 0);
        hipLaunchKernelGGL(k_hc_split_silu_bf16, dim3((uint32_t) ((tot + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                           d_hc_lo_inj, lo_bf16, d_hc_inject, n_tokens, lr_dim, hc, has_inject, inj_ratio);

        const void * wu_bf16 = (w_up.type == TensorType::BF16 && w_up.layout == WeightLayout::GGUF_ROW_MAJOR)
                               ? w_up.ptr : (void *) kctx.bf16_weight_buf;
        if (wu_bf16 == kctx.bf16_weight_buf) {
            launch_dequant_to_bf16(w_up.ptr, kctx.bf16_weight_buf, w_up.type, w_up.layout, M_up, K_up, stream);
        }
        if (kctx.is_gfx12 && hc == 4 && (d_model % 32 == 0) && (lr_dim % 64 == 0)) {
            dim3 grid((uint32_t) (d_model / 32), (uint32_t) ((n_tokens + 63) / 64));
            dim3 blk(WAVE_SIZE, 4);
            hipLaunchKernelGGL(k_hc_up_pre_mix_wmma_bf16, grid, blk, 0, stream,
                               (const uint16_t *) wu_bf16, lo_bf16, xn_bf16, out_mixed, out_mixed_bf16,
                               n_tokens, d_model, lr_dim, sc_up);
        } else {
            (void) rocblas_gemm_ex(
                kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
                (rocblas_int) M_up, (rocblas_int) n_tokens, (rocblas_int) K_up, &sc_up,
                wu_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_up,
                lo_bf16, rocblas_datatype_bf16_r, (rocblas_int) K_up, &zero,
                gate_bf16, rocblas_datatype_bf16_r, (rocblas_int) M_up,
                gate_bf16, rocblas_datatype_bf16_r, (rocblas_int) M_up,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

            hipLaunchKernelGGL(k_hc_pre_mix_bf16, dim3((uint32_t) ((d_model / 4 + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                               xn_bf16, gate_bf16, out_mixed, out_mixed_bf16, n_tokens, d_model, hc);
        }
        return false;
    }

    if (!norm_q8_ready) {
        launch_hc_norm(res_hc, (const float *) w_norm.ptr, d_hc_xn, n_tokens, d_model, hc, eps, stream);
    }
    const bool dn_reuse = norm_q8_ready && !w_down.has_hadamard;
    launch_linear(kctx, w_down, d_hc_xn, d_hc_lo_inj, n_tokens, nullptr, stream, false, dn_reuse);
    if (sep_inject) {
        DeviceTensor wi = *w_inject;
        wi.tensor_scale /= (float) hc;
        const bool inj_reuse = (n_tokens <= 16 && !w_down.has_hadamard && !wi.has_hadamard &&
                                w_down.type != TensorType::F32 && w_down.type != TensorType::F16 &&
                                w_down.type != TensorType::BF16);
        launch_linear(kctx, wi, d_hc_xn, d_hc_inject, n_tokens, nullptr, stream, false, inj_reuse);
    }
    launch_hc_split_silu(d_hc_lo_inj, d_hc_lo, d_hc_inject, n_tokens, lr_dim, hc, has_inject, stream, inj_ratio);
    launch_linear(kctx, w_up, d_hc_lo, d_hc_gate, n_tokens, nullptr, stream);
    launch_hc_pre_mix(d_hc_xn, d_hc_gate, out_mixed, n_tokens, d_model, hc, stream);
    if (out_mixed_bf16) {
        launch_f32_to_bf16(out_mixed, out_mixed_bf16, n_tokens * d_model, stream);
    }
    return false;
}

bool launch_hc_combine_norm_q8(KernelContext & kctx, float * res_hc, const float * block_out,
                               const float * inject, const float * w_next_norm, float * next_xn,
                               int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream) {
    if (n_tokens < 1 || n_tokens > 16 || (d_model % 32 != 0) || !w_next_norm || !next_xn) return false;
    hipLaunchKernelGGL((k_hc_combine_norm_q8<false>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(512), 0, stream,
                       res_hc, block_out, inject, w_next_norm, next_xn, kctx.q8_x_qs, kctx.q8_x_d,
                       d_model, hc, eps, 1.0f);
    return true;
}

bool launch_hc_combine_norm_bf16(float * res_hc, const float * block_out,
                                 const float * inject, const float * w_next_norm, uint16_t * next_xn_bf16,
                                 int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream,
                                 const uint16_t * block_out_bf16) {
    if (n_tokens < 32 || (d_model % 4 != 0) || !w_next_norm || !next_xn_bf16) return false;
    if (block_out_bf16) {
        hipLaunchKernelGGL((k_hc_combine_norm_bf16<true, true>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(256), 0, stream,
                           res_hc, (const void *) block_out_bf16, inject, w_next_norm, next_xn_bf16, d_model, hc, eps);
    } else {
        hipLaunchKernelGGL((k_hc_combine_norm_bf16<false, true>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(256), 0, stream,
                           res_hc, (const void *) block_out, inject, w_next_norm, next_xn_bf16, d_model, hc, eps);
    }
    return true;
}

void launch_hc_combine_bf16_in(float * res_hc, const uint16_t * block_out_bf16, const float * inject,
                               int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    hipLaunchKernelGGL((k_hc_combine_norm_bf16<true, false>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(256), 0, stream,
                       res_hc, (const void *) block_out_bf16, inject, nullptr, nullptr, d_model, hc, 0.0f);
}

bool launch_p2p_hc_combine_norm_q8(KernelContext & kctx,
                                   const float * self_buf, const float * peer_buf,
                                   uint32_t * self_sig, uint32_t * peer_sig,
                                   const uint32_t * d_epoch, int slot, int rank,
                                   float * res_hc, const float * inject,
                                   const float * w_next_norm, float * next_xn,
                                   int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream) {
    if (n_tokens < 1 || n_tokens > 16 || (d_model % 32 != 0) || !self_buf || !peer_buf || !self_sig || !peer_sig || !d_epoch) {
        return false;
    }
    if (w_next_norm && next_xn) {
        hipLaunchKernelGGL((k_p2p_hc_combine_norm_q8<true>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(512), 0, stream,
                           self_buf, peer_buf, self_sig, peer_sig, d_epoch, slot, rank,
                           res_hc, inject, w_next_norm, next_xn, kctx.q8_x_qs, kctx.q8_x_d, d_model, hc, eps);
        return true;
    }
    hipLaunchKernelGGL((k_p2p_hc_combine_norm_q8<false>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(512), 0, stream,
                       self_buf, peer_buf, self_sig, peer_sig, d_epoch, slot, rank,
                       res_hc, inject, nullptr, nullptr, nullptr, nullptr, d_model, hc, eps);
    return false;
}

bool launch_linear_splitk_hc_combine(KernelContext & kctx, const DeviceTensor & W,
                                     const float * X_f32, float * res_hc, const float * inject,
                                     int64_t d_model, int hc, bool reuse_q8, hipStream_t stream,
                                     const float * w_next_norm, float * next_xn, float eps, int64_t n_tokens,
                                     const int8_t * hadamard_signs) {
    const int64_t K = W.ne[0], M = W.ne[1];
    constexpr int SK = 4;
    const bool type_ok = (W.type == TensorType::Q4_0_ROCMI4 || W.type == TensorType::Q8_0 ||
                          W.type == TensorType::Q6_0_ROCMFPX || W.type == TensorType::Q2_0_ROCME8 ||
                          (W.type == TensorType::Q6_K && n_tokens == 1 && (K % 256 == 0) && (K >= 1024)));
    if (n_tokens < 1 || n_tokens > 16 ||
        (n_tokens >= 2 && !kctx.is_gfx12 && W.type != TensorType::Q2_0_ROCME8 && W.type != TensorType::Q6_0_ROCMFPX) ||
        M != d_model || (K % 32 != 0) || (d_model % 32 != 0) ||
        (size_t) n_tokens * (size_t) SK * (size_t) d_model > 16ull * 8192 ||
        W.tier != MemoryTier::VRAM || W.layout != WeightLayout::AMD_TILE16_SWIZ ||
        (W.has_hadamard && (K % 256 != 0)) || !type_ok ||
        kctx.d_splitk_buf == nullptr || (n_tokens > 1 && (!w_next_norm || !next_xn))) {
        return false;
    }
    if (W.has_hadamard) {
        const int8_t * signs_eff = W.hadamard_signs_dev ? W.hadamard_signs_dev : hadamard_signs;
        hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (K / 256), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                           X_f32, signs_eff, kctx.q8_x_qs, kctx.q8_x_d, n_tokens, K);
    } else if (!reuse_q8) {
        const int64_t nblk = (n_tokens * K) / 32;
        hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }
    const uint32_t tiles_m = (uint32_t) ((M + 15) / 16);
    const float sc_eff = (W.type == TensorType::Q2_0_ROCME8) ? (W.tensor_scale * ROCME8_SCALE_SHIFT) : W.tensor_scale;
    if (W.type == TensorType::Q2_0_ROCME8) {
        const uint32_t gz = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
        if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_rocme8_swiz_splitk_tn<false>), dim3(tiles_m, SK, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, SK);
        else               hipLaunchKernelGGL((k_gemv_rocme8_swiz_splitk_tn<true>),  dim3(tiles_m, SK, gz), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
    } else if (W.type == TensorType::Q6_K) {
        if (n_tokens >= 2) {
            hipLaunchKernelGGL(k_wmma_i8_gemm_q6k_swiz_splitk_t16, dim3(tiles_m, SK), dim3(32, 4), 0, stream,
                               (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
        } else {
            hipLaunchKernelGGL(k_gemv_q6k_swiz_splitk_t1, dim3(tiles_m, SK), dim3(32, 4), 0, stream,
                               (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, SK);
        }
    } else if (n_tokens >= 2 && kctx.is_gfx12) {
        if (W.type == TensorType::Q8_0)              hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<1>), dim3(tiles_m, SK), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
        else if (W.type == TensorType::Q6_0_ROCMFPX) hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<2>), dim3(tiles_m, SK), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
        else                                         hipLaunchKernelGGL((k_wmma_i8_gemm_swiz_splitk_t16<0>), dim3(tiles_m, SK), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
    } else if (W.type == TensorType::Q6_0_ROCMFPX) {
        const uint32_t gz = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
        if (n_tokens == 1) hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<false>), dim3(tiles_m, SK, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, SK);
        else               hipLaunchKernelGGL((k_gemv_rocmfp6_swiz_splitk_tn<true>),  dim3(tiles_m, SK, gz), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, n_tokens, SK);
    } else if (W.type == TensorType::Q8_0) {
        hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<true,  false>), dim3(tiles_m, SK, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, SK);
    } else {
        hipLaunchKernelGGL((k_gemv_swiz_splitk_tn<false, false>), dim3(tiles_m, SK, 1u), dim3(32, 4), 0, stream, (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, M, K, 1, SK);
    }
    if (w_next_norm && next_xn) {
        hipLaunchKernelGGL((k_hc_combine_norm_q8<true>), dim3((uint32_t) hc, (uint32_t) n_tokens), dim3(512), 0, stream,
                           res_hc, kctx.d_splitk_buf, inject, w_next_norm, next_xn, kctx.q8_x_qs, kctx.q8_x_d,
                           d_model, hc, eps, sc_eff);
    } else {
        hipLaunchKernelGGL(k_hc_combine_sk4, dim3((uint32_t) ((d_model / 4 + 255) / 256)), dim3(256), 0, stream,
                           res_hc, kctx.d_splitk_buf, inject, d_model, hc, sc_eff);
    }
    return true;
}

void launch_shexp_fast(KernelContext & kctx,
                       const DeviceTensor & W_gate, const DeviceTensor & W_up, const DeviceTensor & W_down,
                       const float * w_router_shexp, const float * X_norm,
                       float * scratch_a, float * scratch_b, float * scratch_out,
                       float * dst_proj_out, int64_t n_tokens,
                       const int8_t * signs_in, const int8_t * signs_down,
                       bool add_to_dst, bool reuse_q8, hipStream_t stream,
                       float swiglu_limit) {
    const int64_t d_model = W_gate.ne[0];
    const int64_t d_ff    = W_gate.ne[1];
    const int kind = (W_gate.type == TensorType::Q4_0_ROCMI4) ? 0 :
                     (W_gate.type == TensorType::Q6_K)        ? 1 :
                     (W_gate.type == TensorType::Q4_T_ROCMFPX) ? 2 :
                     (W_gate.type == TensorType::Q2_0_ROCME8) ? 3 : -1;
    const bool had_in_ok = (!W_gate.has_hadamard && !W_up.has_hadamard) ||
                           (W_gate.has_hadamard && W_up.has_hadamard && (d_model % 256 == 0));
    const bool had_dn_ok = (!W_down.has_hadamard) || (d_ff % 256 == 0);
    const bool swiz_ok =
        (swiglu_limit <= 0.0f) &&
        (n_tokens >= 1 && n_tokens <= 16) && (kind >= 0) &&
        (W_gate.tier == MemoryTier::VRAM && W_up.tier == MemoryTier::VRAM && W_down.tier == MemoryTier::VRAM) &&
        (W_gate.layout == WeightLayout::AMD_TILE16_SWIZ && W_up.layout == WeightLayout::AMD_TILE16_SWIZ && W_down.layout == WeightLayout::AMD_TILE16_SWIZ) &&
        (W_gate.type == W_up.type && W_gate.type == W_down.type) &&
        (kind == 0 || kind == 3 || ((d_model % 256 == 0) && (d_ff % 256 == 0))) &&
        had_in_ok && had_dn_ok &&
        (d_ff % 32 == 0) && (d_model % 4 == 0) &&
        kctx.d_splitk_buf != nullptr && kctx.moe_inter_up != nullptr && kctx.moe_inter_out != nullptr;

    if (swiz_ok) {
        const int SK = (kind == 0) ? ((n_tokens == 1) ? 8 : (n_tokens <= 4 ? 4 : 2))
                     : (kind == 3) ? ((n_tokens <= 8) ? 4 : 2)
                                   : ((n_tokens == 1 && d_model >= 2048) ? 4 : ((n_tokens <= 8 && d_model >= 1024) ? 2 : 1));
        if ((size_t) 2 * (size_t) n_tokens * (size_t) SK * (size_t) d_ff <= 16ull * 8192) {
            if (!reuse_q8) {
                if (W_gate.has_hadamard) {
                    const int8_t * s_in_eff = W_gate.hadamard_signs_dev ? W_gate.hadamard_signs_dev : signs_in;
                    hipLaunchKernelGGL(k_fwht256_to_q8, dim3((uint32_t) (d_model / 256), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                                       X_norm, s_in_eff, kctx.q8_x_qs, kctx.q8_x_d, n_tokens, d_model);
                } else {
                    const int64_t nblk = (n_tokens * d_model) / 32;
                    hipLaunchKernelGGL(k_quantize_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                                       X_norm, kctx.q8_x_qs, kctx.q8_x_d, nblk);
                }
            }
            const uint32_t tiles_ff = (uint32_t) ((d_ff + 15) / 16);
            const uint32_t gz = (n_tokens == 1) ? 1u : (uint32_t) ((n_tokens + 3) / 4);
            dim3 g_gu(tiles_ff, (uint32_t) SK, gz);
            dim3 blk(32, 4);
            if (kind == 0) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_gate_up_sk<0, false>), g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
                else               hipLaunchKernelGGL((k_shexp_gate_up_sk<0, true>),  g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
            } else if (kind == 1) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_gate_up_sk<1, false>), g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
                else               hipLaunchKernelGGL((k_shexp_gate_up_sk<1, true>),  g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
            } else if (kind == 2) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_gate_up_sk<2, false>), g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
                else               hipLaunchKernelGGL((k_shexp_gate_up_sk<2, true>),  g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
            } else {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_gate_up_sk<3, false>), g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
                else               hipLaunchKernelGGL((k_shexp_gate_up_sk<3, true>),  g_gu, blk, 0, stream, (const uint8_t *) W_gate.ptr, (const uint8_t *) W_up.ptr, kctx.q8_x_qs, kctx.q8_x_d, kctx.d_splitk_buf, d_ff, d_model, n_tokens, SK);
            }
            int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
            float *   h_d  = kctx.moe_inter_out + 64;
            float *   g_sc = kctx.moe_inter_out;
            const float sc_g = (kind == 3) ? (W_gate.tensor_scale * ROCME8_SCALE_SHIFT) : W_gate.tensor_scale;
            const float sc_u = (kind == 3) ? (W_up.tensor_scale   * ROCME8_SCALE_SHIFT) : W_up.tensor_scale;
            const float sc_d = (kind == 3) ? (W_down.tensor_scale * ROCME8_SCALE_SHIFT) : W_down.tensor_scale;
            if (W_down.has_hadamard) {
                const int8_t * s_dn_eff = W_down.hadamard_signs_dev ? W_down.hadamard_signs_dev : signs_down;
                hipLaunchKernelGGL(k_shexp_reduce_silu_fwht_q8, dim3((uint32_t) (d_ff / 256 + 1), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                                   kctx.d_splitk_buf, X_norm, w_router_shexp, s_dn_eff, h_qs, h_d, g_sc,
                                   d_ff, d_model, n_tokens, SK, sc_g, sc_u);
            } else {
                hipLaunchKernelGGL(k_shexp_reduce_silu_q8, dim3((uint32_t) (d_ff / 32 + 1), (uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                                   kctx.d_splitk_buf, X_norm, w_router_shexp, h_qs, h_d, g_sc,
                                   d_ff, d_model, n_tokens, SK, sc_g, sc_u);
            }

            const uint32_t tiles_m = (uint32_t) ((W_down.ne[1] + 15) / 16);
            dim3 g_dn(tiles_m, gz);
            float * out_dst = add_to_dst ? dst_proj_out : scratch_out;
            if (kind == 0) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_down_add<0, false>), g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
                else               hipLaunchKernelGGL((k_shexp_down_add<0, true>),  g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
            } else if (kind == 1) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_down_add<1, false>), g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
                else               hipLaunchKernelGGL((k_shexp_down_add<1, true>),  g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
            } else if (kind == 2) {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_down_add<2, false>), g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
                else               hipLaunchKernelGGL((k_shexp_down_add<2, true>),  g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
            } else {
                if (n_tokens == 1) hipLaunchKernelGGL((k_shexp_down_add<3, false>), g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
                else               hipLaunchKernelGGL((k_shexp_down_add<3, true>),  g_dn, blk, 0, stream, (const uint8_t *) W_down.ptr, h_qs, h_d, g_sc, out_dst, W_down.ne[1], d_ff, n_tokens, sc_d, add_to_dst);
            }
            return;
        }
    }

    // FAST PATH 2: Mega-Fused Prefill Shared Expert (T >= 17) — ONE Gate+Up GEMM, ZERO scratch_out, ZERO gate_add!
    const bool prefill_fuse_ok =
        (swiglu_limit <= 0.0f) &&
        (n_tokens >= 17) && (d_model % 4 == 0) &&
        (W_gate.tier == MemoryTier::VRAM && W_up.tier == MemoryTier::VRAM && W_down.tier == MemoryTier::VRAM) &&
        (W_gate.has_hadamard == W_up.has_hadamard) &&
        (!W_gate.has_hadamard || (d_model % 256 == 0)) &&
        (!W_down.has_hadamard || (d_ff % 256 == 0)) &&
        ((size_t) 2 * (size_t) d_ff * (size_t) d_model <= kctx.bf16_weight_elems) &&
        ((size_t) W_down.ne[1] * (size_t) d_ff <= kctx.bf16_weight_elems) &&
        ((size_t) n_tokens * (size_t) d_model <= kctx.bf16_act_elems) &&
        ((size_t) n_tokens * (size_t) (2 * d_ff) <= kctx.fwht_elems);

    if (prefill_fuse_ok) {
        // 1. Convert X_norm -> BF16 ONCE (with optional Hadamard-256)
        const float * x_in = X_norm;
        if (W_gate.has_hadamard) {
            const int8_t * s_in_eff = W_gate.hadamard_signs_dev ? W_gate.hadamard_signs_dev : signs_in;
            launch_fwht256_f32(X_norm, s_in_eff, kctx.fwht_buf, n_tokens, d_model, stream);
            x_in = kctx.fwht_buf;
        }
        launch_f32_to_bf16(x_in, kctx.bf16_act_buf, n_tokens * d_model, stream);

        // 2. Dequant W_gate + W_up contiguously -> ONE fused BF16 WMMA GEMM (M = 2 * d_ff)!
        const size_t w_elems = (size_t) d_ff * (size_t) d_model;
        launch_dequant_to_bf16(W_gate.ptr, kctx.bf16_weight_buf,           W_gate.type, W_gate.layout, d_ff, d_model, stream);
        launch_dequant_to_bf16(W_up.ptr,   kctx.bf16_weight_buf + w_elems, W_up.type,   W_up.layout,   d_ff, d_model, stream);
        const float one = 1.0f, zero = 0.0f;
        (void) rocblas_set_stream(kctx.blas, stream);
        (void) rocblas_gemm_ex(
            kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
            (rocblas_int) (2 * d_ff), (rocblas_int) n_tokens, (rocblas_int) d_model, &one,
            kctx.bf16_weight_buf, rocblas_datatype_bf16_r, (rocblas_int) d_model,
            kctx.bf16_act_buf,    rocblas_datatype_bf16_r, (rocblas_int) d_model, &zero,
            kctx.fwht_buf, rocblas_datatype_f32_r, (rocblas_int) (2 * d_ff),
            kctx.fwht_buf, rocblas_datatype_f32_r, (rocblas_int) (2 * d_ff),
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

        // 3. Fused SiLU(gate) * up * sigmoid(X @ w_g) directly to BF16 (or F32 -> FWHT -> BF16)!
        const float * wg_eff = add_to_dst ? w_router_shexp : nullptr;
        if (!W_down.has_hadamard) {
            hipLaunchKernelGGL((k_shexp_silu_gate_prefill<true>), dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                               kctx.fwht_buf, X_norm, wg_eff, (void *) kctx.bf16_act_buf,
                               n_tokens, d_ff, d_model, W_gate.tensor_scale, W_up.tensor_scale);
        } else {
            hipLaunchKernelGGL((k_shexp_silu_gate_prefill<false>), dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                               kctx.fwht_buf, X_norm, wg_eff, (void *) scratch_a,
                               n_tokens, d_ff, d_model, W_gate.tensor_scale, W_up.tensor_scale);
            const int8_t * s_dn_eff = W_down.hadamard_signs_dev ? W_down.hadamard_signs_dev : signs_down;
            launch_fwht256_f32(scratch_a, s_dn_eff, kctx.fwht_buf, n_tokens, d_ff, stream);
            launch_f32_to_bf16(kctx.fwht_buf, kctx.bf16_act_buf, n_tokens * d_ff, stream);
        }

        // 4. Down GEMM accumulating DIRECTLY into dst_proj_out (beta=1.0 -> ZERO scratch_out, ZERO gate_add!)
        launch_dequant_to_bf16(W_down.ptr, kctx.bf16_weight_buf, W_down.type, W_down.layout, W_down.ne[1], d_ff, stream);
        const float alpha_dn = W_down.tensor_scale;
        const float beta_dn  = add_to_dst ? 1.0f : 0.0f;
        float * out_dst      = add_to_dst ? dst_proj_out : scratch_out;
        (void) rocblas_gemm_ex(
            kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
            (rocblas_int) W_down.ne[1], (rocblas_int) n_tokens, (rocblas_int) d_ff, &alpha_dn,
            kctx.bf16_weight_buf, rocblas_datatype_bf16_r, (rocblas_int) d_ff,
            kctx.bf16_act_buf,    rocblas_datatype_bf16_r, (rocblas_int) d_ff, &beta_dn,
            out_dst, rocblas_datatype_f32_r, (rocblas_int) W_down.ne[1],
            out_dst, rocblas_datatype_f32_r, (rocblas_int) W_down.ne[1],
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        return;
    }

    // Fallback (Prefill T >= 17, swiglu_limit > 0, or unsupported types)
    if (swiglu_limit > 0.0f) {
        launch_linear(kctx, W_gate, X_norm, scratch_a, n_tokens, signs_in, stream, false, false);
        launch_linear(kctx, W_up,   X_norm, scratch_b, n_tokens, signs_in, stream, false, false);
        launch_swiglu_clamped_f32(scratch_a, scratch_b, scratch_a, n_tokens * d_ff, swiglu_limit, stream);
    } else {
        launch_fused_gate_up_silu(kctx, W_gate, W_up, X_norm, scratch_a, scratch_b, n_tokens, signs_in, stream);
    }
    launch_linear(kctx, W_down, scratch_a, scratch_out, n_tokens, signs_down, stream);
    if (add_to_dst) {
        if (w_router_shexp) {
            launch_shexp_gate_add(X_norm, w_router_shexp, scratch_out, dst_proj_out, n_tokens, d_model, stream);
        } else {
            launch_add_f32(dst_proj_out, scratch_out, dst_proj_out, n_tokens * W_down.ne[1], stream);
        }
    }
}

void launch_split_qkv_gate(const float * qkvz, float * qkv, float * z,
                           int64_t n_tokens, int64_t qkv_dim, int64_t z_dim, hipStream_t stream) {
    const int64_t tot = qkv_dim + z_dim;
    dim3 grid((uint32_t) ((tot + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_split_qkv_gate, grid, dim3(256), 0, stream, qkvz, qkv, z, n_tokens, qkv_dim, z_dim);
}

void launch_split_ba(const float * ba, float * beta, float * alpha,
                     int64_t n_tokens, int64_t n_heads, hipStream_t stream) {
    dim3 grid((uint32_t) ((n_heads + 63) / 64), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_split_ba, grid, dim3(64), 0, stream, ba, beta, alpha, n_tokens, n_heads);
}

void launch_shexp_gate_add(const float * x_norm, const float * w_gate_shexp,
                           const float * shexp_out, float * dst,
                           int64_t n_tokens, int64_t d_model, hipStream_t stream) {
    hipLaunchKernelGGL(k_shexp_gate_add, dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                       x_norm, w_gate_shexp, shexp_out, dst, n_tokens, d_model);
}

void launch_ple_gate_value(const float * key_n, const float * query_n, const float * value,
                           float * gated_out, int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    dim3 grid((uint32_t) hc, (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_ple_gate_value, grid, dim3(256), 0, stream, key_n, query_n, value, gated_out, d_model, hc);
}

void launch_ple_conv_silu_add(const float * norm_gated, const float * gated,
                              const void * conv_w, TensorType conv_w_type,
                              float * conv_state, float * res_hc,
                              int64_t n_tokens, int64_t hc_dim, int kern, int dil, hipStream_t stream,
                              float * conv_state_hist, int max_hist_steps) {
    const int is_f16 = (conv_w_type == TensorType::F16) ? 1 : 0;
    hipLaunchKernelGGL(k_ple_conv_silu_add, dim3((uint32_t) ((hc_dim + 255) / 256)), dim3(256), 0, stream,
                       norm_gated, gated, conv_w, is_f16, conv_state, res_hc, n_tokens, hc_dim, kern, dil,
                       conv_state_hist, max_hist_steps);
}

void launch_mtp_eh_concat(const float * e_norm, const float * h_norm, float * eh_out,
                          int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    dim3 grid((uint32_t) ((d_model + 255) / 256), (uint32_t) hc, (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_mtp_eh_concat, grid, dim3(256), 0, stream, e_norm, h_norm, eh_out, n_tokens, d_model, hc);
}

void launch_quant_bf16_to_rocmi4_swiz(const uint16_t * src_bf16, uint8_t * dst_swiz,
                                      int64_t n_rows, int64_t n_cols, hipStream_t stream) {
    dim3 grid((uint32_t) (n_cols / 32), (uint32_t) ((n_rows + 15) / 16));
    hipLaunchKernelGGL(k_quant_bf16_to_rocmi4_swiz, grid, dim3(16), 0, stream, src_bf16, dst_swiz, n_rows, n_cols);
}

void launch_argmax_f32(const float * logits, int32_t * out_ids, float * out_vals,
                       int64_t n_tokens, int64_t vocab_size, hipStream_t stream,
                       KernelContext * kctx) {
    if (n_tokens == 1 && vocab_size >= 16384 && kctx != nullptr && kctx->d_splitk_buf != nullptr) {
        constexpr int NB = 64;
        float *   pv = kctx->d_splitk_buf;
        int32_t * pi = (int32_t *) (kctx->d_splitk_buf + 256);
        hipLaunchKernelGGL(k_argmax_f32_part,  dim3(NB), dim3(256), 0, stream, logits, pv, pi, vocab_size);
        hipLaunchKernelGGL(k_argmax_f32_final, dim3(1),  dim3(WAVE_SIZE), 0, stream, pv, pi, out_ids, out_vals, NB);
        return;
    }
    hipLaunchKernelGGL(k_argmax_f32, dim3((uint32_t) n_tokens), dim3(256), 0, stream, logits, out_ids, out_vals, vocab_size);
}

void launch_top2_f32(const float * logits, int32_t * out_ids2, float * out_vals2,
                     int64_t n_tokens, int64_t vocab_size, hipStream_t stream,
                     KernelContext * kctx) {
    if (n_tokens == 1 && vocab_size >= 16384 && kctx != nullptr && kctx->d_splitk_buf != nullptr) {
        constexpr int NB = 64;
        float *   pv1 = kctx->d_splitk_buf;
        int32_t * pi1 = (int32_t *) (kctx->d_splitk_buf + 256);
        float *   pv2 = kctx->d_splitk_buf + 512;
        int32_t * pi2 = (int32_t *) (kctx->d_splitk_buf + 768);
        hipLaunchKernelGGL(k_top2_f32_part,  dim3(NB), dim3(256), 0, stream, logits, pv1, pi1, pv2, pi2, vocab_size);
        hipLaunchKernelGGL(k_top2_f32_final, dim3(1),  dim3(WAVE_SIZE), 0, stream, pv1, pi1, pv2, pi2, out_ids2, out_vals2, NB);
        return;
    }
    hipLaunchKernelGGL(k_top2_f32, dim3((uint32_t) n_tokens), dim3(256), 0, stream, logits, out_ids2, out_vals2, vocab_size);
}

static __global__ void k_nll_from_logits_f32(const float * __restrict__ logits,
                                             const int32_t * __restrict__ targets,
                                             float * __restrict__ out_nll,
                                             int64_t n_tokens, int64_t vocab_size) {
    const int64_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const float * row = logits + tok * vocab_size;
    float mx = -1e30f;
    for (int64_t i = threadIdx.x; i < vocab_size; i += blockDim.x) mx = fmaxf(mx, row[i]);
    __shared__ float red[32];
    mx = dev_warp_reduce_max(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : -1e30f;
        v = dev_warp_reduce_max(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float m_max = red[0];

    float sum_e = 0.0f;
    for (int64_t i = threadIdx.x; i < vocab_size; i += blockDim.x) sum_e += expf(row[i] - m_max);
    sum_e = dev_warp_reduce_sum(sum_e);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum_e;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (threadIdx.x == 0) {
            const int32_t tid = targets[tok];
            const float tgt_l = (tid >= 0 && tid < vocab_size) ? row[tid] : m_max;
            out_nll[tok] = (m_max + logf(fmaxf(v, 1e-30f))) - tgt_l;
        }
    }
}

void launch_nll_from_logits_f32(const float * logits, const int32_t * targets, float * out_nll,
                                int64_t n_tokens, int64_t vocab_size, hipStream_t stream) {
    hipLaunchKernelGGL(k_nll_from_logits_f32, dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                       logits, targets, out_nll, n_tokens, vocab_size);
}

static __global__ void k_logprobs_shard_f32(const float * __restrict__ logits,
                                            const int32_t * __restrict__ targets,
                                            float * __restrict__ out_stats4,
                                            int64_t n_tokens, int64_t vocab_local,
                                            int64_t vocab_offset) {
    const int64_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const float * row = logits + tok * vocab_local;
    float   mx  = -1e30f;
    int32_t mid = 0;
    for (int64_t i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        const float v = row[i];
        if (v > mx) { mx = v; mid = (int32_t) i; }
    }
    __shared__ float   s_val[32];
    __shared__ int32_t s_idx[32];
#pragma unroll
    for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
        const float   ov = __shfl_down(mx,  off, WAVE_SIZE);
        const int32_t oi = __shfl_down(mid, off, WAVE_SIZE);
        if (ov > mx || (ov == mx && oi < mid)) { mx = ov; mid = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        s_val[threadIdx.x >> 5] = mx;
        s_idx[threadIdx.x >> 5] = mid;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float   v  = (threadIdx.x < nw) ? s_val[threadIdx.x] : -1e30f;
        int32_t id = (threadIdx.x < nw) ? s_idx[threadIdx.x] : 0;
#pragma unroll
        for (int off = WAVE_SIZE / 2; off > 0; off >>= 1) {
            const float   ov = __shfl_down(v,  off, WAVE_SIZE);
            const int32_t oi = __shfl_down(id, off, WAVE_SIZE);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (threadIdx.x == 0) { s_val[0] = v; s_idx[0] = id; }
    }
    __syncthreads();
    const float   m_max = s_val[0];
    const int32_t m_id  = s_idx[0];

    double sum_e = 0.0;
    for (int64_t i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        sum_e += exp((double) (row[i] - m_max));
    }
    __shared__ double s_sum[256];
    s_sum[threadIdx.x] = sum_e;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int32_t tid = targets[tok];
        const int64_t loc = (int64_t) tid - vocab_offset;
        const float tgt_l = (loc >= 0 && loc < vocab_local) ? row[loc] : -1e30f;
        out_stats4[tok * 4 + 0] = m_max;
        out_stats4[tok * 4 + 1] = (float) s_sum[0];
        out_stats4[tok * 4 + 2] = tgt_l;
        out_stats4[tok * 4 + 3] = __int_as_float((int) (vocab_offset + (int64_t) m_id));
    }
}

void launch_logprobs_shard_f32(const float * logits, const int32_t * targets, float * out_stats4,
                               int64_t n_tokens, int64_t vocab_local, int64_t vocab_offset,
                               hipStream_t stream) {
    if (n_tokens <= 0) return;
    hipLaunchKernelGGL(k_logprobs_shard_f32, dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                       logits, targets, out_stats4, n_tokens, vocab_local, vocab_offset);
}

// -----------------------------------------------------------------------------
// 14d. DFlash2 Block-Diffusion Drafter Kernels
// -----------------------------------------------------------------------------

static __global__ void k_hc_mean_capture(const float * __restrict__ res_hc,
                                         float * __restrict__ dst_feats,
                                         int64_t n_tokens, int64_t d_model, int hc,
                                         int slot, int n_slots) {
    const int64_t t = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens || c >= d_model) return;
    const float * src = res_hc + t * (int64_t) hc * d_model + c;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) sum += src[(int64_t) s * d_model];
    dst_feats[(t * (int64_t) n_slots + (int64_t) slot) * d_model + c] = sum / (float) hc;
}

void launch_hc_mean_capture(const float * res_hc, float * dst_feats,
                            int64_t n_tokens, int64_t d_model, int hc,
                            int slot, int n_slots, hipStream_t stream) {
    if (n_tokens <= 0 || d_model <= 0 || hc <= 0 || slot < 0 || slot >= n_slots) return;
    dim3 grid((uint32_t) ((d_model + 255) / 256), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_hc_mean_capture, grid, dim3(256), 0, stream,
                       res_hc, dst_feats, n_tokens, d_model, hc, slot, n_slots);
}

static __global__ void k_dflash2_conv(const float * __restrict__ x,
                                      const float * __restrict__ dyn,
                                      const float * __restrict__ base_kernel,
                                      float * __restrict__ out,
                                      int64_t B, int64_t D,
                                      int k_size, int group_size, int side) {
    const int64_t b = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= D) return;
    const int64_t n_groups = D / (int64_t) group_size;
    const int64_t g        = c / (int64_t) group_size;
    const float * dyn_s    = dyn + ((b * 2 + (int64_t) side) * (int64_t) k_size) * n_groups;
    const float * base_s   = base_kernel + ((int64_t) side * (int64_t) k_size) * D;
    float acc = 0.0f;
    for (int tap = 0; tap < k_size; ++tap) {
        if (b >= (int64_t) tap) {
            const float w = base_s[(int64_t) tap * D + c] + dyn_s[(int64_t) tap * n_groups + g];
            acc += w * x[(b - (int64_t) tap) * D + c];
        }
    }
    out[b * D + c] = acc;
}

void launch_dflash2_conv(const float * x, const float * dyn, const float * base_kernel,
                         float * out, int64_t B, int64_t D,
                         int k_size, int group_size, int side, hipStream_t stream) {
    if (B <= 0 || D <= 0) return;
    dim3 grid((uint32_t) ((D + 255) / 256), (uint32_t) B);
    hipLaunchKernelGGL(k_dflash2_conv, grid, dim3(256), 0, stream,
                       x, dyn, base_kernel, out, B, D, k_size, group_size, side);
}

static __global__ void k_dflash2_qk_norm_rope(float * __restrict__ q,
                                              float * __restrict__ k,
                                              const float * __restrict__ q_norm_w,
                                              const float * __restrict__ k_norm_w,
                                              int64_t pos_start_arg,
                                              int64_t n_head, int64_t n_head_kv,
                                              int64_t head_dim, float freq_base, float norm_eps,
                                              const int32_t * __restrict__ d_pos = nullptr) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x;
    const int64_t pos = (d_pos ? (int64_t) (*d_pos) : pos_start_arg) + tok;
    const int64_t half_rope = head_dim / 2;
    __shared__ float red[8];

    if (h < n_head && q != nullptr) {
        float * qh = q + (tok * n_head + h) * head_dim;
        if (q_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += qh[i] * qh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) qh[i] = qh[i] * inv * q_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) head_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = qh[i];
            const float x1 = qh[i + half_rope];
            qh[i]             = x0 * c - x1 * s;
            qh[i + half_rope] = x0 * s + x1 * c;
        }
    }
    if (h < n_head_kv && k != nullptr) {
        float * kh = k + (tok * n_head_kv + h) * head_dim;
        if (k_norm_w) {
            float s = 0.0f;
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) s += kh[i] * kh[i];
            s = dev_warp_reduce_sum(s);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) red[0] = rsqrtf(vv / (float) head_dim + norm_eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) kh[i] = kh[i] * inv * k_norm_w[i];
            __syncthreads();
        }
        for (int64_t i = threadIdx.x; i < half_rope; i += blockDim.x) {
            const double freq  = pow((double) freq_base, -2.0 * (double) i / (double) head_dim);
            const double theta = (double) pos * freq;
            double sd, cd;
            sincos(theta, &sd, &cd);
            const float s = (float) sd, c = (float) cd;
            const float x0 = kh[i];
            const float x1 = kh[i + half_rope];
            kh[i]             = x0 * c - x1 * s;
            kh[i + half_rope] = x0 * s + x1 * c;
        }
    }
}

void launch_dflash2_qk_norm_rope(float * q, float * k,
                                 const float * q_norm_w, const float * k_norm_w,
                                 int64_t B, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim, float freq_base, float norm_eps,
                                 hipStream_t stream,
                                 const int32_t * d_pos) {
    if (B <= 0) return;
    dim3 grid((uint32_t) std::max(n_head, n_head_kv), (uint32_t) B);
    hipLaunchKernelGGL(k_dflash2_qk_norm_rope, grid, dim3(128), 0, stream,
                       q, k, q_norm_w, k_norm_w, pos_start,
                       n_head, n_head_kv, head_dim, freq_base, norm_eps, d_pos);
}

static __global__ void k_dflash2_attn(const float * __restrict__ q_blk,
                                      const uint16_t * __restrict__ k_ctx,
                                      const uint16_t * __restrict__ v_ctx,
                                      const float * __restrict__ k_blk,
                                      const float * __restrict__ v_blk,
                                      float * __restrict__ out,
                                      int64_t B, int64_t ctx_len, int64_t sliding_window,
                                      int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                      int64_t max_seq, float scale,
                                      const int32_t * __restrict__ d_ctx_meta = nullptr) {
    const int64_t h    = blockIdx.x;
    const int64_t b    = blockIdx.y;
    const int     tid  = threadIdx.x; // 0..127
    const int64_t h_kv = h / (n_head / n_head_kv);

    float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float oa[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float * qr = q_blk + (b * n_head + h) * head_dim;
    const int n_iter = (int) ((head_dim + 127) / 128);
    for (int j = 0; j < n_iter && j < 4; ++j) {
        const int64_t d = (int64_t) tid + (int64_t) j * 128;
        if (d < head_dim) qv[j] = qr[d];
    }

    __shared__ float s_red[8];
    float m = -1e30f;
    float l = 0.0f;

    auto reduce_dot = [&](float partial) -> float {
        partial = dev_warp_reduce_sum(partial);
        if ((tid & 31) == 0) s_red[tid >> 5] = partial;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 4) ? s_red[tid] : 0.0f;
            v = dev_warp_reduce_sum(v);
            if (tid == 0) s_red[0] = v;
        }
        __syncthreads();
        return s_red[0];
    };

    const int64_t ctx_eff   = d_ctx_meta ? (int64_t) d_ctx_meta[0] : ctx_len;
    const int64_t min_ctx   = d_ctx_meta ? (int64_t) d_ctx_meta[1] : 0;
    const int64_t q_pos     = ctx_eff + b;
    const int64_t win_lim   = (sliding_window > 0) ? min(sliding_window, max_seq) : max_seq;
    const int64_t win_start = max(min_ctx, max((int64_t) 0, (sliding_window > 0) ? (q_pos - win_lim + 1) : (ctx_eff - max_seq)));
    const size_t  kv_head_off = (size_t) h_kv * (size_t) max_seq * (size_t) head_dim;

    // 1. Attend over sliding-window target context KV cache (FP16 circular ring indexed by kp % max_seq)
    for (int64_t kp = win_start; kp < ctx_eff; ++kp) {
        const size_t kv_slot = (size_t) (kp % max_seq);
        const uint16_t * kr = k_ctx + kv_head_off + kv_slot * (size_t) head_dim;
        const uint16_t * vr = v_ctx + kv_head_off + kv_slot * (size_t) head_dim;
        float dot = 0.0f;
        for (int j = 0; j < n_iter && j < 4; ++j) {
            const int64_t d = (int64_t) tid + (int64_t) j * 128;
            if (d < head_dim) dot += qv[j] * dev_fp16_bits_to_f32(kr[d]);
        }
        const float score = reduce_dot(dot) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);
        for (int j = 0; j < n_iter && j < 4; ++j) {
            const int64_t d = (int64_t) tid + (int64_t) j * 128;
            if (d < head_dim) oa[j] = oa[j] * alpha + p * dev_fp16_bits_to_f32(vr[d]);
        }
        l = l * alpha + p;
        m = m_new;
    }

    // 2. Non-causal full bidirectional attention over the draft block [0 .. B-1] (FP32)
    for (int64_t kb = 0; kb < B; ++kb) {
        const float * kr = k_blk + (kb * n_head_kv + h_kv) * head_dim;
        const float * vr = v_blk + (kb * n_head_kv + h_kv) * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < n_iter && j < 4; ++j) {
            const int64_t d = (int64_t) tid + (int64_t) j * 128;
            if (d < head_dim) dot += qv[j] * kr[d];
        }
        const float score = reduce_dot(dot) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);
        for (int j = 0; j < n_iter && j < 4; ++j) {
            const int64_t d = (int64_t) tid + (int64_t) j * 128;
            if (d < head_dim) oa[j] = oa[j] * alpha + p * vr[d];
        }
        l = l * alpha + p;
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float * orow = out + (b * n_head + h) * head_dim;
    for (int j = 0; j < n_iter && j < 4; ++j) {
        const int64_t d = (int64_t) tid + (int64_t) j * 128;
        if (d < head_dim) orow[d] = oa[j] * inv_l;
    }
}

// High-bandwidth GQA-Grouped Batched-B Split-KV DFlash2 Sliding+Bidirectional Attention (head_dim == 128).
// - Zero cross-warp dot-product barriers (Wave32 direct: 32 lanes x 4 dims = 128!).
// - Shared-memory PT=16 FP16 K/V tile read ONCE across all GQA heads x TB draft tokens (up to 32x less KV BW!).
// - Split-KV across NS=4/8/16 splits saturates all CUs over 2,048-token sliding windows + non-causal block keys.
template <int GQA, int TB>
static __global__ void k_dflash2_attn_splitkv_d128(const float * __restrict__ q_blk,
                                                   const uint16_t * __restrict__ k_ctx,
                                                   const uint16_t * __restrict__ v_ctx,
                                                   const float * __restrict__ k_blk,
                                                   const float * __restrict__ v_blk,
                                                   float * __restrict__ split_m,
                                                   float * __restrict__ split_l,
                                                   float * __restrict__ split_o,
                                                   int64_t B, int64_t ctx_len, int64_t sliding_window,
                                                   int64_t n_head, int64_t n_head_kv,
                                                   int64_t max_seq, float scale, int n_splits,
                                                   const int32_t * __restrict__ d_ctx_meta = nullptr) {
    constexpr int PT      = 16;
    constexpr int N_WARPS = (GQA < 4) ? 4 : GQA;
    constexpr int HALF_W  = N_WARPS / 2;
    static_assert(N_WARPS >= 4 && (N_WARPS % 2 == 0), "N_WARPS must be even >= 4");

    const int64_t h_kv     = (int64_t) blockIdx.x;
    const int64_t b_base   = (int64_t) blockIdx.y * TB;
    const int64_t nt_blk   = min((int64_t) TB, B - b_base);
    const int     sp       = (int) blockIdx.z;
    const int     lane     = (int) threadIdx.x; // 0..31 -> dims lane*4..lane*4+3
    const int     warp     = (int) threadIdx.y; // 0..N_WARPS-1 -> GQA head g = warp
    const bool    active_w = (N_WARPS == GQA) ? true : (warp < GQA);
    const int64_t h        = h_kv * GQA + min(warp, GQA - 1);

    const float scale_log2e = scale * 1.4426950408889634f;
    const int64_t ctx_eff   = d_ctx_meta ? (int64_t) d_ctx_meta[0] : ctx_len;
    const int64_t min_ctx   = d_ctx_meta ? (int64_t) d_ctx_meta[1] : 0;
    const int64_t win_lim   = (sliding_window > 0) ? min(sliding_window, max_seq) : max_seq;
    const int64_t ws_min    = max(min_ctx, max((int64_t) 0, (sliding_window > 0) ? (ctx_eff + b_base - win_lim + 1) : (ctx_eff - max_seq)));
    const int64_t span      = max((int64_t) 0, ctx_eff - ws_min);
    const int64_t p_beg     = ws_min + (span * sp) / n_splits;
    const int64_t p_end     = ws_min + (span * (sp + 1)) / n_splits;

    float4  qv[TB];
    float4  ov[TB];
    float   mv[TB];
    float   lv[TB];
    int64_t ws[TB];
    if (active_w) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const int64_t bi = min(b_base + tb, B - 1);
            qv[tb] = *((const float4 *) (q_blk + (bi * n_head + h) * 128 + lane * 4));
            ov[tb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mv[tb] = -1e30f;
            lv[tb] = 0.0f;
            ws[tb] = max(min_ctx, max((int64_t) 0, (sliding_window > 0) ? (ctx_eff + (b_base + tb) - win_lim + 1) : (ctx_eff - max_seq)));
        }
    }

    const size_t kv_head_off = (size_t) h_kv * (size_t) max_seq * 128ull;
    const uint16_t * kh_base = k_ctx + kv_head_off;
    const uint16_t * vh_base = v_ctx + kv_head_off;

    __shared__ uint2 sm_k[PT][32];
    __shared__ uint2 sm_v[PT][32];

    for (int64_t p0 = p_beg; p0 < p_end; p0 += PT) {
        const int np = (int) min((int64_t) PT, p_end - p0);
        if (warp < HALF_W) {
            for (int ti = warp; ti < np; ti += HALF_W) {
                const size_t kv_slot = (size_t) ((p0 + ti) % max_seq);
                sm_k[ti][lane] = ((const uint2 *) (kh_base + kv_slot * 128ull))[lane];
            }
        } else {
            const int vw = warp - HALF_W;
            for (int ti = vw; ti < np; ti += HALF_W) {
                const size_t kv_slot = (size_t) ((p0 + ti) % max_seq);
                sm_v[ti][lane] = ((const uint2 *) (vh_base + kv_slot * 128ull))[lane];
            }
        }
        __syncthreads();

        if (active_w) {
            constexpr int SB = 4;
            for (int p_sub = 0; p_sub < np; p_sub += SB) {
                const int nsub = min(SB, np - p_sub);
                float sc[TB][SB];
                float mb[TB];
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) mb[tb] = -1e30f;

                for (int si = 0; si < nsub; ++si) {
                    const int pi = p_sub + si;
                    const int64_t kp = p0 + pi;
                    const uint2 k2 = sm_k[pi][lane];
                    __half2 h0, h1;
                    memcpy(&h0, &k2.x, 4);
                    memcpy(&h1, &k2.y, 4);
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        if (tb < nt_blk && kp >= ws[tb]) {
                            float dot = qv[tb].x * f0.x + qv[tb].y * f0.y + qv[tb].z * f1.x + qv[tb].w * f1.y;
                            dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale_log2e;
                            sc[tb][si] = dot;
                            mb[tb] = fmaxf(mb[tb], dot);
                        } else {
                            sc[tb][si] = -1e30f;
                        }
                    }
                }

#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    if (mb[tb] > -1e29f) {
                        const float m_new = fmaxf(mv[tb], mb[tb]);
                        const float alpha = (lv[tb] > 0.0f) ? exp2f(mv[tb] - m_new) : 0.0f;
                        lv[tb] *= alpha;
                        ov[tb].x *= alpha; ov[tb].y *= alpha; ov[tb].z *= alpha; ov[tb].w *= alpha;
                        mv[tb] = m_new;
                    }
                }

                for (int si = 0; si < nsub; ++si) {
                    const int pi = p_sub + si;
                    const uint2 v2 = sm_v[pi][lane];
                    __half2 h0, h1;
                    memcpy(&h0, &v2.x, 4);
                    memcpy(&h1, &v2.y, 4);
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        if (sc[tb][si] > -1e29f) {
                            const float w = exp2f(sc[tb][si] - mv[tb]);
                            lv[tb] += w;
                            ov[tb].x = fmaf(w, f0.x, ov[tb].x);
                            ov[tb].y = fmaf(w, f0.y, ov[tb].y);
                            ov[tb].z = fmaf(w, f1.x, ov[tb].z);
                            ov[tb].w = fmaf(w, f1.y, ov[tb].w);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Last split ALSO attends bidirectionally over all B draft-block keys [0..B-1] (FP32, L1-resident).
    if (active_w && sp == n_splits - 1) {
        for (int64_t kb = 0; kb < B; ++kb) {
            const float4 kv = *((const float4 *) (k_blk + (kb * n_head_kv + h_kv) * 128 + lane * 4));
            const float4 vv = *((const float4 *) (v_blk + (kb * n_head_kv + h_kv) * 128 + lane * 4));
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
                if (tb < nt_blk) {
                    float dot = qv[tb].x * kv.x + qv[tb].y * kv.y + qv[tb].z * kv.z + qv[tb].w * kv.w;
                    dot = __shfl(dev_warp_reduce_sum(dot), 0, WAVE_SIZE) * scale_log2e;
                    const float m_new = fmaxf(mv[tb], dot);
                    const float alpha = (lv[tb] > 0.0f) ? exp2f(mv[tb] - m_new) : 0.0f;
                    const float w     = exp2f(dot - m_new);
                    ov[tb].x = fmaf(w, vv.x, ov[tb].x * alpha);
                    ov[tb].y = fmaf(w, vv.y, ov[tb].y * alpha);
                    ov[tb].z = fmaf(w, vv.z, ov[tb].z * alpha);
                    ov[tb].w = fmaf(w, vv.w, ov[tb].w * alpha);
                    lv[tb]   = lv[tb] * alpha + w;
                    mv[tb]   = m_new;
                }
            }
        }
    }

    if (active_w) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            if (tb < nt_blk) {
                const int64_t slot = ((b_base + tb) * n_head + h) * n_splits + sp;
                if (lane == 0) {
                    split_m[slot] = (lv[tb] > 0.0f) ? (mv[tb] * 0.6931471805599453f) : -1e30f;
                    split_l[slot] = lv[tb];
                }
                *((float4 *) (split_o + slot * 128 + lane * 4)) = ov[tb];
            }
        }
    }
}

void launch_dflash2_attn(const float * q_blk,
                         const uint16_t * k_ctx, const uint16_t * v_ctx,
                         const float * k_blk, const float * v_blk,
                         float * out, int64_t B, int64_t ctx_len, int64_t sliding_window,
                         int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                         int64_t max_seq, float scale, hipStream_t stream,
                         KernelContext * kctx,
                         const int32_t * d_ctx_meta) {
    if (B <= 0 || n_head <= 0 || n_head_kv <= 0) return;
    const int64_t gqa = n_head / n_head_kv;
    if (kctx != nullptr && kctx->fa_split_o != nullptr && head_dim == 128 && B <= 16 && n_head <= 64 &&
        (gqa == 8 || gqa == 4 || gqa == 2 || gqa == 1)) {
        const int64_t max_slots = 64 * 64 * FA_N_SPLITS;
        const int64_t win_eff   = (sliding_window > 0) ? std::min(ctx_len, std::min(sliding_window, max_seq))
                                                       : std::min(ctx_len, max_seq);
        // When d_ctx_meta is provided (HIP Graph capture), pick static NS invariant to ctx_len!
        const bool use_16 = (d_ctx_meta != nullptr)
                                ? (B * n_head * 16 <= max_slots)
                                : (win_eff >= 256 && (B * n_head * 16 <= max_slots));
        const bool use_8  = (d_ctx_meta != nullptr)
                                ? (!use_16 && (B * n_head * 8 <= max_slots))
                                : (!use_16 && win_eff >= 64 && (B * n_head * 8 <= max_slots));
        auto run_gqa = [&](auto gqa_tag) {
            constexpr int G = decltype(gqa_tag)::value;
            constexpr int N_WARPS = (G < 4) ? 4 : G;
            auto run_ns = [&](auto ns_tag) {
                constexpr int NS = decltype(ns_tag)::value;
                auto run_tb = [&](auto tb_tag) {
                    constexpr int TB = decltype(tb_tag)::value;
                    dim3 grid((uint32_t) n_head_kv, (uint32_t) ((B + TB - 1) / TB), (uint32_t) NS);
                    dim3 blk(WAVE_SIZE, N_WARPS);
                    hipLaunchKernelGGL((k_dflash2_attn_splitkv_d128<G, TB>), grid, blk, 0, stream,
                                       q_blk, k_ctx, v_ctx, k_blk, v_blk,
                                       kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o,
                                       B, ctx_len, sliding_window, n_head, n_head_kv, max_seq, scale, NS, d_ctx_meta);
                    hipLaunchKernelGGL((k_flash_attention_split_reduce_n<NS>),
                                       dim3((uint32_t) n_head, (uint32_t) B), dim3(128), 0, stream,
                                       kctx->fa_split_m, kctx->fa_split_l, kctx->fa_split_o, out, n_head, 128);
                };
                if (B <= 4)      run_tb(std::integral_constant<int, 4>{});
                else             run_tb(std::integral_constant<int, 8>{});
            };
            if (use_16)     run_ns(std::integral_constant<int, 16>{});
            else if (use_8) run_ns(std::integral_constant<int, 8>{});
            else            run_ns(std::integral_constant<int, 4>{});
        };
        if (gqa == 8)      run_gqa(std::integral_constant<int, 8>{});
        else if (gqa == 4) run_gqa(std::integral_constant<int, 4>{});
        else if (gqa == 2) run_gqa(std::integral_constant<int, 2>{});
        else               run_gqa(std::integral_constant<int, 1>{});
        return;
    }
    dim3 grid((uint32_t) n_head, (uint32_t) B);
    hipLaunchKernelGGL(k_dflash2_attn, grid, dim3(128), 0, stream,
                       q_blk, k_ctx, v_ctx, k_blk, v_blk, out,
                       B, ctx_len, sliding_window, n_head, n_head_kv, head_dim, max_seq, scale, d_ctx_meta);
}

static constexpr int TOPK_MAX_K = 32;
static constexpr int TOPK_NB    = 32;

static __global__ void k_topk_f32_part(const float * __restrict__ logits,
                                       float * __restrict__ part_v,
                                       int32_t * __restrict__ part_i,
                                       int64_t vocab_size, int top_k, int n_blocks) {
    const int64_t slot = blockIdx.y;
    const int     blk  = (int) blockIdx.x;
    const int     tid  = (int) threadIdx.x; // 0..255
    const int     K    = min(top_k, TOPK_MAX_K);

    const float * row   = logits + slot * vocab_size;
    const int64_t chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int64_t beg   = (int64_t) blk * chunk;
    const int64_t end   = min(vocab_size, beg + chunk);

    float   tv[TOPK_MAX_K];
    int32_t ti[TOPK_MAX_K];
    for (int r = 0; r < K; ++r) { tv[r] = -1e30f; ti[r] = -1; }

    for (int64_t idx = beg + tid; idx < end; idx += 256) {
        const float v = row[idx];
        if (v > tv[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = (int32_t) idx;
        }
    }

    __shared__ float   sw_v[8];
    __shared__ int32_t sw_i[8];
    __shared__ int32_t sw_t[8];
    __shared__ int32_t s_win_t;

    int cur = 0;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float *   dst_v = part_v + (slot * (int64_t) n_blocks + (int64_t) blk) * (int64_t) K;
    int32_t * dst_i = part_i + (slot * (int64_t) n_blocks + (int64_t) blk) * (int64_t) K;

    for (int r = 0; r < K; ++r) {
        float   bv = (cur < K) ? tv[cur] : -1e30f;
        int32_t bi = (cur < K) ? ti[cur] : -1;
        int32_t bt = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, WAVE_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
            const int32_t ot = __shfl_xor(bt, off, WAVE_SIZE);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov; bi = oi; bt = ot;
            }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; sw_t[warp] = bt; }
        __syncthreads();
        if (warp == 0) {
            float   wv = (lane < 8) ? sw_v[lane] : -1e30f;
            int32_t wi = (lane < 8) ? sw_i[lane] : -1;
            int32_t wt = (lane < 8) ? sw_t[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(wv, off, WAVE_SIZE);
                const int32_t oi = __shfl_xor(wi, off, WAVE_SIZE);
                const int32_t ot = __shfl_xor(wt, off, WAVE_SIZE);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov; wi = oi; wt = ot;
                }
            }
            if (lane == 0) {
                dst_v[r] = wv;
                dst_i[r] = wi;
                s_win_t  = wt;
            }
        }
        __syncthreads();
        if (tid == s_win_t) ++cur;
    }
}

static __global__ void k_topk_f32_final(const float * __restrict__ part_v,
                                        const int32_t * __restrict__ part_i,
                                        int32_t * __restrict__ out_ids,
                                        float * __restrict__ out_vals,
                                        int top_k, int n_blocks) {
    const int64_t slot = blockIdx.x;
    const int     tid  = (int) threadIdx.x; // 0..255
    const int     K    = min(top_k, TOPK_MAX_K);
    const int     N    = n_blocks * K; // <= 1024

    __shared__ float   sv[1024];
    __shared__ int32_t si[1024];
    __shared__ float   sw_v[8];
    __shared__ int32_t sw_i[8];
    __shared__ int32_t sw_j[8];

    const float *   src_v = part_v + slot * (int64_t) N;
    const int32_t * src_i = part_i + slot * (int64_t) N;
    for (int j = tid; j < N; j += 256) {
        sv[j] = src_v[j];
        si[j] = src_i[j];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t * dst_i = out_ids  + slot * (int64_t) K;
    float *   dst_v = out_vals + slot * (int64_t) K;

    for (int r = 0; r < K; ++r) {
        float   bv = -1e30f;
        int32_t bi = -1;
        int32_t bj = -1;
        for (int j = tid; j < N; j += 256) {
            const float   v = sv[j];
            const int32_t id = si[j];
            if (v > bv || (v == bv && id >= 0 && (bi < 0 || id < bi))) {
                bv = v; bi = id; bj = j;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, WAVE_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
            const int32_t oj = __shfl_xor(bj, off, WAVE_SIZE);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov; bi = oi; bj = oj;
            }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; sw_j[warp] = bj; }
        __syncthreads();
        if (warp == 0) {
            float   wv = (lane < 8) ? sw_v[lane] : -1e30f;
            int32_t wi = (lane < 8) ? sw_i[lane] : -1;
            int32_t wj = (lane < 8) ? sw_j[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(wv, off, WAVE_SIZE);
                const int32_t oi = __shfl_xor(wi, off, WAVE_SIZE);
                const int32_t oj = __shfl_xor(wj, off, WAVE_SIZE);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov; wi = oi; wj = oj;
                }
            }
            if (lane == 0) {
                dst_v[r] = wv;
                dst_i[r] = wi;
                if (wj >= 0) sv[wj] = -1e30f;
            }
        }
        __syncthreads();
    }
}

static __global__ void k_apply_penalties_f32(float * __restrict__ logits,
                                             int64_t n_rows, int64_t vocab_local, int64_t vocab_offset,
                                             const int32_t * __restrict__ pen_ids,
                                             const int32_t * __restrict__ pen_cnts,
                                             int n_pen, float rep_pen, float pres_pen, float freq_pen) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int row = (int) blockIdx.y;
    if (idx >= n_pen || row >= n_rows) return;
    const int64_t lid = (int64_t) pen_ids[idx] - vocab_offset;
    if (lid < 0 || lid >= vocab_local) return;
    float & v = logits[(size_t) row * (size_t) vocab_local + (size_t) lid];
    if (rep_pen != 1.0f && rep_pen > 0.0f) {
        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
    }
    v -= pres_pen + freq_pen * (float) pen_cnts[idx];
}

void launch_apply_penalties_f32(float * logits, int64_t n_rows, int64_t vocab_local, int64_t vocab_offset,
                                const int32_t * pen_ids, const int32_t * pen_cnts, int n_pen,
                                float rep_pen, float pres_pen, float freq_pen, hipStream_t stream) {
    if (n_rows <= 0 || vocab_local <= 0 || n_pen <= 0) return;
    dim3 grid((uint32_t) ((n_pen + 255) / 256), (uint32_t) n_rows);
    hipLaunchKernelGGL(k_apply_penalties_f32, grid, dim3(256), 0, stream,
                       logits, n_rows, vocab_local, vocab_offset,
                       pen_ids, pen_cnts, n_pen, rep_pen, pres_pen, freq_pen);
}

void launch_topk_f32(const float * logits, int32_t * out_ids, float * out_vals,
                     int64_t n_slots, int64_t vocab_size, int top_k,
                     hipStream_t stream, KernelContext * kctx) {
    if (n_slots <= 0 || vocab_size <= 0 || top_k <= 0) return;
    const int K = std::min(top_k, TOPK_MAX_K);
    const size_t part_elems = (size_t) n_slots * (size_t) TOPK_NB * (size_t) K;
    if (kctx != nullptr && kctx->d_splitk_buf != nullptr && part_elems * 2 <= 16ull * 8192) {
        float *   pv = kctx->d_splitk_buf;
        int32_t * pi = (int32_t *) (kctx->d_splitk_buf + part_elems);
        hipLaunchKernelGGL(k_topk_f32_part,  dim3((uint32_t) TOPK_NB, (uint32_t) n_slots), dim3(256), 0, stream,
                           logits, pv, pi, vocab_size, K, TOPK_NB);
        hipLaunchKernelGGL(k_topk_f32_final, dim3((uint32_t) n_slots), dim3(256), 0, stream,
                           pv, pi, out_ids, out_vals, K, TOPK_NB);
    } else {
        hipLaunchKernelGGL(k_topk_f32_part,  dim3(1u, (uint32_t) n_slots), dim3(256), 0, stream,
                           logits, out_vals, out_ids, vocab_size, K, 1);
    }
}

// =============================================================================
// Dual-USB4 Coherent-Ring GPU Collectives (100% HIP-Graph Capturable!)
// =============================================================================

namespace {

__device__ __forceinline__ float dev_usb4_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

__device__ __forceinline__ void dev_usb4_wait_block(Usb4HostCtl * ctl, Usb4DevState * st,
                                                    uint64_t target_seq, uint64_t timeout_ticks) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (threadIdx.x == 0) {
            const uint64_t t0 = (uint64_t) wall_clock64();
            for (;;) {
                if (__hip_atomic_load(&ctl->rx_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= target_seq) {
                    break;
                }
                if (__hip_atomic_load(&ctl->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0ull) {
                    st->error = 1u;
                    break;
                }
                if (timeout_ticks > 0ull && ((uint64_t) wall_clock64() - t0) > timeout_ticks) {
                    __hip_atomic_store(&ctl->gpu_timeout, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    st->error = 2u;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            __hip_atomic_store(&st->gate, target_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else if (threadIdx.x == 0) {
        while (__hip_atomic_load(&st->gate, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target_seq) {
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence_system();
    }
    __syncthreads();
}

template <bool f32_to_bf16>
__global__ void k_usb4_post_copy(const void * __restrict__ src_dev,
                                 Usb4HostCtl * __restrict__ ctl,
                                 Usb4DevState * __restrict__ st,
                                 uint8_t * __restrict__ tx_ring,
                                 size_t slot_stride,
                                 size_t wire_bytes,
                                 uint32_t op_kind) {
    const uint64_t next_seq = st->seq + 1ull;
    const size_t   slot     = (size_t) (next_seq & 1ull);
    uint8_t *      dst      = tx_ring + slot * slot_stride;

    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;

    if (src_dev != nullptr && wire_bytes > 0) {
        if constexpr (f32_to_bf16) {
            const float *    sp = (const float *) src_dev;
            uint16_t *       dp = (uint16_t *) dst;
            const size_t     n  = wire_bytes / 2;
            const size_t     n2 = n / 2;
            uint32_t *       dp2 = (uint32_t *) dst;
            for (size_t i = tid; i < n2; i += stride) {
                const uint16_t b0 = dev_f32_to_bf16_bits(sp[2 * i + 0]);
                const uint16_t b1 = dev_f32_to_bf16_bits(sp[2 * i + 1]);
                dp2[i] = (uint32_t) b0 | ((uint32_t) b1 << 16);
            }
            if ((n & 1ull) && tid == 0) {
                dp[n - 1] = dev_f32_to_bf16_bits(sp[n - 1]);
            }
        } else {
            const size_t n16 = wire_bytes / 16;
            const uint4 * sp4 = (const uint4 *) src_dev;
            uint4 *       dp4 = (uint4 *) dst;
            for (size_t i = tid; i < n16; i += stride) {
                dp4[i] = sp4[i];
            }
            const size_t tail_off = n16 * 16;
            const uint8_t * sp1 = (const uint8_t *) src_dev;
            for (size_t i = tail_off + tid; i < wire_bytes; i += stride) {
                dst[i] = sp1[i];
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t done = atomicAdd(&st->blocks_done, 1u) + 1u;
        if (done == gridDim.x) {
            st->blocks_done = 0u;
            st->seq         = next_seq;
            __hip_atomic_store(&ctl->op_bytes[slot], (uint64_t) wire_bytes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&ctl->op_kind[slot],  (uint64_t) op_kind,    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&ctl->tx_seq, next_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

template <int mode>
__global__ void k_usb4_wait_and_sum(void * __restrict__ dst_dev,
                                    const void * __restrict__ local_dev,
                                    Usb4HostCtl * __restrict__ ctl,
                                    Usb4DevState * __restrict__ st,
                                    const uint8_t * __restrict__ rx_ring,
                                    size_t slot_stride,
                                    size_t count,
                                    uint64_t timeout_ticks) {
    // mode: 0 = F32 + F32 -> F32, 1 = F32 + BF16_wire -> F32, 2 = BF16 + BF16 -> BF16, 3 = F16 + F16 -> F16
    const uint64_t seq  = st->seq;
    const size_t   slot = (size_t) (seq & 1ull);
    dev_usb4_wait_block(ctl, st, seq, timeout_ticks);

    const uint8_t * peer = rx_ring + slot * slot_stride;
    const size_t    tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t    stride = (size_t) gridDim.x * blockDim.x;

    if constexpr (mode == 0) {
        const float * lp = (const float *) local_dev;
        const float * pp = (const float *) peer;
        float *       op = (float *) dst_dev;
        for (size_t i = tid; i < count; i += stride) {
            op[i] = lp[i] + pp[i];
        }
    } else if constexpr (mode == 1) {
        const float *    lp = (const float *) local_dev;
        const uint16_t * pp = (const uint16_t *) peer;
        float *          op = (float *) dst_dev;
        for (size_t i = tid; i < count; i += stride) {
            // Round local operand to BF16 too so bf16(r0)+bf16(r1) == bf16(r1)+bf16(r0) bit-exact on both nodes!
            const float lv = dev_usb4_bf16_to_f32(dev_f32_to_bf16_bits(lp[i]));
            op[i] = lv + dev_usb4_bf16_to_f32(pp[i]);
        }
    } else if constexpr (mode == 2) {
        const uint16_t * lp = (const uint16_t *) local_dev;
        const uint16_t * pp = (const uint16_t *) peer;
        uint16_t *       op = (uint16_t *) dst_dev;
        for (size_t i = tid; i < count; i += stride) {
            op[i] = dev_f32_to_bf16_bits(dev_usb4_bf16_to_f32(lp[i]) + dev_usb4_bf16_to_f32(pp[i]));
        }
    } else {
        const __half * lp = (const __half *) local_dev;
        const __half * pp = (const __half *) peer;
        __half *       op = (__half *) dst_dev;
        for (size_t i = tid; i < count; i += stride) {
            op[i] = __float2half(__half2float(lp[i]) + __half2float(pp[i]));
        }
    }
}

__global__ void k_usb4_wait_and_copy(void * __restrict__ dst_dev,
                                     Usb4HostCtl * __restrict__ ctl,
                                     Usb4DevState * __restrict__ st,
                                     const uint8_t * __restrict__ rx_ring,
                                     size_t slot_stride,
                                     size_t nbytes,
                                     uint64_t timeout_ticks) {
    const uint64_t seq  = st->seq;
    const size_t   slot = (size_t) (seq & 1ull);
    dev_usb4_wait_block(ctl, st, seq, timeout_ticks);
    if (!dst_dev || nbytes == 0) return;

    const uint8_t * peer   = rx_ring + slot * slot_stride;
    const size_t    tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t    stride = (size_t) gridDim.x * blockDim.x;
    const size_t    n16    = nbytes / 16;
    const uint4 *   sp4    = (const uint4 *) peer;
    uint4 *         dp4    = (uint4 *) dst_dev;
    for (size_t i = tid; i < n16; i += stride) {
        dp4[i] = sp4[i];
    }
    const size_t tail = n16 * 16;
    uint8_t * dp1 = (uint8_t *) dst_dev;
    for (size_t i = tail + tid; i < nbytes; i += stride) {
        dp1[i] = peer[i];
    }
}

template <bool do_norm, bool wire_bf16>
__global__ void k_usb4_wait_hc_combine_norm_q8(const float * __restrict__ local_proj,
                                               Usb4HostCtl * __restrict__ ctl,
                                               Usb4DevState * __restrict__ st,
                                               const uint8_t * __restrict__ rx_ring,
                                               size_t slot_stride,
                                               float * __restrict__ res_hc,
                                               const float * __restrict__ inject,
                                               const float * __restrict__ w_next_norm,
                                               float * __restrict__ next_xn,
                                               int32_t * __restrict__ q8_qs,
                                               float * __restrict__ q8_d,
                                               int64_t d_model, int hc, float eps,
                                               uint64_t timeout_ticks) {
    const uint64_t seq  = st->seq;
    const size_t   slot = (size_t) (seq & 1ull);
    dev_usb4_wait_block(ctl, st, seq, timeout_ticks);

    const uint8_t * peer_base = rx_ring + slot * slot_stride;
    const int64_t   tok       = blockIdx.y;
    const int64_t   c         = blockIdx.x;
    const int64_t   row_off   = (tok * hc + c) * d_model;
    float *         rt        = res_hc + row_off;
    const float *   loc_row   = local_proj + tok * d_model;
    const int64_t   nblk      = d_model / 32;
    const int       nw        = blockDim.x >> 5;
    const int       warp      = threadIdx.x >> 5;
    const int       lane      = threadIdx.x & 31;
    const float     w_inj     = inject ? (2.0f / (1.0f + __expf(-inject[tok * hc + c]))) : 1.0f;

    float s = 0.0f;
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        const float lv = wire_bf16
                             ? dev_usb4_bf16_to_f32(dev_f32_to_bf16_bits(loc_row[i]))
                             : loc_row[i];
        const float pv = wire_bf16
                             ? dev_usb4_bf16_to_f32(((const uint16_t *) peer_base)[tok * d_model + i])
                             : ((const float *) peer_base)[tok * d_model + i];
        const float bo = lv + pv;
        const float u  = rt[i] + bo * w_inj;
        rt[i] = u;
        if constexpr (do_norm) s += u * u;
    }
    if constexpr (!do_norm) return;

    __shared__ float red[16];
    s = dev_warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? red[lane] : 0.0f;
        v = dev_warp_reduce_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float) d_model + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const float * wn  = w_next_norm + c * d_model;
    float *       dst = next_xn + row_off;
    const int64_t blk_base = (tok * hc + c) * nblk;
    for (int64_t b = warp; b < nblk; b += nw) {
        const int64_t i = b * 32 + lane;
        const float val = rt[i] * inv * wn[i];
        dst[i] = val;
        dev_warp_quant_f32_to_q8(val, lane, q8_qs + (blk_base + b) * 8, q8_d + (blk_base + b));
    }
}

} // namespace

void launch_usb4_post_copy(const void * src_dev, Usb4HostCtl * ctl_dev, Usb4DevState * st_dev,
                           uint8_t * tx_dev, size_t slot_stride, size_t nbytes,
                           uint32_t op_kind, bool f32_to_bf16, hipStream_t stream) {
    const uint32_t nb = (src_dev == nullptr || nbytes == 0)
                            ? 1u
                            : (uint32_t) std::min<size_t>(64, std::max<size_t>(1, (nbytes + 4095ull) / 4096ull));
    if (f32_to_bf16) {
        hipLaunchKernelGGL((k_usb4_post_copy<true>), dim3(nb), dim3(256), 0, stream,
                           src_dev, ctl_dev, st_dev, tx_dev, slot_stride, nbytes, op_kind);
    } else {
        hipLaunchKernelGGL((k_usb4_post_copy<false>), dim3(nb), dim3(256), 0, stream,
                           src_dev, ctl_dev, st_dev, tx_dev, slot_stride, nbytes, op_kind);
    }
}

void launch_usb4_wait_and_sum(void * dst_dev, const void * local_dev, Usb4HostCtl * ctl_dev,
                              Usb4DevState * st_dev, const uint8_t * rx_dev, size_t slot_stride,
                              size_t count, Usb4Dtype dtype, bool wire_bf16_to_f32,
                              uint64_t timeout_ticks, hipStream_t stream) {
    if (count == 0) return;
    const uint32_t nb = (uint32_t) std::min<size_t>(64, std::max<size_t>(1, (count + 1023ull) / 1024ull));
    if (dtype == Usb4Dtype::F32 && !wire_bf16_to_f32) {
        hipLaunchKernelGGL((k_usb4_wait_and_sum<0>), dim3(nb), dim3(256), 0, stream,
                           dst_dev, local_dev, ctl_dev, st_dev, rx_dev, slot_stride, count, timeout_ticks);
    } else if (dtype == Usb4Dtype::F32 && wire_bf16_to_f32) {
        hipLaunchKernelGGL((k_usb4_wait_and_sum<1>), dim3(nb), dim3(256), 0, stream,
                           dst_dev, local_dev, ctl_dev, st_dev, rx_dev, slot_stride, count, timeout_ticks);
    } else if (dtype == Usb4Dtype::BF16) {
        hipLaunchKernelGGL((k_usb4_wait_and_sum<2>), dim3(nb), dim3(256), 0, stream,
                           dst_dev, local_dev, ctl_dev, st_dev, rx_dev, slot_stride, count, timeout_ticks);
    } else {
        hipLaunchKernelGGL((k_usb4_wait_and_sum<3>), dim3(nb), dim3(256), 0, stream,
                           dst_dev, local_dev, ctl_dev, st_dev, rx_dev, slot_stride, count, timeout_ticks);
    }
}

void launch_usb4_wait_and_copy(void * dst_dev, Usb4HostCtl * ctl_dev, Usb4DevState * st_dev,
                               const uint8_t * rx_dev, size_t slot_stride, size_t nbytes,
                               uint64_t timeout_ticks, hipStream_t stream) {
    const uint32_t nb = (dst_dev == nullptr || nbytes == 0)
                            ? 1u
                            : (uint32_t) std::min<size_t>(64, std::max<size_t>(1, (nbytes + 4095ull) / 4096ull));
    hipLaunchKernelGGL(k_usb4_wait_and_copy, dim3(nb), dim3(256), 0, stream,
                       dst_dev, ctl_dev, st_dev, rx_dev, slot_stride, nbytes, timeout_ticks);
}

bool launch_usb4_wait_hc_combine_norm_q8(void * kctx_ptr,
                                         const float * local_proj,
                                         Usb4HostCtl * ctl_dev,
                                         Usb4DevState * st_dev,
                                         const uint8_t * rx_dev,
                                         size_t slot_stride,
                                         float * res_buf,
                                         const float * hc_inject,
                                         const float * next_norm_w,
                                         float * norm_out,
                                         int n_tokens, int n_embd, int hc_count, float rms_eps,
                                         bool wire_bf16, uint64_t timeout_ticks, hipStream_t stream) {
    auto * kctx = (KernelContext *) kctx_ptr;
    if (!kctx || !local_proj || !ctl_dev || !st_dev || !rx_dev || !res_buf ||
        n_tokens < 1 || n_tokens > 16 || (n_embd % 32) != 0) {
        return false;
    }
    const bool do_norm = (next_norm_w != nullptr && norm_out != nullptr);
    dim3 grid((uint32_t) hc_count, (uint32_t) n_tokens);
    dim3 blk(512);
    if (do_norm && wire_bf16) {
        hipLaunchKernelGGL((k_usb4_wait_hc_combine_norm_q8<true, true>), grid, blk, 0, stream,
                           local_proj, ctl_dev, st_dev, rx_dev, slot_stride, res_buf, hc_inject,
                           next_norm_w, norm_out, kctx->q8_x_qs, kctx->q8_x_d,
                           (int64_t) n_embd, hc_count, rms_eps, timeout_ticks);
        return true;
    } else if (do_norm && !wire_bf16) {
        hipLaunchKernelGGL((k_usb4_wait_hc_combine_norm_q8<true, false>), grid, blk, 0, stream,
                           local_proj, ctl_dev, st_dev, rx_dev, slot_stride, res_buf, hc_inject,
                           next_norm_w, norm_out, kctx->q8_x_qs, kctx->q8_x_d,
                           (int64_t) n_embd, hc_count, rms_eps, timeout_ticks);
        return true;
    } else if (!do_norm && wire_bf16) {
        hipLaunchKernelGGL((k_usb4_wait_hc_combine_norm_q8<false, true>), grid, blk, 0, stream,
                           local_proj, ctl_dev, st_dev, rx_dev, slot_stride, res_buf, hc_inject,
                           nullptr, nullptr, nullptr, nullptr,
                           (int64_t) n_embd, hc_count, rms_eps, timeout_ticks);
        return false;
    } else {
        hipLaunchKernelGGL((k_usb4_wait_hc_combine_norm_q8<false, false>), grid, blk, 0, stream,
                           local_proj, ctl_dev, st_dev, rx_dev, slot_stride, res_buf, hc_inject,
                           nullptr, nullptr, nullptr, nullptr,
                           (int64_t) n_embd, hc_count, rms_eps, timeout_ticks);
        return false;
    }
}

// -----------------------------------------------------------------------------
// 16. Universal Architecture Kernels: QKV Bias, Gemma2/3 (GeGLU, Softcap, Scale, SWA),
//     Scaled RoPE (Linear / Llama-3 / YaRN / Interleaved), DeepSeek MLA (Compressed KV
//     + Matrix Absorption), Tencent HY4 (iHC, Gated MLA, Learnable Sink, Clamped SwiGLU),
//     and DeepSeek-V3 Group-Limited MoE Routing. (100% Portable across RDNA2/3/3.5/4!)
// -----------------------------------------------------------------------------

static __global__ void k_add_bias_f32(float * __restrict__ x, const void * __restrict__ bias,
                                      uint32_t bias_type, int64_t n_tokens, int64_t dim) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tok = blockIdx.y;
    if (col >= dim || tok >= n_tokens) return;
    float b = 0.0f;
    if (bias_type == (uint32_t) TensorType::F32) {
        b = ((const float *) bias)[col];
    } else if (bias_type == (uint32_t) TensorType::BF16) {
        b = dev_bf16_bits_to_f32(((const uint16_t *) bias)[col]);
    } else if (bias_type == (uint32_t) TensorType::F16) {
        b = dev_fp16_bits_to_f32(((const uint16_t *) bias)[col]);
    }
    x[tok * dim + col] += b;
}

void launch_add_bias_f32(float * x, const void * bias, TensorType bias_type,
                         int64_t n_tokens, int64_t dim, hipStream_t stream) {
    if (!bias || n_tokens <= 0 || dim <= 0) return;
    hipLaunchKernelGGL(k_add_bias_f32, dim3((uint32_t) ((dim + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                       x, bias, (uint32_t) bias_type, n_tokens, dim);
}

static __global__ void k_scale_f32(float * __restrict__ x, float scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

void launch_scale_f32(float * x, float scale, int64_t n, hipStream_t stream) {
    if (n <= 0 || scale == 1.0f) return;
    hipLaunchKernelGGL(k_scale_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, x, scale, n);
}

static __global__ void k_geglu_f32(const float * __restrict__ gate, const float * __restrict__ up,
                                   float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        const float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out[i] = gelu * up[i];
    }
}

void launch_geglu_f32(const float * gate, const float * up, float * out, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_geglu_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, gate, up, out, n);
}

static __global__ void k_swiglu_clamped_f32(const float * __restrict__ gate, const float * __restrict__ up,
                                            float * __restrict__ out, int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = fminf(gate[i], limit);
        const float u = fmaxf(fminf(up[i], limit), -limit);
        out[i] = (g / (1.0f + expf(-g))) * u;
    }
}

void launch_swiglu_clamped_f32(const float * gate, const float * up, float * out,
                               int64_t n, float limit, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_swiglu_clamped_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream,
                       gate, up, out, n, limit);
}

static __global__ void k_softcap_f32(float * __restrict__ x, float cap, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

void launch_softcap_f32(float * x, float cap, int64_t n, hipStream_t stream) {
    if (n <= 0 || cap <= 0.0f) return;
    hipLaunchKernelGGL(k_softcap_f32, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream, x, cap, n);
}

__device__ __forceinline__ double dev_rope_inv_freq(int pair_idx, int rope_dim, const RopeScalingParams & rp) {
    double inv_freq = 1.0 / pow((double) rp.freq_base, (double) (2 * pair_idx) / (double) rope_dim);
    if (rp.scaling_type == 1u && rp.factor > 0.0f) {
        // Linear scaling
        inv_freq /= (double) rp.factor;
    } else if (rp.scaling_type == 2u && rp.factor > 1.0f) {
        // Meta Llama-3 smoothstep frequency scaling
        const double orig_c  = (double) (rp.orig_ctx > 0u ? rp.orig_ctx : 8192u);
        const double wavelen = (2.0 * 3.14159265358979323846) / inv_freq;
        const double low_wl  = orig_c / (double) rp.low_freq_factor;
        const double high_wl = orig_c / (double) rp.high_freq_factor;
        if (wavelen > low_wl) {
            inv_freq /= (double) rp.factor;
        } else if (wavelen >= high_wl) {
            const double smooth = (orig_c / wavelen - (double) rp.low_freq_factor) /
                                  ((double) rp.high_freq_factor - (double) rp.low_freq_factor);
            inv_freq = (1.0 - smooth) * (inv_freq / (double) rp.factor) + smooth * inv_freq;
        }
    } else if (rp.scaling_type == 3u && rp.factor > 1.0f) {
        // YaRN NTK-by-parts frequency ramp (DeepSeek-V2/V3/R1, Qwen YaRN)
        const double orig_c = (double) (rp.orig_ctx > 0u ? rp.orig_ctx : 4096u);
        const double log_b  = log((double) rp.freq_base);
        const double d_low  = ((double) rope_dim * log(orig_c / ((double) rp.beta_fast * 2.0 * 3.14159265358979323846))) / (2.0 * log_b);
        const double d_high = ((double) rope_dim * log(orig_c / ((double) rp.beta_slow * 2.0 * 3.14159265358979323846))) / (2.0 * log_b);
        double low  = fmax(0.0, floor(d_low));
        double high = fmin((double) (rope_dim - 1), ceil(d_high));
        if (low == high) high += 0.001;
        double ramp = ((double) pair_idx - low) / (high - low);
        ramp = fmin(1.0, fmax(0.0, ramp));
        const double extra_mask = 1.0 - ramp;
        inv_freq = (inv_freq / (double) rp.factor) * (1.0 - extra_mask) + inv_freq * extra_mask;
    }
    return inv_freq;
}

static __global__ void k_rope_scaled_kv_store(float * __restrict__ q, float * __restrict__ k,
                                              const float * __restrict__ v,
                                              uint16_t * __restrict__ k_cache, uint16_t * __restrict__ v_cache,
                                              int64_t n_tokens, int64_t pos_start,
                                              int64_t n_head, int64_t n_head_kv,
                                              int64_t head_dim_k, int64_t head_dim_v, int64_t rope_dim,
                                              RopeScalingParams rp, int64_t max_seq,
                                              const int32_t * __restrict__ d_pos,
                                              const float * __restrict__ q_norm_w,
                                              const float * __restrict__ k_norm_w,
                                              float norm_eps, bool norm_add_one) {
    const int64_t tok  = blockIdx.y;
    const int64_t h    = blockIdx.x;
    if (tok >= n_tokens) return;
    const int64_t p0   = d_pos ? (int64_t) d_pos[0] : pos_start;
    const int64_t pos  = p0 + tok;
    const int64_t half = rope_dim / 2;

    auto apply_rope_vec = [&](float * vec, int64_t dim_k, const float * norm_w) {
        if (norm_w) {
            float ss = 0.0f;
            for (int64_t d = threadIdx.x; d < dim_k; d += blockDim.x) ss += vec[d] * vec[d];
            __shared__ float s_red[8];
            ss = dev_warp_reduce_sum(ss);
            if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
            __syncthreads();
            if (threadIdx.x < 32) {
                const int nw = blockDim.x >> 5;
                float vv = (threadIdx.x < nw) ? s_red[threadIdx.x] : 0.0f;
                vv = dev_warp_reduce_sum(vv);
                if (threadIdx.x == 0) s_red[0] = rsqrtf(vv / (float) dim_k + norm_eps);
            }
            __syncthreads();
            const float inv = s_red[0];
            for (int64_t d = threadIdx.x; d < dim_k; d += blockDim.x) {
                const float wi = norm_add_one ? (1.0f + norm_w[d]) : norm_w[d];
                vec[d] = vec[d] * inv * wi;
            }
            __syncthreads();
        }
        for (int64_t p = threadIdx.x; p < half; p += blockDim.x) {
            const double angle = (double) pos * dev_rope_inv_freq((int) p, (int) rope_dim, rp);
            const float c = (float) cos(angle);
            const float s = (float) sin(angle);
            const int64_t i0 = rp.interleaved ? (2 * p)     : p;
            const int64_t i1 = rp.interleaved ? (2 * p + 1) : (p + half);
            const float v0 = vec[i0], v1 = vec[i1];
            vec[i0] = v0 * c - v1 * s;
            vec[i1] = v0 * s + v1 * c;
        }
        __syncthreads();
    };

    if (h < n_head) {
        float * qh = q + (tok * n_head + h) * head_dim_k;
        apply_rope_vec(qh, head_dim_k, q_norm_w);
    } else {
        const int64_t hkv = h - n_head;
        if (hkv >= n_head_kv) return;
        float * kh = k + (tok * n_head_kv + hkv) * head_dim_k;
        const float * vh = v + (tok * n_head_kv + hkv) * head_dim_v;
        apply_rope_vec(kh, head_dim_k, k_norm_w);
        if (pos >= 0 && pos < max_seq) {
            uint16_t * kc = k_cache + (hkv * max_seq + pos) * head_dim_k;
            uint16_t * vc = v_cache + (hkv * max_seq + pos) * head_dim_v;
            for (int64_t d = threadIdx.x; d < head_dim_k; d += blockDim.x) kc[d] = dev_f32_to_fp16_bits(kh[d]);
            for (int64_t d = threadIdx.x; d < head_dim_v; d += blockDim.x) vc[d] = dev_f32_to_fp16_bits(vh[d]);
        }
    }
}

void launch_rope_scaled_kv_store(float * q, float * k, const float * v,
                                 uint16_t * k_cache, uint16_t * v_cache,
                                 int64_t n_tokens, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim_k, int64_t head_dim_v, int64_t rope_dim,
                                 const RopeScalingParams & rp, int64_t max_seq, hipStream_t stream,
                                 const int32_t * d_pos, const float * q_norm_w, const float * k_norm_w,
                                 float norm_eps, bool norm_add_one) {
    if (n_tokens <= 0) return;
    dim3 grid((uint32_t) (n_head + n_head_kv), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_rope_scaled_kv_store, grid, dim3(128), 0, stream,
                       q, k, v, k_cache, v_cache, n_tokens, pos_start,
                       n_head, n_head_kv, head_dim_k, head_dim_v, rope_dim, rp, max_seq,
                       d_pos, q_norm_w, k_norm_w, norm_eps, norm_add_one);
}

// General online-softmax FlashAttention supporting sliding_window, attn_logit_softcap,
// per-head learnable_sink_param, arbitrary head_dim_k (up to 1024), head_dim_v (up to 512),
// and both [T, H, D] (standard) and [H, T, D] (MLA head-major) layouts.
template <bool HEAD_MAJOR>
static __global__ void k_attention_general_f16(const float * __restrict__ q,
                                               const uint16_t * __restrict__ k_cache,
                                               const uint16_t * __restrict__ v_cache,
                                               float * __restrict__ out,
                                               int64_t n_tokens, int64_t pos_start,
                                               int64_t n_head, int64_t n_head_kv,
                                               int64_t head_dim_k, int64_t head_dim_v,
                                               int64_t k_stride, int64_t v_stride,
                                               int64_t max_seq, float scale,
                                               int64_t sliding_window, float attn_softcap,
                                               const float * __restrict__ attn_sink,
                                               const int32_t * __restrict__ d_pos) {
    const int64_t h   = blockIdx.x;
    const int64_t tok = blockIdx.y;
    if (h >= n_head || tok >= n_tokens) return;
    const int     warp = threadIdx.x >> 5; // 0..7
    const int     lane = threadIdx.x & 31; // 0..31
    const int64_t p0   = d_pos ? (int64_t) d_pos[0] : pos_start;
    const int64_t qpos = p0 + tok;
    const int64_t k_beg = (sliding_window > 0 && qpos + 1 > sliding_window) ? (qpos - sliding_window + 1) : 0;
    const int64_t hkv  = (h * n_head_kv) / n_head;

    const float * q_vec = HEAD_MAJOR ? (q + (h * n_tokens + tok) * head_dim_k)
                                     : (q + (tok * n_head + h) * head_dim_k);
    const uint16_t * kc_h = k_cache + hkv * max_seq * k_stride;
    const uint16_t * vc_h = v_cache + hkv * max_seq * v_stride;

    // 8 warps x up to 512 dims = 16 KB LDS + shared sQ[576] = 2.3 KB LDS (zero private scratch arrays, zero VGPR bloat!).
    __shared__ float sO[8][512];
    __shared__ float sQ[576];
    __shared__ float sM[8];
    __shared__ float sL[8];

    const bool use_sq = (head_dim_k <= 576);
    if (use_sq) {
        for (int64_t d = threadIdx.x; d < head_dim_k; d += blockDim.x) sQ[d] = q_vec[d];
    }
    for (int64_t d = lane; d < head_dim_v; d += 32) sO[warp][d] = 0.0f;
    __syncthreads();

    float m_w = -1e30f;
    float l_w = 0.0f;
    const float * q_eff = use_sq ? sQ : q_vec;

    if ((head_dim_k & 3) == 0 && (head_dim_v & 3) == 0 && (k_stride & 3) == 0 && (v_stride & 3) == 0) {
        const int64_t dk4 = head_dim_k >> 2;
        const int64_t dv4 = head_dim_v >> 2;
        const float4 * q4 = (const float4 *) q_eff;
        for (int64_t t = k_beg + warp; t <= qpos; t += 8) {
            const uint2 * kt4 = (const uint2 *) (kc_h + t * k_stride);
            float dot = 0.0f;
            for (int64_t c = lane; c < dk4; c += 32) {
                const uint2  ku = kt4[c];
                const float4 qv = q4[c];
                dot += qv.x * dev_fp16_bits_to_f32((uint16_t) (ku.x & 0xFFFFu))
                     + qv.y * dev_fp16_bits_to_f32((uint16_t) (ku.x >> 16))
                     + qv.z * dev_fp16_bits_to_f32((uint16_t) (ku.y & 0xFFFFu))
                     + qv.w * dev_fp16_bits_to_f32((uint16_t) (ku.y >> 16));
            }
            dot = dev_warp_reduce_sum(dot);
            float score = __shfl(dot, 0, WAVE_SIZE) * scale;
            if (attn_softcap > 0.0f) score = attn_softcap * tanhf(score / attn_softcap);

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            const uint2 * vt4 = (const uint2 *) (vc_h + t * v_stride);
            float4 * o4 = (float4 *) sO[warp];
            for (int64_t c = lane; c < dv4; c += 32) {
                const uint2  vu = vt4[c];
                float4 ov = o4[c];
                ov.x = ov.x * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (vu.x & 0xFFFFu));
                ov.y = ov.y * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (vu.x >> 16));
                ov.z = ov.z * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (vu.y & 0xFFFFu));
                ov.w = ov.w * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (vu.y >> 16));
                o4[c] = ov;
            }
            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
    } else {
        for (int64_t t = k_beg + warp; t <= qpos; t += 8) {
            const uint16_t * kt = kc_h + t * k_stride;
            float dot = 0.0f;
            for (int64_t d = lane; d < head_dim_k; d += 32) {
                dot += q_eff[d] * dev_fp16_bits_to_f32(kt[d]);
            }
            dot = dev_warp_reduce_sum(dot);
            float score = __shfl(dot, 0, WAVE_SIZE) * scale;
            if (attn_softcap > 0.0f) score = attn_softcap * tanhf(score / attn_softcap);

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            const uint16_t * vt = vc_h + t * v_stride;
            for (int64_t d = lane; d < head_dim_v; d += 32) {
                sO[warp][d] = sO[warp][d] * alpha + beta * dev_fp16_bits_to_f32(vt[d]);
            }
            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
    }

    if (lane == 0) {
        sM[warp] = m_w;
        sL[warp] = l_w;
    }
    __syncthreads();

    float g_max = -1e30f;
    for (int w = 0; w < 8; ++w) {
        if (sL[w] > 0.0f) g_max = fmaxf(g_max, sM[w]);
    }
    const bool has_sink = (attn_sink != nullptr);
    const float sink_s  = has_sink ? attn_sink[h] : -1e30f;
    if (has_sink) g_max = fmaxf(g_max, sink_s);

    float w_fac[8];
    float g_l = has_sink ? expf(sink_s - g_max) : 0.0f;
    for (int w = 0; w < 8; ++w) {
        w_fac[w] = (sL[w] > 0.0f) ? expf(sM[w] - g_max) : 0.0f;
        g_l += sL[w] * w_fac[w];
    }
    const float inv_l = 1.0f / fmaxf(g_l, 1e-30f);

    float * o_vec = HEAD_MAJOR ? (out + (h * n_tokens + tok) * head_dim_v)
                               : (out + (tok * n_head + h) * head_dim_v);
    for (int64_t d = threadIdx.x; d < head_dim_v; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) acc += sO[w][d] * w_fac[w];
        o_vec[d] = acc * inv_l;
    }
}

void launch_attention_general_f16(const float * q, const uint16_t * k_cache, const uint16_t * v_cache,
                                  float * out, int64_t n_tokens, int64_t pos_start,
                                  int64_t n_head, int64_t n_head_kv,
                                  int64_t head_dim_k, int64_t head_dim_v,
                                  int64_t max_seq, float scale,
                                  int64_t sliding_window, float attn_softcap,
                                  const float * attn_sink, hipStream_t stream,
                                  const int32_t * d_pos) {
    if (n_tokens <= 0 || n_head <= 0) return;
    dim3 grid((uint32_t) n_head, (uint32_t) n_tokens);
    hipLaunchKernelGGL((k_attention_general_f16<false>), grid, dim3(256), 0, stream,
                       q, k_cache, v_cache, out, n_tokens, pos_start,
                       n_head, n_head_kv, head_dim_k, head_dim_v, head_dim_k, head_dim_v,
                       max_seq, scale, sliding_window, attn_softcap, attn_sink, d_pos);
}

// DeepSeek / HY4 MLA: rotate Q_pe [T, H, nope+rope] & K_pe + RMSNorm c_kv -> store compressed [c_kv | k_pe] FP16 KV!
static __global__ void k_mla_rope_and_kv_store(float * __restrict__ q_full, float * __restrict__ kv_a,
                                               const float * __restrict__ kv_a_norm_w, float norm_eps,
                                               uint16_t * __restrict__ kv_mla_cache,
                                               int64_t n_tokens, int64_t pos_start,
                                               int64_t n_head, int64_t qk_nope_dim,
                                               int64_t kv_lora_rank, int64_t qk_rope_dim,
                                               RopeScalingParams rp, int64_t max_seq,
                                               const int32_t * __restrict__ d_pos) {
    const int64_t tok = blockIdx.y;
    const int64_t h   = blockIdx.x; // 0..n_head-1 => Q head; n_head => compressed KV row!
    if (tok >= n_tokens) return;
    const int64_t p0   = d_pos ? (int64_t) d_pos[0] : pos_start;
    const int64_t pos  = p0 + tok;
    const int64_t half = qk_rope_dim / 2;

    auto rope_cs = [&](int64_t p, float & c, float & s) {
        float angle;
        if (rp.scaling_type == 0u) {
            const float inv_f = exp2f(-log2f(rp.freq_base) * ((float) (2 * p) / (float) qk_rope_dim));
            angle = (float) pos * inv_f;
        } else {
            angle = (float) ((double) pos * dev_rope_inv_freq((int) p, (int) qk_rope_dim, rp));
        }
        sincosf(angle, &s, &c);
    };

    if (h < n_head) {
        const int64_t qk_dim = qk_nope_dim + qk_rope_dim;
        float * q_pe = q_full + (tok * n_head + h) * qk_dim + qk_nope_dim;
        for (int64_t p = threadIdx.x; p < half; p += blockDim.x) {
            float c, s;
            rope_cs(p, c, s);
            const int64_t i0 = rp.interleaved ? (2 * p)     : p;
            const int64_t i1 = rp.interleaved ? (2 * p + 1) : (p + half);
            const float v0 = q_pe[i0], v1 = q_pe[i1];
            q_pe[i0] = v0 * c - v1 * s;
            q_pe[i1] = v0 * s + v1 * c;
        }
    } else if (h == n_head) {
        const int64_t kv_dim = kv_lora_rank + qk_rope_dim;
        float * row  = kv_a + tok * kv_dim;
        float * c_kv = row;
        float * k_pe = row + kv_lora_rank;
        // RMSNorm on c_kv[0..kv_lora_rank-1]
        float ss = 0.0f;
        for (int64_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) ss += c_kv[d] * c_kv[d];
        __shared__ float s_red[8];
        ss = dev_warp_reduce_sum(ss);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x < 32) {
            const int nw = blockDim.x >> 5;
            float vv = (threadIdx.x < nw) ? s_red[threadIdx.x] : 0.0f;
            vv = dev_warp_reduce_sum(vv);
            if (threadIdx.x == 0) s_red[0] = rsqrtf(vv / (float) kv_lora_rank + norm_eps);
        }
        __syncthreads();
        const float inv = s_red[0];
        if (pos >= 0 && pos < max_seq) {
            uint16_t * dst = kv_mla_cache + pos * kv_dim;
            for (int64_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
                const float v = c_kv[d] * inv * (kv_a_norm_w ? kv_a_norm_w[d] : 1.0f);
                c_kv[d] = v;
                dst[d]  = dev_f32_to_fp16_bits(v);
            }
            for (int64_t p = threadIdx.x; p < half; p += blockDim.x) {
                float c, s;
                rope_cs(p, c, s);
                const int64_t i0 = rp.interleaved ? (2 * p)     : p;
                const int64_t i1 = rp.interleaved ? (2 * p + 1) : (p + half);
                const float v0 = k_pe[i0], v1 = k_pe[i1];
                const float r0 = v0 * c - v1 * s;
                const float r1 = v0 * s + v1 * c;
                k_pe[i0] = r0;
                k_pe[i1] = r1;
                dst[kv_lora_rank + i0] = dev_f32_to_fp16_bits(r0);
                dst[kv_lora_rank + i1] = dev_f32_to_fp16_bits(r1);
            }
        }
    }
}

void launch_mla_rope_and_kv_store(float * q_full, float * kv_a,
                                  const float * kv_a_norm_w, float norm_eps,
                                  uint16_t * kv_mla_cache,
                                  int64_t n_tokens, int64_t pos_start,
                                  int64_t n_head, int64_t qk_nope_dim,
                                  int64_t kv_lora_rank, int64_t qk_rope_dim,
                                  const RopeScalingParams & rp, int64_t max_seq,
                                  hipStream_t stream, const int32_t * d_pos) {
    if (n_tokens <= 0) return;
    dim3 grid((uint32_t) (n_head + 1), (uint32_t) n_tokens);
    hipLaunchKernelGGL(k_mla_rope_and_kv_store, grid, dim3(256), 0, stream,
                       q_full, kv_a, kv_a_norm_w, norm_eps, kv_mla_cache,
                       n_tokens, pos_start, n_head, qk_nope_dim, kv_lora_rank, qk_rope_dim,
                       rp, max_seq, d_pos);
}

static __global__ void k_mla_pack_q_nope_bf16(const float * __restrict__ q_full,
                                              uint16_t * __restrict__ q_nope_bf16,
                                              float * __restrict__ q_comb_f32,
                                              int64_t n_tokens, int64_t n_head,
                                              int64_t qk_nope_dim, int64_t kv_lora_rank, int64_t qk_rope_dim) {
    // q_full: [T, H, nope+rope] -> q_nope_bf16: [H, T, nope], and copies q_pe into q_comb_f32[H, T, kv_lora..kv_lora+rope)
    const int64_t h = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (h >= n_head || t >= n_tokens) return;
    const int64_t qk_dim = qk_nope_dim + qk_rope_dim;
    const int64_t c_dim  = kv_lora_rank + qk_rope_dim;
    const float * src = q_full + (t * n_head + h) * qk_dim;
    uint16_t * dst_n  = q_nope_bf16 + (h * n_tokens + t) * qk_nope_dim;
    float *    dst_pe = q_comb_f32  + (h * n_tokens + t) * c_dim + kv_lora_rank;
    for (int64_t d = threadIdx.x; d < qk_nope_dim; d += blockDim.x) dst_n[d] = dev_f32_to_bf16_bits(src[d]);
    for (int64_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) dst_pe[d] = src[qk_nope_dim + d];
}

static __global__ void k_mla_unpack_o_and_gate(const float * __restrict__ o_hm,
                                               const float * __restrict__ mla_gate,
                                               float * __restrict__ out_tm,
                                               int64_t n_tokens, int64_t n_head, int64_t v_head_dim) {
    // o_hm: [H, T, v_head_dim] -> out_tm: [T, H, v_head_dim] (* sigmoid(mla_gate) if gated_mla!)
    const int64_t h = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (h >= n_head || t >= n_tokens) return;
    const float * src = o_hm + (h * n_tokens + t) * v_head_dim;
    const int64_t off = (t * n_head + h) * v_head_dim;
    float * dst = out_tm + off;
    const float * g = mla_gate ? (mla_gate + off) : nullptr;
    for (int64_t d = threadIdx.x; d < v_head_dim; d += blockDim.x) {
        float v = src[d];
        if (g) v *= 1.0f / (1.0f + expf(-g[d]));
        dst[d] = v;
    }
}

// Direct zero-dequant fused MLA Q-absorption for T=1..16:
//   q_comb[h, t, c] = alpha_w * sum_{d=0..nope-1} q_full[t, h, d] * W_uk[h, d, c]
//   q_comb[h, t, kv_lora + r] = q_full[t, h, nope + r]
// Supports Q8_0 (FMT=0), BF16 (FMT=1), F16 (FMT=2), F32 (FMT=3) row-major W_kv_b.
// Grid: (kv_lora_rank / 32, n_head), Block: (32, 4). 100% HIP-Graph capturable, zero rocBLAS!
template <int FMT, int MAX_T>
static __global__ void k_mla_absorb_q_t16(const float * __restrict__ q_full,
                                          const uint8_t * __restrict__ w_kv_b,
                                          float * __restrict__ q_comb_f32,
                                          int64_t n_tokens, int64_t n_head,
                                          int64_t qk_nope_dim, int64_t kv_lora_rank,
                                          int64_t qk_rope_dim, int64_t v_head_dim,
                                          float alpha_w) {
    const int64_t bk   = blockIdx.x;
    const int64_t h    = blockIdx.y;
    const int     lane = threadIdx.x; // 0..31 -> c = bk*32 + lane
    const int     warp = threadIdx.y; // 0..3 splits d in [0..qk_nope_dim)
    if (h >= n_head) return;

    const int64_t qk_dim   = qk_nope_dim + qk_rope_dim;
    const int64_t kv_dim   = kv_lora_rank + qk_rope_dim;
    const int64_t c        = bk * 32 + lane;
    const int64_t row_base = h * (qk_nope_dim + v_head_dim);
    const size_t  row_b    = (FMT == 0) ? (size_t) (kv_lora_rank / 32) * 34u
                           : (FMT == 3) ? (size_t) kv_lora_rank * 4u
                                        : (size_t) kv_lora_rank * 2u;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int64_t d = warp; d < qk_nope_dim; d += 4) {
        const uint8_t * wr = w_kv_b + (size_t) (row_base + d) * row_b;
        float wv = 0.0f;
        if constexpr (FMT == 0) {
            const uint8_t * blk = wr + (size_t) bk * 34u;
            float ds = 0.0f;
            if (lane == 0) {
                const uint16_t db = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                ds = dev_fp16_bits_to_f32(db);
            }
            ds = __shfl(ds, 0, WAVE_SIZE);
            wv = ds * (float) ((const int8_t *) (blk + 2))[lane];
        } else if constexpr (FMT == 1) {
            wv = dev_bf16_bits_to_f32(((const uint16_t *) wr)[c]);
        } else if constexpr (FMT == 2) {
            wv = dev_fp16_bits_to_f32(((const uint16_t *) wr)[c]);
        } else {
            wv = ((const float *) wr)[c];
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tokens) {
                acc[t] += q_full[((int64_t) t * n_head + h) * qk_dim + d] * wv;
            }
        }
    }

    __shared__ float s_red[4][32];
    for (int t = 0; t < (int) n_tokens; ++t) {
        s_red[warp][lane] = acc[t];
        __syncthreads();
        if (warp == 0) {
            const float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            q_comb_f32[(h * n_tokens + t) * kv_dim + c] = sum * alpha_w;
        }
        __syncthreads();
    }

    // Copy Q_pe into q_comb_f32[h, t, kv_lora .. kv_lora + qk_rope) from block 0 (zero extra launch!).
    if (bk == 0) {
        const int tid = warp * 32 + lane;
        for (int t = 0; t < (int) n_tokens; ++t) {
            const float * qpe = q_full + ((int64_t) t * n_head + h) * qk_dim + qk_nope_dim;
            float *       dst = q_comb_f32 + (h * n_tokens + t) * kv_dim + kv_lora_rank;
            for (int64_t r = tid; r < qk_rope_dim; r += 128) dst[r] = qpe[r];
        }
    }
}

// Direct zero-dequant fused MLA V-unabsorption + unpack + optional HY4 sigmoid gate for T=1..16:
//   out_f32[t, h, v] = (alpha_w * sum_{c=0..kv_lora-1} o_lat[h, t, c] * W_uv[h, v, c]) [* sigmoid(mla_gate)]
// Grid: ((v_head_dim + 3) / 4, n_head), Block: (32, 4). 100% HIP-Graph capturable, zero rocBLAS!
template <int FMT, int MAX_T>
static __global__ void k_mla_unabsorb_o_t16(const float * __restrict__ o_lat_f32,
                                            const uint8_t * __restrict__ w_kv_b,
                                            const float * __restrict__ mla_gate,
                                            float * __restrict__ out_f32,
                                            int64_t n_tokens, int64_t n_head,
                                            int64_t qk_nope_dim, int64_t kv_lora_rank,
                                            int64_t v_head_dim, float alpha_w) {
    const int64_t h    = blockIdx.y;
    const int     lane = threadIdx.x; // 0..31
    const int     warp = threadIdx.y; // 0..3 -> 4 v-rows per block
    const int64_t v    = (int64_t) blockIdx.x * 4 + warp;
    if (h >= n_head || v >= v_head_dim) return;

    const int64_t row_idx = h * (qk_nope_dim + v_head_dim) + qk_nope_dim + v;
    const int64_t nbk     = kv_lora_rank / 32;
    const size_t  row_b   = (FMT == 0) ? (size_t) nbk * 34u
                          : (FMT == 3) ? (size_t) kv_lora_rank * 4u
                                       : (size_t) kv_lora_rank * 2u;
    const uint8_t * wr    = w_kv_b + (size_t) row_idx * row_b;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int64_t bk = 0; bk < nbk; ++bk) {
        const int64_t c = bk * 32 + lane;
        float wv = 0.0f;
        if constexpr (FMT == 0) {
            const uint8_t * blk = wr + (size_t) bk * 34u;
            float ds = 0.0f;
            if (lane == 0) {
                const uint16_t db = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                ds = dev_fp16_bits_to_f32(db);
            }
            ds = __shfl(ds, 0, WAVE_SIZE);
            wv = ds * (float) ((const int8_t *) (blk + 2))[lane];
        } else if constexpr (FMT == 1) {
            wv = dev_bf16_bits_to_f32(((const uint16_t *) wr)[c]);
        } else if constexpr (FMT == 2) {
            wv = dev_fp16_bits_to_f32(((const uint16_t *) wr)[c]);
        } else {
            wv = ((const float *) wr)[c];
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tokens) {
                acc[t] += o_lat_f32[(h * n_tokens + t) * kv_lora_rank + c] * wv;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tokens) {
            float sum = dev_warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float val = sum * alpha_w;
                const int64_t off = ((int64_t) t * n_head + h) * v_head_dim + v;
                if (mla_gate) val *= 1.0f / (1.0f + expf(-mla_gate[off]));
                out_f32[off] = val;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Multi-Head Cooperative Split-KV MLA Decode (FlashMLA-style Shared-KV Load!)
// Grid: ((n_head + H_GRP - 1) / H_GRP, n_tokens, n_splits), Block: (32, H_GRP).
// All H_GRP (=10) Q-heads in a workgroup cooperatively load each compressed KV
// latent vector ONCE into LDS sK[kv_dim], cutting long-context DRAM traffic by
// up to 10x (2x instead of 20x for GLM-4.7-Flash)! 100% HIP-Graph capturable.
// -----------------------------------------------------------------------------
template <int H_GRP>
static __global__ void k_mla_splitkv_part_mqa(const float * __restrict__ q_comb,
                                              const uint16_t * __restrict__ kv_mla_cache,
                                              float * __restrict__ part_buf,
                                              int64_t n_tokens, int64_t pos_start,
                                              int64_t n_head, int64_t kv_dim,
                                              int64_t kv_lora_rank, int64_t max_seq,
                                              int n_splits, float scale,
                                              int64_t sliding_window, float attn_softcap,
                                              const int32_t * __restrict__ d_pos) {
    const int64_t h0  = (int64_t) blockIdx.x * H_GRP;
    const int64_t tok = blockIdx.y;
    const int     sp  = (int) blockIdx.z;
    const int     lane = threadIdx.x; // 0..31
    const int     w    = threadIdx.y; // 0..H_GRP-1
    const int     tid  = w * WAVE_SIZE + lane;
    const int     n_th = H_GRP * WAVE_SIZE;
    const int64_t h    = h0 + w;
    if (tok >= n_tokens || sp >= n_splits) return;

    const int64_t p0    = d_pos ? (int64_t) d_pos[0] : pos_start;
    const int64_t qpos  = p0 + tok;
    const int64_t k_beg = (sliding_window > 0 && qpos + 1 > sliding_window) ? (qpos - sliding_window + 1) : 0;
    const int64_t k_len = qpos - k_beg + 1;
    const int64_t chunk = (k_len + n_splits - 1) / n_splits;
    const int64_t t_beg = k_beg + (int64_t) sp * chunk;
    const int64_t t_end = min(qpos + 1, t_beg + chunk);

    const int64_t p_stride = kv_lora_rank + 2;
    if (t_beg >= t_end) {
        if (h < n_head && lane == 0) {
            float * dst = part_buf + ((h * n_tokens + tok) * n_splits + sp) * p_stride;
            dst[kv_lora_rank]     = -1e30f;
            dst[kv_lora_rank + 1] = 0.0f;
        }
        return;
    }

    // 22.8 KB LDS for H_GRP=10 (sO[10][512] = 20.5 KB + sK[576] = 2.3 KB -> 2 blocks/CU = 20 waves/CU!)
    __shared__ float sO[H_GRP][512];
    __shared__ float sK[576];

    const bool active_h = (h < n_head);
    const float * q_vec = active_h ? (q_comb + (h * n_tokens + tok) * kv_dim) : nullptr;
    if (active_h) {
        for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) sO[w][d] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const bool vec4_ok = ((kv_dim & 3) == 0 && (kv_lora_rank & 3) == 0);
    const int64_t dk4  = kv_dim >> 2;
    const int64_t dv4  = kv_lora_rank >> 2;
    const float4 * q4  = (const float4 *) q_vec;
    const float4 * sk4 = (const float4 *) sK;
    float4 *       o4  = (float4 *) sO[w];

    for (int64_t t = t_beg; t < t_end; ++t) {
        // ALL H_GRP warps cooperatively load ONE compressed KV vector from DRAM -> LDS sK!
        const uint16_t * kt = kv_mla_cache + t * kv_dim;
        if (vec4_ok) {
            const uint2 * kt4 = (const uint2 *) kt;
            float4 * sk4_w    = (float4 *) sK;
            for (int64_t c = tid; c < dk4; c += n_th) {
                const uint2 ku = kt4[c];
                float4 fv;
                fv.x = dev_fp16_bits_to_f32((uint16_t) (ku.x & 0xFFFFu));
                fv.y = dev_fp16_bits_to_f32((uint16_t) (ku.x >> 16));
                fv.z = dev_fp16_bits_to_f32((uint16_t) (ku.y & 0xFFFFu));
                fv.w = dev_fp16_bits_to_f32((uint16_t) (ku.y >> 16));
                sk4_w[c] = fv;
            }
        } else {
            for (int64_t d = tid; d < kv_dim; d += n_th) sK[d] = dev_fp16_bits_to_f32(kt[d]);
        }
        __syncthreads();

        if (active_h) {
            float dot = 0.0f;
            if (vec4_ok) {
                for (int64_t c = lane; c < dk4; c += WAVE_SIZE) {
                    const float4 qv = q4[c];
                    const float4 kv = sk4[c];
                    dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            } else {
                for (int64_t d = lane; d < kv_dim; d += WAVE_SIZE) dot += q_vec[d] * sK[d];
            }
            dot = dev_warp_reduce_sum(dot);
            float score = __shfl(dot, 0, WAVE_SIZE) * scale;
            if (attn_softcap > 0.0f) score = attn_softcap * tanhf(score / attn_softcap);

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            if (vec4_ok) {
                for (int64_t c = lane; c < dv4; c += WAVE_SIZE) {
                    const float4 kv = sk4[c];
                    float4 ov = o4[c];
                    ov.x = ov.x * alpha + beta * kv.x;
                    ov.y = ov.y * alpha + beta * kv.y;
                    ov.z = ov.z * alpha + beta * kv.z;
                    ov.w = ov.w * alpha + beta * kv.w;
                    o4[c] = ov;
                }
            } else {
                for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) {
                    sO[w][d] = sO[w][d] * alpha + beta * sK[d];
                }
            }
            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
        __syncthreads();
    }

    if (active_h) {
        float * dst = part_buf + ((h * n_tokens + tok) * n_splits + sp) * p_stride;
        for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) dst[d] = sO[w][d];
        if (lane == 0) {
            dst[kv_lora_rank]     = m_w;
            dst[kv_lora_rank + 1] = l_w;
        }
    }
}

static __global__ void k_mla_splitkv_part(const float * __restrict__ q_comb,
                                          const uint16_t * __restrict__ kv_mla_cache,
                                          float * __restrict__ part_buf,
                                          int64_t n_tokens, int64_t pos_start,
                                          int64_t n_head, int64_t kv_dim,
                                          int64_t kv_lora_rank, int64_t max_seq,
                                          int n_splits, float scale,
                                          int64_t sliding_window, float attn_softcap,
                                          const int32_t * __restrict__ d_pos) {
    const int64_t h   = blockIdx.x;
    const int64_t tok = blockIdx.y;
    const int     sp  = (int) blockIdx.z;
    if (h >= n_head || tok >= n_tokens || sp >= n_splits) return;

    const int lane       = threadIdx.x; // 0..31
    const int64_t p0     = d_pos ? (int64_t) d_pos[0] : pos_start;
    const int64_t qpos   = p0 + tok;
    const int64_t k_beg  = (sliding_window > 0 && qpos + 1 > sliding_window) ? (qpos - sliding_window + 1) : 0;
    const int64_t k_len  = qpos - k_beg + 1;
    const int64_t chunk  = (k_len + n_splits - 1) / n_splits;
    const int64_t t_beg  = k_beg + (int64_t) sp * chunk;
    const int64_t t_end  = min(qpos + 1, t_beg + chunk);

    const int64_t p_stride = kv_lora_rank + 2;
    float * dst = part_buf + ((h * n_tokens + tok) * n_splits + sp) * p_stride;
    if (t_beg >= t_end) {
        if (lane == 0) {
            dst[kv_lora_rank]     = -1e30f;
            dst[kv_lora_rank + 1] = 0.0f;
        }
        return;
    }

    // 4.3 KB total LDS per 1-wave block -> max wave occupancy on all AMD GPUs!
    __shared__ float sQ[576];
    __shared__ float sO[512];

    const float * q_vec = q_comb + (h * n_tokens + tok) * kv_dim;
    const bool use_sq   = (kv_dim <= 576);
    if (use_sq) {
        for (int64_t d = lane; d < kv_dim; d += WAVE_SIZE) sQ[d] = q_vec[d];
    }
    for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) sO[d] = 0.0f;
    const float * q_eff = use_sq ? sQ : q_vec;

    float m_w = -1e30f;
    float l_w = 0.0f;
    if ((kv_dim & 3) == 0 && (kv_lora_rank & 3) == 0) {
        const int64_t dk4 = kv_dim >> 2;
        const int64_t dv4 = kv_lora_rank >> 2;
        const float4 * q4 = (const float4 *) q_eff;
        float4 * o4       = (float4 *) sO;
        for (int64_t t = t_beg; t < t_end; ++t) {
            const uint2 * kt4 = (const uint2 *) (kv_mla_cache + t * kv_dim);
            float dot = 0.0f;
            for (int64_t c = lane; c < dk4; c += WAVE_SIZE) {
                const uint2  ku = kt4[c];
                const float4 qv = q4[c];
                dot += qv.x * dev_fp16_bits_to_f32((uint16_t) (ku.x & 0xFFFFu))
                     + qv.y * dev_fp16_bits_to_f32((uint16_t) (ku.x >> 16))
                     + qv.z * dev_fp16_bits_to_f32((uint16_t) (ku.y & 0xFFFFu))
                     + qv.w * dev_fp16_bits_to_f32((uint16_t) (ku.y >> 16));
            }
            dot = dev_warp_reduce_sum(dot);
            float score = __shfl(dot, 0, WAVE_SIZE) * scale;
            if (attn_softcap > 0.0f) score = attn_softcap * tanhf(score / attn_softcap);

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            for (int64_t c = lane; c < dv4; c += WAVE_SIZE) {
                const uint2 ku = kt4[c];
                float4 ov = o4[c];
                ov.x = ov.x * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (ku.x & 0xFFFFu));
                ov.y = ov.y * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (ku.x >> 16));
                ov.z = ov.z * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (ku.y & 0xFFFFu));
                ov.w = ov.w * alpha + beta * dev_fp16_bits_to_f32((uint16_t) (ku.y >> 16));
                o4[c] = ov;
            }
            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
    } else {
        for (int64_t t = t_beg; t < t_end; ++t) {
            const uint16_t * kt = kv_mla_cache + t * kv_dim;
            float dot = 0.0f;
            for (int64_t d = lane; d < kv_dim; d += WAVE_SIZE) {
                dot += q_eff[d] * dev_fp16_bits_to_f32(kt[d]);
            }
            dot = dev_warp_reduce_sum(dot);
            float score = __shfl(dot, 0, WAVE_SIZE) * scale;
            if (attn_softcap > 0.0f) score = attn_softcap * tanhf(score / attn_softcap);
            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) {
                sO[d] = sO[d] * alpha + beta * dev_fp16_bits_to_f32(kt[d]);
            }
            l_w = l_w * alpha + beta;
            m_w = m_new;
        }
    }

    for (int64_t d = lane; d < kv_lora_rank; d += WAVE_SIZE) dst[d] = sO[d];
    if (lane == 0) {
        dst[kv_lora_rank]     = m_w;
        dst[kv_lora_rank + 1] = l_w;
    }
}

static __global__ void k_mla_splitkv_reduce(const float * __restrict__ part_buf,
                                            float * __restrict__ o_lat_f32,
                                            int64_t n_tokens, int64_t n_head,
                                            int64_t kv_lora_rank, int n_splits,
                                            const float * __restrict__ attn_sink) {
    const int64_t h   = blockIdx.x;
    const int64_t tok = blockIdx.y;
    if (h >= n_head || tok >= n_tokens) return;
    const int tid = threadIdx.x;
    const int64_t p_stride = kv_lora_rank + 2;
    const float * base = part_buf + (h * n_tokens + tok) * n_splits * p_stride;

    __shared__ float sM[64];
    __shared__ float sL[64];
    __shared__ float sW[64];
    __shared__ float sInvL;

    if (tid < n_splits) {
        sM[tid] = base[(int64_t) tid * p_stride + kv_lora_rank];
        sL[tid] = base[(int64_t) tid * p_stride + kv_lora_rank + 1];
    }
    __syncthreads();

    if (tid == 0) {
        float g_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (sL[sp] > 0.0f) g_max = fmaxf(g_max, sM[sp]);
        }
        const bool has_sink = (attn_sink != nullptr);
        const float sink_s  = has_sink ? attn_sink[h] : -1e30f;
        if (has_sink) g_max = fmaxf(g_max, sink_s);
        float g_l = has_sink ? expf(sink_s - g_max) : 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = (sL[sp] > 0.0f) ? expf(sM[sp] - g_max) : 0.0f;
            sW[sp] = w;
            g_l += sL[sp] * w;
        }
        sInvL = 1.0f / fmaxf(g_l, 1e-30f);
    }
    __syncthreads();

    const float inv_l = sInvL;
    float * out = o_lat_f32 + (h * n_tokens + tok) * kv_lora_rank;
    for (int64_t d = tid; d < kv_lora_rank; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = sW[sp];
            if (w > 0.0f) acc += base[(int64_t) sp * p_stride + d] * w;
        }
        out[d] = acc * inv_l;
    }
}

// -----------------------------------------------------------------------------
// WMMA Tensor-Core Tiled FlashMLA Prefill Helpers (rocBLAS BF16 Q@K^T + P@V)
// -----------------------------------------------------------------------------
static __global__ void k_mla_slice_q_f32_to_bf16(const float * __restrict__ q_comb_f32,
                                                 uint16_t * __restrict__ q_bf16,
                                                 int64_t n_head, int64_t nt, int64_t q0,
                                                 int64_t nq, int64_t kv_dim) {
    const int64_t h = blockIdx.x;
    const int64_t q = blockIdx.y;
    if (h >= n_head || q >= nq) return;
    const float * src = q_comb_f32 + (h * nt + (q0 + q)) * kv_dim;
    uint16_t *    dst = q_bf16     + (h * nq + q) * kv_dim;
    for (int64_t d = threadIdx.x; d < kv_dim; d += blockDim.x) dst[d] = dev_f32_to_bf16_bits(src[d]);
}

static __global__ void k_mla_init_prefill_state(float * __restrict__ m_run,
                                                float * __restrict__ l_run,
                                                float * __restrict__ o_lat_f32,
                                                int64_t n_head, int64_t nt, int64_t q0,
                                                int64_t nq, int64_t kv_lora_rank) {
    const int64_t h = blockIdx.x;
    const int64_t q = blockIdx.y;
    if (h >= n_head || q >= nq) return;
    if (threadIdx.x == 0) {
        m_run[h * nq + q] = -1e30f;
        l_run[h * nq + q] = 0.0f;
    }
    float * o = o_lat_f32 + (h * nt + (q0 + q)) * kv_lora_rank;
    for (int64_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) o[d] = 0.0f;
}

static __global__ void k_mla_fp16_to_bf16_tile(const uint16_t * __restrict__ src_fp16,
                                               uint16_t * __restrict__ dst_bf16,
                                               int64_t n_elems) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) dst_bf16[i] = dev_f32_to_bf16_bits(dev_fp16_bits_to_f32(src_fp16[i]));
}

static __global__ void k_mla_tile_softmax_rescale(const float * __restrict__ s_f32,
                                                  uint16_t * __restrict__ p_bf16,
                                                  float * __restrict__ m_run,
                                                  float * __restrict__ l_run,
                                                  float * __restrict__ o_lat_f32,
                                                  int64_t n_head, int64_t nt, int64_t q0, int64_t nq,
                                                  int64_t q_pos_base, int64_t k0, int64_t nk,
                                                  int64_t kv_lora_rank, int64_t sliding_window,
                                                  float attn_softcap) {
    const int64_t q = blockIdx.x;
    const int64_t h = blockIdx.y;
    if (q >= nq || h >= n_head) return;

    const int64_t qpos  = q_pos_base + q;
    const int64_t k_beg = (sliding_window > 0 && qpos + 1 > sliding_window) ? (qpos - sliding_window + 1) : 0;
    const float * s_row = s_f32  + (h * nq + q) * nk;
    uint16_t *    p_row = p_bf16 + (h * nq + q) * nk;

    float lmax = -1e30f;
    for (int64_t j = threadIdx.x; j < nk; j += blockDim.x) {
        const int64_t kp = k0 + j;
        if (kp >= k_beg && kp <= qpos) {
            float sv = s_row[j];
            if (attn_softcap > 0.0f) sv = attn_softcap * tanhf(sv / attn_softcap);
            lmax = fmaxf(lmax, sv);
        }
    }
    __shared__ float s_red[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    lmax = dev_warp_reduce_max(lmax);
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tm = -1e30f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tm = fmaxf(tm, s_red[w]);
        s_red[0] = tm;
    }
    __syncthreads();
    const float tile_max = s_red[0];

    const float m_old = m_run[h * nq + q];
    const float l_old = l_run[h * nq + q];
    if (tile_max <= -1e29f) {
        for (int64_t j = threadIdx.x; j < nk; j += blockDim.x) p_row[j] = 0u;
        return;
    }
    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;

    if (l_old > 0.0f && alpha != 1.0f) {
        float * o = o_lat_f32 + (h * nt + (q0 + q)) * kv_lora_rank;
        for (int64_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) o[d] *= alpha;
    }

    float lsum = 0.0f;
    for (int64_t j = threadIdx.x; j < nk; j += blockDim.x) {
        const int64_t kp = k0 + j;
        float pv = 0.0f;
        if (kp >= k_beg && kp <= qpos) {
            float sv = s_row[j];
            if (attn_softcap > 0.0f) sv = attn_softcap * tanhf(sv / attn_softcap);
            pv = expf(sv - m_new);
            lsum += pv;
        }
        p_row[j] = dev_f32_to_bf16_bits(pv);
    }
    lsum = dev_warp_reduce_sum(lsum);
    if (lane == 0) s_red[warp] = lsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) ts += s_red[w];
        m_run[h * nq + q] = m_new;
        l_run[h * nq + q] = l_old * alpha + ts;
    }
}

static __global__ void k_mla_tile_norm_o(float * __restrict__ o_lat_f32,
                                         const float * __restrict__ m_run,
                                         const float * __restrict__ l_run,
                                         const float * __restrict__ attn_sink,
                                         int64_t n_head, int64_t nt, int64_t q0,
                                         int64_t nq, int64_t kv_lora_rank) {
    const int64_t q = blockIdx.x;
    const int64_t h = blockIdx.y;
    if (q >= nq || h >= n_head) return;
    float l = l_run[h * nq + q];
    float fac = 1.0f;
    if (attn_sink != nullptr) {
        const float m = m_run[h * nq + q];
        const float s = attn_sink[h];
        const float gm = fmaxf(m, s);
        const float w_o = (l > 0.0f) ? expf(m - gm) : 0.0f;
        const float g_l = l * w_o + expf(s - gm);
        fac = w_o / fmaxf(g_l, 1e-30f);
    } else {
        fac = 1.0f / fmaxf(l, 1e-30f);
    }
    float * o = o_lat_f32 + (h * nt + (q0 + q)) * kv_lora_rank;
    for (int64_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) o[d] *= fac;
}

void launch_mla_absorb_attention_f16(KernelContext & kctx,
                                     const float * q_full,
                                     const uint16_t * kv_mla_cache,
                                     const DeviceTensor & W_kv_b,
                                     float * out_f32,
                                     int64_t n_tokens, int64_t pos_start,
                                     int64_t n_head, int64_t qk_nope_dim,
                                     int64_t kv_lora_rank, int64_t qk_rope_dim,
                                     int64_t v_head_dim, int64_t max_seq,
                                     float scale, int64_t sliding_window,
                                     float attn_softcap, const float * attn_sink,
                                     const float * mla_gate_f32,
                                     hipStream_t stream, const int32_t * d_pos) {
    if (n_tokens <= 0 || n_head <= 0) return;
    const int64_t kv_b_rows = n_head * (qk_nope_dim + v_head_dim);
    const int64_t kv_dim    = kv_lora_rank + qk_rope_dim;
    const int64_t qk_dim    = qk_nope_dim + qk_rope_dim;

    // FAST ZERO-DEQUANT ZERO-ROCBLAS PATH for T=1..16 decode/verify (reads Q8_0/BF16/F16/F32 W_kv_b directly!).
    const int fmt = (W_kv_b.type == TensorType::Q8_0) ? 0
                  : (W_kv_b.type == TensorType::BF16) ? 1
                  : (W_kv_b.type == TensorType::F16)  ? 2
                  : (W_kv_b.type == TensorType::F32)  ? 3 : -1;
    const size_t f32_need_fast = (size_t) n_head * (size_t) n_tokens * (size_t) (kv_dim + kv_lora_rank);
    if (n_tokens <= 16 && fmt >= 0 && W_kv_b.layout == WeightLayout::GGUF_ROW_MAJOR &&
        (kv_lora_rank % 32 == 0) && kctx.fwht_buf != nullptr && kctx.fwht_elems >= f32_need_fast) {
        float * q_comb_f32 = kctx.fwht_buf;
        float * o_lat_f32  = q_comb_f32 + (size_t) n_head * (size_t) n_tokens * (size_t) kv_dim;
        float * part_buf   = o_lat_f32  + (size_t) n_head * (size_t) n_tokens * (size_t) kv_lora_rank;
        const int n_splits = (n_tokens == 1) ? 64 : ((n_tokens <= 4) ? 32 : 16);
        const size_t part_need = (size_t) n_head * (size_t) n_tokens * (size_t) n_splits * (size_t) (kv_lora_rank + 2);
        const bool use_splitkv = (kv_lora_rank <= 512 && kctx.fwht_elems >= f32_need_fast + part_need);
        const bool use_mqa_grp = (use_splitkv && kv_dim <= 576 && n_head >= 4);

        const float alpha_w = W_kv_b.tensor_scale;
        const uint8_t * w_ptr = (const uint8_t *) W_kv_b.ptr;
        dim3 grid_q((uint32_t) (kv_lora_rank / 32), (uint32_t) n_head);
        dim3 grid_o((uint32_t) ((v_head_dim + 3) / 4), (uint32_t) n_head);

        auto run_fast = [&](auto fmt_tag, auto mt_tag) {
            constexpr int F  = decltype(fmt_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            hipLaunchKernelGGL((k_mla_absorb_q_t16<F, MT>), grid_q, dim3(32, 4), 0, stream,
                               q_full, w_ptr, q_comb_f32, n_tokens, n_head,
                               qk_nope_dim, kv_lora_rank, qk_rope_dim, v_head_dim, alpha_w);
            if (use_mqa_grp) {
                constexpr int H_GRP = 10;
                hipLaunchKernelGGL((k_mla_splitkv_part_mqa<H_GRP>),
                                   dim3((uint32_t) ((n_head + H_GRP - 1) / H_GRP), (uint32_t) n_tokens, (uint32_t) n_splits),
                                   dim3(WAVE_SIZE, H_GRP), 0, stream,
                                   q_comb_f32, kv_mla_cache, part_buf,
                                   n_tokens, pos_start, n_head, kv_dim, kv_lora_rank, max_seq,
                                   n_splits, scale, sliding_window, attn_softcap, d_pos);
                hipLaunchKernelGGL(k_mla_splitkv_reduce,
                                   dim3((uint32_t) n_head, (uint32_t) n_tokens),
                                   dim3(128), 0, stream,
                                   part_buf, o_lat_f32, n_tokens, n_head, kv_lora_rank, n_splits, attn_sink);
            } else if (use_splitkv) {
                hipLaunchKernelGGL(k_mla_splitkv_part,
                                   dim3((uint32_t) n_head, (uint32_t) n_tokens, (uint32_t) n_splits),
                                   dim3(WAVE_SIZE), 0, stream,
                                   q_comb_f32, kv_mla_cache, part_buf,
                                   n_tokens, pos_start, n_head, kv_dim, kv_lora_rank, max_seq,
                                   n_splits, scale, sliding_window, attn_softcap, d_pos);
                hipLaunchKernelGGL(k_mla_splitkv_reduce,
                                   dim3((uint32_t) n_head, (uint32_t) n_tokens),
                                   dim3(128), 0, stream,
                                   part_buf, o_lat_f32, n_tokens, n_head, kv_lora_rank, n_splits, attn_sink);
            } else {
                hipLaunchKernelGGL((k_attention_general_f16<true>), dim3((uint32_t) n_head, (uint32_t) n_tokens), dim3(256), 0, stream,
                                   q_comb_f32, kv_mla_cache, kv_mla_cache, o_lat_f32,
                                   n_tokens, pos_start, n_head, 1, kv_dim, kv_lora_rank, kv_dim, kv_dim,
                                   max_seq, scale, sliding_window, attn_softcap, attn_sink, d_pos);
            }
            hipLaunchKernelGGL((k_mla_unabsorb_o_t16<F, MT>), grid_o, dim3(32, 4), 0, stream,
                               o_lat_f32, w_ptr, mla_gate_f32, out_f32, n_tokens, n_head,
                               qk_nope_dim, kv_lora_rank, v_head_dim, alpha_w);
        };
        auto dispatch_mt = [&](auto fmt_tag) {
            if (n_tokens == 1)      run_fast(fmt_tag, std::integral_constant<int, 1>{});
            else if (n_tokens <= 2) run_fast(fmt_tag, std::integral_constant<int, 2>{});
            else if (n_tokens <= 4) run_fast(fmt_tag, std::integral_constant<int, 4>{});
            else if (n_tokens <= 8) run_fast(fmt_tag, std::integral_constant<int, 8>{});
            else                    run_fast(fmt_tag, std::integral_constant<int, 16>{});
        };
        if (fmt == 0)      dispatch_mt(std::integral_constant<int, 0>{});
        else if (fmt == 1) dispatch_mt(std::integral_constant<int, 1>{});
        else if (fmt == 2) dispatch_mt(std::integral_constant<int, 2>{});
        else               dispatch_mt(std::integral_constant<int, 3>{});
        return;
    }

    // 1. Dequantize W_kv_b [H*(nope+v_head), kv_lora] into BF16 workspace (or use directly if already BF16 row-major!)
    const void * w_kvb_bf16 = kctx.bf16_weight_buf;
    if (W_kv_b.type == TensorType::BF16 && W_kv_b.layout == WeightLayout::GGUF_ROW_MAJOR) {
        w_kvb_bf16 = W_kv_b.ptr;
    } else {
        launch_dequant_to_bf16(W_kv_b.ptr, kctx.bf16_weight_buf, W_kv_b.type, W_kv_b.layout, kv_b_rows, kv_lora_rank, stream);
    }

    // 2. Tile along n_tokens so scratch always fits inside kctx.bf16_act_buf & kctx.fwht_buf.
    const size_t bf16_per_tok = (size_t) n_head * (size_t) std::max(qk_nope_dim, kv_lora_rank);
    const size_t f32_per_tok  = (size_t) n_head * (size_t) (kv_dim + kv_lora_rank + v_head_dim);
    int64_t tile_t = n_tokens;
    if (bf16_per_tok > 0) tile_t = std::min<int64_t>(tile_t, std::max<int64_t>(1, (int64_t) (kctx.bf16_act_elems / bf16_per_tok)));
    if (f32_per_tok  > 0) tile_t = std::min<int64_t>(tile_t, std::max<int64_t>(1, (int64_t) (kctx.fwht_elems     / f32_per_tok)));

    const float alpha_w = W_kv_b.tensor_scale;
    const float zero    = 0.0f;
    const float one     = 1.0f;
    const rocblas_stride w_head_stride = (rocblas_stride) ((qk_nope_dim + v_head_dim) * kv_lora_rank);
    const uint16_t * w_uk_ptr = (const uint16_t *) w_kvb_bf16;
    const uint16_t * w_uv_ptr = (const uint16_t *) w_kvb_bf16 + (size_t) qk_nope_dim * (size_t) kv_lora_rank;
    (void) rocblas_set_stream(kctx.blas, stream);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += tile_t) {
        const int64_t nt = std::min(tile_t, n_tokens - t0);
        uint16_t * tmp_bf16 = kctx.bf16_act_buf;
        float * q_comb_f32  = kctx.fwht_buf;                                                      // [H, nt, kv_lora + rope]
        float * o_lat_f32   = q_comb_f32 + (size_t) n_head * (size_t) nt * (size_t) kv_dim;       // [H, nt, kv_lora]
        float * o_hm_f32    = o_lat_f32  + (size_t) n_head * (size_t) nt * (size_t) kv_lora_rank; // [H, nt, v_head]

        // 2a. Pack Q_nope -> BF16 [H, nt, qk_nope] and copy Q_pe -> q_comb_f32[H, nt, kv_lora..]
        hipLaunchKernelGGL(k_mla_pack_q_nope_bf16, dim3((uint32_t) n_head, (uint32_t) nt), dim3(256), 0, stream,
                           q_full + t0 * n_head * qk_dim, tmp_bf16, q_comb_f32,
                           nt, n_head, qk_nope_dim, kv_lora_rank, qk_rope_dim);

        // 2b. Matrix-Absorption Q_abs = Q_nope @ W_UK (col-major: [kv_lora, nt] = W_UK_col[kv_lora, nope] @ Q_nope_col[nope, nt])
        //     Write directly into first kv_lora cols of q_comb_f32 (ldc = kv_dim = kv_lora + rope)!
        (void) rocblas_gemm_strided_batched_ex(
            kctx.blas, rocblas_operation_none, rocblas_operation_none,
            (rocblas_int) kv_lora_rank, (rocblas_int) nt, (rocblas_int) qk_nope_dim,
            &alpha_w,
            w_uk_ptr, rocblas_datatype_bf16_r, (rocblas_int) kv_lora_rank, w_head_stride,
            tmp_bf16, rocblas_datatype_bf16_r, (rocblas_int) qk_nope_dim, (rocblas_stride) (nt * qk_nope_dim),
            &zero,
            q_comb_f32, rocblas_datatype_f32_r, (rocblas_int) kv_dim, (rocblas_stride) (nt * kv_dim),
            q_comb_f32, rocblas_datatype_f32_r, (rocblas_int) kv_dim, (rocblas_stride) (nt * kv_dim),
            (rocblas_int) n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

        // 2c. Exact compressed-KV attention over kv_mla_cache!
        //     For prefill (nt >= 32, d_pos == nullptr): WMMA Tensor-Core Tiled FlashMLA via rocBLAS BF16 StridedBatchedGEMM!
        //     Uses o_hm_f32 + tail of fwht_buf for S_f32/m_run/l_run, and tmp_bf16 for Q_bf16/K_bf16/P_bf16 (ZERO extra VRAM!).
        const size_t f32_avail_for_s = (kctx.fwht_elems > (size_t) (o_hm_f32 - kctx.fwht_buf))
                                           ? (kctx.fwht_elems - (size_t) (o_hm_f32 - kctx.fwht_buf))
                                           : 0u;
        const int64_t BK = 512;
        const int64_t max_bq_f32  = (int64_t) (f32_avail_for_s / std::max<size_t>(1, (size_t) n_head * (size_t) (BK + 2)));
        const int64_t max_bq_bf16 = (kctx.bf16_act_elems > (size_t) (BK * kv_dim))
                                        ? (int64_t) ((kctx.bf16_act_elems - (size_t) (BK * kv_dim)) /
                                                     std::max<size_t>(1, (size_t) n_head * (size_t) (kv_dim + BK)))
                                        : 0;
        const int64_t BQ = std::min<int64_t>({ nt, 256, max_bq_f32, max_bq_bf16 });

        if (nt >= 32 && d_pos == nullptr && BQ >= 16) {
            uint16_t * k_tile_bf16 = tmp_bf16;
            uint16_t * q_tile_bf16 = k_tile_bf16 + (size_t) BK * (size_t) kv_dim;
            uint16_t * p_tile_bf16 = q_tile_bf16 + (size_t) n_head * (size_t) BQ * (size_t) kv_dim;

            float * s_tile_f32 = o_hm_f32;
            float * m_run      = s_tile_f32 + (size_t) n_head * (size_t) BQ * (size_t) BK;
            float * l_run      = m_run      + (size_t) n_head * (size_t) BQ;

            for (int64_t q0 = 0; q0 < nt; q0 += BQ) {
                const int64_t nq = std::min(BQ, nt - q0);
                const int64_t q_pos_base = pos_start + t0 + q0;
                const int64_t q_pos_end  = q_pos_base + nq;
                const int64_t kv_start   = (sliding_window > 0 && q_pos_base + 1 > sliding_window)
                                               ? ((q_pos_base - sliding_window + 1) / BK) * BK
                                               : 0;

                hipLaunchKernelGGL(k_mla_slice_q_f32_to_bf16, dim3((uint32_t) n_head, (uint32_t) nq), dim3(256), 0, stream,
                                   q_comb_f32, q_tile_bf16, n_head, nt, q0, nq, kv_dim);
                hipLaunchKernelGGL(k_mla_init_prefill_state, dim3((uint32_t) n_head, (uint32_t) nq), dim3(256), 0, stream,
                                   m_run, l_run, o_lat_f32, n_head, nt, q0, nq, kv_lora_rank);

                for (int64_t k0 = kv_start; k0 < q_pos_end; k0 += BK) {
                    const int64_t nk = std::min(BK, q_pos_end - k0);
                    const int64_t k_elems = nk * kv_dim;
                    hipLaunchKernelGGL(k_mla_fp16_to_bf16_tile, dim3((uint32_t) ((k_elems + 255) / 256)), dim3(256), 0, stream,
                                       kv_mla_cache + k0 * kv_dim, k_tile_bf16, k_elems);

                    // S[h, nq, nk] = scale * Q_bf16[h, nq, kv_dim] @ K_bf16[nk, kv_dim]^T  (stride_A=0 => 20x L2 reuse!)
                    (void) rocblas_gemm_strided_batched_ex(
                        kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
                        (rocblas_int) nk, (rocblas_int) nq, (rocblas_int) kv_dim,
                        &scale,
                        k_tile_bf16, rocblas_datatype_bf16_r, (rocblas_int) kv_dim, (rocblas_stride) 0,
                        q_tile_bf16, rocblas_datatype_bf16_r, (rocblas_int) kv_dim, (rocblas_stride) (nq * kv_dim),
                        &zero,
                        s_tile_f32, rocblas_datatype_f32_r, (rocblas_int) nk, (rocblas_stride) (nq * nk),
                        s_tile_f32, rocblas_datatype_f32_r, (rocblas_int) nk, (rocblas_stride) (nq * nk),
                        (rocblas_int) n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

                    // Causal online softmax + O rescale -> P_bf16[h, nq, nk]
                    hipLaunchKernelGGL(k_mla_tile_softmax_rescale, dim3((uint32_t) nq, (uint32_t) n_head), dim3(256), 0, stream,
                                       s_tile_f32, p_tile_bf16, m_run, l_run, o_lat_f32,
                                       n_head, nt, q0, nq, q_pos_base, k0, nk, kv_lora_rank,
                                       sliding_window, attn_softcap);

                    // O_lat[h, q0..q0+nq, kv_lora] += P_bf16[h, nq, nk] @ K_bf16[nk, 0..kv_lora]
                    (void) rocblas_gemm_strided_batched_ex(
                        kctx.blas, rocblas_operation_none, rocblas_operation_none,
                        (rocblas_int) kv_lora_rank, (rocblas_int) nq, (rocblas_int) nk,
                        &one,
                        k_tile_bf16, rocblas_datatype_bf16_r, (rocblas_int) kv_dim, (rocblas_stride) 0,
                        p_tile_bf16, rocblas_datatype_bf16_r, (rocblas_int) nk, (rocblas_stride) (nq * nk),
                        &one,
                        o_lat_f32 + q0 * kv_lora_rank, rocblas_datatype_f32_r, (rocblas_int) kv_lora_rank, (rocblas_stride) (nt * kv_lora_rank),
                        o_lat_f32 + q0 * kv_lora_rank, rocblas_datatype_f32_r, (rocblas_int) kv_lora_rank, (rocblas_stride) (nt * kv_lora_rank),
                        (rocblas_int) n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }

                hipLaunchKernelGGL(k_mla_tile_norm_o, dim3((uint32_t) nq, (uint32_t) n_head), dim3(256), 0, stream,
                                   o_lat_f32, m_run, l_run, attn_sink, n_head, nt, q0, nq, kv_lora_rank);
            }
        } else {
            hipLaunchKernelGGL((k_attention_general_f16<true>), dim3((uint32_t) n_head, (uint32_t) nt), dim3(256), 0, stream,
                               q_comb_f32, kv_mla_cache, kv_mla_cache, o_lat_f32,
                               nt, pos_start + t0, n_head, 1, kv_dim, kv_lora_rank, kv_dim, kv_dim,
                               max_seq, scale, sliding_window, attn_softcap, attn_sink,
                               (t0 == 0) ? d_pos : nullptr);
        }

        // 2d. Un-absorb O = O_lat @ W_UV^T (col-major: [v_head, nt] = W_UV_col[kv_lora, v_head]^T @ O_lat_col[kv_lora, nt])
        launch_f32_to_bf16(o_lat_f32, tmp_bf16, n_head * nt * kv_lora_rank, stream);
        (void) rocblas_gemm_strided_batched_ex(
            kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
            (rocblas_int) v_head_dim, (rocblas_int) nt, (rocblas_int) kv_lora_rank,
            &alpha_w,
            w_uv_ptr, rocblas_datatype_bf16_r, (rocblas_int) kv_lora_rank, w_head_stride,
            tmp_bf16, rocblas_datatype_bf16_r, (rocblas_int) kv_lora_rank, (rocblas_stride) (nt * kv_lora_rank),
            &zero,
            o_hm_f32, rocblas_datatype_f32_r, (rocblas_int) v_head_dim, (rocblas_stride) (nt * v_head_dim),
            o_hm_f32, rocblas_datatype_f32_r, (rocblas_int) v_head_dim, (rocblas_stride) (nt * v_head_dim),
            (rocblas_int) n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);

        // 2e. Unpack [H, nt, v_head] -> [nt, H*v_head] (+ fused HY4 gated_mla sigmoid gate if enabled!)
        hipLaunchKernelGGL(k_mla_unpack_o_and_gate, dim3((uint32_t) n_head, (uint32_t) nt), dim3(256), 0, stream,
                           o_hm_f32, mla_gate_f32 ? (mla_gate_f32 + t0 * n_head * v_head_dim) : nullptr,
                           out_f32 + t0 * n_head * v_head_dim, nt, n_head, v_head_dim);
    }
}

// Tencent HY4 Independent Hyper-Connections (iHC) Kernels
static __global__ void k_ihc_apply_pre(const float * __restrict__ res_hc,
                                       const float * __restrict__ mixes_2hc,
                                       const float * __restrict__ scale_2,
                                       const float * __restrict__ base_2hc,
                                       float * __restrict__ h_out,
                                       float * __restrict__ post_gates_out,
                                       int64_t d_model, int hc,
                                       float norm_eps, float hc_eps, float hc_magnitude) {
    const int64_t tok   = blockIdx.x;
    const int64_t hcdim = (int64_t) hc * d_model;
    const float * xt    = res_hc + tok * hcdim;

    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < hcdim; i += blockDim.x) {
        const float v = xt[i];
        sum_sq += v * v;
    }
    __shared__ float s_red[8];
    sum_sq = dev_warp_reduce_sum(sum_sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float vv = (threadIdx.x < nw) ? s_red[threadIdx.x] : 0.0f;
        vv = dev_warp_reduce_sum(vv);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(vv / (float) hcdim + norm_eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    __shared__ float s_pre[16];
    if (threadIdx.x < hc) {
        const int c = threadIdx.x;
        const float m_pre  = mixes_2hc[tok * (2 * hc) + c] * inv_rms;
        const float m_post = mixes_2hc[tok * (2 * hc) + hc + c] * inv_rms;
        const float sc0    = scale_2 ? scale_2[0] : 1.0f;
        const float sc1    = scale_2 ? scale_2[1] : 1.0f;
        const float b0     = base_2hc ? base_2hc[c] : 0.0f;
        const float b1     = base_2hc ? base_2hc[hc + c] : 0.0f;
        s_pre[c] = (1.0f / (1.0f + expf(-(m_pre * sc0 + b0)))) + hc_eps;
        if (post_gates_out) {
            post_gates_out[tok * hc + c] = hc_magnitude * (1.0f / (1.0f + expf(-(m_post * sc1 + b1)))) + hc_eps;
        }
    }
    __syncthreads();

    float * yt = h_out + tok * d_model;
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += s_pre[c] * xt[(int64_t) c * d_model + i];
        yt[i] = acc;
    }
}

void launch_ihc_apply_pre(const float * res_hc, const float * mixes_2hc,
                          const float * scale_2, const float * base_2hc,
                          float * h_out, float * post_gates_out,
                          int64_t n_tokens, int64_t d_model, int hc,
                          float norm_eps, float hc_eps, float hc_magnitude,
                          hipStream_t stream) {
    if (n_tokens <= 0) return;
    hipLaunchKernelGGL(k_ihc_apply_pre, dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                       res_hc, mixes_2hc, scale_2, base_2hc, h_out, post_gates_out,
                       d_model, hc, norm_eps, hc_eps, hc_magnitude);
}

static __global__ void k_ihc_post_add(float * __restrict__ res_hc,
                                      const float * __restrict__ sub_out,
                                      const float * __restrict__ post_gates,
                                      int64_t n_tokens, int64_t d_model, int hc) {
    const int64_t i   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tok = blockIdx.y;
    if (i >= d_model || tok >= n_tokens) return;
    const float y = sub_out[tok * d_model + i];
    float * xt = res_hc + tok * (int64_t) hc * d_model;
    for (int c = 0; c < hc; ++c) {
        xt[(int64_t) c * d_model + i] += post_gates[tok * hc + c] * y;
    }
}

void launch_ihc_post_add(float * res_hc, const float * sub_out, const float * post_gates,
                         int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream) {
    if (n_tokens <= 0) return;
    hipLaunchKernelGGL(k_ihc_post_add, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                       res_hc, sub_out, post_gates, n_tokens, d_model, hc);
}

static __global__ void k_ihc_apply_head(const float * __restrict__ res_hc,
                                        const float * __restrict__ mixes_hc,
                                        const float * __restrict__ scale_1,
                                        const float * __restrict__ base_hc,
                                        float * __restrict__ h_out,
                                        int64_t d_model, int hc, float norm_eps, float hc_eps) {
    const int64_t tok   = blockIdx.x;
    const int64_t hcdim = (int64_t) hc * d_model;
    const float * xt    = res_hc + tok * hcdim;

    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < hcdim; i += blockDim.x) {
        const float v = xt[i];
        sum_sq += v * v;
    }
    __shared__ float s_red[8];
    sum_sq = dev_warp_reduce_sum(sum_sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float vv = (threadIdx.x < nw) ? s_red[threadIdx.x] : 0.0f;
        vv = dev_warp_reduce_sum(vv);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(vv / (float) hcdim + norm_eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    __shared__ float s_pre[16];
    if (threadIdx.x < hc) {
        const int c = threadIdx.x;
        const float m = mixes_hc[tok * hc + c] * inv_rms;
        const float sc = scale_1 ? scale_1[0] : 1.0f;
        const float b  = base_hc ? base_hc[c] : 0.0f;
        s_pre[c] = (1.0f / (1.0f + expf(-(m * sc + b)))) + hc_eps;
    }
    __syncthreads();

    float * yt = h_out + tok * d_model;
    for (int64_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += s_pre[c] * xt[(int64_t) c * d_model + i];
        yt[i] = acc;
    }
}

void launch_ihc_apply_head(const float * res_hc, const float * mixes_hc,
                           const float * scale_1, const float * base_hc,
                           float * h_out, int64_t n_tokens, int64_t d_model, int hc,
                           float norm_eps, float hc_eps, hipStream_t stream) {
    if (n_tokens <= 0) return;
    hipLaunchKernelGGL(k_ihc_apply_head, dim3((uint32_t) n_tokens), dim3(256), 0, stream,
                       res_hc, mixes_hc, scale_1, base_hc, h_out, d_model, hc, norm_eps, hc_eps);
}

// DeepSeek-V3 Group-Limited Top-K MoE Router (supports up to 512 experts, 32 groups, topk_group selection)
static __global__ void k_moe_topk_group_limited(const float * __restrict__ router_logits,
                                                int32_t * __restrict__ topk_ids,
                                                float * __restrict__ topk_weights,
                                                int32_t * __restrict__ expert_counts,
                                                int n_tokens, int n_experts, int k_used,
                                                int n_group, int topk_group, bool norm_topk_prob,
                                                const float * __restrict__ exp_probs_b,
                                                bool use_sigmoid, float routed_scale) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens || threadIdx.x != 0) return;
    const float * lg = router_logits + (int64_t) tok * n_experts;

    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_gscore[64];
    __shared__ uint8_t s_gmask[64];

    if (use_sigmoid) {
        for (int e = 0; e < n_experts; ++e) {
            const float p = 1.0f / (1.0f + expf(-lg[e]));
            s_prob[e] = p;
            s_sel[e]  = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    } else {
        float mx = -1e30f;
        for (int e = 0; e < n_experts; ++e) mx = fmaxf(mx, lg[e]);
        float sm = 0.0f;
        for (int e = 0; e < n_experts; ++e) { s_prob[e] = expf(lg[e] - mx); sm += s_prob[e]; }
        const float inv = 1.0f / fmaxf(sm, 1e-30f);
        for (int e = 0; e < n_experts; ++e) {
            s_prob[e] *= inv;
            s_sel[e]   = s_prob[e] + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    }

    const int gs = n_experts / n_group;
    for (int g = 0; g < n_group; ++g) {
        float b1 = -1e30f, b2 = -1e30f;
        const int base = g * gs;
        for (int i = 0; i < gs; ++i) {
            const float v = s_sel[base + i];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        s_gscore[g] = (gs >= 2) ? (b1 + b2) : b1;
        s_gmask[g]  = 0;
    }
    for (int tg = 0; tg < topk_group; ++tg) {
        int best_g = -1; float best_v = -1e30f;
        for (int g = 0; g < n_group; ++g) {
            if (!s_gmask[g] && s_gscore[g] > best_v) { best_v = s_gscore[g]; best_g = g; }
        }
        if (best_g >= 0) s_gmask[best_g] = 1;
    }
    for (int g = 0; g < n_group; ++g) {
        if (!s_gmask[g]) {
            const int base = g * gs;
            for (int i = 0; i < gs; ++i) s_sel[base + i] = -1e30f;
        }
    }

    float w_sum = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        int best_e = 0; float best_v = -1e30f;
        for (int e = 0; e < n_experts; ++e) {
            if (s_sel[e] > best_v) { best_v = s_sel[e]; best_e = e; }
        }
        s_sel[best_e] = -1e30f;
        topk_ids[tok * k_used + k] = best_e;
        const float w = s_prob[best_e];
        topk_weights[tok * k_used + k] = w;
        w_sum += w;
        if (expert_counts) atomicAdd(&expert_counts[best_e], 1);
    }
    const float mult = norm_topk_prob ? (routed_scale / fmaxf(w_sum, 1e-20f)) : routed_scale;
    for (int k = 0; k < k_used; ++k) topk_weights[tok * k_used + k] *= mult;
}

void launch_moe_topk_group_limited(const float * router_logits, int32_t * topk_ids, float * topk_weights,
                                   int32_t * expert_counts, int n_tokens, int n_experts, int k_used,
                                   int n_group, int topk_group, bool norm_topk_prob,
                                   const float * exp_probs_b, bool use_sigmoid, float routed_scale,
                                   hipStream_t stream) {
    if (n_tokens <= 0) return;
    hipLaunchKernelGGL(k_moe_topk_group_limited, dim3((uint32_t) n_tokens), dim3(WAVE_SIZE), 0, stream,
                       router_logits, topk_ids, topk_weights, expert_counts,
                       n_tokens, n_experts, k_used, n_group, topk_group,
                       norm_topk_prob, exp_probs_b, use_sigmoid, routed_scale);
}

} // namespace rocmfpx
