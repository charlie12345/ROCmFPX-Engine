#include "rocmfpx/kernels_ggml.hpp"
#include "rocmfpx/ggml_codebooks.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rocmfpx {

namespace {

static constexpr int WAVE = 32;

// -----------------------------------------------------------------------------
// Compile-time constant-cache codebooks (~33 KB total — fits in AMD L0/K$)
// -----------------------------------------------------------------------------
__device__ __constant__ int8_t   c_iq4nl[16]        = GGML_KVALUES_IQ4NL_INIT;
__device__ __constant__ int8_t   c_mxfp4[16]        = GGML_KVALUES_MXFP4_INIT;
__device__ __constant__ uint64_t c_iq2xxs_grid[256] = GGML_IQ2XXS_GRID_INIT;
__device__ __constant__ uint64_t c_iq2xs_grid[512]  = GGML_IQ2XS_GRID_INIT;
__device__ __constant__ uint64_t c_iq2s_grid[1024]  = GGML_IQ2S_GRID_INIT;
__device__ __constant__ uint32_t c_iq3xxs_grid[256] = GGML_IQ3XXS_GRID_INIT;
__device__ __constant__ uint32_t c_iq3s_grid[512]   = GGML_IQ3S_GRID_INIT;
__device__ __constant__ uint64_t c_iq1s_grid[2048]  = GGML_IQ1S_GRID_INIT;

// -----------------------------------------------------------------------------
// Portable Multi-Arch Device Helpers (gfx1030 / gfx1100 / gfx1151 / gfx1201)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t dev_ld_u16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t dev_ld_u32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ float dev_fp16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float dev_e8m0_half_to_f32(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t dev_iq2_signs(uint32_t idx7) {
    const uint32_t p = idx7 & 0x7Fu;
    return (uint8_t) (p | ((__popc(p) & 1u) << 7));
}

// Pure branchless SWAR 2's complement negation for 4 non-zero magnitude bytes in [1..127].
// Verified zero_byte == false for iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid!
__device__ __forceinline__ int32_t dev_iq_neg4(uint32_t m4, uint32_t s4) {
    const uint32_t add = __umul24(s4 & 0x0Fu, 0x00204081u) & 0x01010101u;
    const uint32_t msk = (add << 8) - add;
    return (int32_t) ((m4 ^ msk) + add);
}

__device__ __forceinline__ int2 dev_iq_neg8(uint64_t m8, uint8_t s8) {
    return make_int2(dev_iq_neg4((uint32_t) (m8 & 0xFFFFFFFFu), s8 & 0x0Fu),
                     dev_iq_neg4((uint32_t) (m8 >> 32),         s8 >> 4));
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

__device__ __forceinline__ float dev_warp_sum(float v) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v += __shfl_down(v, off, WAVE);
    return v;
}

__device__ __forceinline__ float dev_warp_max(float v) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, WAVE));
    return v;
}

// Fast 4-byte LUT unpack from 4 nibbles packed in low/high halves of a uint32_t.
template <bool IS_MXFP4>
__device__ __forceinline__ int32_t dev_lut4_pack(uint32_t nib4) {
    const int8_t * tbl = IS_MXFP4 ? c_mxfp4 : c_iq4nl;
    const uint32_t b0 = (uint8_t) tbl[(nib4 >>  0) & 0x0Fu];
    const uint32_t b1 = (uint8_t) tbl[(nib4 >>  8) & 0x0Fu];
    const uint32_t b2 = (uint8_t) tbl[(nib4 >> 16) & 0x0Fu];
    const uint32_t b3 = (uint8_t) tbl[(nib4 >> 24) & 0x0Fu];
    return (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Fast branchless Q4_K / Q5_K 6-bit (scale, min) decode for sub-block ib in [0..7].
__device__ __forceinline__ void dev_k4_scale_min(int ib, const uint32_t s0, const uint32_t s1, const uint32_t s2,
                                                 uint32_t & sc, uint32_t & mn) {
    if (ib < 4) {
        const int sh = ib * 8;
        sc = (s0 >> sh) & 63u;
        mn = (s1 >> sh) & 63u;
    } else {
        const int sh = (ib - 4) * 8;
        const uint32_t b = (s2 >> sh) & 0xFFu;
        sc = (b & 0x0Fu) | (((s0 >> (sh + 6)) & 3u) << 4);
        mn = (b >> 4)    | (((s1 >> (sh + 6)) & 3u) << 4);
    }
}

__device__ __forceinline__ void dev_k4_scale_min_raw(int ib, const uint8_t * q, uint32_t & sc, uint32_t & mn) {
    if (ib < 4) {
        sc = q[ib] & 63u;
        mn = q[ib + 4] & 63u;
    } else {
        sc = (q[ib + 4] & 0x0Fu) | ((q[ib - 4] >> 6) << 4);
        mn = (q[ib + 4] >> 4)    | ((q[ib]     >> 6) << 4);
    }
}

// Local Q8_0 per-32 activation quantizer (matches k_quantize_f32_to_q8 in kernels.hip).
__global__ void k_ggml_quant_f32_to_q8(const float * __restrict__ x,
                                       int32_t * __restrict__ x_qs,
                                       float * __restrict__ x_d,
                                       int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (ib >= n_blocks) return;
    const int lane = threadIdx.x;
    const float v = x[ib * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, (int32_t) lrintf(v * inv_d)));
    if (lane == 0) x_d[ib] = d;
    const int32_t q0 = q & 0xFF;
    const int32_t q1 = __shfl_down(q0, 1, WAVE);
    const int32_t q2 = __shfl_down(q0, 2, WAVE);
    const int32_t q3 = __shfl_down(q0, 3, WAVE);
    if ((lane & 3) == 0) {
        x_qs[ib * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// =============================================================================
// 1. Sub-Block 32-Element Dot Product Helpers (ZERO spill, 1:1 with Q8_0 X!)
// =============================================================================

// 32-element block types: MXFP4 (17B), Q4_0 (18B), IQ4_NL (18B), Q8_0 (34B) — both SWIZ & RAW!
template <TensorType TT, bool SWIZ>
__device__ __forceinline__ float dev_dot_blk32(const uint8_t * blk, int r,
                                               const int32_t * x_qs, float x_d) {
    if constexpr (TT == TensorType::Q8_0) {
        float d = 0.0f;
        int acc = 0;
        if constexpr (SWIZ) {
            const uint32_t * q32 = (const uint32_t *) blk;
            d = dev_fp16_to_f32(((const uint16_t *) (blk + 512))[r]);
#pragma unroll
            for (int p = 0; p < 8; ++p) acc = dev_sdot4((int) q32[p * 16 + r], x_qs[p], acc);
        } else {
            d = dev_fp16_to_f32(dev_ld_u16(blk));
#pragma unroll
            for (int p = 0; p < 8; ++p) acc = dev_sdot4((int) dev_ld_u32(blk + 2 + p * 4), x_qs[p], acc);
        }
        return d * x_d * (float) acc;
    }
    float d = 0.0f;
    uint32_t q0, q1, q2, q3;
    if constexpr (SWIZ) {
        const uint32_t * q32 = (const uint32_t *) blk;
        q0 = q32[0 * 16 + r];
        q1 = q32[1 * 16 + r];
        q2 = q32[2 * 16 + r];
        q3 = q32[3 * 16 + r];
        if constexpr (TT == TensorType::MXFP4) {
            d = dev_e8m0_half_to_f32(blk[256 + r]);
        } else {
            d = dev_fp16_to_f32(((const uint16_t *) (blk + 256))[r]);
        }
    } else {
        if constexpr (TT == TensorType::MXFP4) {
            d  = dev_e8m0_half_to_f32(blk[0]);
            q0 = dev_ld_u32(blk + 1);
            q1 = dev_ld_u32(blk + 5);
            q2 = dev_ld_u32(blk + 9);
            q3 = dev_ld_u32(blk + 13);
        } else {
            d  = dev_fp16_to_f32(dev_ld_u16(blk));
            q0 = dev_ld_u32(blk + 2);
            q1 = dev_ld_u32(blk + 6);
            q2 = dev_ld_u32(blk + 10);
            q3 = dev_ld_u32(blk + 14);
        }
    }
    int acc = 0;
    if constexpr (TT == TensorType::Q4_0) {
        int sx = 0;
        acc = dev_sdot4((int) (q0 & 0x0F0F0F0Fu), x_qs[0], acc);
        acc = dev_sdot4((int) (q1 & 0x0F0F0F0Fu), x_qs[1], acc);
        acc = dev_sdot4((int) (q2 & 0x0F0F0F0Fu), x_qs[2], acc);
        acc = dev_sdot4((int) (q3 & 0x0F0F0F0Fu), x_qs[3], acc);
        acc = dev_sdot4((int) ((q0 >> 4) & 0x0F0F0F0Fu), x_qs[4], acc);
        acc = dev_sdot4((int) ((q1 >> 4) & 0x0F0F0F0Fu), x_qs[5], acc);
        acc = dev_sdot4((int) ((q2 >> 4) & 0x0F0F0F0Fu), x_qs[6], acc);
        acc = dev_sdot4((int) ((q3 >> 4) & 0x0F0F0F0Fu), x_qs[7], acc);
#pragma unroll
        for (int p = 0; p < 8; ++p) sx = dev_sdot4(0x01010101, x_qs[p], sx);
        return d * x_d * (float) (acc - 8 * sx);
    } else {
        constexpr bool is_mx = (TT == TensorType::MXFP4);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q0),        x_qs[0], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q1),        x_qs[1], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q2),        x_qs[2], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q3),        x_qs[3], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q0 >> 4),   x_qs[4], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q1 >> 4),   x_qs[5], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q2 >> 4),   x_qs[6], acc);
        acc = dev_sdot4(dev_lut4_pack<is_mx>(q3 >> 4),   x_qs[7], acc);
        return d * x_d * (float) acc;
    }
}

// 64-element pair dot for Q4_K / Q5_K, or 128-element half dot for Q6_K (SWIZ).
template <TensorType TT>
__device__ __forceinline__ float dev_dot_q6k_half128_swiz(const uint8_t * blk, int r, int half,
                                                          const int32_t * x_qs_half, const float * x_d_half) {
    const uint32_t * ql32 = (const uint32_t *) blk + half * 16 * 16;
    const uint32_t * qh32 = (const uint32_t *) (blk + 2048) + half * 8 * 16;
    const uint32_t * sc32 = (const uint32_t *) (blk + 3072) + half * 2 * 16;
    const float d = dev_fp16_to_f32(((const uint16_t *) (blk + 3328))[r]);
    const uint32_t s_lo = sc32[0 * 16 + r]; // sc[0..3]
    const uint32_t s_hi = sc32[1 * 16 + r]; // sc[4..7]
    const int8_t sc0 = (int8_t) ((s_lo >>  0) & 0xFFu), sc1 = (int8_t) ((s_lo >>  8) & 0xFFu);
    const int8_t sc2 = (int8_t) ((s_lo >> 16) & 0xFFu), sc3 = (int8_t) ((s_lo >> 24) & 0xFFu);
    const int8_t sc4 = (int8_t) ((s_hi >>  0) & 0xFFu), sc5 = (int8_t) ((s_hi >>  8) & 0xFFu);
    const int8_t sc6 = (int8_t) ((s_hi >> 16) & 0xFFu), sc7 = (int8_t) ((s_hi >> 24) & 0xFFu);
    int a00 = 0, a01 = 0, a10 = 0, a11 = 0, a20 = 0, a21 = 0, a30 = 0, a31 = 0;
    int sx00 = 0, sx01 = 0, sx10 = 0, sx11 = 0, sx20 = 0, sx21 = 0, sx30 = 0, sx31 = 0;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t ql0 = ql32[p * 16 + r];
        const uint32_t ql1 = ql32[(p + 8) * 16 + r];
        const uint32_t qh  = qh32[p * 16 + r];
        const int w0 = (int) ((ql0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x03030303u) << 4));
        const int w1 = (int) ((ql1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
        const int w2 = (int) (((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
        const int w3 = (int) (((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
        const int x0 = x_qs_half[ 0 + p], x1 = x_qs_half[ 8 + p];
        const int x2 = x_qs_half[16 + p], x3 = x_qs_half[24 + p];
        if (p < 4) {
            a00 = dev_sdot4(w0, x0, a00); sx00 = dev_sdot4(0x01010101, x0, sx00);
            a10 = dev_sdot4(w1, x1, a10); sx10 = dev_sdot4(0x01010101, x1, sx10);
            a20 = dev_sdot4(w2, x2, a20); sx20 = dev_sdot4(0x01010101, x2, sx20);
            a30 = dev_sdot4(w3, x3, a30); sx30 = dev_sdot4(0x01010101, x3, sx30);
        } else {
            a01 = dev_sdot4(w0, x0, a01); sx01 = dev_sdot4(0x01010101, x0, sx01);
            a11 = dev_sdot4(w1, x1, a11); sx11 = dev_sdot4(0x01010101, x1, sx11);
            a21 = dev_sdot4(w2, x2, a21); sx21 = dev_sdot4(0x01010101, x2, sx21);
            a31 = dev_sdot4(w3, x3, a31); sx31 = dev_sdot4(0x01010101, x3, sx31);
        }
    }
    const float r0 = x_d_half[0] * (float) ((int) sc0 * (a00 - 32 * sx00) + (int) sc1 * (a01 - 32 * sx01));
    const float r1 = x_d_half[1] * (float) ((int) sc2 * (a10 - 32 * sx10) + (int) sc3 * (a11 - 32 * sx11));
    const float r2 = x_d_half[2] * (float) ((int) sc4 * (a20 - 32 * sx20) + (int) sc5 * (a21 - 32 * sx21));
    const float r3 = x_d_half[3] * (float) ((int) sc6 * (a30 - 32 * sx30) + (int) sc7 * (a31 - 32 * sx31));
    return d * (r0 + r1 + r2 + r3);
}

// 64-element pair dot (pair = bk*4 + g -> reads q32 ONCE for both low & high nibbles, 1x DRAM, 4x parallelism!).
template <TensorType TT>
__device__ __forceinline__ float dev_dot_pair64_swiz(const uint8_t * blk, int r, int g,
                                                     const int32_t * x_qs_pair, const float * x_d_pair) {
    const uint32_t * q32  = (const uint32_t *) blk;
    const uint32_t * qh32 = (TT == TensorType::Q5_K) ? (const uint32_t *) (blk + 2048) : nullptr;
    const uint32_t * sc32 = (const uint32_t *) (blk + ((TT == TensorType::Q5_K) ? 2560 : 2048));
    const uint32_t   dm   = ((const uint32_t *) (blk + ((TT == TensorType::Q5_K) ? 2752 : 2240)))[r];
    const float d    = dev_fp16_to_f32((uint16_t) (dm & 0xFFFFu));
    const float dmin = dev_fp16_to_f32((uint16_t) (dm >> 16));
    const uint32_t s0 = sc32[0 * 16 + r];
    const uint32_t s1 = sc32[1 * 16 + r];
    const uint32_t s2 = sc32[2 * 16 + r];
    uint32_t sc1, m1, sc2, m2;
    dev_k4_scale_min(2 * g + 0, s0, s1, s2, sc1, m1);
    dev_k4_scale_min(2 * g + 1, s0, s1, s2, sc2, m2);
    const int32_t * x1 = x_qs_pair;
    const int32_t * x2 = x_qs_pair + 8;
    int a1 = 0, a2 = 0, sx1 = 0, sx2 = 0;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t qw = q32[(g * 8 + p) * 16 + r];
        uint32_t w1 = qw & 0x0F0F0F0Fu;
        uint32_t w2 = (qw >> 4) & 0x0F0F0F0Fu;
        if constexpr (TT == TensorType::Q5_K) {
            const uint32_t h = qh32[p * 16 + r];
            w1 |= ((h >> (2 * g + 0)) & 0x01010101u) << 4;
            w2 |= ((h >> (2 * g + 1)) & 0x01010101u) << 4;
        }
        const int32_t xv1 = x1[p];
        const int32_t xv2 = x2[p];
        a1  = dev_sdot4((int) w1, xv1, a1);
        sx1 = dev_sdot4(0x01010101, xv1, sx1);
        a2  = dev_sdot4((int) w2, xv2, a2);
        sx2 = dev_sdot4(0x01010101, xv2, sx2);
    }
    return x_d_pair[0] * (d * (float) sc1 * (float) a1 - dmin * (float) m1 * (float) sx1)
         + x_d_pair[1] * (d * (float) sc2 * (float) a2 - dmin * (float) m2 * (float) sx2);
}

// 256-element swizzled block dot (Q4_K / Q5_K): computes full 256-elem dot for row r in tile!
template <TensorType TT>
__device__ __forceinline__ float dev_dot_blk256_swiz(const uint8_t * blk, int r,
                                                     const int32_t * x_qs_base, const float * x_d_base) {
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        sum += dev_dot_pair64_swiz<TT>(blk, r, g, x_qs_base + g * 16, x_d_base + g * 2);
    }
    return sum;
}

// 256-element raw sub-block dot (ib in [0..7] -> 32 elements = 1:1 with Q8_0 X!):
// Called with 8 lanes per 256-elem super-block -> ZERO inner loop over 8 sub-blocks -> 0 B spills!
template <TensorType TT>
__device__ __forceinline__ float dev_dot_sub32_raw(const uint8_t * blk, int ib,
                                                   const int32_t * x_qs, float x_d) {
    if constexpr (TT == TensorType::Q4_K || TT == TensorType::Q5_K) {
        const float d    = dev_fp16_to_f32(dev_ld_u16(blk));
        const float dmin = dev_fp16_to_f32(dev_ld_u16(blk + 2));
        uint32_t sc, mn;
        dev_k4_scale_min_raw(ib, blk + 4, sc, mn);
        const int g  = ib >> 1;
        const int hi = (ib & 1) ? 4 : 0;
        const uint8_t * q_base = blk + ((TT == TensorType::Q5_K) ? 48 : 16) + g * 32;
        const uint8_t * h_base = blk + 16;
        int aq = 0, sx = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t w = (dev_ld_u32(q_base + p * 4) >> hi) & 0x0F0F0F0Fu;
            if constexpr (TT == TensorType::Q5_K) {
                w |= ((dev_ld_u32(h_base + p * 4) >> ib) & 0x01010101u) << 4;
            }
            const int32_t xv = x_qs[p];
            aq = dev_sdot4((int) w, xv, aq);
            sx = dev_sdot4(0x01010101, xv, sx);
        }
        return x_d * (d * (float) sc * (float) aq - dmin * (float) mn * (float) sx);
    } else if constexpr (TT == TensorType::Q2_K) {
        const float d    = dev_fp16_to_f32(dev_ld_u16(blk + 80));
        const float dmin = dev_fp16_to_f32(dev_ld_u16(blk + 82));
        const uint8_t s0 = blk[2 * ib + 0];
        const uint8_t s1 = blk[2 * ib + 1];
        const int n  = ib >> 2;
        const int sh = (ib & 3) * 2;
        const uint8_t * q_base = blk + 16 + n * 32;
        int a0 = 0, sx0 = 0, a1 = 0, sx1 = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w0 = (dev_ld_u32(q_base + p * 4) >> sh) & 0x03030303u;
            const uint32_t w1 = (dev_ld_u32(q_base + 16 + p * 4) >> sh) & 0x03030303u;
            const int32_t x0 = x_qs[p], x1 = x_qs[4 + p];
            a0  = dev_sdot4((int) w0, x0, a0);
            sx0 = dev_sdot4(0x01010101, x0, sx0);
            a1  = dev_sdot4((int) w1, x1, a1);
            sx1 = dev_sdot4(0x01010101, x1, sx1);
        }
        const float r0 = d * (float) (s0 & 0x0Fu) * (float) a0 - dmin * (float) (s0 >> 4) * (float) sx0;
        const float r1 = d * (float) (s1 & 0x0Fu) * (float) a1 - dmin * (float) (s1 >> 4) * (float) sx1;
        return x_d * (r0 + r1);
    } else if constexpr (TT == TensorType::Q3_K) {
        const float d_all = dev_fp16_to_f32(dev_ld_u16(blk + 108));
        const uint32_t u0 = dev_ld_u32(blk + 96);
        const uint32_t u1 = dev_ld_u32(blk + 100);
        const uint32_t u2 = dev_ld_u32(blk + 104);
        constexpr uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
        const uint32_t a0 = (u0 & km2) | (((u2 >> 0) & km1) << 4);
        const uint32_t a1 = (u1 & km2) | (((u2 >> 2) & km1) << 4);
        const uint32_t a2 = ((u0 >> 4) & km2) | (((u2 >> 4) & km1) << 4);
        const uint32_t a3 = ((u1 >> 4) & km2) | (((u2 >> 6) & km1) << 4);
        const uint32_t sw = (ib < 2) ? a0 : ((ib < 4) ? a1 : ((ib < 6) ? a2 : a3));
        const int sh_s = (ib & 1) * 16;
        const int sc0 = (int) ((sw >> sh_s) & 0xFFu) - 32;
        const int sc1 = (int) ((sw >> (sh_s + 8)) & 0xFFu) - 32;
        const int n  = ib >> 2;
        const int sh = (ib & 3) * 2;
        const uint8_t * hm = blk;
        const uint8_t * q  = blk + 32 + n * 32;
        int q0 = 0, sx0 = 0, q1 = 0, sx1 = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w0 = ((dev_ld_u32(q + p * 4) >> sh) & 0x03030303u)
                              | (((dev_ld_u32(hm + p * 4) >> ib) & 0x01010101u) << 2);
            const uint32_t w1 = ((dev_ld_u32(q + 16 + p * 4) >> sh) & 0x03030303u)
                              | (((dev_ld_u32(hm + 16 + p * 4) >> ib) & 0x01010101u) << 2);
            const int32_t x0 = x_qs[p], x1 = x_qs[4 + p];
            q0  = dev_sdot4((int) w0, x0, q0);
            sx0 = dev_sdot4(0x01010101, x0, sx0);
            q1  = dev_sdot4((int) w1, x1, q1);
            sx1 = dev_sdot4(0x01010101, x1, sx1);
        }
        return x_d * d_all * ((float) sc0 * (float) (q0 - 4 * sx0) + (float) sc1 * (float) (q1 - 4 * sx1));
    } else if constexpr (TT == TensorType::IQ4_XS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint16_t sh = dev_ld_u16(blk + 2);
        const int ls = (int) (((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float) (ls - 32);
        const uint8_t * qp = blk + 8 + ib * 16;
        int acc = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t qw = dev_ld_u32(qp + p * 4);
            acc = dev_sdot4(dev_lut4_pack<false>(qw),      x_qs[p],     acc);
            acc = dev_sdot4(dev_lut4_pack<false>(qw >> 4), x_qs[4 + p], acc);
        }
        return x_d * dl * (float) acc;
    } else if constexpr (TT == TensorType::IQ2_XXS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint32_t aux0 = dev_ld_u32(blk + 2 + ib * 8);
        const uint32_t aux1 = dev_ld_u32(blk + 6 + ib * 8);
        const float dl = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
        int acc = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = dev_iq2_signs((aux1 >> (7 * l)) & 127u);
            const int2 w = dev_iq_neg8(g, sg);
            acc = dev_sdot4(w.x, x_qs[2 * l + 0], acc);
            acc = dev_sdot4(w.y, x_qs[2 * l + 1], acc);
        }
        return x_d * dl * (float) acc;
    } else if constexpr (TT == TensorType::IQ2_XS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t sc = blk[66 + ib];
        const float d0 = d * (0.5f + (float) (sc & 0x0Fu)) * 0.25f;
        const float d1 = d * (0.5f + (float) (sc >> 4))    * 0.25f;
        const uint8_t * qp = blk + 2 + ib * 8;
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = dev_ld_u16(qp + 2 * l);
            const int2 w = dev_iq_neg8(c_iq2xs_grid[q & 511u], dev_iq2_signs(q >> 9));
            if (l < 2) {
                a0 = dev_sdot4(w.x, x_qs[2 * l + 0], a0);
                a0 = dev_sdot4(w.y, x_qs[2 * l + 1], a0);
            } else {
                a1 = dev_sdot4(w.x, x_qs[2 * l + 0], a1);
                a1 = dev_sdot4(w.y, x_qs[2 * l + 1], a1);
            }
        }
        return x_d * (d0 * (float) a0 + d1 * (float) a1);
    } else if constexpr (TT == TensorType::IQ2_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t qh = blk[66 + ib];
        const uint8_t sc = blk[74 + ib];
        const float d0 = d * (0.5f + (float) (sc & 0x0Fu)) * 0.25f;
        const float d1 = d * (0.5f + (float) (sc >> 4))    * 0.25f;
        const uint8_t * qs = blk + 2 + 4 * ib;
        const uint8_t * sg = blk + 34 + 4 * ib;
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) qh << (8 - 2 * l)) & 0x300u);
            const int2 w = dev_iq_neg8(c_iq2s_grid[idx], sg[l]);
            if (l < 2) {
                a0 = dev_sdot4(w.x, x_qs[2 * l + 0], a0);
                a0 = dev_sdot4(w.y, x_qs[2 * l + 1], a0);
            } else {
                a1 = dev_sdot4(w.x, x_qs[2 * l + 0], a1);
                a1 = dev_sdot4(w.y, x_qs[2 * l + 1], a1);
            }
        }
        return x_d * (d0 * (float) a0 + d1 * (float) a1);
    } else if constexpr (TT == TensorType::IQ3_XXS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint32_t aux = dev_ld_u32(blk + 66 + 4 * ib);
        const float dl = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint8_t * qs = blk + 2 + 8 * ib;
        int acc = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = dev_iq2_signs((aux >> (7 * l)) & 127u);
            const int32_t w0 = dev_iq_neg4(c_iq3xxs_grid[qs[2 * l + 0]], sg & 0x0Fu);
            const int32_t w1 = dev_iq_neg4(c_iq3xxs_grid[qs[2 * l + 1]], sg >> 4);
            acc = dev_sdot4(w0, x_qs[2 * l + 0], acc);
            acc = dev_sdot4(w1, x_qs[2 * l + 1], acc);
        }
        return x_d * dl * (float) acc;
    } else if constexpr (TT == TensorType::IQ3_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const int s4 = (int) ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu);
        const float dl = d * (float) (1 + 2 * s4);
        const uint8_t qh = blk[66 + ib];
        const uint8_t * qs = blk + 2 + 8 * ib;
        const uint8_t * sg = blk + 74 + 4 * ib;
        int acc = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = (uint32_t) qs[2 * l + 0] | (((uint32_t) qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t) qs[2 * l + 1] | (((uint32_t) qh << (7 - 2 * l)) & 256u);
            const int32_t w0 = dev_iq_neg4(c_iq3s_grid[i1], sg[l] & 0x0Fu);
            const int32_t w1 = dev_iq_neg4(c_iq3s_grid[i2], sg[l] >> 4);
            acc = dev_sdot4(w0, x_qs[2 * l + 0], acc);
            acc = dev_sdot4(w1, x_qs[2 * l + 1], acc);
        }
        return x_d * dl * (float) acc;
    } else if constexpr (TT == TensorType::IQ1_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint16_t qh = dev_ld_u16(blk + 34 + 2 * ib);
        const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -k_ggml_iq1_delta : k_ggml_iq1_delta;
        const uint8_t * qs = blk + 2 + 4 * ib;
        int aq = 0, sx = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) (qh >> (3 * l)) & 7u) << 8);
            const uint64_t g = c_iq1s_grid[idx];
            const int32_t x0 = x_qs[2 * l + 0], x1 = x_qs[2 * l + 1];
            aq = dev_sdot4((int) (uint32_t) (g & 0xFFFFFFFFu), x0, aq);
            aq = dev_sdot4((int) (uint32_t) (g >> 32),         x1, aq);
            sx = dev_sdot4(0x01010101, x0, sx);
            sx = dev_sdot4(0x01010101, x1, sx);
        }
        return x_d * dl * ((float) aq + delta * (float) sx);
    } else if constexpr (TT == TensorType::Q6_K) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk + 208));
        const int n  = ib >> 2;
        const int qg = ib & 3;
        const uint8_t * ql = blk + 64 * n + ((qg & 1) ? 32 : 0);
        const uint8_t * qh = blk + 128 + 32 * n;
        const int8_t *  sc = (const int8_t *) (blk + 192) + 8 * n;
        const int ql_sh = (qg >= 2) ? 4 : 0;
        const int qh_sh = qg * 2;
        int a0 = 0, a1 = 0, sx0 = 0, sx1 = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t qlw = (dev_ld_u32(ql + p * 4) >> ql_sh) & 0x0F0F0F0Fu;
            const uint32_t qhw = ((dev_ld_u32(qh + p * 4) >> qh_sh) & 0x03030303u) << 4;
            const int w = (int) (qlw | qhw);
            const int xv = x_qs[p];
            if (p < 4) { a0 = dev_sdot4(w, xv, a0); sx0 = dev_sdot4(0x01010101, xv, sx0); }
            else       { a1 = dev_sdot4(w, xv, a1); sx1 = dev_sdot4(0x01010101, xv, sx1); }
        }
        return x_d * d * (float) ((int) sc[2 * qg + 0] * (a0 - 32 * sx0) + (int) sc[2 * qg + 1] * (a1 - 32 * sx1));
    } else if constexpr (TT == TensorType::IQ1_M) {
        const uint16_t s0 = dev_ld_u16(blk + 48);
        const uint16_t s1 = dev_ld_u16(blk + 50);
        const uint16_t s2 = dev_ld_u16(blk + 52);
        const uint16_t s3 = dev_ld_u16(blk + 54);
        const uint16_t db = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = dev_fp16_to_f32(db);
        const uint16_t sw = dev_ld_u16(blk + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1);
        const float dl1 = d * (float) (2 * ((sw >> (sh + 0)) & 7u) + 1);
        const float dl2 = d * (float) (2 * ((sw >> (sh + 3)) & 7u) + 1);
        const uint8_t h0 = blk[32 + 2 * ib + 0], h1 = blk[32 + 2 * ib + 1];
        const uint8_t * qs = blk + 4 * ib;
        float sum = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t hb = (l < 2) ? h0 : h1;
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) hb << ((l & 1) ? 4 : 8)) & 0x700u);
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -k_ggml_iq1_delta : k_ggml_iq1_delta;
            const uint64_t g = c_iq1s_grid[idx];
            const int32_t x0 = x_qs[2 * l + 0], x1 = x_qs[2 * l + 1];
            int aq = dev_sdot4((int) (uint32_t) (g & 0xFFFFFFFFu), x0, 0);
            aq     = dev_sdot4((int) (uint32_t) (g >> 32),         x1, aq);
            int sx = dev_sdot4(0x01010101, x0, 0);
            sx     = dev_sdot4(0x01010101, x1, sx);
            sum += ((l < 2) ? dl1 : dl2) * ((float) aq + delta * (float) sx);
        }
        return x_d * sum;
    } else {
        return 0.0f;
    }
}

// Compile-time block byte size helper.
template <TensorType TT>
__device__ __host__ constexpr size_t ggml_blk_bytes() {
    if constexpr (TT == TensorType::MXFP4)   return 17;
    if constexpr (TT == TensorType::Q4_0)    return 18;
    if constexpr (TT == TensorType::IQ4_NL)  return 18;
    if constexpr (TT == TensorType::Q8_0)    return 34;
    if constexpr (TT == TensorType::Q2_K)    return 84;
    if constexpr (TT == TensorType::Q3_K)    return 110;
    if constexpr (TT == TensorType::Q4_K)    return 144;
    if constexpr (TT == TensorType::Q5_K)    return 176;
    if constexpr (TT == TensorType::Q6_K)    return 210;
    if constexpr (TT == TensorType::IQ2_XXS) return 66;
    if constexpr (TT == TensorType::IQ2_XS)  return 74;
    if constexpr (TT == TensorType::IQ2_S)   return 82;
    if constexpr (TT == TensorType::IQ3_XXS) return 98;
    if constexpr (TT == TensorType::IQ3_S)   return 110;
    if constexpr (TT == TensorType::IQ4_XS)  return 136;
    if constexpr (TT == TensorType::IQ1_S)   return 50;
    if constexpr (TT == TensorType::IQ1_M)   return 56;
    return 1;
}

template <TensorType TT>
__device__ __host__ constexpr bool ggml_is_blk32() {
    return TT == TensorType::MXFP4 || TT == TensorType::Q4_0 || TT == TensorType::IQ4_NL || TT == TensorType::Q8_0;
}

// =============================================================================
// 2. Fast GPU BF16 Dequantizer (All 15 Formats — Swizzled & Raw -> rocBLAS WMMA)
// =============================================================================

template <TensorType TT, bool SWIZ>
__global__ void k_dequant_ggml_blk32_to_bf16(const uint8_t * __restrict__ src,
                                             uint16_t * __restrict__ dst,
                                             int64_t n_rows, int64_t n_cols) {
    constexpr size_t BB = ggml_blk_bytes<TT>();
    const int64_t nb = n_cols / 32;
    if constexpr (SWIZ) {
        const int64_t bk = blockIdx.x;
        const int64_t tile = blockIdx.y;
        const int r = threadIdx.x; // 0..15
        const int p = threadIdx.y; // 0..3 (4 bytes -> 8 outputs: 4 lo + 4 hi)
        const int64_t row = tile * 16 + r;
        if (row >= n_rows || bk >= nb) return;
        const uint8_t * blk = src + ((size_t) tile * (size_t) nb + (size_t) bk) * (16 * BB);
        const uint32_t qw = ((const uint32_t *) blk)[p * 16 + r];
        const float d = (TT == TensorType::MXFP4)
                            ? dev_e8m0_half_to_f32(blk[256 + r])
                            : dev_fp16_to_f32(((const uint16_t *) (blk + 256))[r]);
        uint16_t * out = dst + row * n_cols + bk * 32;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = (uint8_t) ((qw >> (8 * b)) & 0xFFu);
            const uint32_t lo = byte & 0x0Fu, hi = byte >> 4;
            float v0, v1;
            if constexpr (TT == TensorType::Q4_0) {
                v0 = d * (float) ((int) lo - 8);
                v1 = d * (float) ((int) hi - 8);
            } else if constexpr (TT == TensorType::MXFP4) {
                v0 = d * (float) c_mxfp4[lo];
                v1 = d * (float) c_mxfp4[hi];
            } else {
                v0 = d * (float) c_iq4nl[lo];
                v1 = d * (float) c_iq4nl[hi];
            }
            out[p * 4 + b]      = dev_f32_to_bf16(v0);
            out[16 + p * 4 + b] = dev_f32_to_bf16(v1);
        }
    } else {
        const int64_t row = blockIdx.y;
        const int64_t bk  = (int64_t) blockIdx.x * 16 + threadIdx.y;
        const int p = threadIdx.x; // 0..3
        if (row >= n_rows || bk >= nb) return;
        const uint8_t * blk = src + ((size_t) row * (size_t) nb + (size_t) bk) * BB;
        const float d = (TT == TensorType::MXFP4)
                            ? dev_e8m0_half_to_f32(blk[0])
                            : dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t * qs = blk + ((TT == TensorType::MXFP4) ? 1 : 2) + p * 4;
        uint16_t * out = dst + row * n_cols + bk * 32;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = qs[b];
            const uint32_t lo = byte & 0x0Fu, hi = byte >> 4;
            float v0, v1;
            if constexpr (TT == TensorType::Q4_0) {
                v0 = d * (float) ((int) lo - 8);
                v1 = d * (float) ((int) hi - 8);
            } else if constexpr (TT == TensorType::MXFP4) {
                v0 = d * (float) c_mxfp4[lo];
                v1 = d * (float) c_mxfp4[hi];
            } else {
                v0 = d * (float) c_iq4nl[lo];
                v1 = d * (float) c_iq4nl[hi];
            }
            out[p * 4 + b]      = dev_f32_to_bf16(v0);
            out[16 + p * 4 + b] = dev_f32_to_bf16(v1);
        }
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void dev_store_val(void * out, int idx, float v) {
    if constexpr (OUT_F32) ((float *) out)[idx]    = v;
    else                   ((uint16_t *) out)[idx] = dev_f32_to_bf16(v);
}

// Dequant 1 sub-block of 32 elements from any 256-element raw GGML block -> BF16 or FP32 (0 stack!).
template <TensorType TT, bool OUT_F32 = false>
__device__ __forceinline__ void dev_deq_sub32_raw(const uint8_t * blk, int ib, void * out) {
    if constexpr (TT == TensorType::Q4_K || TT == TensorType::Q5_K) {
        const float d    = dev_fp16_to_f32(dev_ld_u16(blk));
        const float dmin = dev_fp16_to_f32(dev_ld_u16(blk + 2));
        uint32_t sc, mn;
        dev_k4_scale_min_raw(ib, blk + 4, sc, mn);
        const float dl = d * (float) sc, ml = dmin * (float) mn;
        const int g  = ib >> 1;
        const int hi = (ib & 1) ? 4 : 0;
        const uint8_t * qp = blk + ((TT == TensorType::Q5_K) ? 48 : 16) + g * 32;
        const uint8_t * hp = blk + 16;
        const uint8_t hmask = (uint8_t) (1u << ib);
        for (int l = 0; l < 32; ++l) {
            uint32_t q = (qp[l] >> hi) & 0x0Fu;
            if constexpr (TT == TensorType::Q5_K) { if (hp[l] & hmask) q += 16u; }
            dev_store_val<OUT_F32>(out, l, dl * (float) q - ml);
        }
    } else if constexpr (TT == TensorType::Q2_K) {
        const float d    = dev_fp16_to_f32(dev_ld_u16(blk + 80));
        const float dmin = dev_fp16_to_f32(dev_ld_u16(blk + 82));
        const uint8_t s0 = blk[2 * ib + 0], s1 = blk[2 * ib + 1];
        const float dl0 = d * (float) (s0 & 0x0Fu), ml0 = dmin * (float) (s0 >> 4);
        const float dl1 = d * (float) (s1 & 0x0Fu), ml1 = dmin * (float) (s1 >> 4);
        const int n = ib >> 2, sh = (ib & 3) * 2;
        const uint8_t * qp = blk + 16 + n * 32;
        for (int l = 0; l < 16; ++l) {
            dev_store_val<OUT_F32>(out, l,      dl0 * (float) ((qp[l]      >> sh) & 3u) - ml0);
            dev_store_val<OUT_F32>(out, l + 16, dl1 * (float) ((qp[l + 16] >> sh) & 3u) - ml1);
        }
    } else if constexpr (TT == TensorType::Q3_K) {
        const float d_all = dev_fp16_to_f32(dev_ld_u16(blk + 108));
        const uint32_t u0 = dev_ld_u32(blk + 96), u1 = dev_ld_u32(blk + 100), u2 = dev_ld_u32(blk + 104);
        constexpr uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
        const uint32_t a0 = (u0 & km2) | (((u2 >> 0) & km1) << 4);
        const uint32_t a1 = (u1 & km2) | (((u2 >> 2) & km1) << 4);
        const uint32_t a2 = ((u0 >> 4) & km2) | (((u2 >> 4) & km1) << 4);
        const uint32_t a3 = ((u1 >> 4) & km2) | (((u2 >> 6) & km1) << 4);
        const uint32_t sw = (ib < 2) ? a0 : ((ib < 4) ? a1 : ((ib < 6) ? a2 : a3));
        const int sh_s = (ib & 1) * 16;
        const float dl0 = d_all * (float) ((int) ((sw >> sh_s) & 0xFFu) - 32);
        const float dl1 = d_all * (float) ((int) ((sw >> (sh_s + 8)) & 0xFFu) - 32);
        const int n = ib >> 2, sh = (ib & 3) * 2;
        const uint8_t m = (uint8_t) (1u << ib);
        const uint8_t * hm = blk, * qp = blk + 32 + n * 32;
        for (int l = 0; l < 16; ++l) {
            dev_store_val<OUT_F32>(out, l,      dl0 * (float) ((int) ((qp[l]      >> sh) & 3u) - ((hm[l]      & m) ? 0 : 4)));
            dev_store_val<OUT_F32>(out, l + 16, dl1 * (float) ((int) ((qp[l + 16] >> sh) & 3u) - ((hm[l + 16] & m) ? 0 : 4)));
        }
    } else if constexpr (TT == TensorType::IQ4_XS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint16_t sh = dev_ld_u16(blk + 2);
        const int ls = (int) (((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float) (ls - 32);
        const uint8_t * qp = blk + 8 + ib * 16;
        for (int j = 0; j < 16; ++j) {
            dev_store_val<OUT_F32>(out, j,      dl * (float) c_iq4nl[qp[j] & 0x0Fu]);
            dev_store_val<OUT_F32>(out, j + 16, dl * (float) c_iq4nl[qp[j] >> 4]);
        }
    } else if constexpr (TT == TensorType::IQ2_XXS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint32_t aux0 = dev_ld_u32(blk + 2 + ib * 8), aux1 = dev_ld_u32(blk + 6 + ib * 8);
        const float dl = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const int2 w = dev_iq_neg8(c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu], dev_iq2_signs((aux1 >> (7 * l)) & 127u));
            for (int j = 0; j < 4; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j + 0, dl * (float) (int8_t) ((w.x >> (8 * j)) & 0xFF));
                dev_store_val<OUT_F32>(out, 8 * l + j + 4, dl * (float) (int8_t) ((w.y >> (8 * j)) & 0xFF));
            }
        }
    } else if constexpr (TT == TensorType::IQ2_XS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t sc = blk[66 + ib];
        const float d0 = d * (0.5f + (float) (sc & 0x0Fu)) * 0.25f;
        const float d1 = d * (0.5f + (float) (sc >> 4))    * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = dev_ld_u16(blk + 2 + (4 * ib + l) * 2);
            const int2 w = dev_iq_neg8(c_iq2xs_grid[q & 511u], dev_iq2_signs(q >> 9));
            const float dl = (l < 2) ? d0 : d1;
            for (int j = 0; j < 4; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j + 0, dl * (float) (int8_t) ((w.x >> (8 * j)) & 0xFF));
                dev_store_val<OUT_F32>(out, 8 * l + j + 4, dl * (float) (int8_t) ((w.y >> (8 * j)) & 0xFF));
            }
        }
    } else if constexpr (TT == TensorType::IQ2_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t qh = blk[66 + ib], sc = blk[74 + ib];
        const float d0 = d * (0.5f + (float) (sc & 0x0Fu)) * 0.25f;
        const float d1 = d * (0.5f + (float) (sc >> 4))    * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) blk[2 + 4 * ib + l] | (((uint32_t) qh << (8 - 2 * l)) & 0x300u);
            const int2 w = dev_iq_neg8(c_iq2s_grid[idx], blk[34 + 4 * ib + l]);
            const float dl = (l < 2) ? d0 : d1;
            for (int j = 0; j < 4; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j + 0, dl * (float) (int8_t) ((w.x >> (8 * j)) & 0xFF));
                dev_store_val<OUT_F32>(out, 8 * l + j + 4, dl * (float) (int8_t) ((w.y >> (8 * j)) & 0xFF));
            }
        }
    } else if constexpr (TT == TensorType::IQ3_XXS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint32_t aux = dev_ld_u32(blk + 66 + 4 * ib);
        const float dl = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint8_t * qs = blk + 2 + 8 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = dev_iq2_signs((aux >> (7 * l)) & 127u);
            const int32_t w0 = dev_iq_neg4(c_iq3xxs_grid[qs[2 * l + 0]], sg & 0x0Fu);
            const int32_t w1 = dev_iq_neg4(c_iq3xxs_grid[qs[2 * l + 1]], sg >> 4);
            for (int j = 0; j < 4; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j + 0, dl * (float) (int8_t) ((w0 >> (8 * j)) & 0xFF));
                dev_store_val<OUT_F32>(out, 8 * l + j + 4, dl * (float) (int8_t) ((w1 >> (8 * j)) & 0xFF));
            }
        }
    } else if constexpr (TT == TensorType::IQ3_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const int s4 = (int) ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu);
        const float dl = d * (float) (1 + 2 * s4);
        const uint8_t qh = blk[66 + ib];
        const uint8_t * qs = blk + 2 + 8 * ib, * sg = blk + 74 + 4 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = (uint32_t) qs[2 * l + 0] | (((uint32_t) qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t) qs[2 * l + 1] | (((uint32_t) qh << (7 - 2 * l)) & 256u);
            const int32_t w0 = dev_iq_neg4(c_iq3s_grid[i1], sg[l] & 0x0Fu);
            const int32_t w1 = dev_iq_neg4(c_iq3s_grid[i2], sg[l] >> 4);
            for (int j = 0; j < 4; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j + 0, dl * (float) (int8_t) ((w0 >> (8 * j)) & 0xFF));
                dev_store_val<OUT_F32>(out, 8 * l + j + 4, dl * (float) (int8_t) ((w1 >> (8 * j)) & 0xFF));
            }
        }
    } else if constexpr (TT == TensorType::IQ1_S) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint16_t qh = dev_ld_u16(blk + 34 + 2 * ib);
        const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -k_ggml_iq1_delta : k_ggml_iq1_delta;
        const uint8_t * qs = blk + 2 + 4 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = c_iq1s_grid[(uint32_t) qs[l] | (((uint32_t) (qh >> (3 * l)) & 7u) << 8)];
            for (int j = 0; j < 8; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j, dl * ((float) (int8_t) ((g >> (8 * j)) & 0xFF) + delta));
            }
        }
    } else if constexpr (TT == TensorType::IQ1_M) {
        const uint16_t s0 = dev_ld_u16(blk + 48), s1 = dev_ld_u16(blk + 50);
        const uint16_t s2 = dev_ld_u16(blk + 52), s3 = dev_ld_u16(blk + 54);
        const float d = dev_fp16_to_f32((uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u)));
        const uint16_t sw = dev_ld_u16(blk + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1);
        const float dl1 = d * (float) (2 * ((sw >> (sh + 0)) & 7u) + 1);
        const float dl2 = d * (float) (2 * ((sw >> (sh + 3)) & 7u) + 1);
        const uint8_t h0 = blk[32 + 2 * ib + 0], h1 = blk[32 + 2 * ib + 1];
        const uint8_t * qs = blk + 4 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint8_t hb = (l < 2) ? h0 : h1;
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) hb << ((l & 1) ? 4 : 8)) & 0x700u);
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -k_ggml_iq1_delta : k_ggml_iq1_delta;
            const float dl = (l < 2) ? dl1 : dl2;
            const uint64_t g = c_iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                dev_store_val<OUT_F32>(out, 8 * l + j, dl * ((float) (int8_t) ((g >> (8 * j)) & 0xFF) + delta));
            }
        }
    }
}

template <TensorType TT>
__global__ void k_dequant_ggml_blk256_raw_to_bf16(const uint8_t * __restrict__ src,
                                                  uint16_t * __restrict__ dst,
                                                  int64_t n_rows, int64_t n_cols) {
    constexpr size_t BB = ggml_blk_bytes<TT>();
    const int64_t nb  = n_cols / 256;
    const int64_t row = blockIdx.y;
    const int64_t sub_global = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t bk  = sub_global >> 3;
    const int     ib  = (int) (sub_global & 7);
    if (row >= n_rows || bk >= nb) return;
    const uint8_t * blk = src + ((size_t) row * (size_t) nb + (size_t) bk) * BB;
    dev_deq_sub32_raw<TT, false>(blk, ib, dst + row * n_cols + bk * 256 + ib * 32);
}

template <TensorType TT>
__global__ void k_dequant_ggml_blk256_swiz_to_bf16(const uint8_t * __restrict__ src,
                                                   uint16_t * __restrict__ dst,
                                                   int64_t n_rows, int64_t n_cols) {
    constexpr size_t BB = ggml_blk_bytes<TT>();
    const int64_t nb   = n_cols / 256;
    const int64_t bk   = blockIdx.x;
    const int64_t tile = blockIdx.y;
    const int r  = threadIdx.x; // 0..15
    const int ib = threadIdx.y; // 0..7
    const int64_t row = tile * 16 + r;
    if (row >= n_rows || bk >= nb) return;
    const uint8_t * blk = src + ((size_t) tile * (size_t) nb + (size_t) bk) * (16 * BB);
    const uint32_t * q32  = (const uint32_t *) blk;
    const uint32_t * qh32 = (TT == TensorType::Q5_K) ? (const uint32_t *) (blk + 2048) : nullptr;
    const uint32_t * sc32 = (const uint32_t *) (blk + ((TT == TensorType::Q5_K) ? 2560 : 2048));
    const uint32_t   dm   = ((const uint32_t *) (blk + ((TT == TensorType::Q5_K) ? 2752 : 2240)))[r];
    const float d    = dev_fp16_to_f32((uint16_t) (dm & 0xFFFFu));
    const float dmin = dev_fp16_to_f32((uint16_t) (dm >> 16));
    uint32_t sc, mn;
    dev_k4_scale_min(ib, sc32[0 * 16 + r], sc32[1 * 16 + r], sc32[2 * 16 + r], sc, mn);
    const float dl = d * (float) sc, ml = dmin * (float) mn;
    const int g = ib >> 1, hi = (ib & 1) ? 4 : 0;
    uint16_t * out = dst + row * n_cols + bk * 256 + ib * 32;
    for (int p = 0; p < 8; ++p) {
        const uint32_t qw = (q32[(g * 8 + p) * 16 + r] >> hi) & 0x0F0F0F0Fu;
        const uint32_t hw = (TT == TensorType::Q5_K) ? (((qh32[p * 16 + r] >> ib) & 0x01010101u) << 4) : 0u;
        const uint32_t w4 = qw | hw;
        out[p * 4 + 0] = dev_f32_to_bf16(dl * (float) ((w4 >>  0) & 0xFFu) - ml);
        out[p * 4 + 1] = dev_f32_to_bf16(dl * (float) ((w4 >>  8) & 0xFFu) - ml);
        out[p * 4 + 2] = dev_f32_to_bf16(dl * (float) ((w4 >> 16) & 0xFFu) - ml);
        out[p * 4 + 3] = dev_f32_to_bf16(dl * (float) ((w4 >> 24) & 0xFFu) - ml);
    }
}

// Embedding lookup kernel via sub-block dequant (raw GGUF rows).
template <TensorType TT>
__global__ void k_embed_ggml(const uint8_t * __restrict__ W,
                             const int32_t * __restrict__ tok_ids,
                             float * __restrict__ out,
                             int64_t n_tokens, int64_t dim) {
    const int64_t tok = blockIdx.y;
    const int64_t ib_g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_sub = dim / 32;
    if (tok >= n_tokens || ib_g >= n_sub) return;
    const int64_t row = tok_ids[tok];
    constexpr size_t BB = ggml_blk_bytes<TT>();
    if constexpr (ggml_is_blk32<TT>()) {
        const uint8_t * blk = W + ((size_t) row * (size_t) n_sub + (size_t) ib_g) * BB;
        const float d = (TT == TensorType::MXFP4) ? dev_e8m0_half_to_f32(blk[0]) : dev_fp16_to_f32(dev_ld_u16(blk));
        const uint8_t * qs = blk + ((TT == TensorType::MXFP4) ? 1 : 2);
        float * dst = out + tok * dim + ib_g * 32;
        for (int j = 0; j < 16; ++j) {
            const uint32_t lo = qs[j] & 0x0Fu, hi = qs[j] >> 4;
            if constexpr (TT == TensorType::Q4_0) {
                dst[j]      = d * (float) ((int) lo - 8);
                dst[j + 16] = d * (float) ((int) hi - 8);
            } else if constexpr (TT == TensorType::MXFP4) {
                dst[j]      = d * (float) c_mxfp4[lo];
                dst[j + 16] = d * (float) c_mxfp4[hi];
            } else {
                dst[j]      = d * (float) c_iq4nl[lo];
                dst[j + 16] = d * (float) c_iq4nl[hi];
            }
        }
    } else {
        const int64_t nb = dim / 256;
        const int64_t bk = ib_g >> 3;
        const int     ib = (int) (ib_g & 7);
        const uint8_t * blk = W + ((size_t) row * (size_t) nb + (size_t) bk) * BB;
        dev_deq_sub32_raw<TT, true>(blk, ib, out + tok * dim + ib_g * 32);
    }
}

// =============================================================================
// 3. Zero-Spill Wave32 Coalesced GEMV (T=1) & TN GEMM (T=2..16)
// =============================================================================

// 3a. Swizzled Tile-16 T=1 GEMV for MXFP4 / Q4_0 / IQ4_NL (100% coalesced 16-row tiles!)
template <TensorType TT, int N_WARPS>
__global__ void k_gemv_ggml_blk32_swiz_t1(const uint8_t * __restrict__ W,
                                          const int32_t * __restrict__ x_qs,
                                          const float * __restrict__ x_d,
                                          float * __restrict__ Y,
                                          int64_t M, int64_t K, float sc, bool accumulate) {
    constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
    const int64_t tile = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int r    = lane & 15;
    const int lk   = lane >> 4; // 0 or 1
    const int64_t row = tile * 16 + r;
    const int64_t nb  = K / 32;
    const uint8_t * tile_base = W + (size_t) tile * (size_t) nb * TB;

    float sum = 0.0f;
    if (row < M) {
        const int stride = N_WARPS * 2;
        for (int64_t bk = wid * 2 + lk; bk < nb; bk += stride) {
            sum += dev_dot_blk32<TT, true>(tile_base + (size_t) bk * TB, r, x_qs + bk * 8, x_d[bk]);
        }
    }
    sum += __shfl_down(sum, 16, WAVE);
    __shared__ float s_red[N_WARPS][16];
    if (lk == 0) s_red[wid][r] = sum;
    __syncthreads();
    if (wid == 0 && lk == 0 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_red[w][r];
        tot *= sc;
        if (accumulate) Y[row] += tot; else Y[row] = tot;
    }
}

// 3b. Swizzled Tile-16 TN=4 GEMM for MXFP4 / Q4_0 / IQ4_NL (single weight pass for 4 tokens!)
template <TensorType TT>
__global__ void k_gemm_ggml_blk32_swiz_tn(const uint8_t * __restrict__ W,
                                          const int32_t * __restrict__ x_qs,
                                          const float * __restrict__ x_d,
                                          float * __restrict__ Y,
                                          int64_t M, int64_t K, int64_t n_tokens, float sc, bool accumulate) {
    constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int nt = (int) min<int64_t>(4, n_tokens - t0);
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y; // 0..3
    const int r    = lane & 15;
    const int lk   = lane >> 4;
    const int64_t row = tile * 16 + r;
    const int64_t nb  = K / 32;
    const uint8_t * tile_base = W + (size_t) tile * (size_t) nb * TB;

    float sum[4] = { 0.f, 0.f, 0.f, 0.f };
    if (row < M) {
        for (int64_t bk = wid * 2 + lk; bk < nb; bk += 8) {
            const uint8_t * blk = tile_base + (size_t) bk * TB;
            for (int t = 0; t < nt; ++t) {
                const int64_t q8i = (t0 + t) * nb + bk;
                sum[t] += dev_dot_blk32<TT, true>(blk, r, x_qs + q8i * 8, x_d[q8i]);
            }
        }
    }
    __shared__ float s_red[4][4][16];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        sum[t] += __shfl_down(sum[t], 16, WAVE);
        if (lk == 0) s_red[wid][t][r] = sum[t];
    }
    __syncthreads();
    if (wid < nt && lk == 0 && row < M) {
        float tot = (s_red[0][wid][r] + s_red[1][wid][r] + s_red[2][wid][r] + s_red[3][wid][r]) * sc;
        float * dst = Y + (t0 + wid) * M + row;
        if (accumulate) *dst += tot; else *dst = tot;
    }
}

// 3c. Swizzled Tile-16 T=1 GEMV for Q4_K / Q5_K (pair64 K-parallel: 4x occupancy, 1x DRAM, 100% active on K=512!)
template <TensorType TT, int N_WARPS>
__global__ void k_gemv_ggml_blk256_swiz_t1(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ Y,
                                           int64_t M, int64_t K, float sc, bool accumulate) {
    constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
    const int64_t tile = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int r    = lane & 15;
    const int lk   = lane >> 4;
    const int64_t row = tile * 16 + r;
    const int64_t nb  = K / 256;
    const int64_t n_pairs = nb * 4;
    const uint8_t * tile_base = W + (size_t) tile * (size_t) nb * TB;

    float sum = 0.0f;
    if (row < M) {
        const int stride = N_WARPS * 2;
        for (int64_t pr = wid * 2 + lk; pr < n_pairs; pr += stride) {
            const int64_t bk = pr >> 2;
            const int     g  = (int) (pr & 3);
            sum += dev_dot_pair64_swiz<TT>(tile_base + (size_t) bk * TB, r, g, x_qs + pr * 16, x_d + pr * 2);
        }
    }
    sum += __shfl_down(sum, 16, WAVE);
    __shared__ float s_red[N_WARPS][16];
    if (lk == 0) s_red[wid][r] = sum;
    __syncthreads();
    if (wid == 0 && lk == 0 && row < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_red[w][r];
        tot *= sc;
        if (accumulate) Y[row] += tot; else Y[row] = tot;
    }
}

// 3c-2. Zero-LDS, Zero-Barrier 4-Tile-per-Block NOSYNC T=1 GEMV for large-M Q4_K / Q5_K (M >= 4096)!
template <TensorType TT>
__global__ void k_gemv_ggml_blk256_swiz_t1_nosync(const uint8_t * __restrict__ W,
                                                  const int32_t * __restrict__ x_qs,
                                                  const float * __restrict__ x_d,
                                                  float * __restrict__ Y,
                                                  int64_t M, int64_t K, float sc, bool accumulate) {
    constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
    const int64_t tile = (int64_t) blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int r    = lane & 15;
    const int lk   = lane >> 4;
    const int64_t row = tile * 16 + r;
    if (row >= M) return;
    const int64_t nb = K / 256;
    const int64_t n_pairs = nb * 4;
    const uint8_t * tile_base = W + (size_t) tile * (size_t) nb * TB;
    float sum = 0.0f;
    for (int64_t pr = lk; pr < n_pairs; pr += 2) {
        const int64_t bk = pr >> 2;
        const int     g  = (int) (pr & 3);
        sum += dev_dot_pair64_swiz<TT>(tile_base + (size_t) bk * TB, r, g, x_qs + pr * 16, x_d + pr * 2);
    }
    sum += __shfl_down(sum, 16, WAVE);
    if (lk == 0) {
        const float tot = sum * sc;
        if (accumulate) Y[row] += tot; else Y[row] = tot;
    }
}

// 3d. Swizzled Tile-16 TN=4 GEMM for Q4_K / Q5_K (pair64 K-parallel, exact match with T=1 N_WARPS=4!)
template <TensorType TT>
__global__ void k_gemm_ggml_blk256_swiz_tn(const uint8_t * __restrict__ W,
                                           const int32_t * __restrict__ x_qs,
                                           const float * __restrict__ x_d,
                                           float * __restrict__ Y,
                                           int64_t M, int64_t K, int64_t n_tokens, float sc, bool accumulate) {
    constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
    const int64_t tile = blockIdx.x;
    const int64_t t0   = (int64_t) blockIdx.y * 4;
    const int nt = (int) min<int64_t>(4, n_tokens - t0);
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int r    = lane & 15;
    const int lk   = lane >> 4;
    const int64_t row = tile * 16 + r;
    const int64_t nb  = K / 256;
    const int64_t n_pairs = nb * 4;
    const int64_t nb32 = K / 32;
    const uint8_t * tile_base = W + (size_t) tile * (size_t) nb * TB;

    float sum[4] = { 0.f, 0.f, 0.f, 0.f };
    if (row < M) {
        for (int64_t pr = wid * 2 + lk; pr < n_pairs; pr += 8) {
            const int64_t bk = pr >> 2;
            const int     g  = (int) (pr & 3);
            const uint8_t * blk = tile_base + (size_t) bk * TB;
            for (int t = 0; t < nt; ++t) {
                const int64_t q8_off = (t0 + t) * nb32 + pr * 2;
                sum[t] += dev_dot_pair64_swiz<TT>(blk, r, g, x_qs + q8_off * 8, x_d + q8_off);
            }
        }
    }
    __shared__ float s_red[4][4][16];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        sum[t] += __shfl_down(sum[t], 16, WAVE);
        if (lk == 0) s_red[wid][t][r] = sum[t];
    }
    __syncthreads();
    if (wid < nt && lk == 0 && row < M) {
        float tot = (s_red[0][wid][r] + s_red[1][wid][r] + s_red[2][wid][r] + s_red[3][wid][r]) * sc;
        float * dst = Y + (t0 + wid) * M + row;
        if (accumulate) *dst += tot; else *dst = tot;
    }
}

// 3e. Raw Row-Major Wave32 GEMV (T=1) for ALL 15 GGML / Unsloth UD Types!
// For 256-elem types: 8 lanes/super-block (sub=lane&7 -> 1:1 with Q8_0!) -> 100% wave utilization & 0 B spills!
// 4 rows per block (blockDim = (32, 4), grid = (M+3)/4).
template <TensorType TT>
__global__ void k_gemv_ggml_raw_t1(const uint8_t * __restrict__ W,
                                   const int32_t * __restrict__ x_qs,
                                   const float * __restrict__ x_d,
                                   float * __restrict__ Y,
                                   int64_t M, int64_t K, float sc, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    constexpr size_t BB = ggml_blk_bytes<TT>();
    float sum = 0.0f;
    if constexpr (ggml_is_blk32<TT>()) {
        const int64_t nb = K / 32;
        const uint8_t * row_p = W + (size_t) row * (size_t) nb * BB;
        for (int64_t bk = lane; bk < nb; bk += WAVE) {
            sum += dev_dot_blk32<TT, false>(row_p + (size_t) bk * BB, 0, x_qs + bk * 8, x_d[bk]);
        }
    } else {
        const int64_t nb = K / 256;
        const uint8_t * row_p = W + (size_t) row * (size_t) nb * BB;
        const int ib   = lane & 7;
        const int kgrp = lane >> 3; // 0..3
        for (int64_t bk = kgrp; bk < nb; bk += 4) {
            const int64_t q8i = bk * 8 + ib;
            sum += dev_dot_sub32_raw<TT>(row_p + (size_t) bk * BB, ib, x_qs + q8i * 8, x_d[q8i]);
        }
    }
    sum = dev_warp_sum(sum);
    if (lane == 0) {
        const float v = sum * sc;
        if (accumulate) Y[row] += v; else Y[row] = v;
    }
}

// 3f. Raw Row-Major Wave32 TN=4 GEMM (T=2..16) for ALL 15 GGML / Unsloth UD Types!
template <TensorType TT>
__global__ void k_gemm_ggml_raw_tn(const uint8_t * __restrict__ W,
                                   const int32_t * __restrict__ x_qs,
                                   const float * __restrict__ x_d,
                                   float * __restrict__ Y,
                                   int64_t M, int64_t K, int64_t n_tokens, float sc, bool accumulate) {
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.y;
    const int64_t t0  = (int64_t) blockIdx.y * 4;
    if (row >= M) return;
    const int nt   = (int) min<int64_t>(4, n_tokens - t0);
    const int lane = threadIdx.x;
    constexpr size_t BB = ggml_blk_bytes<TT>();
    const int64_t nb32  = K / 32;
    float sum[4] = { 0.f, 0.f, 0.f, 0.f };
    if constexpr (ggml_is_blk32<TT>()) {
        const uint8_t * row_p = W + (size_t) row * (size_t) nb32 * BB;
        for (int64_t bk = lane; bk < nb32; bk += WAVE) {
            const uint8_t * blk = row_p + (size_t) bk * BB;
            for (int t = 0; t < nt; ++t) {
                const int64_t q8i = (t0 + t) * nb32 + bk;
                sum[t] += dev_dot_blk32<TT, false>(blk, 0, x_qs + q8i * 8, x_d[q8i]);
            }
        }
    } else {
        const int64_t nb = K / 256;
        const uint8_t * row_p = W + (size_t) row * (size_t) nb * BB;
        const int ib   = lane & 7;
        const int kgrp = lane >> 3;
        for (int64_t bk = kgrp; bk < nb; bk += 4) {
            const uint8_t * blk = row_p + (size_t) bk * BB;
            for (int t = 0; t < nt; ++t) {
                const int64_t q8i = (t0 + t) * nb32 + bk * 8 + ib;
                sum[t] += dev_dot_sub32_raw<TT>(blk, ib, x_qs + q8i * 8, x_d[q8i]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < nt) {
            const float s = dev_warp_sum(sum[t]);
            if (lane == 0) {
                float * dst = Y + (t0 + t) * M + row;
                const float v = s * sc;
                if (accumulate) *dst += v; else *dst = v;
            }
        }
    }
}

// =============================================================================
// 4. 100% GPU-Side Zero-Sync Fused MoE Kernels (Gate+Up+Act -> Q8 & Down)
// =============================================================================

__device__ __forceinline__ float dev_moe_act(float g, float u, bool use_geglu, float swiglu_limit) {
    if (use_geglu) {
        const float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
        return (g * cdf) * u;
    }
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fmaxf(-swiglu_limit, fminf(u, swiglu_limit));
    }
    return (g / (1.0f + expf(-g))) * u;
}

// 4a. Fused MoE Gate+Up+Act -> Q8_0 (32 output rows per block, 1 block per 32-elem Q8 output group!)
// Grid: (d_ff / 32, n_expert_used, n_tokens), Block: (32, 8)
// Supports BOTH AMD_TILE16_SWIZ (Q4_K, Q5_K, MXFP4, Q4_0, IQ4_NL) AND GGUF_ROW_MAJOR (ALL 15 types)!
template <TensorType TT, bool SWIZ>
__global__ void k_moe_ggml_gate_up_to_q8(const uint8_t * __restrict__ W_gate,
                                         const uint8_t * __restrict__ W_up,
                                         const int32_t * __restrict__ in_qs,
                                         const float * __restrict__ in_d,
                                         const int32_t * __restrict__ topk_ids,
                                         const float * __restrict__ g_exp_sc,
                                         const float * __restrict__ u_exp_sc,
                                         float g_tsc, float u_tsc,
                                         int32_t * __restrict__ h_qs,
                                         float * __restrict__ h_d,
                                         int d_ff, int d_model, int n_expert_used,
                                         size_t exp_bytes, bool use_geglu, float swiglu_limit) {
    const int grp32 = (int) blockIdx.x;
    const int slot  = (int) blockIdx.y;
    const int tok   = (int) blockIdx.z;
    const int entry = tok * n_expert_used + slot;
    const int eid   = topk_ids[entry];
    const float sg  = g_tsc * (g_exp_sc ? g_exp_sc[eid] : 1.0f);
    const float su  = u_tsc * (u_exp_sc ? u_exp_sc[eid] : 1.0f);

    const uint8_t * wg = W_gate + (size_t) eid * exp_bytes;
    const uint8_t * wu = W_up   + (size_t) eid * exp_bytes;
    const int nb32 = d_model / 32;
    const int32_t * xq = in_qs + (int64_t) tok * nb32 * 8;
    const float *   xd = in_d  + (int64_t) tok * nb32;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y; // 0..7
    __shared__ float s_act[32];

    if constexpr (SWIZ) {
        // 2 tiles of 16 rows = 32 output rows; warps 0..3 -> tile 0, warps 4..7 -> tile 1!
        const int half = wid >> 2;  // 0 or 1
        const int lw   = wid & 3;   // 0..3
        const int r    = lane & 15; // 0..15
        const int lk   = lane >> 4; // 0 or 1
        const int tile = grp32 * 2 + half;
        constexpr size_t TB = 16 * ggml_blk_bytes<TT>();

        float gv = 0.0f, uv = 0.0f;
        if constexpr (ggml_is_blk32<TT>()) {
            const uint8_t * tg = wg + (size_t) tile * (size_t) nb32 * TB;
            const uint8_t * tu = wu + (size_t) tile * (size_t) nb32 * TB;
            for (int bk = lw * 2 + lk; bk < nb32; bk += 8) {
                gv += dev_dot_blk32<TT, true>(tg + (size_t) bk * TB, r, xq + bk * 8, xd[bk]);
                uv += dev_dot_blk32<TT, true>(tu + (size_t) bk * TB, r, xq + bk * 8, xd[bk]);
            }
        } else if constexpr (TT == TensorType::Q6_K) {
            const int nb = d_model / 256;
            const int n_halves = nb * 2;
            const uint8_t * tg = wg + (size_t) tile * (size_t) nb * TB;
            const uint8_t * tu = wu + (size_t) tile * (size_t) nb * TB;
            for (int hf = lw * 2 + lk; hf < n_halves; hf += 8) {
                const int bk = hf >> 1;
                const int h  = hf & 1;
                gv += dev_dot_q6k_half128_swiz<TT>(tg + (size_t) bk * TB, r, h, xq + hf * 32, xd + hf * 4);
                uv += dev_dot_q6k_half128_swiz<TT>(tu + (size_t) bk * TB, r, h, xq + hf * 32, xd + hf * 4);
            }
        } else {
            const int nb = d_model / 256;
            const int n_pairs = nb * 4;
            const uint8_t * tg = wg + (size_t) tile * (size_t) nb * TB;
            const uint8_t * tu = wu + (size_t) tile * (size_t) nb * TB;
            for (int pr = lw * 2 + lk; pr < n_pairs; pr += 8) {
                const int bk = pr >> 2;
                const int g  = pr & 3;
                gv += dev_dot_pair64_swiz<TT>(tg + (size_t) bk * TB, r, g, xq + pr * 16, xd + pr * 2);
                uv += dev_dot_pair64_swiz<TT>(tu + (size_t) bk * TB, r, g, xq + pr * 16, xd + pr * 2);
            }
        }
        gv += __shfl_down(gv, 16, WAVE);
        uv += __shfl_down(uv, 16, WAVE);
        __shared__ float s_g[2][4][16];
        __shared__ float s_u[2][4][16];
        if (lk == 0) { s_g[half][lw][r] = gv; s_u[half][lw][r] = uv; }
        __syncthreads();
        if (lw == 0 && lk == 0) {
            const float gtot = (s_g[half][0][r] + s_g[half][1][r] + s_g[half][2][r] + s_g[half][3][r]) * sg;
            const float utot = (s_u[half][0][r] + s_u[half][1][r] + s_u[half][2][r] + s_u[half][3][r]) * su;
            s_act[half * 16 + r] = dev_moe_act(gtot, utot, use_geglu, swiglu_limit);
        }
    } else {
        // Raw row-major: 8 warps compute 4 rows each (32 rows total)!
        constexpr size_t BB = ggml_blk_bytes<TT>();
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_loc = pass * 8 + wid;
            const int row   = grp32 * 32 + r_loc;
            float gv = 0.0f, uv = 0.0f;
            if constexpr (ggml_is_blk32<TT>()) {
                const uint8_t * rg = wg + (size_t) row * (size_t) nb32 * BB;
                const uint8_t * ru = wu + (size_t) row * (size_t) nb32 * BB;
                for (int bk = lane; bk < nb32; bk += WAVE) {
                    gv += dev_dot_blk32<TT, false>(rg + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
                    uv += dev_dot_blk32<TT, false>(ru + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
                }
            } else {
                const int nb   = d_model / 256;
                const int ib   = lane & 7;
                const int kgrp = lane >> 3;
                const uint8_t * rg = wg + (size_t) row * (size_t) nb * BB;
                const uint8_t * ru = wu + (size_t) row * (size_t) nb * BB;
                for (int bk = kgrp; bk < nb; bk += 4) {
                    const int q8i = bk * 8 + ib;
                    gv += dev_dot_sub32_raw<TT>(rg + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
                    uv += dev_dot_sub32_raw<TT>(ru + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
                }
            }
            gv = dev_warp_sum(gv);
            uv = dev_warp_sum(uv);
            if (lane == 0) {
                s_act[r_loc] = dev_moe_act(gv * sg, uv * su, use_geglu, swiglu_limit);
            }
        }
    }
    __syncthreads();

    // Warp 0 quantizes the 32 activated outputs directly into Q8_0 (ZERO extra kernel launch!).
    if (wid == 0) {
        const float v = s_act[lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = max(-127, min(127, (int32_t) lrintf(v * inv_d)));
        const int64_t out_blk = (int64_t) entry * (d_ff / 32) + grp32;
        if (lane == 0) h_d[out_blk] = d;
        const int32_t q0 = q & 0xFF;
        const int32_t q1 = __shfl_down(q0, 1, WAVE);
        const int32_t q2 = __shfl_down(q0, 2, WAVE);
        const int32_t q3 = __shfl_down(q0, 3, WAVE);
        if ((lane & 3) == 0) {
            h_qs[out_blk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
}

// 4b. Zero-Atomic Fused MoE Down + Weighted Token Reduction!
// Grid: (d_model / 16, 1, n_tokens), Block: (32, 8) -> ZERO hipMemsetAsync, ZERO atomicAdd!
// Each warp wid processes expert slots wid, wid+8, ... and reduces across warps in LDS!
template <TensorType TT, bool SWIZ>
__global__ void k_moe_ggml_down_q8(const uint8_t * __restrict__ W_down,
                                   const int32_t * __restrict__ h_qs,
                                   const float * __restrict__ h_d,
                                   const int32_t * __restrict__ topk_ids,
                                   const float * __restrict__ topk_weights,
                                   const float * __restrict__ d_exp_sc,
                                   float d_tsc,
                                   float * __restrict__ Y,
                                   int d_model, int d_ff, int n_expert_used,
                                   size_t exp_bytes) {
    const int tile = (int) blockIdx.x;
    const int tok  = (int) blockIdx.z;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y; // 0..7
    const int nb32 = d_ff / 32;
    __shared__ float s_acc[8][16];

    if constexpr (SWIZ) {
        const int r  = lane & 15;
        const int lk = lane >> 4;
        const int row = tile * 16 + r;
        constexpr size_t TB = 16 * ggml_blk_bytes<TT>();
        float acc = 0.0f;
        if (row < d_model) {
            for (int slot = wid; slot < n_expert_used; slot += 8) {
                const int entry = tok * n_expert_used + slot;
                const int eid   = topk_ids[entry];
                const float wt  = topk_weights[entry] * d_tsc * (d_exp_sc ? d_exp_sc[eid] : 1.0f);
                const uint8_t * wd = W_down + (size_t) eid * exp_bytes;
                const int32_t * xq = h_qs + (int64_t) entry * nb32 * 8;
                const float *   xd = h_d  + (int64_t) entry * nb32;
                float s = 0.0f;
                if constexpr (ggml_is_blk32<TT>()) {
                    const uint8_t * td = wd + (size_t) tile * (size_t) nb32 * TB;
                    for (int bk = lk; bk < nb32; bk += 2) {
                        s += dev_dot_blk32<TT, true>(td + (size_t) bk * TB, r, xq + bk * 8, xd[bk]);
                    }
                } else if constexpr (TT == TensorType::Q6_K) {
                    const int nb = d_ff / 256;
                    const int n_halves = nb * 2;
                    const uint8_t * td = wd + (size_t) tile * (size_t) nb * TB;
                    for (int hf = lk; hf < n_halves; hf += 2) {
                        const int bk = hf >> 1;
                        const int h  = hf & 1;
                        s += dev_dot_q6k_half128_swiz<TT>(td + (size_t) bk * TB, r, h, xq + hf * 32, xd + hf * 4);
                    }
                } else {
                    const int nb = d_ff / 256;
                    const int n_pairs = nb * 4;
                    const uint8_t * td = wd + (size_t) tile * (size_t) nb * TB;
                    for (int pr = lk; pr < n_pairs; pr += 2) {
                        const int bk = pr >> 2;
                        const int g  = pr & 3;
                        s += dev_dot_pair64_swiz<TT>(td + (size_t) bk * TB, r, g, xq + pr * 16, xd + pr * 2);
                    }
                }
                acc += s * wt;
            }
        }
        acc += __shfl_down(acc, 16, WAVE);
        if (lk == 0) s_acc[wid][r] = acc;
        __syncthreads();
        if (wid == 0 && lk == 0 && row < d_model) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_acc[w][r];
            Y[(int64_t) tok * d_model + row] = tot;
        }
    } else {
        // Raw row-major: 8 warps split the 16 rows (2 rows per warp) across all active experts!
        constexpr size_t BB = ggml_blk_bytes<TT>();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r_loc = pass * 8 + wid;
            const int row   = tile * 16 + r_loc;
            if (row >= d_model) continue;
            float tot = 0.0f;
            for (int slot = 0; slot < n_expert_used; ++slot) {
                const int entry = tok * n_expert_used + slot;
                const int eid   = topk_ids[entry];
                const float wt  = topk_weights[entry] * d_tsc * (d_exp_sc ? d_exp_sc[eid] : 1.0f);
                const uint8_t * wd = W_down + (size_t) eid * exp_bytes;
                const int32_t * xq = h_qs + (int64_t) entry * nb32 * 8;
                const float *   xd = h_d  + (int64_t) entry * nb32;
                float s = 0.0f;
                if constexpr (ggml_is_blk32<TT>()) {
                    const uint8_t * rd = wd + (size_t) row * (size_t) nb32 * BB;
                    for (int bk = lane; bk < nb32; bk += WAVE) {
                        s += dev_dot_blk32<TT, false>(rd + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
                    }
                } else {
                    const int nb   = d_ff / 256;
                    const int ib   = lane & 7;
                    const int kgrp = lane >> 3;
                    const uint8_t * rd = wd + (size_t) row * (size_t) nb * BB;
                    for (int bk = kgrp; bk < nb; bk += 4) {
                        const int q8i = bk * 8 + ib;
                        s += dev_dot_sub32_raw<TT>(rd + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
                    }
                }
                tot += s * wt;
            }
            tot = dev_warp_sum(tot);
            if (lane == 0) Y[(int64_t) tok * d_model + row] = tot;
        }
    }
}

// 4c. Wave 11C: Pointer-table Scattered-L1 Fused MoE (MoEExpertCache + Asymmetric EP=2!)
template <TensorType TT>
__global__ void k_moe_ggml_gate_up_ptrs_to_q8(const void * const * __restrict__ gate_ptrs,
                                              const void * const * __restrict__ up_ptrs,
                                              const int32_t * __restrict__ in_qs,
                                              const float * __restrict__ in_d,
                                              int32_t * __restrict__ h_qs,
                                              float * __restrict__ h_d,
                                              int d_ff, int d_model, int n_expert_used,
                                              bool use_geglu, float swiglu_limit) {
    const int grp32 = (int) blockIdx.x;
    const int slot  = (int) blockIdx.y;
    const int tok   = (int) blockIdx.z;
    const int entry = tok * n_expert_used + slot;
    const uint8_t * wg = (const uint8_t *) gate_ptrs[entry];
    const uint8_t * wu = (const uint8_t *) up_ptrs[entry];
    if (!wg || !wu) return; // Expert owned by peer GPU in EP=2!

    const int nb32 = d_model / 32;
    const int32_t * xq = in_qs + (int64_t) tok * nb32 * 8;
    const float *   xd = in_d  + (int64_t) tok * nb32;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    __shared__ float s_act[32];

    constexpr size_t BB = ggml_blk_bytes<TT>();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r_loc = pass * 8 + wid;
        const int row   = grp32 * 32 + r_loc;
        float gv = 0.0f, uv = 0.0f;
        if constexpr (ggml_is_blk32<TT>()) {
            const uint8_t * rg = wg + (size_t) row * (size_t) nb32 * BB;
            const uint8_t * ru = wu + (size_t) row * (size_t) nb32 * BB;
            for (int bk = lane; bk < nb32; bk += WAVE) {
                gv += dev_dot_blk32<TT, false>(rg + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
                uv += dev_dot_blk32<TT, false>(ru + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
            }
        } else {
            const int nb   = d_model / 256;
            const int ib   = lane & 7;
            const int kgrp = lane >> 3;
            const uint8_t * rg = wg + (size_t) row * (size_t) nb * BB;
            const uint8_t * ru = wu + (size_t) row * (size_t) nb * BB;
            for (int bk = kgrp; bk < nb; bk += 4) {
                const int q8i = bk * 8 + ib;
                gv += dev_dot_sub32_raw<TT>(rg + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
                uv += dev_dot_sub32_raw<TT>(ru + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
            }
        }
        gv = dev_warp_sum(gv);
        uv = dev_warp_sum(uv);
        if (lane == 0) {
            s_act[r_loc] = dev_moe_act(gv, uv, use_geglu, swiglu_limit);
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_act[lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = max(-127, min(127, (int32_t) lrintf(v * inv_d)));
        const int64_t out_blk = (int64_t) entry * (d_ff / 32) + grp32;
        if (lane == 0) h_d[out_blk] = d;
        const int32_t q0 = q & 0xFF;
        const int32_t q1 = __shfl_down(q0, 1, WAVE);
        const int32_t q2 = __shfl_down(q0, 2, WAVE);
        const int32_t q3 = __shfl_down(q0, 3, WAVE);
        if ((lane & 3) == 0) {
            h_qs[out_blk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
}

template <TensorType TT>
__global__ void k_moe_ggml_down_ptrs_q8(const void * const * __restrict__ down_ptrs,
                                        const int32_t * __restrict__ h_qs,
                                        const float * __restrict__ h_d,
                                        const float * __restrict__ topk_weights,
                                        float * __restrict__ Y,
                                        int d_model, int d_ff, int n_expert_used,
                                        bool accumulate_y) {
    const int tile = (int) blockIdx.x;
    const int tok  = (int) blockIdx.z;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int nb32 = d_ff / 32;
    constexpr size_t BB = ggml_blk_bytes<TT>();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = pass * 8 + wid;
        const int row   = tile * 16 + r_loc;
        if (row >= d_model) continue;
        float tot = 0.0f;
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int entry = tok * n_expert_used + slot;
            const uint8_t * wd = (const uint8_t *) down_ptrs[entry];
            if (!wd) continue;
            const float wt = topk_weights[entry];
            const int32_t * xq = h_qs + (int64_t) entry * nb32 * 8;
            const float *   xd = h_d  + (int64_t) entry * nb32;
            float s = 0.0f;
            if constexpr (ggml_is_blk32<TT>()) {
                const uint8_t * rd = wd + (size_t) row * (size_t) nb32 * BB;
                for (int bk = lane; bk < nb32; bk += WAVE) {
                    s += dev_dot_blk32<TT, false>(rd + (size_t) bk * BB, 0, xq + bk * 8, xd[bk]);
                }
            } else {
                const int nb   = d_ff / 256;
                const int ib   = lane & 7;
                const int kgrp = lane >> 3;
                const uint8_t * rd = wd + (size_t) row * (size_t) nb * BB;
                for (int bk = kgrp; bk < nb; bk += 4) {
                    const int q8i = bk * 8 + ib;
                    s += dev_dot_sub32_raw<TT>(rd + (size_t) bk * BB, ib, xq + q8i * 8, xd[q8i]);
                }
            }
            tot += s * wt;
        }
        tot = dev_warp_sum(tot);
        if (lane == 0) {
            if (accumulate_y) Y[(int64_t) tok * d_model + row] += tot;
            else              Y[(int64_t) tok * d_model + row]  = tot;
        }
    }
}

// =============================================================================
// Clean Dispatch Helpers
// =============================================================================

template <typename Fn>
bool dispatch_ggml_type(TensorType tt, Fn && fn) {
    switch (tt) {
        case TensorType::MXFP4:   fn(std::integral_constant<TensorType, TensorType::MXFP4>{});   return true;
        case TensorType::Q4_0:    fn(std::integral_constant<TensorType, TensorType::Q4_0>{});    return true;
        case TensorType::IQ4_NL:  fn(std::integral_constant<TensorType, TensorType::IQ4_NL>{});  return true;
        case TensorType::Q4_K:    fn(std::integral_constant<TensorType, TensorType::Q4_K>{});    return true;
        case TensorType::Q5_K:    fn(std::integral_constant<TensorType, TensorType::Q5_K>{});    return true;
        case TensorType::Q2_K:    fn(std::integral_constant<TensorType, TensorType::Q2_K>{});    return true;
        case TensorType::Q3_K:    fn(std::integral_constant<TensorType, TensorType::Q3_K>{});    return true;
        case TensorType::IQ4_XS:  fn(std::integral_constant<TensorType, TensorType::IQ4_XS>{});  return true;
        case TensorType::IQ2_XXS: fn(std::integral_constant<TensorType, TensorType::IQ2_XXS>{}); return true;
        case TensorType::IQ2_XS:  fn(std::integral_constant<TensorType, TensorType::IQ2_XS>{});  return true;
        case TensorType::IQ2_S:   fn(std::integral_constant<TensorType, TensorType::IQ2_S>{});   return true;
        case TensorType::IQ3_XXS: fn(std::integral_constant<TensorType, TensorType::IQ3_XXS>{}); return true;
        case TensorType::IQ3_S:   fn(std::integral_constant<TensorType, TensorType::IQ3_S>{});   return true;
        case TensorType::IQ1_S:   fn(std::integral_constant<TensorType, TensorType::IQ1_S>{});   return true;
        case TensorType::IQ1_M:   fn(std::integral_constant<TensorType, TensorType::IQ1_M>{});   return true;
        default: return false;
    }
}

template <typename Fn>
bool dispatch_ggml_moe_type(TensorType tt, Fn && fn) {
    if (tt == TensorType::Q6_K) { fn(std::integral_constant<TensorType, TensorType::Q6_K>{}); return true; }
    if (tt == TensorType::Q8_0) { fn(std::integral_constant<TensorType, TensorType::Q8_0>{}); return true; }
    return dispatch_ggml_type(tt, std::forward<Fn>(fn));
}

} // namespace

// =============================================================================
// Public Launch Entry Points
// =============================================================================

void launch_ggml_dequant_to_bf16(const void * src, uint16_t * dst_bf16,
                                 TensorType type, WeightLayout layout,
                                 int64_t n_rows, int64_t n_cols, hipStream_t stream) {
    const bool swiz = (layout == WeightLayout::AMD_TILE16_SWIZ) && is_ggml_swiz_quant(type);
    dispatch_ggml_type(type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        if constexpr (ggml_is_blk32<TT>()) {
            const uint32_t nb = (uint32_t) (n_cols / 32);
            if (swiz) {
                hipLaunchKernelGGL((k_dequant_ggml_blk32_to_bf16<TT, true>),
                                   dim3(nb, (uint32_t) ((n_rows + 15) / 16)), dim3(16, 4), 0, stream,
                                   (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            } else {
                hipLaunchKernelGGL((k_dequant_ggml_blk32_to_bf16<TT, false>),
                                   dim3((nb + 15) / 16, (uint32_t) n_rows), dim3(4, 16), 0, stream,
                                   (const uint8_t *) src, dst_bf16, n_rows, n_cols);
            }
        } else {
            if constexpr (TT == TensorType::Q4_K || TT == TensorType::Q5_K) {
                if (swiz) {
                    hipLaunchKernelGGL((k_dequant_ggml_blk256_swiz_to_bf16<TT>),
                                       dim3((uint32_t) (n_cols / 256), (uint32_t) ((n_rows + 15) / 16)), dim3(16, 8), 0, stream,
                                       (const uint8_t *) src, dst_bf16, n_rows, n_cols);
                    return;
                }
            }
            const uint32_t n_sub = (uint32_t) (n_cols / 32);
            hipLaunchKernelGGL((k_dequant_ggml_blk256_raw_to_bf16<TT>),
                               dim3((n_sub + 63) / 64, (uint32_t) n_rows), dim3(64), 0, stream,
                               (const uint8_t *) src, dst_bf16, n_rows, n_cols);
        }
    });
}

void launch_ggml_embed_lookup(const DeviceTensor & embd, const int32_t * tok_ids_dev,
                              float * out_f32, int64_t n_tokens, hipStream_t stream) {
    const int64_t dim = embd.ne[0];
    const uint32_t n_sub = (uint32_t) (dim / 32);
    dispatch_ggml_type(embd.type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        hipLaunchKernelGGL((k_embed_ggml<TT>),
                           dim3((n_sub + 63) / 64, (uint32_t) n_tokens), dim3(64), 0, stream,
                           (const uint8_t *) embd.ptr, tok_ids_dev, out_f32, n_tokens, dim);
    });
}

bool launch_ggml_linear(KernelContext & kctx,
                        const DeviceTensor & W,
                        const float * X_f32,
                        float * Y_f32,
                        int64_t n_tokens,
                        hipStream_t stream,
                        bool accumulate,
                        bool reuse_q8) {
    if (!is_ggml_ext_quant(W.type)) return false;
    const int64_t K = W.ne[0];
    const int64_t M = W.ne[1];
    const auto tr   = get_type_traits(W.type);
    if (n_tokens <= 0 || n_tokens > 16 || K <= 0 || (K % tr.block_elems != 0)) return false;
    if ((size_t) n_tokens * (size_t) K > kctx.q8_act_elems) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * K) / 32;
        hipLaunchKernelGGL(k_ggml_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    const bool swiz = (W.layout == WeightLayout::AMD_TILE16_SWIZ) && is_ggml_swiz_quant(W.type);
    const float sc  = W.tensor_scale;
    const uint32_t tiles_m = (uint32_t) ((M + 15) / 16);
    const uint32_t gy      = (uint32_t) ((n_tokens + 3) / 4);

    return dispatch_ggml_type(W.type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        if (n_tokens == 1) {
            if constexpr (ggml_is_blk32<TT>()) {
                if (swiz) {
                    if (!kctx.batch_invariant && M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_ggml_blk32_swiz_t1<TT, 8>), dim3(tiles_m), dim3(32, 8), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_ggml_blk32_swiz_t1<TT, 4>), dim3(tiles_m), dim3(32, 4), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                    return;
                }
            } else if constexpr (TT == TensorType::Q4_K || TT == TensorType::Q5_K) {
                if (swiz) {
                    if (!kctx.batch_invariant && M >= 4096) {
                        hipLaunchKernelGGL((k_gemv_ggml_blk256_swiz_t1_nosync<TT>), dim3((tiles_m + 3) / 4), dim3(32, 4), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else if (!kctx.batch_invariant && M <= 512 && K >= 4096) {
                        hipLaunchKernelGGL((k_gemv_ggml_blk256_swiz_t1<TT, 16>), dim3(tiles_m), dim3(32, 16), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else if (!kctx.batch_invariant && M <= 1024 && K >= 2048) {
                        hipLaunchKernelGGL((k_gemv_ggml_blk256_swiz_t1<TT, 8>), dim3(tiles_m), dim3(32, 8), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    } else {
                        hipLaunchKernelGGL((k_gemv_ggml_blk256_swiz_t1<TT, 4>), dim3(tiles_m), dim3(32, 4), 0, stream,
                                           (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
                    }
                    return;
                }
            }
            hipLaunchKernelGGL((k_gemv_ggml_raw_t1<TT>), dim3((uint32_t) ((M + 3) / 4)), dim3(32, 4), 0, stream,
                               (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, sc, accumulate);
        } else {
            if constexpr (ggml_is_blk32<TT>()) {
                if (swiz) {
                    hipLaunchKernelGGL((k_gemm_ggml_blk32_swiz_tn<TT>), dim3(tiles_m, gy), dim3(32, 4), 0, stream,
                                       (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                }
            } else if constexpr (TT == TensorType::Q4_K || TT == TensorType::Q5_K) {
                if (swiz) {
                    hipLaunchKernelGGL((k_gemm_ggml_blk256_swiz_tn<TT>), dim3(tiles_m, gy), dim3(32, 4), 0, stream,
                                       (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
                    return;
                }
            }
            hipLaunchKernelGGL((k_gemm_ggml_raw_tn<TT>), dim3((uint32_t) ((M + 3) / 4), gy), dim3(32, 4), 0, stream,
                               (const uint8_t *) W.ptr, kctx.q8_x_qs, kctx.q8_x_d, Y_f32, M, K, n_tokens, sc, accumulate);
        }
    });
}

bool launch_ggml_moe_experts_gpu(KernelContext & kctx,
                                 const DeviceTensor & W_gate_exps,
                                 const DeviceTensor & W_up_exps,
                                 const DeviceTensor & W_down_exps,
                                 const float * X_f32,
                                 float * Y_f32,
                                 int64_t n_tokens,
                                 int n_expert_used,
                                 hipStream_t stream,
                                 bool reuse_q8,
                                 bool use_geglu,
                                 float swiglu_limit) {
    if (!is_ggml_moe_quant(W_gate_exps.type) || !is_ggml_moe_quant(W_down_exps.type)) return false;
    if (W_gate_exps.type != W_up_exps.type || W_gate_exps.layout != W_up_exps.layout) return false;
    if (W_gate_exps.tier != MemoryTier::VRAM || W_up_exps.tier != MemoryTier::VRAM || W_down_exps.tier != MemoryTier::VRAM) return false;

    const int d_model  = (int) W_gate_exps.ne[0];
    const int d_ff_exp = (int) W_gate_exps.ne[1];
    const auto tr_gu = get_type_traits(W_gate_exps.type);
    const auto tr_dn = get_type_traits(W_down_exps.type);
    if (n_tokens <= 0 || n_tokens > 32 || (d_model % tr_gu.block_elems != 0) ||
        (d_ff_exp % tr_dn.block_elems != 0) || (d_ff_exp % 32 != 0) || (d_model % 16 != 0)) {
        return false;
    }
    if ((size_t) n_tokens * (size_t) d_model > kctx.q8_act_elems) return false;
    const size_t n_entries = (size_t) n_tokens * (size_t) n_expert_used;
    if (n_entries * (size_t) d_ff_exp > kctx.moe_inter_gate_elems) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * d_model) / 32;
        hipLaunchKernelGGL(k_ggml_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
    float *   h_d  = kctx.moe_inter_out;

    const auto is_swiz_t = [](TensorType t) {
        return is_ggml_swiz_quant(t) || t == TensorType::Q6_K || t == TensorType::Q8_0;
    };
    const size_t gu_exp_bytes = (size_t) ((d_ff_exp + 15) & ~15) * row_nbytes(W_gate_exps.type, d_model);
    const size_t gu_raw_bytes = (size_t) d_ff_exp * row_nbytes(W_gate_exps.type, d_model);
    const bool gu_swiz = (W_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ) && is_swiz_t(W_gate_exps.type);
    const size_t gu_stride = gu_swiz ? gu_exp_bytes : gu_raw_bytes;

    const size_t dn_exp_bytes = (size_t) ((d_model + 15) & ~15) * row_nbytes(W_down_exps.type, d_ff_exp);
    const size_t dn_raw_bytes = (size_t) d_model * row_nbytes(W_down_exps.type, d_ff_exp);
    const bool dn_swiz = (W_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ) && is_swiz_t(W_down_exps.type);
    const size_t dn_stride = dn_swiz ? dn_exp_bytes : dn_raw_bytes;

    const dim3 grid_gu((uint32_t) (d_ff_exp / 32), (uint32_t) n_expert_used, (uint32_t) n_tokens);
    dispatch_ggml_moe_type(W_gate_exps.type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        if constexpr (TT == TensorType::MXFP4 || TT == TensorType::Q4_0 || TT == TensorType::IQ4_NL ||
                      TT == TensorType::Q4_K  || TT == TensorType::Q5_K || TT == TensorType::Q6_K ||
                      TT == TensorType::Q8_0) {
            if (gu_swiz) {
                hipLaunchKernelGGL((k_moe_ggml_gate_up_to_q8<TT, true>), grid_gu, dim3(32, 8), 0, stream,
                    (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
                    kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_topk_ids,
                    W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
                    W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
                    h_qs, h_d, d_ff_exp, d_model, n_expert_used, gu_stride, use_geglu, swiglu_limit);
                return;
            }
        }
        hipLaunchKernelGGL((k_moe_ggml_gate_up_to_q8<TT, false>), grid_gu, dim3(32, 8), 0, stream,
            (const uint8_t *) W_gate_exps.ptr, (const uint8_t *) W_up_exps.ptr,
            kctx.q8_x_qs, kctx.q8_x_d, kctx.moe_topk_ids,
            W_gate_exps.expert_scales_dev, W_up_exps.expert_scales_dev,
            W_gate_exps.tensor_scale, W_up_exps.tensor_scale,
            h_qs, h_d, d_ff_exp, d_model, n_expert_used, gu_stride, use_geglu, swiglu_limit);
    });

    const dim3 grid_dn((uint32_t) (d_model / 16), 1u, (uint32_t) n_tokens);
    dispatch_ggml_moe_type(W_down_exps.type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        if constexpr (TT == TensorType::MXFP4 || TT == TensorType::Q4_0 || TT == TensorType::IQ4_NL ||
                      TT == TensorType::Q4_K  || TT == TensorType::Q5_K || TT == TensorType::Q6_K ||
                      TT == TensorType::Q8_0) {
            if (dn_swiz) {
                hipLaunchKernelGGL((k_moe_ggml_down_q8<TT, true>), grid_dn, dim3(32, 8), 0, stream,
                    (const uint8_t *) W_down_exps.ptr, h_qs, h_d,
                    kctx.moe_topk_ids, kctx.moe_topk_weights,
                    W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
                    Y_f32, d_model, d_ff_exp, n_expert_used, dn_stride);
                return;
            }
        }
        hipLaunchKernelGGL((k_moe_ggml_down_q8<TT, false>), grid_dn, dim3(32, 8), 0, stream,
            (const uint8_t *) W_down_exps.ptr, h_qs, h_d,
            kctx.moe_topk_ids, kctx.moe_topk_weights,
            W_down_exps.expert_scales_dev, W_down_exps.tensor_scale,
            Y_f32, d_model, d_ff_exp, n_expert_used, dn_stride);
    });
    return true;
}

bool launch_ggml_moe_experts_ptrs_gpu(KernelContext & kctx,
                                      TensorType gate_up_type,
                                      TensorType down_type,
                                      const void * const * gate_ptrs_dev,
                                      const void * const * up_ptrs_dev,
                                      const void * const * down_ptrs_dev,
                                      const float * X_f32,
                                      float * Y_f32,
                                      int64_t n_tokens,
                                      int d_model,
                                      int d_ff,
                                      int n_expert_used,
                                      hipStream_t stream,
                                      bool reuse_q8,
                                      bool accumulate_y,
                                      bool use_geglu,
                                      float swiglu_limit) {
    if (!is_ggml_moe_quant(gate_up_type) || !is_ggml_moe_quant(down_type)) return false;
    const auto tr_gu = get_type_traits(gate_up_type);
    const auto tr_dn = get_type_traits(down_type);
    if (n_tokens <= 0 || n_tokens > 32 || (d_model % tr_gu.block_elems != 0) ||
        (d_ff % tr_dn.block_elems != 0) || (d_ff % 32 != 0) || (d_model % 16 != 0)) {
        return false;
    }
    if ((size_t) n_tokens * (size_t) d_model > kctx.q8_act_elems) return false;
    const size_t n_entries = (size_t) n_tokens * (size_t) n_expert_used;
    if (n_entries * (size_t) d_ff > kctx.moe_inter_gate_elems) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * d_model) / 32;
        hipLaunchKernelGGL(k_ggml_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
    float *   h_d  = kctx.moe_inter_out;

    const dim3 grid_gu((uint32_t) (d_ff / 32), (uint32_t) n_expert_used, (uint32_t) n_tokens);
    dispatch_ggml_moe_type(gate_up_type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        hipLaunchKernelGGL((k_moe_ggml_gate_up_ptrs_to_q8<TT>), grid_gu, dim3(32, 8), 0, stream,
                           gate_ptrs_dev, up_ptrs_dev, kctx.q8_x_qs, kctx.q8_x_d,
                           h_qs, h_d, d_ff, d_model, n_expert_used, use_geglu, swiglu_limit);
    });

    const dim3 grid_dn((uint32_t) (d_model / 16), 1u, (uint32_t) n_tokens);
    dispatch_ggml_moe_type(down_type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        hipLaunchKernelGGL((k_moe_ggml_down_ptrs_q8<TT>), grid_dn, dim3(32, 8), 0, stream,
                           down_ptrs_dev, h_qs, h_d, kctx.moe_topk_weights,
                           Y_f32, d_model, d_ff, n_expert_used, accumulate_y);
    });
    return true;
}

// =============================================================================
// Wave 11L: Active-Expert Deduplicated Parallel-U GGML MoE (T=1..16, 0 B spills!)
// =============================================================================

namespace {

template <TensorType TT>
__device__ __forceinline__ void dev_dot_sub32_raw_quad(const uint8_t * blk, int ib,
                                                       const int32_t * xq0, float xd0,
                                                       const int32_t * xq1, float xd1,
                                                       const int32_t * xq2, float xd2,
                                                       const int32_t * xq3, float xd3,
                                                       int c_cnt,
                                                       float & acc0, float & acc1,
                                                       float & acc2, float & acc3) {
    if constexpr (TT == TensorType::IQ1_S) {
        // Load IQ1_S block header & 4x 64-bit codebook entries ONCE and dot against up to 4 tokens!
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint16_t qh = dev_ld_u16(blk + 34 + 2 * ib);
        const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -k_ggml_iq1_delta : k_ggml_iq1_delta;
        const uint8_t * qs = blk + 2 + 4 * ib;
        int aq0 = 0, sx0 = 0, aq1 = 0, sx1 = 0, aq2 = 0, sx2 = 0, aq3 = 0, sx3 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) (qh >> (3 * l)) & 7u) << 8);
            const uint64_t g = c_iq1s_grid[idx];
            const int g0 = (int) (uint32_t) (g & 0xFFFFFFFFu);
            const int g1 = (int) (uint32_t) (g >> 32);
            const int32_t x0a = xq0[2 * l + 0], x0b = xq0[2 * l + 1];
            aq0 = dev_sdot4(g0, x0a, aq0); aq0 = dev_sdot4(g1, x0b, aq0);
            sx0 = dev_sdot4(0x01010101, x0a, sx0); sx0 = dev_sdot4(0x01010101, x0b, sx0);
            if (c_cnt > 1) {
                const int32_t x1a = xq1[2 * l + 0], x1b = xq1[2 * l + 1];
                aq1 = dev_sdot4(g0, x1a, aq1); aq1 = dev_sdot4(g1, x1b, aq1);
                sx1 = dev_sdot4(0x01010101, x1a, sx1); sx1 = dev_sdot4(0x01010101, x1b, sx1);
            }
            if (c_cnt > 2) {
                const int32_t x2a = xq2[2 * l + 0], x2b = xq2[2 * l + 1];
                aq2 = dev_sdot4(g0, x2a, aq2); aq2 = dev_sdot4(g1, x2b, aq2);
                sx2 = dev_sdot4(0x01010101, x2a, sx2); sx2 = dev_sdot4(0x01010101, x2b, sx2);
            }
            if (c_cnt > 3) {
                const int32_t x3a = xq3[2 * l + 0], x3b = xq3[2 * l + 1];
                aq3 = dev_sdot4(g0, x3a, aq3); aq3 = dev_sdot4(g1, x3b, aq3);
                sx3 = dev_sdot4(0x01010101, x3a, sx3); sx3 = dev_sdot4(0x01010101, x3b, sx3);
            }
        }
        acc0 += xd0 * dl * ((float) aq0 + delta * (float) sx0);
        if (c_cnt > 1) acc1 += xd1 * dl * ((float) aq1 + delta * (float) sx1);
        if (c_cnt > 2) acc2 += xd2 * dl * ((float) aq2 + delta * (float) sx2);
        if (c_cnt > 3) acc3 += xd3 * dl * ((float) aq3 + delta * (float) sx3);
    } else if constexpr (TT == TensorType::IQ2_XXS) {
        const float d = dev_fp16_to_f32(dev_ld_u16(blk));
        const uint32_t aux0 = dev_ld_u32(blk + 2 + ib * 8);
        const uint32_t aux1 = dev_ld_u32(blk + 6 + ib * 8);
        const float dl = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
        int a0_s = 0, a1_s = 0, a2_s = 0, a3_s = 0;
#pragma nounroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = dev_iq2_signs((aux1 >> (7 * l)) & 127u);
            const int2 w = dev_iq_neg8(g, sg);
            a0_s = dev_sdot4(w.x, xq0[2 * l + 0], a0_s); a0_s = dev_sdot4(w.y, xq0[2 * l + 1], a0_s);
            if (c_cnt > 1) { a1_s = dev_sdot4(w.x, xq1[2 * l + 0], a1_s); a1_s = dev_sdot4(w.y, xq1[2 * l + 1], a1_s); }
            if (c_cnt > 2) { a2_s = dev_sdot4(w.x, xq2[2 * l + 0], a2_s); a2_s = dev_sdot4(w.y, xq2[2 * l + 1], a2_s); }
            if (c_cnt > 3) { a3_s = dev_sdot4(w.x, xq3[2 * l + 0], a3_s); a3_s = dev_sdot4(w.y, xq3[2 * l + 1], a3_s); }
        }
        acc0 += xd0 * dl * (float) a0_s;
        if (c_cnt > 1) acc1 += xd1 * dl * (float) a1_s;
        if (c_cnt > 2) acc2 += xd2 * dl * (float) a2_s;
        if (c_cnt > 3) acc3 += xd3 * dl * (float) a3_s;
    } else {
        acc0 += dev_dot_sub32_raw<TT>(blk, ib, xq0, xd0);
        if (c_cnt > 1) acc1 += dev_dot_sub32_raw<TT>(blk, ib, xq1, xd1);
        if (c_cnt > 2) acc2 += dev_dot_sub32_raw<TT>(blk, ib, xq2, xd2);
        if (c_cnt > 3) acc3 += dev_dot_sub32_raw<TT>(blk, ib, xq3, xd3);
    }
}

template <TensorType TT>
__global__ void k_moe_ggml_gate_up_dedup(const Ds41MoeUniqDesc * __restrict__ descs,
                                         const int32_t * __restrict__ in_qs,
                                         const float * __restrict__ in_d,
                                         int32_t * __restrict__ h_qs,
                                         float * __restrict__ h_d,
                                         int d_ff, int d_model,
                                         bool use_geglu, float swiglu_limit) {
    const int grp32 = (int) blockIdx.x;
    const int uid   = (int) blockIdx.y;
    const Ds41MoeUniqDesc & desc = descs[uid];
    const uint8_t * wg = (const uint8_t *) desc.gate;
    const uint8_t * wu = (const uint8_t *) desc.up;
    const int cnt = desc.cnt;
    if (!wg || !wu || cnt <= 0) return;

    const int nb32 = d_model / 32;
    const int lane = (int) threadIdx.x;
    const int wid  = (int) threadIdx.y; // 0..7
    constexpr size_t BB = ggml_blk_bytes<TT>();

    __shared__ float s_act[4][32];
    __shared__ int   s_toks[4];
    __shared__ int   s_ents[4];

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int c_cnt = min(4, cnt - c0);
        if (wid == 0 && lane < 4) {
            s_toks[lane] = (lane < c_cnt) ? desc.toks[c0 + lane]    : 0;
            s_ents[lane] = (lane < c_cnt) ? desc.entries[c0 + lane] : 0;
        }
        __syncthreads();
        const int32_t * xq0 = in_qs + (int64_t) s_toks[0] * nb32 * 8;
        const float *   xd0 = in_d  + (int64_t) s_toks[0] * nb32;
        const int32_t * xq1 = in_qs + (int64_t) s_toks[1] * nb32 * 8;
        const float *   xd1 = in_d  + (int64_t) s_toks[1] * nb32;
        const int32_t * xq2 = in_qs + (int64_t) s_toks[2] * nb32 * 8;
        const float *   xd2 = in_d  + (int64_t) s_toks[2] * nb32;
        const int32_t * xq3 = in_qs + (int64_t) s_toks[3] * nb32 * 8;
        const float *   xd3 = in_d  + (int64_t) s_toks[3] * nb32;

#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_loc = pass * 8 + wid;
            const int row   = grp32 * 32 + r_loc;
            float gv0 = 0.0f, uv0 = 0.0f, gv1 = 0.0f, uv1 = 0.0f;
            float gv2 = 0.0f, uv2 = 0.0f, gv3 = 0.0f, uv3 = 0.0f;
            if constexpr (ggml_is_blk32<TT>()) {
                const uint8_t * rg = wg + (size_t) row * (size_t) nb32 * BB;
                const uint8_t * ru = wu + (size_t) row * (size_t) nb32 * BB;
                for (int bk = lane; bk < nb32; bk += WAVE) {
                    const uint8_t * bg = rg + (size_t) bk * BB;
                    const uint8_t * bu = ru + (size_t) bk * BB;
                    gv0 += dev_dot_blk32<TT, false>(bg, 0, xq0 + bk * 8, xd0[bk]);
                    uv0 += dev_dot_blk32<TT, false>(bu, 0, xq0 + bk * 8, xd0[bk]);
                    if (c_cnt > 1) { gv1 += dev_dot_blk32<TT, false>(bg, 0, xq1 + bk * 8, xd1[bk]); uv1 += dev_dot_blk32<TT, false>(bu, 0, xq1 + bk * 8, xd1[bk]); }
                    if (c_cnt > 2) { gv2 += dev_dot_blk32<TT, false>(bg, 0, xq2 + bk * 8, xd2[bk]); uv2 += dev_dot_blk32<TT, false>(bu, 0, xq2 + bk * 8, xd2[bk]); }
                    if (c_cnt > 3) { gv3 += dev_dot_blk32<TT, false>(bg, 0, xq3 + bk * 8, xd3[bk]); uv3 += dev_dot_blk32<TT, false>(bu, 0, xq3 + bk * 8, xd3[bk]); }
                }
            } else {
                const int nb   = d_model / 256;
                const int ib   = lane & 7;
                const int kgrp = lane >> 3;
                const uint8_t * rg = wg + (size_t) row * (size_t) nb * BB;
                const uint8_t * ru = wu + (size_t) row * (size_t) nb * BB;
                for (int bk = kgrp; bk < nb; bk += 4) {
                    const int q8i = bk * 8 + ib;
                    dev_dot_sub32_raw_quad<TT>(rg + (size_t) bk * BB, ib,
                                               xq0 + q8i * 8, xd0[q8i], xq1 + q8i * 8, xd1[q8i],
                                               xq2 + q8i * 8, xd2[q8i], xq3 + q8i * 8, xd3[q8i],
                                               c_cnt, gv0, gv1, gv2, gv3);
                    dev_dot_sub32_raw_quad<TT>(ru + (size_t) bk * BB, ib,
                                               xq0 + q8i * 8, xd0[q8i], xq1 + q8i * 8, xd1[q8i],
                                               xq2 + q8i * 8, xd2[q8i], xq3 + q8i * 8, xd3[q8i],
                                               c_cnt, uv0, uv1, uv2, uv3);
                }
            }
            gv0 = dev_warp_sum(gv0); uv0 = dev_warp_sum(uv0);
            if (lane == 0) s_act[0][r_loc] = dev_moe_act(gv0, uv0, use_geglu, swiglu_limit);
            if (c_cnt > 1) { gv1 = dev_warp_sum(gv1); uv1 = dev_warp_sum(uv1); if (lane == 0) s_act[1][r_loc] = dev_moe_act(gv1, uv1, use_geglu, swiglu_limit); }
            if (c_cnt > 2) { gv2 = dev_warp_sum(gv2); uv2 = dev_warp_sum(uv2); if (lane == 0) s_act[2][r_loc] = dev_moe_act(gv2, uv2, use_geglu, swiglu_limit); }
            if (c_cnt > 3) { gv3 = dev_warp_sum(gv3); uv3 = dev_warp_sum(uv3); if (lane == 0) s_act[3][r_loc] = dev_moe_act(gv3, uv3, use_geglu, swiglu_limit); }
        }
        __syncthreads();

        if (wid < c_cnt) {
            const float v = s_act[wid][lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q = max(-127, min(127, (int32_t) lrintf(v * inv_d)));
            const int64_t out_blk = (int64_t) s_ents[wid] * (d_ff / 32) + grp32;
            if (lane == 0) h_d[out_blk] = d;
            const int32_t q0 = q & 0xFF;
            const int32_t q1 = __shfl_down(q0, 1, WAVE);
            const int32_t q2 = __shfl_down(q0, 2, WAVE);
            const int32_t q3 = __shfl_down(q0, 3, WAVE);
            if ((lane & 3) == 0) {
                h_qs[out_blk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        __syncthreads();
    }
}

template <TensorType TT>
__global__ void k_moe_ggml_down_dedup_par(const Ds41MoeUniqDesc * __restrict__ descs,
                                          const int32_t * __restrict__ h_qs,
                                          const float * __restrict__ h_d,
                                          const float * __restrict__ topk_weights,
                                          float * __restrict__ partial_Y,
                                          int d_model, int d_ff, int n_tokens) {
    const int tile = (int) blockIdx.x;
    const int uid  = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int wid  = (int) threadIdx.y; // 0..7
    const int nb32 = d_ff / 32;
    constexpr size_t BB = ggml_blk_bytes<TT>();

    const Ds41MoeUniqDesc & desc = descs[uid];
    const uint8_t * wd = (const uint8_t *) desc.down;
    const int cnt = desc.cnt;
    float * py_u = partial_Y + (int64_t) uid * (int64_t) n_tokens * d_model;

    __shared__ float s_y[16][16];
    __shared__ int   s_ents[16];
    __shared__ int   s_toks[16];
    if (wid == 0 && lane < 16) {
        s_ents[lane] = (lane < cnt) ? desc.entries[lane] : 0;
        s_toks[lane] = (lane < cnt) ? desc.toks[lane]    : 0;
    }
    if (lane < n_tokens) {
        s_y[wid][lane]     = 0.0f;
        s_y[wid + 8][lane] = 0.0f;
    }
    __syncthreads();

    if (wd && cnt > 0) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r_loc = pass * 8 + wid;
            const int row   = tile * 16 + r_loc;
            if (row >= d_model) continue;
            for (int c0 = 0; c0 < cnt; c0 += 4) {
                const int c_cnt = min(4, cnt - c0);
                const int ent0 = s_ents[c0 + 0];
                const int ent1 = (c_cnt > 1) ? s_ents[c0 + 1] : ent0;
                const int ent2 = (c_cnt > 2) ? s_ents[c0 + 2] : ent0;
                const int ent3 = (c_cnt > 3) ? s_ents[c0 + 3] : ent0;
                const int32_t * xq0 = h_qs + (int64_t) ent0 * nb32 * 8;
                const float *   xd0 = h_d  + (int64_t) ent0 * nb32;
                const int32_t * xq1 = h_qs + (int64_t) ent1 * nb32 * 8;
                const float *   xd1 = h_d  + (int64_t) ent1 * nb32;
                const int32_t * xq2 = h_qs + (int64_t) ent2 * nb32 * 8;
                const float *   xd2 = h_d  + (int64_t) ent2 * nb32;
                const int32_t * xq3 = h_qs + (int64_t) ent3 * nb32 * 8;
                const float *   xd3 = h_d  + (int64_t) ent3 * nb32;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if constexpr (ggml_is_blk32<TT>()) {
                    const uint8_t * rd = wd + (size_t) row * (size_t) nb32 * BB;
                    for (int bk = lane; bk < nb32; bk += WAVE) {
                        const uint8_t * bd = rd + (size_t) bk * BB;
                        s0 += dev_dot_blk32<TT, false>(bd, 0, xq0 + bk * 8, xd0[bk]);
                        if (c_cnt > 1) s1 += dev_dot_blk32<TT, false>(bd, 0, xq1 + bk * 8, xd1[bk]);
                        if (c_cnt > 2) s2 += dev_dot_blk32<TT, false>(bd, 0, xq2 + bk * 8, xd2[bk]);
                        if (c_cnt > 3) s3 += dev_dot_blk32<TT, false>(bd, 0, xq3 + bk * 8, xd3[bk]);
                    }
                } else {
                    const int nb   = d_ff / 256;
                    const int ib   = lane & 7;
                    const int kgrp = lane >> 3;
                    const uint8_t * rd = wd + (size_t) row * (size_t) nb * BB;
                    for (int bk = kgrp; bk < nb; bk += 4) {
                        const int q8i = bk * 8 + ib;
                        dev_dot_sub32_raw_quad<TT>(rd + (size_t) bk * BB, ib,
                                                   xq0 + q8i * 8, xd0[q8i], xq1 + q8i * 8, xd1[q8i],
                                                   xq2 + q8i * 8, xd2[q8i], xq3 + q8i * 8, xd3[q8i],
                                                   c_cnt, s0, s1, s2, s3);
                    }
                }
                s0 = dev_warp_sum(s0);
                if (lane == 0) s_y[r_loc][s_toks[c0 + 0]] += s0 * topk_weights[ent0];
                if (c_cnt > 1) { s1 = dev_warp_sum(s1); if (lane == 0) s_y[r_loc][s_toks[c0 + 1]] += s1 * topk_weights[ent1]; }
                if (c_cnt > 2) { s2 = dev_warp_sum(s2); if (lane == 0) s_y[r_loc][s_toks[c0 + 2]] += s2 * topk_weights[ent2]; }
                if (c_cnt > 3) { s3 = dev_warp_sum(s3); if (lane == 0) s_y[r_loc][s_toks[c0 + 3]] += s3 * topk_weights[ent3]; }
            }
        }
    }
    __syncthreads();

    // Coalesced write of partial_Y[uid, tk, tile*16 + r]
    if (lane < 16) {
        const int row = tile * 16 + lane;
        if (row < d_model) {
            for (int tk = wid; tk < n_tokens; tk += 8) {
                py_u[(int64_t) tk * d_model + row] = s_y[lane][tk];
            }
        }
    }
}

__global__ void k_ggml_moe_down_reduce(const float * __restrict__ partial_Y,
                                       float * __restrict__ Y,
                                       int n_uniq, int n_tokens, int d_model,
                                       bool accumulate_y) {
    const int d  = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int tk = (int) blockIdx.y;
    if (d >= d_model || tk >= n_tokens) return;
    float acc = 0.0f;
    const size_t stride = (size_t) n_tokens * (size_t) d_model;
    const size_t off    = (size_t) tk * (size_t) d_model + (size_t) d;
    for (int u = 0; u < n_uniq; ++u) {
        acc += partial_Y[(size_t) u * stride + off];
    }
    if (accumulate_y) Y[off] += acc;
    else              Y[off]  = acc;
}

} // namespace

bool launch_ggml_moe_dedup_gpu(KernelContext & kctx,
                               TensorType gate_up_type,
                               TensorType down_type,
                               const Ds41MoeUniqDesc * uniq_descs_dev,
                               int n_uniq,
                               const float * X_f32,
                               float * Y_f32,
                               int64_t n_tokens,
                               int d_model,
                               int d_ff,
                               int n_expert_used,
                               hipStream_t stream,
                               bool reuse_q8,
                               bool accumulate_y,
                               bool use_geglu,
                               float swiglu_limit) {
    if (n_uniq <= 0) return true;
    if (!is_ggml_moe_quant(gate_up_type) || !is_ggml_moe_quant(down_type)) return false;
    const auto tr_gu = get_type_traits(gate_up_type);
    const auto tr_dn = get_type_traits(down_type);
    if (n_tokens <= 0 || n_tokens > 16 || (d_model % tr_gu.block_elems != 0) ||
        (d_ff % tr_dn.block_elems != 0) || (d_ff % 32 != 0) || (d_model % 16 != 0)) {
        return false;
    }
    if ((size_t) n_tokens * (size_t) d_model > kctx.q8_act_elems) return false;
    const size_t n_entries = (size_t) n_tokens * (size_t) n_expert_used;
    if (n_entries * (size_t) d_ff > kctx.moe_inter_gate_elems) return false;
    const size_t par_f32_elems   = (size_t) n_uniq * (size_t) n_tokens * (size_t) d_model;
    const size_t staging_f32_cap = kctx.bf16_weight_elems / 2;
    if (!kctx.bf16_weight_buf || par_f32_elems > staging_f32_cap) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * d_model) / 32;
        hipLaunchKernelGGL(k_ggml_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
    float *   h_d  = kctx.moe_inter_out;

    const dim3 grid_gu((uint32_t) (d_ff / 32), (uint32_t) n_uniq);
    dispatch_ggml_moe_type(gate_up_type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        hipLaunchKernelGGL((k_moe_ggml_gate_up_dedup<TT>), grid_gu, dim3(32, 8), 0, stream,
                           uniq_descs_dev, kctx.q8_x_qs, kctx.q8_x_d,
                           h_qs, h_d, d_ff, d_model, use_geglu, swiglu_limit);
    });

    float * partial_Y = (float *) kctx.bf16_weight_buf;
    const dim3 grid_dn((uint32_t) (d_model / 16), (uint32_t) n_uniq);
    dispatch_ggml_moe_type(down_type, [&](auto tag) {
        constexpr TensorType TT = decltype(tag)::value;
        hipLaunchKernelGGL((k_moe_ggml_down_dedup_par<TT>), grid_dn, dim3(32, 8), 0, stream,
                           uniq_descs_dev, h_qs, h_d, kctx.moe_topk_weights,
                           partial_Y, d_model, d_ff, (int) n_tokens);
    });
    hipLaunchKernelGGL(k_ggml_moe_down_reduce,
                       dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                       partial_Y, Y_f32, n_uniq, (int) n_tokens, d_model, accumulate_y);
    return true;
}

} // namespace rocmfpx
