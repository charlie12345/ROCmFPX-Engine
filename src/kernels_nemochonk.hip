#include "rocmfpx/kernels_nemochonk.hpp"
#include "rocmfpx/ggml_codebooks.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace rocmfpx {

namespace {

constexpr int WAVE = 32;

__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, WAVE);
    return v;
}

__device__ __forceinline__ float nc_warp_max(float v) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, WAVE));
    return v;
}

__device__ __forceinline__ float nc_f16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t nc_f32_to_f16(float f) {
    __half hh = __float2half(f);
    uint16_t out;
    memcpy(&out, &hh, sizeof(out));
    return out;
}

__device__ __forceinline__ float nc_e8m0_half_to_f32(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float nc_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = u < 8u;
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    const float f = __uint_as_float(bits);
    return sub ? (f - (1.0f / 128.0f)) : f;
}

__device__ __constant__ uint64_t k_nc_rocme8_tbl[256] = ROCME8_TABLE_U64_INIT;

__device__ __forceinline__ int2 nc_rocme8_apply_signs(uint64_t m8, uint8_t signs) {
    const uint32_t lo     = (uint32_t) (m8 & 0xFFFFFFFFu);
    const uint32_t hi     = (uint32_t) (m8 >> 32);
    const uint32_t s_lo   = signs & 0x0Fu;
    const uint32_t s_hi   = signs >> 4;
    const uint32_t add_lo = __umul24(s_lo, 0x00204081u) & 0x01010101u;
    const uint32_t add_hi = __umul24(s_hi, 0x00204081u) & 0x01010101u;
    const uint32_t msk_lo = (add_lo << 8) - add_lo;
    const uint32_t msk_hi = (add_hi << 8) - add_hi;
    return make_int2((int32_t) ((lo ^ msk_lo) + add_lo),
                     (int32_t) ((hi ^ msk_hi) + add_hi));
}

__device__ __forceinline__ int2 nc_unpack_i4_nibbles(uint32_t q4) {
    const uint32_t even = q4 & 0x0F0F0F0Fu;
    const uint32_t odd  = (q4 >> 4) & 0x0F0F0F0Fu;
    const uint32_t se   = even & 0x08080808u;
    const uint32_t so   = odd  & 0x08080808u;
    return make_int2((int) (even | (((se << 4) - se) << 1)),
                     (int) (odd  | (((so << 4) - so) << 1)));
}

__device__ __forceinline__ int nc_sdot4(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t a0 = (int8_t) (a & 0xFF), a1 = (int8_t) ((a >> 8) & 0xFF),
                 a2 = (int8_t) ((a >> 16) & 0xFF), a3 = (int8_t) ((a >> 24) & 0xFF);
    const int8_t b0 = (int8_t) (b & 0xFF), b1 = (int8_t) ((b >> 8) & 0xFF),
                 b2 = (int8_t) ((b >> 16) & 0xFF), b3 = (int8_t) ((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// Pure 6-cycle RDNA4 v_perm_b32 MXFP4 4-nibble -> packed int8x4 decode!
// Bit-exact match to GGML_KVALUES_MXFP4_INIT = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}.
// ZERO memory/LDS/constant-cache loads, ZERO bank conflicts, ZERO register spills!
__device__ __forceinline__ int nc_mxfp4_lut4_pack(uint32_t nibs) {
#if defined(__AMDGCN__)
    const uint32_t sel_mag = nibs & 0x07070707u;
    const uint32_t p = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel_mag);
    const uint32_t n = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel_mag);
    const uint32_t m = ((nibs >> 3) & 0x01010101u) * 0xFFu;
    return (int) ((n & m) | (p & ~m));
#else
    auto dec = [](uint32_t v) -> uint32_t {
        const uint32_t mag3 = v & 7u;
        const uint32_t mag  = (mag3 < 4u) ? mag3 : ((0x0C080604u >> ((mag3 & 3u) << 3)) & 0xFFu);
        return ((v & 8u) ? (uint32_t) (-(int32_t) mag) : mag) & 0xFFu;
    };
    return (int) (dec(nibs) | (dec(nibs >> 8) << 8) | (dec(nibs >> 16) << 16) | (dec(nibs >> 24) << 24));
#endif
}

// Tile-16 preswizzled MXFP4 (17B/32 elems -> 272B/tile: q32[4][16] + e[16]) x Q8_0 activation dot product!
__device__ __forceinline__ float nc_dot_mxfp4_swiz(const uint8_t * blk, int r,
                                                   const int32_t * x_qs, float x_d) {
    const uint32_t * q32 = (const uint32_t *) blk;
    const uint32_t q0 = q32[0 * 16 + r];
    const uint32_t q1 = q32[1 * 16 + r];
    const uint32_t q2 = q32[2 * 16 + r];
    const uint32_t q3 = q32[3 * 16 + r];
    const float d = nc_e8m0_half_to_f32(blk[256 + r]);
    int acc = 0;
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q0),        x_qs[0], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q1),        x_qs[1], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q2),        x_qs[2], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q3),        x_qs[3], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q0 >> 4),   x_qs[4], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q1 >> 4),   x_qs[5], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q2 >> 4),   x_qs[6], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q3 >> 4),   x_qs[7], acc);
    return d * x_d * (float) acc;
}

// Tile-16 preswizzled Q2_0_ROCME8 (9B/32 -> 144B/tile: s32[16] + i32[16] + sc[16]) x Q8_0 dot!
__device__ __forceinline__ float nc_dot_rocme8_swiz(const uint8_t * blk, int r,
                                                    const int32_t * x_qs, float x_d) {
    const uint32_t sv = ((const uint32_t *) blk)[r];
    const uint32_t iv = ((const uint32_t *) (blk + 64))[r];
    const float d     = nc_ue4m3_to_f32(blk[128 + r]) * ROCME8_SCALE_SHIFT;
    int acc = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint8_t sg = (uint8_t) ((sv >> (8 * g)) & 0xFFu);
        const uint8_t ig = (uint8_t) ((iv >> (8 * g)) & 0xFFu);
        const int2 w2 = nc_rocme8_apply_signs(k_nc_rocme8_tbl[ig], sg);
        acc = nc_sdot4(w2.x, x_qs[2 * g + 0], acc);
        acc = nc_sdot4(w2.y, x_qs[2 * g + 1], acc);
    }
    return d * x_d * (float) acc;
}

// Tile-16 preswizzled Q4_16_UNIQ (18B/32 -> 288B/tile: q32[4][16] + e16[16]) x Q8_0 dot!
__device__ __forceinline__ float nc_dot_uniq4_16_swiz(const uint8_t * blk, int r,
                                                      const int32_t * x_qs, float x_d) {
    const uint32_t * q32 = (const uint32_t *) blk;
    const int2 v0 = nc_unpack_i4_nibbles(q32[0 * 16 + r]);
    const int2 v1 = nc_unpack_i4_nibbles(q32[1 * 16 + r]);
    const int2 v2 = nc_unpack_i4_nibbles(q32[2 * 16 + r]);
    const int2 v3 = nc_unpack_i4_nibbles(q32[3 * 16 + r]);
    const uint16_t ev = ((const uint16_t *) (blk + 256))[r];
    const float d0 = nc_ue4m3_to_f32((uint8_t) (ev & 0xFFu));
    const float d1 = nc_ue4m3_to_f32((uint8_t) (ev >> 8));
    int acc0 = 0, acc1 = 0;
    acc0 = nc_sdot4(v0.x, x_qs[0], acc0);
    acc0 = nc_sdot4(v1.x, x_qs[1], acc0);
    acc0 = nc_sdot4(v2.x, x_qs[2], acc0);
    acc0 = nc_sdot4(v3.x, x_qs[3], acc0);
    acc1 = nc_sdot4(v0.y, x_qs[4], acc1);
    acc1 = nc_sdot4(v1.y, x_qs[5], acc1);
    acc1 = nc_sdot4(v2.y, x_qs[6], acc1);
    acc1 = nc_sdot4(v3.y, x_qs[7], acc1);
    return x_d * (d0 * (float) acc0 + d1 * (float) acc1);
}

// Exact 14-bit ROCmTrellis Q2_T_ROCMFPX (2.125 bpw, 17 u32/256) & Q3_T_ROCMFPX (3.125 bpw, 25 u32/256) device decode!
// Matches src/kernels.hip:dev_trellis_unpack4_at BIT-FOR-BIT with zero LUTs and zero bank conflicts.
__device__ __forceinline__ uint32_t nc_trellis_mul_u24(uint32_t s) {
    return __umul24(s, TRELLIS_MUL_LO) + (__umul24(s, TRELLIS_MUL_HI) << 24);
}

template <uint32_t k_bits>
__device__ __forceinline__ int32_t nc_trellis_pack4(uint32_t bits) {
    const uint32_t s0 = bits & 0x3FFFu;
    const uint32_t s1 = __builtin_amdgcn_ubfe(bits, 1u * k_bits, 14u);
    const uint32_t s2 = __builtin_amdgcn_ubfe(bits, 2u * k_bits, 14u);
    const uint32_t s3 = __builtin_amdgcn_ubfe(bits, 3u * k_bits, 14u);
    const uint32_t u0 = nc_trellis_mul_u24(s0);
    const uint32_t u1 = nc_trellis_mul_u24(s1);
    const uint32_t u2 = nc_trellis_mul_u24(s2);
    const uint32_t u3 = nc_trellis_mul_u24(s3);
    uint32_t p02 = __builtin_amdgcn_sad_u8(u0, 0u, 0x02030203u);
    p02 = __builtin_amdgcn_sad_hi_u8(u2, 0u, p02);
    uint32_t p13 = __builtin_amdgcn_sad_u8(u1, 0u, 0x02030203u);
    p13 = __builtin_amdgcn_sad_hi_u8(u3, 0u, p13);
    return (int32_t) (((p02 >> 2) & 0x00FF00FFu) | ((p13 << 6) & 0xFF00FF00u));
}

template <uint32_t k_bits>
__device__ __forceinline__ int32_t nc_trellis_unpack4_swiz(const uint32_t * blk_base, uint32_t j) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    const uint32_t p  = (32u - 14u + k_bits) + j * k_bits;
    const uint32_t wi = p >> 5;
    const uint32_t sh = p & 31u;
    const uint32_t lo = blk_base[wi * 16u];
    uint32_t bits = lo;
    if (sh != 0u) {
        const uint32_t hi = (wi + 1u < nwords) ? blk_base[(wi + 1u) * 16u] : 0u;
        bits = __builtin_amdgcn_alignbit(hi, lo, sh);
    }
    return nc_trellis_pack4<k_bits>(bits);
}

// Compute 32-weight sub-block `bk` (bk256 = bk >> 3, g32 = bk & 7) of Tile-16 preswizzled Trellis x Q8_0!
template <uint32_t k_bits>
__device__ __forceinline__ float nc_dot_trellis_sub32_swiz(const uint8_t * tbase, int bk, int r,
                                                           const int32_t * x_qs, float x_d) {
    constexpr uint32_t nwords = 1u + 8u * k_bits;
    constexpr size_t TB256    = 16u * (size_t) nwords * 4u; // 1088B (Q2_T) or 1600B (Q3_T)
    const int bk256 = bk >> 3;
    const int g32   = bk & 7;
    const uint32_t * blk_base = (const uint32_t *) (tbase + (size_t) bk256 * TB256) + r;
    const float d = nc_f16_to_f32((uint16_t) (blk_base[0] & 0xFFFFu));
    const uint32_t j0 = (uint32_t) (g32 * 32);
    int acc = 0;
#pragma unroll
    for (uint32_t q = 0; q < 8u; ++q) {
        acc = nc_sdot4(nc_trellis_unpack4_swiz<k_bits>(blk_base, j0 + q * 4u), x_qs[q], acc);
    }
    return d * x_d * (float) acc;
}

template <int QMODE>
__device__ __forceinline__ constexpr size_t nc_tile_bytes() {
    if constexpr (QMODE == 1)      return 16u * 9u;   // Q2_0_ROCME8  (144B / 32-blk)
    else if constexpr (QMODE == 2) return 16u * 18u;  // Q4_16_UNIQ   (288B / 32-blk)
    else if constexpr (QMODE == 3) return 136u;       // Q2_T_ROCMFPX (1088B / 256-blk = 136B / 32-sub)
    else if constexpr (QMODE == 4) return 200u;       // Q3_T_ROCMFPX (1600B / 256-blk = 200B / 32-sub)
    else                           return 16u * 17u;  // MXFP4        (272B / 32-blk)
}

template <int QMODE>
__device__ __forceinline__ float nc_dot_swiz(const uint8_t * tbase, int bk, int r,
                                             const int32_t * x_qs, float x_d) {
    if constexpr (QMODE == 3) {
        return nc_dot_trellis_sub32_swiz<2u>(tbase, bk, r, x_qs, x_d);
    } else if constexpr (QMODE == 4) {
        return nc_dot_trellis_sub32_swiz<3u>(tbase, bk, r, x_qs, x_d);
    } else {
        const uint8_t * blk = tbase + (size_t) bk * nc_tile_bytes<QMODE>();
        if constexpr (QMODE == 1)      return nc_dot_rocme8_swiz(blk, r, x_qs, x_d);
        else if constexpr (QMODE == 2) return nc_dot_uniq4_16_swiz(blk, r, x_qs, x_d);
        else                           return nc_dot_mxfp4_swiz(blk, r, x_qs, x_d);
    }
}

// Raw row-major MXFP4 (17B = 1B e8m0 + 16B qs) x Q8_0 activation dot product (fallback for unswizzled tensors)
__device__ __forceinline__ float nc_dot_mxfp4_raw(const uint8_t * blk,
                                                  const int32_t * x_qs, float x_d) {
    const float d = nc_e8m0_half_to_f32(blk[0]);
    uint32_t q0, q1, q2, q3;
    memcpy(&q0, blk + 1,  4);
    memcpy(&q1, blk + 5,  4);
    memcpy(&q2, blk + 9,  4);
    memcpy(&q3, blk + 13, 4);
    int acc = 0;
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q0),        x_qs[0], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q1),        x_qs[1], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q2),        x_qs[2], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q3),        x_qs[3], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q0 >> 4),   x_qs[4], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q1 >> 4),   x_qs[5], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q2 >> 4),   x_qs[6], acc);
    acc = nc_sdot4(nc_mxfp4_lut4_pack(q3 >> 4),   x_qs[7], acc);
    return d * x_d * (float) acc;
}

__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    uint32_t u = __float_as_uint(c);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    const float r = fmaxf(0.0f, __uint_as_float(u));
    return r * r;
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// =============================================================================
// 1. Wide Residual Kernels (num_residuals = 3, zero register spill!)
// =============================================================================

__global__ void k_nc_wide_init(const float * __restrict__ emb,
                               float * __restrict__ H,
                               int T, int D, int n_streams) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const float v = emb[(int64_t) t * D + d];
    float * dst = H + (int64_t) t * n_streams * D;
    for (int s = 0; s < n_streams; ++s) {
        dst[(int64_t) s * D + d] = v;
    }
}

__global__ void k_nc_wide_read_rmsnorm(const float * __restrict__ H,
                                       const float * __restrict__ read_logit,
                                       const float * __restrict__ norm_w,
                                       float * __restrict__ out_normed,
                                       float * __restrict__ out_raw_opt,
                                       int T, int D, int n_streams, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wid  = tid >> 5;          // 0..7

    float f0 = nc_sigmoid(read_logit[0]);
    float f1 = (n_streams > 1) ? nc_sigmoid(read_logit[1]) : 0.0f;
    float f2 = (n_streams > 2) ? nc_sigmoid(read_logit[2]) : 0.0f;

    const float * h0 = H + (int64_t) t * n_streams * D;
    const float * h1 = h0 + D;
    const float * h2 = h0 + 2 * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * h0[d];
        if (n_streams > 1) x += f1 * h1[d];
        if (n_streams > 2) x += f2 * h2[d];
        if (out_raw_opt) out_raw_opt[(int64_t) t * D + d] = x;
        ss += x * x;
    }
    ss = nc_warp_sum(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float * dst = out_normed + (int64_t) t * D;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * h0[d];
        if (n_streams > 1) x += f1 * h1[d];
        if (n_streams > 2) x += f2 * h2[d];
        dst[d] = x * inv_rms * norm_w[d];
    }
}

__global__ void k_nc_wide_read2_rmsnorm(const float * __restrict__ H,
                                        const float * __restrict__ rl0, const float * __restrict__ nw0, float * __restrict__ out0,
                                        const float * __restrict__ rl1, const float * __restrict__ nw1, float * __restrict__ out1,
                                        int T, int D, int n_streams, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float a0 = nc_sigmoid(rl0[0]), a1 = nc_sigmoid(rl0[1]), a2 = nc_sigmoid(rl0[2]);
    const float b0 = nc_sigmoid(rl1[0]), b1 = nc_sigmoid(rl1[1]), b2 = nc_sigmoid(rl1[2]);
    const float * h0 = H + (int64_t) t * n_streams * D;
    const float * h1 = h0 + D;
    const float * h2 = h0 + 2 * D;

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v0 = h0[d], v1 = h1[d], v2 = h2[d];
        const float x0 = a0 * v0 + a1 * v1 + a2 * v2;
        const float x1 = b0 * v0 + b1 * v1 + b2 * v2;
        ss0 += x0 * x0;
        ss1 += x1 * x1;
    }
    ss0 = nc_warp_sum(ss0);
    ss1 = nc_warp_sum(ss1);
    __shared__ float s_r0[8], s_r1[8];
    if (lane == 0) { s_r0[wid] = ss0; s_r1[wid] = ss1; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int w = 0; w < 8; ++w) { t0 += s_r0[w]; t1 += s_r1[w]; }
        s_r0[0] = rsqrtf(t0 / (float) D + eps);
        s_r1[0] = rsqrtf(t1 / (float) D + eps);
    }
    __syncthreads();
    const float ir0 = s_r0[0], ir1 = s_r1[0];
    float * d0 = out0 + (int64_t) t * D;
    float * d1 = out1 + (int64_t) t * D;
    for (int d = tid; d < D; d += 256) {
        const float v0 = h0[d], v1 = h1[d], v2 = h2[d];
        d0[d] = (a0 * v0 + a1 * v1 + a2 * v2) * ir0 * nw0[d];
        d1[d] = (b0 * v0 + b1 * v1 + b2 * v2) * ir1 * nw1[d];
    }
}

__global__ void k_nc_wide_write(float * __restrict__ H,
                                const float * __restrict__ update,
                                const float * __restrict__ extra_opt,
                                const float * __restrict__ write_logit,
                                const float * __restrict__ ret_logit,
                                float max_forget, int T, int D, int n_streams) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float u = update[(int64_t) t * D + d];
    if (extra_opt) u += extra_opt[(int64_t) t * D + d];
    float * dst = H + (int64_t) t * n_streams * D;
    for (int s = 0; s < n_streams; ++s) {
        const float w = 2.0f * nc_sigmoid(write_logit[s]);
        const float r = 1.0f - max_forget * nc_sigmoid(-ret_logit[s]);
        dst[(int64_t) s * D + d] = r * dst[(int64_t) s * D + d] + w * u;
    }
}

__global__ void k_nc_add_rmsnorm(float * __restrict__ residual,
                                 const float * __restrict__ delta,
                                 const float * __restrict__ norm_w,
                                 float * __restrict__ out_normed,
                                 int T, int D, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    float * res = residual + (int64_t) t * D;
    const float * del = delta ? (delta + (int64_t) t * D) : nullptr;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = res[d];
        if (del) { v += del[d]; res[d] = v; }
        ss += v * v;
    }
    ss = nc_warp_sum(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float ir = s_red[0];
    float * dst = out_normed + (int64_t) t * D;
    for (int d = tid; d < D; d += 256) {
        dst[d] = res[d] * ir * norm_w[d];
    }
}

// =============================================================================
// 2. Clamped Squared ReLU
// =============================================================================

__global__ void k_nc_clamped_relu2(const float * __restrict__ x,
                                   float * __restrict__ out,
                                   int64_t n_elems, float clamp_scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) out[i] = nc_clamped_relu2(x[i], clamp_scale);
}

// =============================================================================
// 3. Gated Delta Product (GDP, H=3 Householder updates, zero-spill!)
// =============================================================================

__global__ void k_nc_gdp_conv1d_silu(const float * __restrict__ qkvg_in, int qkvg_stride,
                                     const float * __restrict__ conv_w,
                                     float * __restrict__ conv_state,
                                     float * __restrict__ conv_out,
                                     int T, int conv_dim,
                                     float * __restrict__ conv_snap) {
    const int c = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float w0 = conv_w[(int64_t) c * 4 + 0];
    const float w1 = conv_w[(int64_t) c * 4 + 1];
    const float w2 = conv_w[(int64_t) c * 4 + 2];
    const float w3 = conv_w[(int64_t) c * 4 + 3];

    float h0 = conv_state[(int64_t) 0 * conv_dim + c];
    float h1 = conv_state[(int64_t) 1 * conv_dim + c];
    float h2 = conv_state[(int64_t) 2 * conv_dim + c];

    for (int t = 0; t < T; ++t) {
        const float cur = qkvg_in[(int64_t) t * qkvg_stride + c];
        const float y   = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        conv_out[(int64_t) t * conv_dim + c] = nc_silu(y);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (conv_snap) {
            float * sn = conv_snap + (int64_t) t * 3 * conv_dim;
            sn[(int64_t) 0 * conv_dim + c] = h0;
            sn[(int64_t) 1 * conv_dim + c] = h1;
            sn[(int64_t) 2 * conv_dim + c] = h2;
        }
    }
    conv_state[(int64_t) 0 * conv_dim + c] = h0;
    conv_state[(int64_t) 1 * conv_dim + c] = h1;
    conv_state[(int64_t) 2 * conv_dim + c] = h2;
}

// Exact FP32 GDP Recurrence (K=128, V=64, H=3 Householder updates).
// Grid: (16, n_heads_loc), Block: (32, 4) -> 1 warp = 1 V-row, 4 K-elements/lane -> ONLY 4 VGPRs for S!
__global__ void k_nc_gdp_recurrence(const float * __restrict__ conv_out,
                                    const float * __restrict__ decay_beta,
                                    const float * __restrict__ a_log,
                                    const float * __restrict__ dt_bias,
                                    float * __restrict__ ssm_state,
                                    float * __restrict__ o_out,
                                    int T, int n_heads_loc, int conv_dim,
                                    float * __restrict__ state_snap) {
    const int h     = (int) blockIdx.y;
    const int v_row = (int) blockIdx.x * 4 + (int) threadIdx.y; // 0..63
    const int lane  = (int) threadIdx.x;                        // 0..31 -> covers K = 4*lane + 0..3
    if (h >= n_heads_loc || v_row >= 64) return;

    const int q_dim = n_heads_loc * 128;
    const int k_dim = n_heads_loc * 3 * 128;
    const int db_stride = n_heads_loc * 4; // decay[H] + beta[H*3]

    const float neg_exp_a = -expf(a_log[h]);
    const float dt_b      = dt_bias[h];
    constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kL2Eps  = 1e-6f;

    const int64_t s_row_off = ((int64_t) h * 64 + v_row) * 128 + lane * 4;
    const int64_t state_plane = (int64_t) n_heads_loc * 64 * 128;

    float4 sv = *reinterpret_cast<const float4 *>(ssm_state + s_row_off);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    for (int t = 0; t < T; ++t) {
        const float * co = conv_out + (int64_t) t * conv_dim;
        const float * db = decay_beta + (int64_t) t * db_stride;

        // 1. Apply decay ONLY on Householder step j = 0
        const float g_val = neg_exp_a * nc_softplus(db[h] + dt_b);
        const float dec   = expf(g_val);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        // 2. Three sequential Householder rank-1 delta updates
        const float * k_head = co + q_dim + (int64_t) h * 3 * 128;
        const float * v_head = co + q_dim + k_dim + (int64_t) h * 3 * 64;
        const float * b_head = db + n_heads_loc + (int64_t) h * 3;

#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float4 kv = *reinterpret_cast<const float4 *>(k_head + j * 128 + lane * 4);
            const float ksq = nc_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float ikn = rsqrtf(ksq + kL2Eps);
            const float k0 = kv.x * ikn, k1 = kv.y * ikn, k2 = kv.z * ikn, k3 = kv.w * ikn;

            const float sk  = nc_warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            const float bj  = nc_sigmoid(b_head[j]);
            const float vj  = v_head[j * 64 + v_row];
            const float del = (vj - sk) * bj;

            s0 += del * k0;
            s1 += del * k1;
            s2 += del * k2;
            s3 += del * k3;
        }

        // 3. Readout with L2-normalized q * 1/sqrt(128) AFTER all 3 Householder updates
        const float4 qv = *reinterpret_cast<const float4 *>(co + (int64_t) h * 128 + lane * 4);
        const float qsq = nc_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float iqn = rsqrtf(qsq + kL2Eps) * kQScale;
        const float out_v = nc_warp_sum((s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w) * iqn);
        if (lane == 0) {
            o_out[(int64_t) t * n_heads_loc * 64 + h * 64 + v_row] = out_v;
        }
        if (state_snap) {
            *reinterpret_cast<float4 *>(state_snap + (int64_t) t * state_plane + s_row_off) = make_float4(s0, s1, s2, s3);
        }
    }

    *reinterpret_cast<float4 *>(ssm_state + s_row_off) = make_float4(s0, s1, s2, s3);
}

// RMSNormGated(group_size=64, norm_before_gate=False, activation="silu")
__global__ void k_nc_rmsnorm_gated_mamba2(const float * __restrict__ o_in,
                                          const float * __restrict__ qkvg_in,
                                          int gate_offset, int qkvg_stride,
                                          const float * __restrict__ o_norm_w,
                                          float * __restrict__ out,
                                          int T, int n_heads_loc, int v_hd, float eps) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int i = (int) threadIdx.x; // 0..63
    if (h >= n_heads_loc || t >= T || i >= v_hd) return;
    const int col = h * v_hd + i;
    const float ov = o_in[(int64_t) t * n_heads_loc * v_hd + col];
    const float gv = qkvg_in[(int64_t) t * qkvg_stride + gate_offset + col];
    const float gated = ov * nc_silu(gv);

    const float sq = nc_warp_sum(gated * gated);
    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float) v_hd + eps);
    out[(int64_t) t * n_heads_loc * v_hd + col] = gated * inv_rms * o_norm_w[col];
}

// =============================================================================
// 4. DSA Sparse MQA (NoPE, D=256, 16Q:1KV) + Lightning Indexer
// =============================================================================

__global__ void k_nc_layernorm(const float * __restrict__ x,
                               const float * __restrict__ w,
                               const float * __restrict__ b,
                               float * __restrict__ out,
                               int T, int D, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_warps = (int) blockDim.x >> 5;
    const float * xr = x + (int64_t) t * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += (int) blockDim.x) sum += xr[d];
    sum = nc_warp_sum(sum);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < n_warps; ++wi) tot += s_buf[wi];
        s_buf[0] = tot / (float) D;
    }
    __syncthreads();
    const float mu = s_buf[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += (int) blockDim.x) {
        const float df = xr[d] - mu;
        var += df * df;
    }
    var = nc_warp_sum(var);
    if (lane == 0) s_buf[wid] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < n_warps; ++wi) tot += s_buf[wi];
        s_buf[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv_std = s_buf[0];

    float * yr = out + (int64_t) t * D;
    for (int d = tid; d < D; d += (int) blockDim.x) {
        yr[d] = (xr[d] - mu) * inv_std * w[d] + b[d];
    }
}

__global__ void k_nc_mqa_kv_store(const float * __restrict__ qkv_in, int k_off, int v_off, int qkv_stride,
                                  uint16_t * __restrict__ kv_k_f16, uint16_t * __restrict__ kv_v_f16,
                                  int pos_start, const int32_t * __restrict__ d_pos_ptr,
                                  int T, int head_dim, int max_seq) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= head_dim) return;
    const int p0  = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int pos = p0 + t;
    if (pos < 0 || pos >= max_seq) return;
    const float * row = qkv_in + (int64_t) t * qkv_stride;
    kv_k_f16[(int64_t) pos * head_dim + d] = nc_f32_to_f16(row[k_off + d]);
    kv_v_f16[(int64_t) pos * head_dim + d] = nc_f32_to_f16(row[v_off + d]);
}

__global__ void k_nc_idx_k_store(const float * __restrict__ idx_k_f32,
                                 uint16_t * __restrict__ idx_k_f16,
                                 int pos_start, const int32_t * __restrict__ d_pos_ptr,
                                 int T, int idx_dim, int max_seq) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= idx_dim) return;
    const int p0  = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int pos = p0 + t;
    if (pos < 0 || pos >= max_seq) return;
    idx_k_f16[(int64_t) pos * idx_dim + d] = nc_f32_to_f16(idx_k_f32[(int64_t) t * idx_dim + d]);
}

// Lightning Indexer score computation (grid-stride over j -> fixed grid works inside HIP Graphs at any seq_len!)
__global__ void k_nc_indexer_scores(const float * __restrict__ idx_q,
                                    const float * __restrict__ idx_w,
                                    const uint16_t * __restrict__ idx_k_cache,
                                    float * __restrict__ scores,
                                    int pos_start, const int32_t * __restrict__ d_pos_ptr,
                                    int T, int n_idx_heads, int idx_dim, int score_stride) {
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x; // 0..31 -> covers idx_dim=128 (4 floats/lane)
    if (t >= T) return;
    const int p0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int seq_len = p0 + t + 1;
    const int j_stride = (int) gridDim.x * 4;
    const float w_scale = rsqrtf((float) idx_dim * (float) n_idx_heads);
    const float * qt = idx_q + (int64_t) t * n_idx_heads * idx_dim;
    const float * wt = idx_w + (int64_t) t * n_idx_heads;

    // Preload Q for all 4 indexer heads into registers once (4 float4s = 16 VGPRs!)
    const float4 q0 = *reinterpret_cast<const float4 *>(qt + 0 * idx_dim + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4 *>(qt + 1 * idx_dim + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4 *>(qt + 2 * idx_dim + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4 *>(qt + 3 * idx_dim + lane * 4);
    const float w0 = wt[0] * w_scale;
    const float w1 = wt[1] * w_scale;
    const float w2 = wt[2] * w_scale;
    const float w3 = wt[3] * w_scale;

    for (int j = (int) blockIdx.x * 4 + (int) threadIdx.y; j < seq_len; j += j_stride) {
        const uint16_t * kj = idx_k_cache + (int64_t) j * idx_dim + lane * 4;
        const float k0 = nc_f16_to_f32(kj[0]);
        const float k1 = nc_f16_to_f32(kj[1]);
        const float k2 = nc_f16_to_f32(kj[2]);
        const float k3 = nc_f16_to_f32(kj[3]);
        const float d0 = nc_warp_sum(q0.x * k0 + q0.y * k1 + q0.z * k2 + q0.w * k3);
        const float d1 = nc_warp_sum(q1.x * k0 + q1.y * k1 + q1.z * k2 + q1.w * k3);
        const float d2 = nc_warp_sum(q2.x * k0 + q2.y * k1 + q2.z * k2 + q2.w * k3);
        const float d3 = nc_warp_sum(q3.x * k0 + q3.y * k1 + q3.z * k2 + q3.w * k3);
        if (lane == 0) {
            scores[(int64_t) t * score_stride + j] =
                w0 * fmaxf(0.0f, d0) + w1 * fmaxf(0.0f, d1) + w2 * fmaxf(0.0f, d2) + w3 * fmaxf(0.0f, d3);
        }
    }
}

__device__ __forceinline__ uint32_t nc_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact radix-select Top-K (2048) over causal scores[t, 0..seq_len-1] in 1 block per token!
__global__ void k_nc_indexer_radix_topk(const float * __restrict__ scores,
                                        int32_t * __restrict__ topk_ids,
                                        int pos_start, const int32_t * __restrict__ d_pos_ptr,
                                        int T, int topk, int score_stride) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x; // 0..255
    const int p0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int seq_len = p0 + t + 1;
    int32_t * dst = topk_ids + (int64_t) t * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < seq_len) ? i : -1;
        return;
    }

    const float * sc = scores + (int64_t) t * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t) topk; }
    __syncthreads();

    // 4-pass 8-bit MSB radix select (exact 32-bit float order!)
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        for (int j = tid; j < seq_len; j += 256) {
            const uint32_t ord = nc_float_to_ord(sc[j]);
            if ((ord & mask) == pfx) {
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    chosen = b;
                    break;
                }
                rem -= cnt;
            }
            s_prefix = pfx | ((uint32_t) chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_write_cnt = 0u;
    __syncthreads();

    // First emit all strictly greater than thresh
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t ord = nc_float_to_ord(sc[j]);
        if (ord > thresh) {
            const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
            if ((int) idx < topk) dst[idx] = j;
        }
    }
    __syncthreads();

    // Fill ties equal to thresh up to exact topk
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t ord = nc_float_to_ord(sc[j]);
        if (ord == thresh) {
            const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
            if ((int) idx < topk) dst[idx] = j;
        }
    }
}

// Zero-Barrier 8-Warp Split-K Causal Flash-MQA (NoPE, D=256, 1 KV head) — dense & sparse top-2048!
// Grid: (n_head_loc, T), Block: (32, 8) -> 8 warps split keys strided by 8 with ZERO __syncthreads() in the key loop!
// Each lane owns 8 dims (2x float4 Q, 1x uint4 coalesced 128-bit K/V load = entire 256-dim vector in 1 cacheline burst!).
// Only ONE __syncthreads() total at the very end to merge all 8 warps via exact online log-sum-exp!
__global__ void k_nc_mqa_attn(const float * __restrict__ qkv_in, int qkv_stride,
                              const uint16_t * __restrict__ kv_k_f16,
                              const uint16_t * __restrict__ kv_v_f16,
                              const int32_t * __restrict__ topk_ids_opt,
                              float * __restrict__ out,
                              int pos_start, const int32_t * __restrict__ d_pos_ptr,
                              int T, int n_head_loc, int head_dim, int topk,
                              float scale) {
    const int h    = (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x; // 0..31 -> covers 8 dims/lane (32*8 = 256)
    const int wid  = (int) threadIdx.y; // 0..7  -> 8-way key split
    if (h >= n_head_loc || t >= T) return;

    const int p0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int seq_len = p0 + t + 1;
    const bool use_sparse = (topk_ids_opt != nullptr && seq_len > topk);
    const int n_keys = use_sparse ? topk : seq_len;
    const int32_t * t_ids = use_sparse ? (topk_ids_opt + (int64_t) t * topk) : nullptr;

    const int d0 = lane * 8;
    const float * qr = qkv_in + (int64_t) t * qkv_stride + (int64_t) h * head_dim + d0;
    const float4 qa = *reinterpret_cast<const float4 *>(qr);
    const float4 qb = *reinterpret_cast<const float4 *>(qr + 4);
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    auto unpack_h2 = [](uint32_t u) -> float2 {
        __half2 hh;
        memcpy(&hh, &u, 4);
        return __half22float2(hh);
    };

    for (int idx = wid; idx < n_keys; idx += 8) {
        const int j = use_sparse ? t_ids[idx] : idx;
        if (j < 0) continue;
        const uint4 ku = *reinterpret_cast<const uint4 *>(kv_k_f16 + (int64_t) j * head_dim + d0);
        const float2 k01 = unpack_h2(ku.x);
        const float2 k23 = unpack_h2(ku.y);
        const float2 k45 = unpack_h2(ku.z);
        const float2 k67 = unpack_h2(ku.w);
        const float score = nc_warp_sum(
            q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y +
            q4 * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y);

        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p     = expf(score - m_new);
        const uint4 vu = *reinterpret_cast<const uint4 *>(kv_v_f16 + (int64_t) j * head_dim + d0);
        const float2 v01 = unpack_h2(vu.x);
        const float2 v23 = unpack_h2(vu.y);
        const float2 v45 = unpack_h2(vu.z);
        const float2 v67 = unpack_h2(vu.w);
        o0 = o0 * alpha + p * v01.x;
        o1 = o1 * alpha + p * v01.y;
        o2 = o2 * alpha + p * v23.x;
        o3 = o3 * alpha + p * v23.y;
        o4 = o4 * alpha + p * v45.x;
        o5 = o5 * alpha + p * v45.y;
        o6 = o6 * alpha + p * v67.x;
        o7 = o7 * alpha + p * v67.y;
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_run;
        s_l[wid] = l_run;
    }
    s_o[wid][d0 + 0] = o0; s_o[wid][d0 + 1] = o1; s_o[wid][d0 + 2] = o2; s_o[wid][d0 + 3] = o3;
    s_o[wid][d0 + 4] = o4; s_o[wid][d0 + 5] = o5; s_o[wid][d0 + 6] = o6; s_o[wid][d0 + 7] = o7;
    __syncthreads();

    // All 256 threads cooperate: 1 thread per output dim d = wid*32 + lane!
    const int d = wid * 32 + lane;
    float m_max = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_max = fmaxf(m_max, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = expf(s_m[w] - m_max);
            l_tot += s_l[w] * sc;
            o_tot += s_o[w][d] * sc;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[(int64_t) t * n_head_loc * head_dim + (int64_t) h * head_dim + d] = o_tot * inv_l;
}

// =============================================================================
// 5. Latent Shortcut MoE (512 experts, top-10, native Tile-16 MXFP4!)
// =============================================================================

__global__ void k_nc_router_sigmoid_bias_topk(const float * __restrict__ logits,
                                              const float * __restrict__ biases,
                                              int32_t * __restrict__ topk_ids,
                                              float * __restrict__ topk_weights,
                                              int T, int n_experts, int topk, float routed_scale) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x; // 0..255
    const float * lr = logits + (int64_t) t * n_experts;

    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ float s_wsum;

    for (int e = tid; e < n_experts; e += 256) {
        const float sc = nc_sigmoid(lr[e]);
        s_scores[e] = sc;
        s_keys[e]   = sc + biases[e];
    }
    __syncthreads();

    // Exact deterministic top-K selection (tie-breaking by lowest expert ID)
    __shared__ float s_bval[8];
    __shared__ int   s_bidx[8];
    if (tid == 0) s_wsum = 0.0f;
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float bv = -1e30f;
        int   bi = -1;
        for (int e = tid; e < n_experts; e += 256) {
            const float v = s_keys[e];
            if (v > bv || (v == bv && (bi < 0 || e < bi))) {
                bv = v;
                bi = e;
            }
        }
        // Warp-level argmax
#pragma unroll
        for (int off = WAVE / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, WAVE);
            const int   oi = __shfl_xor(bi, off, WAVE);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if ((tid & 31) == 0) { s_bval[tid >> 5] = bv; s_bidx[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = -1e30f;
            int   fi = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_bval[w] > fv || (s_bval[w] == fv && s_bidx[w] < fi)) {
                    fv = s_bval[w];
                    fi = s_bidx[w];
                }
            }
            topk_ids[(int64_t) t * topk + k] = fi;
            const float sc_i = s_scores[fi];
            topk_weights[(int64_t) t * topk + k] = sc_i;
            s_wsum += sc_i;
            s_keys[fi] = -1e30f;
        }
        __syncthreads();
    }

    if (tid < topk) {
        const float denom = (s_wsum > 0.0f) ? s_wsum : 1.0f;
        topk_weights[(int64_t) t * topk + tid] = (topk_weights[(int64_t) t * topk + tid] / denom) * routed_scale;
    }
}

// Pass 1: Fused non-gated MoE W1 [E, FF_loc, D_lat] * lat_in_q8 -> ClampedReLU2(16.0) -> Q8 [T, topk, FF_loc]!
// Supports QMODE: 0=MXFP4 (4.25 bpw), 1=Q2_0_ROCME8 (2.25 bpw), 2=Q4_16_UNIQ (4.50 bpw).
// Grid: (FF_loc / 32, topk, T), Block: (32, 8)
template <bool SWIZ, int QMODE = 0>
__global__ void k_nc_moe_mxfp4_w1_relu2_to_q8(const uint8_t * __restrict__ W1,
                                              const float * __restrict__ exp_scales,
                                              const int32_t * __restrict__ in_qs,
                                              const float * __restrict__ in_d,
                                              const int32_t * __restrict__ topk_ids,
                                              int32_t * __restrict__ h_qs,
                                              float * __restrict__ h_d,
                                              int FF_loc, int D_lat, int topk,
                                              size_t exp_bytes, float clamp_scale) {
    const int grp32 = (int) blockIdx.x;
    const int slot  = (int) blockIdx.y;
    const int tok   = (int) blockIdx.z;
    const int entry = tok * topk + slot;
    const int eid   = topk_ids[entry];
    const float esc = exp_scales ? exp_scales[eid] : 1.0f;

    const uint8_t * w_exp = W1 + (size_t) eid * exp_bytes;
    const int nb32 = D_lat / 32;
    const int32_t * xq = in_qs + (int64_t) tok * nb32 * 8;
    const float *   xd = in_d  + (int64_t) tok * nb32;

    const int lane = (int) threadIdx.x; // 0..31
    const int wid  = (int) threadIdx.y; // 0..7
    __shared__ float s_act[32];

    if constexpr (SWIZ) {
        const int half = wid >> 2;  // 0 or 1
        const int lw   = wid & 3;   // 0..3
        const int r    = lane & 15; // 0..15
        const int lk   = lane >> 4; // 0 or 1
        const int tile = grp32 * 2 + half;
        constexpr size_t TB = nc_tile_bytes<QMODE>();

        const uint8_t * tbase = w_exp + (size_t) tile * (size_t) nb32 * TB;
        float acc = 0.0f;
        for (int bk = lw * 2 + lk; bk < nb32; bk += 8) {
            acc += nc_dot_swiz<QMODE>(tbase, bk, r, xq + bk * 8, xd[bk]);
        }
        acc += __shfl_down(acc, 16, WAVE);
        __shared__ float s_red[2][4][16];
        if (lk == 0) s_red[half][lw][r] = acc;
        __syncthreads();
        if (lw == 0 && lk == 0) {
            const float tot = (s_red[half][0][r] + s_red[half][1][r] + s_red[half][2][r] + s_red[half][3][r]) * esc;
            s_act[half * 16 + r] = nc_clamped_relu2(tot, clamp_scale);
        }
    } else {
        constexpr size_t BB = 17;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_loc = pass * 8 + wid;
            const int row   = grp32 * 32 + r_loc;
            const uint8_t * rbase = w_exp + (size_t) row * (size_t) nb32 * BB;
            float acc = 0.0f;
            for (int bk = lane; bk < nb32; bk += WAVE) {
                acc += nc_dot_mxfp4_raw(rbase + (size_t) bk * BB, xq + bk * 8, xd[bk]);
            }
            acc = nc_warp_sum(acc) * esc;
            if (lane == 0) s_act[r_loc] = nc_clamped_relu2(acc, clamp_scale);
        }
    }
    __syncthreads();

    // Warp 0 quantizes the 32 activated outputs directly to Q8_0 (0 extra launches!)
    if (wid == 0) {
        const float v = s_act[lane];
        const float amax = nc_warp_max(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        const uint32_t qb = (uint32_t) (uint8_t) (int8_t) q;
        const uint32_t p0 = qb;
        const uint32_t p1 = __shfl_down(qb, 1, WAVE);
        const uint32_t p2 = __shfl_down(qb, 2, WAVE);
        const uint32_t p3 = __shfl_down(qb, 3, WAVE);
        const int64_t out_blk = (int64_t) entry * (FF_loc / 32) + grp32;
        if ((lane & 3) == 0) {
            h_qs[out_blk * 8 + (lane >> 2)] = (int32_t) (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24));
        }
        if (lane == 0) h_d[out_blk] = d;
    }
}

// Pass 2: Fused MoE W2 [E, D_lat, FF_loc] * h_q8 + weighted topk reduction -> lat_out [T, D_lat]!
// Grid: (D_lat / 16, T), Block: (32, 8) -> ZERO atomics, deterministic reduction order!
template <bool SWIZ, int QMODE = 0>
__global__ void k_nc_moe_mxfp4_w2_reduce(const uint8_t * __restrict__ W2,
                                         const float * __restrict__ exp_scales,
                                         const int32_t * __restrict__ h_qs,
                                         const float * __restrict__ h_d,
                                         const int32_t * __restrict__ topk_ids,
                                         const float * __restrict__ topk_weights,
                                         float * __restrict__ lat_out,
                                         int D_lat, int FF_loc, int topk,
                                         size_t exp_bytes) {
    const int tile = (int) blockIdx.x;
    const int tok  = (int) blockIdx.y;
    const int lane = (int) threadIdx.x; // 0..31
    const int wid  = (int) threadIdx.y; // 0..7
    const int nb32 = FF_loc / 32;

    __shared__ int32_t s_eids[16];
    __shared__ float   s_wts[16];
    if (wid == 0 && lane < topk) {
        const int eid = topk_ids[tok * topk + lane];
        s_eids[lane] = eid;
        s_wts[lane]  = topk_weights[tok * topk + lane] * (exp_scales ? exp_scales[eid] : 1.0f);
    }
    __syncthreads();

    if constexpr (SWIZ) {
        const int r  = lane & 15;
        const int lk = lane >> 4;
        const int row = tile * 16 + r;
        constexpr size_t TB = nc_tile_bytes<QMODE>();

        float acc = 0.0f;
        if (row < D_lat) {
            for (int slot = 0; slot < topk; ++slot) {
                const int entry = tok * topk + slot;
                const int eid   = s_eids[slot];
                const float wt  = s_wts[slot];
                const uint8_t * tbase = W2 + (size_t) eid * exp_bytes + (size_t) tile * (size_t) nb32 * TB;
                const int32_t * hq = h_qs + (int64_t) entry * nb32 * 8;
                const float *   hd = h_d  + (int64_t) entry * nb32;
                float esum = 0.0f;
                for (int bk = wid * 2 + lk; bk < nb32; bk += 16) {
                    esum += nc_dot_swiz<QMODE>(tbase, bk, r, hq + bk * 8, hd[bk]);
                }
                acc += wt * esum;
            }
        }
        acc += __shfl_down(acc, 16, WAVE);
        __shared__ float s_red[8][16];
        if (lk == 0) s_red[wid][r] = acc;
        __syncthreads();
        if (wid == 0 && lk == 0 && row < D_lat) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w][r];
            lat_out[(int64_t) tok * D_lat + row] = tot;
        }
    } else {
        constexpr size_t BB = 17;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int row = tile * 16 + pass * 8 + wid;
            if (row >= D_lat) continue;
            float acc = 0.0f;
            for (int slot = 0; slot < topk; ++slot) {
                const int entry = tok * topk + slot;
                const int eid   = topk_ids[entry];
                const float wt  = topk_weights[entry] * (exp_scales ? exp_scales[eid] : 1.0f);
                const uint8_t * rbase = W2 + (size_t) eid * exp_bytes + (size_t) row * (size_t) nb32 * BB;
                const int32_t * hq = h_qs + (int64_t) entry * nb32 * 8;
                const float *   hd = h_d  + (int64_t) entry * nb32;
                float esum = 0.0f;
                for (int bk = lane; bk < nb32; bk += WAVE) {
                    esum += nc_dot_mxfp4_raw(rbase + (size_t) bk * BB, hq + bk * 8, hd[bk]);
                }
                acc += wt * nc_warp_sum(esum);
            }
            if (lane == 0) lat_out[(int64_t) tok * D_lat + row] = acc;
        }
    }
}

// Pass 2b: 5-way expert-split MoE W2 for T <= 4 (Grid: (D_lat/16, 5, T) = 240 blocks -> 100% 64-CU saturation!)
template <bool SWIZ, int QMODE = 0>
__global__ void k_nc_moe_mxfp4_w2_part5(const uint8_t * __restrict__ W2,
                                        const float * __restrict__ exp_scales,
                                        const int32_t * __restrict__ h_qs,
                                        const float * __restrict__ h_d,
                                        const int32_t * __restrict__ topk_ids,
                                        const float * __restrict__ topk_weights,
                                        float * __restrict__ part_out,
                                        int D_lat, int FF_loc, int topk,
                                        size_t exp_bytes) {
    const int tile = (int) blockIdx.x;
    const int grp  = (int) blockIdx.y; // 0..4 (2 experts per group for topk=10)
    const int tok  = (int) blockIdx.z;
    const int lane = (int) threadIdx.x; // 0..31
    const int wid  = (int) threadIdx.y; // 0..3 (4 warps/block -> high CU occupancy!)
    const int nb32 = FF_loc / 32;
    const int s0   = grp * 2;
    const int s1   = min(topk, s0 + 2);

    if constexpr (SWIZ) {
        const int r  = lane & 15;
        const int lk = lane >> 4;
        const int row = tile * 16 + r;
        constexpr size_t TB = nc_tile_bytes<QMODE>();

        float acc = 0.0f;
        if (row < D_lat) {
            for (int slot = s0; slot < s1; ++slot) {
                const int entry = tok * topk + slot;
                const int eid   = topk_ids[entry];
                const float wt  = topk_weights[entry] * (exp_scales ? exp_scales[eid] : 1.0f);
                const uint8_t * tbase = W2 + (size_t) eid * exp_bytes + (size_t) tile * (size_t) nb32 * TB;
                const int32_t * hq = h_qs + (int64_t) entry * nb32 * 8;
                const float *   hd = h_d  + (int64_t) entry * nb32;
                float esum = 0.0f;
                for (int bk = wid * 2 + lk; bk < nb32; bk += 8) {
                    esum += nc_dot_swiz<QMODE>(tbase, bk, r, hq + bk * 8, hd[bk]);
                }
                acc += wt * esum;
            }
        }
        acc += __shfl_down(acc, 16, WAVE);
        __shared__ float s_red[4][16];
        if (lk == 0) s_red[wid][r] = acc;
        __syncthreads();
        if (wid == 0 && lk == 0 && row < D_lat) {
            const float tot = s_red[0][r] + s_red[1][r] + s_red[2][r] + s_red[3][r];
            part_out[((int64_t) tok * 5 + grp) * D_lat + row] = tot;
        }
    }
}

__global__ void k_nc_sum5_rows(const float * __restrict__ part_out,
                               float * __restrict__ dst,
                               int T, int D_lat) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D_lat) return;
    const float * p = part_out + (int64_t) t * 5 * D_lat + d;
    dst[(int64_t) t * D_lat + d] = p[0] + p[D_lat] + p[2 * D_lat] + p[3 * D_lat] + p[4 * D_lat];
}

__global__ void k_nc_concat2(const float * __restrict__ a, const float * __restrict__ b,
                             float * __restrict__ out, int T, int D) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    out[(int64_t) t * 2 * D + d]     = a[(int64_t) t * D + d];
    out[(int64_t) t * 2 * D + D + d] = b[(int64_t) t * D + d];
}

__global__ void k_nc_copy_slice(const float * __restrict__ src, int src_off, int src_stride,
                                float * __restrict__ dst, int T, int width) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= width) return;
    dst[(int64_t) t * width + d] = src[(int64_t) t * src_stride + src_off + d];
}

__global__ void k_nc_rmsnorm_slice(const float * __restrict__ x,
                                   const float * __restrict__ w,
                                   float * __restrict__ out_slice,
                                   int T, int D, int slice_off, int slice_len, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x; // 0..255
    const float * xr = x + (int64_t) t * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xr[d];
        sq += v * v;
    }
    sq = nc_warp_sum(sq);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        s_w[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    float * dst = out_slice + (int64_t) t * slice_len;
    for (int i = tid; i < slice_len; i += 256) {
        const int d = slice_off + i;
        dst[i] = xr[d] * inv * w[d];
    }
}

__device__ __forceinline__ uint16_t nc_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__global__ void k_nc_p2p_ar_bf16(float * __restrict__ local_buf,
                                 uint16_t * __restrict__ peer_recv,
                                 const uint16_t * __restrict__ local_recv,
                                 uint32_t * __restrict__ peer_sig,
                                 uint32_t * __restrict__ local_sig,
                                 int count, int slot, const uint32_t * __restrict__ d_epoch_ptr) {
    const uint32_t epoch = *d_epoch_ptr;
    const int tid = (int) threadIdx.x;
    const int bid = (int) blockIdx.x;
    const int nb  = (int) gridDim.x;
    const int n4  = count >> 2;
    const int i0  = (int) (((int64_t) n4 * bid) / nb);
    const int i1  = (int) (((int64_t) n4 * (bid + 1)) / nb);
    const float4 * src4 = (const float4 *) local_buf;
    uint2 *        dst4 = (uint2 *) peer_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        const float4 v = src4[i];
        const uint32_t b0 = (uint32_t) nc_f32_to_bf16_rne(v.x) | ((uint32_t) nc_f32_to_bf16_rne(v.y) << 16);
        const uint32_t b1 = (uint32_t) nc_f32_to_bf16_rne(v.z) | ((uint32_t) nc_f32_to_bf16_rne(v.w) << 16);
        dst4[i] = make_uint2(b0, b1);
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            peer_recv[i] = nc_f32_to_bf16_rne(local_buf[i]);
        }
    }
    __syncthreads();
    const int sig_idx = slot * 16 + bid;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer_sig[sig_idx], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_sig[sig_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    __syncthreads();
    float4 *      loc4 = (float4 *) local_buf;
    const uint2 * rcv4 = (const uint2 *) local_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        const float4 v = loc4[i];
        const uint2  p = rcv4[i];
        float4 out;
        out.x = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.x)) + nc_bf16_to_f32((uint16_t) (p.x & 0xFFFFu));
        out.y = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.y)) + nc_bf16_to_f32((uint16_t) (p.x >> 16));
        out.z = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.z)) + nc_bf16_to_f32((uint16_t) (p.y & 0xFFFFu));
        out.w = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.w)) + nc_bf16_to_f32((uint16_t) (p.y >> 16));
        loc4[i] = out;
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            local_buf[i] = nc_bf16_to_f32(nc_f32_to_bf16_rne(local_buf[i])) + nc_bf16_to_f32(local_recv[i]);
        }
    }
}

__global__ void k_nc_p2p_ar_f32(float * __restrict__ local_buf,
                                float * __restrict__ peer_recv,
                                const float * __restrict__ local_recv,
                                uint32_t * __restrict__ peer_sig,
                                uint32_t * __restrict__ local_sig,
                                int count, int slot, const uint32_t * __restrict__ d_epoch_ptr) {
    const uint32_t epoch = *d_epoch_ptr;
    const int tid = (int) threadIdx.x;
    const int bid = (int) blockIdx.x;
    const int nb  = (int) gridDim.x;
    const int n4  = count >> 2;
    const int i0  = (int) (((int64_t) n4 * bid) / nb);
    const int i1  = (int) (((int64_t) n4 * (bid + 1)) / nb);
    const float4 * src4 = (const float4 *) local_buf;
    float4 *       dst4 = (float4 *) peer_recv;
    for (int i = i0 + tid; i < i1; i += 512) dst4[i] = src4[i];
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) peer_recv[i] = local_buf[i];
    }
    __syncthreads();
    const int sig_idx = slot * 16 + bid;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer_sig[sig_idx], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_sig[sig_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    __syncthreads();
    float4 *       loc4 = (float4 *) local_buf;
    const float4 * rcv4 = (const float4 *) local_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        const float4 a = loc4[i];
        const float4 b = rcv4[i];
        loc4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) local_buf[i] += local_recv[i];
    }
}

// Fused P2P BF16 AllReduce + 3-stream Wide Residual write (0 global round-trip of d_sub_out!)
__global__ void k_nc_p2p_ar_bf16_wide_write(const float * __restrict__ local_buf,
                                            uint16_t * __restrict__ peer_recv,
                                            const uint16_t * __restrict__ local_recv,
                                            uint32_t * __restrict__ peer_sig,
                                            uint32_t * __restrict__ local_sig,
                                            float * __restrict__ H,
                                            const float * __restrict__ write_logit,
                                            const float * __restrict__ ret_logit,
                                            float max_forget, int T, int D, int n_streams,
                                            int slot, uint32_t epoch_val, const uint32_t * __restrict__ d_epoch_ptr) {
    const uint32_t epoch = d_epoch_ptr ? *d_epoch_ptr : epoch_val;
    const int count = T * D;
    const int tid = (int) threadIdx.x;
    const int bid = (int) blockIdx.x;
    const int nb  = (int) gridDim.x;
    const int n4  = count >> 2;
    const int i0  = (int) (((int64_t) n4 * bid) / nb);
    const int i1  = (int) (((int64_t) n4 * (bid + 1)) / nb);
    const float4 * src4 = (const float4 *) local_buf;
    uint2 *        dst4 = (uint2 *) peer_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        const float4 v = src4[i];
        const uint32_t b0 = (uint32_t) nc_f32_to_bf16_rne(v.x) | ((uint32_t) nc_f32_to_bf16_rne(v.y) << 16);
        const uint32_t b1 = (uint32_t) nc_f32_to_bf16_rne(v.z) | ((uint32_t) nc_f32_to_bf16_rne(v.w) << 16);
        dst4[i] = make_uint2(b0, b1);
    }
    __syncthreads();
    const int sig_idx = slot * 16 + bid;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer_sig[sig_idx], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_sig[sig_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    __syncthreads();

    // Load 3 stream scales once into registers
    float ws[4], rs[4];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        ws[s] = 2.0f * nc_sigmoid(write_logit[s]);
        rs[s] = 1.0f - max_forget * nc_sigmoid(-ret_logit[s]);
    }
    const int D4 = D >> 2;
    const uint2 * rcv4 = (const uint2 *) local_recv;
    float4 *      H4   = (float4 *) H;
    for (int i = i0 + tid; i < i1; i += 512) {
        const float4 v = src4[i];
        const uint2  p = rcv4[i];
        const float u0 = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.x)) + nc_bf16_to_f32((uint16_t) (p.x & 0xFFFFu));
        const float u1 = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.y)) + nc_bf16_to_f32((uint16_t) (p.x >> 16));
        const float u2 = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.z)) + nc_bf16_to_f32((uint16_t) (p.y & 0xFFFFu));
        const float u3 = nc_bf16_to_f32(nc_f32_to_bf16_rne(v.w)) + nc_bf16_to_f32((uint16_t) (p.y >> 16));
        const int t  = i / D4;
        const int d4 = i - t * D4;
        const int64_t h_base = (int64_t) t * n_streams * D4 + d4;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            float4 hv = H4[h_base + (int64_t) s * D4];
            hv.x = hv.x * rs[s] + u0 * ws[s];
            hv.y = hv.y * rs[s] + u1 * ws[s];
            hv.z = hv.z * rs[s] + u2 * ws[s];
            hv.w = hv.w * rs[s] + u3 * ws[s];
            H4[h_base + (int64_t) s * D4] = hv;
        }
    }
}

// Fused P2P F32 AllReduce + full-D RMSNorm + rank slice write (Grid = T blocks, T <= 16, Block = 256, D = 768!)
__global__ void k_nc_p2p_ar_f32_rmsnorm_slice(const float * __restrict__ local_buf,
                                              float * __restrict__ peer_recv,
                                              const float * __restrict__ local_recv,
                                              uint32_t * __restrict__ peer_sig,
                                              uint32_t * __restrict__ local_sig,
                                              const float * __restrict__ norm_w,
                                              float * __restrict__ out_slice,
                                              int D, int slice_off, int slice_len, float eps,
                                              int slot, uint32_t epoch_val, const uint32_t * __restrict__ d_epoch_ptr) {
    const uint32_t epoch = d_epoch_ptr ? *d_epoch_ptr : epoch_val;
    const int t   = (int) blockIdx.x; // 0..T-1 (T <= 16)
    const int tid = (int) threadIdx.x; // 0..255
    const int D4  = D >> 2;
    const float4 * src4 = (const float4 *) (local_buf  + (int64_t) t * D);
    float4 *       dst4 = (float4 *)       (peer_recv  + (int64_t) t * D);
    for (int i = tid; i < D4; i += 256) dst4[i] = src4[i];
    __syncthreads();
    const int sig_idx = slot * 16 + t;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer_sig[sig_idx], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_sig[sig_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    __syncthreads();

    __shared__ float s_x[1024]; // supports D <= 1024 (D=768)
    __shared__ float s_w[8];
    const float * loc_t = local_buf  + (int64_t) t * D;
    const float * rcv_t = local_recv + (int64_t) t * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = loc_t[d] + rcv_t[d];
        s_x[d] = v;
        sq += v * v;
    }
    sq = nc_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        s_w[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    float * out_t = out_slice + (int64_t) t * slice_len;
    for (int i = tid; i < slice_len; i += 256) {
        const int d = slice_off + i;
        out_t[i] = s_x[d] * inv * norm_w[d];
    }
}

// DFlash2 post-block wide-residual readout tap -> dst_feats[(t * n_slots + slot) * D + d]
__global__ void k_nc_wide_read_tap(const float * __restrict__ H,
                                   const float * __restrict__ rl_opt,
                                   const float * __restrict__ nw_opt,
                                   float * __restrict__ dst_feats,
                                   int T, int D, int n_streams, int slot, int n_slots, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x; // 0..255
    const float * Ht = H + (int64_t) t * n_streams * D;
    float * dst = dst_feats + ((int64_t) t * n_slots + slot) * D;

    float ws[4];
    if (rl_opt) {
        for (int s = 0; s < n_streams; ++s) ws[s] = nc_sigmoid(rl_opt[s]);
    } else {
        const float inv_s = 1.0f / (float) n_streams;
        for (int s = 0; s < n_streams; ++s) ws[s] = inv_s;
    }

    if (!nw_opt) {
        for (int d = tid; d < D; d += 256) {
            float v = 0.0f;
            for (int s = 0; s < n_streams; ++s) v += ws[s] * Ht[(int64_t) s * D + d];
            dst[d] = v;
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = 0.0f;
        for (int s = 0; s < n_streams; ++s) v += ws[s] * Ht[(int64_t) s * D + d];
        dst[d] = v;
        sq += v * v;
    }
    sq = nc_warp_sum(sq);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        s_w[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        dst[d] = dst[d] * inv * nw_opt[d];
    }
}

// DFlash2 No-RoPE layer KV store: exact per-head RMSNorm(k, k_norm_w) + FP16 store to [n_head_kv, kv_cap, head_dim]!
__global__ void k_nc_df2_kv_store_norope(const float * __restrict__ k_in,
                                         const float * __restrict__ v_in,
                                         const float * __restrict__ k_norm_w,
                                         uint16_t * __restrict__ k_cache,
                                         uint16_t * __restrict__ v_cache,
                                         int T, int pos_start, const int32_t * __restrict__ d_pos_ptr,
                                         int n_head_kv, int head_dim, int kv_cap, float eps, int kv_ring) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = (int) threadIdx.x; // 0..head_dim-1 (head_dim = 128)
    if (h >= n_head_kv || t >= T || d >= head_dim) return;
    const int p0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    const int pos = p0 + t;
    if (pos < 0 || (!kv_ring && pos >= kv_cap)) return;
    const int slot = kv_ring ? (pos % kv_cap) : pos;

    const float * kr = k_in + ((int64_t) t * n_head_kv + h) * head_dim;
    const float * vr = v_in + ((int64_t) t * n_head_kv + h) * head_dim;
    float kv = kr[d];
    if (k_norm_w) {
        float sq = nc_warp_sum(kv * kv);
        __shared__ float s_w[4];
        if ((d & 31) == 0) s_w[d >> 5] = sq;
        __syncthreads();
        const int nw = (head_dim + 31) >> 5;
        float tot = 0.0f;
        for (int i = 0; i < nw; ++i) tot += s_w[i];
        kv = kv * rsqrtf(tot / (float) head_dim + eps) * k_norm_w[d];
    }
    const size_t dst_off = ((size_t) h * (size_t) kv_cap + (size_t) slot) * (size_t) head_dim + (size_t) d;
    k_cache[dst_off] = nc_f32_to_f16(kv);
    v_cache[dst_off] = nc_f32_to_f16(vr[d]);
}

} // namespace

// =============================================================================
// Host Launch Wrappers
// =============================================================================

void launch_nc_wide_init(const float * emb, float * H, int T, int D, int n_streams, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_wide_init, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       emb, H, T, D, n_streams);
}

void launch_nc_wide_read_rmsnorm(const float * H, const float * read_logit, const float * norm_w,
                                 float * out_normed, int T, int D, int n_streams, float eps,
                                 hipStream_t stream, float * out_raw_opt) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_wide_read_rmsnorm, dim3((uint32_t) T), dim3(256), 0, stream,
                       H, read_logit, norm_w, out_normed, out_raw_opt, T, D, n_streams, eps);
}

void launch_nc_wide_read2_rmsnorm(const float * H,
                                  const float * rl0, const float * nw0, float * out0,
                                  const float * rl1, const float * nw1, float * out1,
                                  int T, int D, int n_streams, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_wide_read2_rmsnorm, dim3((uint32_t) T), dim3(256), 0, stream,
                       H, rl0, nw0, out0, rl1, nw1, out1, T, D, n_streams, eps);
}

void launch_nc_wide_write(float * H, const float * update, const float * extra_update_opt,
                          const float * write_logit, const float * ret_logit,
                          float max_forget, int T, int D, int n_streams, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_wide_write, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       H, update, extra_update_opt, write_logit, ret_logit, max_forget, T, D, n_streams);
}

void launch_nc_add_rmsnorm(float * residual, const float * delta, const float * norm_w,
                           float * out_normed, int T, int D, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_add_rmsnorm, dim3((uint32_t) T), dim3(256), 0, stream,
                       residual, delta, norm_w, out_normed, T, D, eps);
}

void launch_nc_clamped_relu2(const float * x, float * out, int64_t n_elems, float clamp_scale, hipStream_t stream) {
    if (n_elems <= 0) return;
    hipLaunchKernelGGL(k_nc_clamped_relu2, dim3((uint32_t) ((n_elems + 255) / 256)), dim3(256), 0, stream,
                       x, out, n_elems, clamp_scale);
}

void launch_nc_gdp_conv1d_silu(const float * qkvg_in, int qkvg_stride,
                               const float * conv_w, float * conv_state,
                               float * conv_out, int T, int conv_dim,
                               hipStream_t stream, float * conv_snap) {
    if (T <= 0 || conv_dim <= 0) return;
    hipLaunchKernelGGL(k_nc_gdp_conv1d_silu, dim3((uint32_t) ((conv_dim + 255) / 256)), dim3(256), 0, stream,
                       qkvg_in, qkvg_stride, conv_w, conv_state, conv_out, T, conv_dim, conv_snap);
}

void launch_nc_gdp_recurrence(const float * conv_out, const float * decay_beta,
                              const float * a_log, const float * dt_bias,
                              float * ssm_state, float * o_out,
                              int T, int n_heads_loc, int conv_dim,
                              hipStream_t stream, float * state_snap) {
    if (T <= 0 || n_heads_loc <= 0) return;
    hipLaunchKernelGGL(k_nc_gdp_recurrence, dim3(16u, (uint32_t) n_heads_loc), dim3(32u, 4u), 0, stream,
                       conv_out, decay_beta, a_log, dt_bias, ssm_state, o_out, T, n_heads_loc, conv_dim, state_snap);
}

void launch_nc_rmsnorm_gated_mamba2(const float * o_in, const float * qkvg_in, int gate_offset, int qkvg_stride,
                                    const float * o_norm_w, float * out,
                                    int T, int n_heads_loc, int v_hd, float eps, hipStream_t stream) {
    if (T <= 0 || n_heads_loc <= 0) return;
    hipLaunchKernelGGL(k_nc_rmsnorm_gated_mamba2, dim3((uint32_t) n_heads_loc, (uint32_t) T), dim3((uint32_t) v_hd), 0, stream,
                       o_in, qkvg_in, gate_offset, qkvg_stride, o_norm_w, out, T, n_heads_loc, v_hd, eps);
}

void launch_nc_layernorm(const float * x, const float * w, const float * b,
                         float * out, int T, int D, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    const uint32_t nthr = (D <= 128) ? 128u : 256u;
    hipLaunchKernelGGL(k_nc_layernorm, dim3((uint32_t) T), dim3(nthr), 0, stream,
                       x, w, b, out, T, D, eps);
}

void launch_nc_mqa_kv_store(const float * qkv_in, int k_off, int v_off, int qkv_stride,
                            uint16_t * kv_k_f16, uint16_t * kv_v_f16,
                            int pos_start, int T, int head_dim, int max_seq, hipStream_t stream,
                            const int32_t * d_pos_ptr) {
    if (T <= 0 || head_dim <= 0) return;
    hipLaunchKernelGGL(k_nc_mqa_kv_store, dim3((uint32_t) ((head_dim + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       qkv_in, k_off, v_off, qkv_stride, kv_k_f16, kv_v_f16, pos_start, d_pos_ptr, T, head_dim, max_seq);
}

void launch_nc_idx_k_store(const float * idx_k_f32, uint16_t * idx_k_f16,
                           int pos_start, int T, int idx_dim, int max_seq, hipStream_t stream,
                           const int32_t * d_pos_ptr) {
    if (T <= 0 || idx_dim <= 0) return;
    hipLaunchKernelGGL(k_nc_idx_k_store, dim3((uint32_t) ((idx_dim + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       idx_k_f32, idx_k_f16, pos_start, d_pos_ptr, T, idx_dim, max_seq);
}

void launch_nc_indexer_topk(const float * idx_q, const float * idx_w, const uint16_t * idx_k_cache,
                            float * score_scratch, int32_t * topk_ids,
                            int pos_start, int T, int n_idx_heads, int idx_dim, int topk,
                            hipStream_t stream, int max_seq_stride,
                            const int32_t * d_pos_ptr) {
    if (T <= 0 || (!d_pos_ptr && pos_start + T <= topk)) return;
    const int stride = (max_seq_stride > 0) ? max_seq_stride : (pos_start + T);
    const uint32_t gx = d_pos_ptr ? 256u : (uint32_t) std::min(1024, (pos_start + T + 3) / 4);
    hipLaunchKernelGGL(k_nc_indexer_scores, dim3(gx, (uint32_t) T), dim3(32u, 4u), 0, stream,
                       idx_q, idx_w, idx_k_cache, score_scratch, pos_start, d_pos_ptr, T, n_idx_heads, idx_dim, stride);
    hipLaunchKernelGGL(k_nc_indexer_radix_topk, dim3((uint32_t) T), dim3(256), 0, stream,
                       score_scratch, topk_ids, pos_start, d_pos_ptr, T, topk, stride);
}

void launch_nc_mqa_attn(const float * qkv_in, int qkv_stride,
                        const uint16_t * kv_k_f16, const uint16_t * kv_v_f16,
                        const int32_t * topk_ids_opt, float * out,
                        int pos_start, int T, int n_head_loc, int head_dim, int topk,
                        float scale, hipStream_t stream, const int32_t * d_pos_ptr) {
    if (T <= 0 || n_head_loc <= 0) return;
    hipLaunchKernelGGL(k_nc_mqa_attn, dim3((uint32_t) n_head_loc, (uint32_t) T), dim3(32u, 8u), 0, stream,
                       qkv_in, qkv_stride, kv_k_f16, kv_v_f16, topk_ids_opt, out,
                       pos_start, d_pos_ptr, T, n_head_loc, head_dim, topk, scale);
}

void launch_nc_router_sigmoid_bias_topk(const float * logits, const float * biases,
                                        int32_t * topk_ids, float * topk_weights,
                                        int T, int n_experts, int topk, float routed_scale,
                                        hipStream_t stream) {
    if (T <= 0 || n_experts <= 0) return;
    hipLaunchKernelGGL(k_nc_router_sigmoid_bias_topk, dim3((uint32_t) T), dim3(256), 0, stream,
                       logits, biases, topk_ids, topk_weights, T, n_experts, topk, routed_scale);
}

// Fast F32 -> Q8_0 activation quantizer matching KernelContext::q8_x_qs / q8_x_d layout (1 block per 32 elems).
__global__ void k_nc_quantize_f32_to_q8(const float * __restrict__ x,
                                        int32_t * __restrict__ qs,
                                        float * __restrict__ d_out,
                                        int64_t n_blocks32) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (int64_t) threadIdx.y;
    if (b >= n_blocks32) return;
    const int lane = (int) threadIdx.x; // 0..31
    const float v = x[b * 32 + lane];
    const float amax = nc_warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    const uint32_t qb = (uint32_t) (uint8_t) (int8_t) q;
    const uint32_t p0 = qb;
    const uint32_t p1 = __shfl_down(qb, 1, WAVE);
    const uint32_t p2 = __shfl_down(qb, 2, WAVE);
    const uint32_t p3 = __shfl_down(qb, 3, WAVE);
    if ((lane & 3) == 0) {
        qs[b * 8 + (lane >> 2)] = (int32_t) (p0 | (p1 << 8) | (p2 << 16) | (p3 << 24));
    }
    if (lane == 0) d_out[b] = d;
}

bool launch_nc_moe_mxfp4_gpu(KernelContext & kctx,
                             const DeviceTensor & W1_exps,
                             const DeviceTensor & W2_exps,
                             const float * lat_in_f32,
                             const int32_t * topk_ids,
                             const float * topk_weights,
                             float * lat_out_f32,
                             int T, int D_lat, int FF_loc, int topk, float clamp_scale,
                             hipStream_t stream, bool reuse_q8,
                             float * split_scratch_opt) {
    auto qmode_of = [](TensorType t) -> int {
        if (t == TensorType::MXFP4)        return 0;
        if (t == TensorType::Q2_0_ROCME8)  return 1;
        if (t == TensorType::Q4_16_UNIQ)   return 2;
        if (t == TensorType::Q2_T_ROCMFPX) return 3;
        if (t == TensorType::Q3_T_ROCMFPX) return 4;
        return -1;
    };
    const int qm1 = qmode_of(W1_exps.type);
    const int qm2 = qmode_of(W2_exps.type);
    if (T <= 0 || qm1 < 0 || qm2 < 0) return false;
    if ((D_lat % 32) != 0 || (FF_loc % 32) != 0) return false;
    if ((qm1 >= 3 && (D_lat % 256) != 0) || (qm2 >= 3 && (FF_loc % 256) != 0)) return false;
    if ((size_t) T * (size_t) D_lat > kctx.q8_act_elems || !kctx.moe_inter_gate || !kctx.moe_inter_up) return false;
    const size_t w1_exp_b = (size_t) FF_loc * row_nbytes(W1_exps.type, D_lat);
    const size_t w2_exp_b = (size_t) D_lat  * row_nbytes(W2_exps.type, FF_loc);
    const int64_t n_in_blks = (int64_t) T * (int64_t) (D_lat / 32);
    if (!reuse_q8) {
        hipLaunchKernelGGL(k_nc_quantize_f32_to_q8, dim3((uint32_t) ((n_in_blks + 7) / 8)), dim3(32u, 8u), 0, stream,
                           lat_in_f32, kctx.q8_x_qs, kctx.q8_x_d, n_in_blks);
    }
    int32_t * h_qs = reinterpret_cast<int32_t *>(kctx.moe_inter_gate);
    float *   h_d  = kctx.moe_inter_up;
    const bool sw1 = (W1_exps.layout == WeightLayout::AMD_TILE16_SWIZ);
    const bool sw2 = (W2_exps.layout == WeightLayout::AMD_TILE16_SWIZ);
    const dim3 g1((uint32_t) (FF_loc / 32), (uint32_t) topk, (uint32_t) T);
    if (sw1) {
        switch (qm1) {
            case 1:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<true, 1>), g1, dim3(32u, 8u), 0, stream,
                                   (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                                   h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
                break;
            case 2:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<true, 2>), g1, dim3(32u, 8u), 0, stream,
                                   (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                                   h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
                break;
            case 3:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<true, 3>), g1, dim3(32u, 8u), 0, stream,
                                   (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                                   h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
                break;
            case 4:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<true, 4>), g1, dim3(32u, 8u), 0, stream,
                                   (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                                   h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
                break;
            default:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<true, 0>), g1, dim3(32u, 8u), 0, stream,
                                   (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                                   h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
                break;
        }
    } else {
        if (qm1 != 0) return false;
        hipLaunchKernelGGL((k_nc_moe_mxfp4_w1_relu2_to_q8<false, 0>), g1, dim3(32u, 8u), 0, stream,
                           (const uint8_t *) W1_exps.ptr, W1_exps.expert_scales_dev, kctx.q8_x_qs, kctx.q8_x_d, topk_ids,
                           h_qs, h_d, FF_loc, D_lat, topk, w1_exp_b, clamp_scale);
    }
    if (sw2 && split_scratch_opt && T <= 4 && topk == 10 && !kctx.batch_invariant) {
        const dim3 g2p((uint32_t) ((D_lat + 15) / 16), 5u, (uint32_t) T);
        switch (qm2) {
            case 1:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_part5<true, 1>), g2p, dim3(32u, 4u), 0, stream,
                                   (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                   topk_ids, topk_weights, split_scratch_opt, D_lat, FF_loc, topk, w2_exp_b);
                break;
            case 2:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_part5<true, 2>), g2p, dim3(32u, 4u), 0, stream,
                                   (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                   topk_ids, topk_weights, split_scratch_opt, D_lat, FF_loc, topk, w2_exp_b);
                break;
            case 3:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_part5<true, 3>), g2p, dim3(32u, 4u), 0, stream,
                                   (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                   topk_ids, topk_weights, split_scratch_opt, D_lat, FF_loc, topk, w2_exp_b);
                break;
            case 4:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_part5<true, 4>), g2p, dim3(32u, 4u), 0, stream,
                                   (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                   topk_ids, topk_weights, split_scratch_opt, D_lat, FF_loc, topk, w2_exp_b);
                break;
            default:
                hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_part5<true, 0>), g2p, dim3(32u, 4u), 0, stream,
                                   (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                   topk_ids, topk_weights, split_scratch_opt, D_lat, FF_loc, topk, w2_exp_b);
                break;
        }
        hipLaunchKernelGGL(k_nc_sum5_rows, dim3((uint32_t) ((D_lat + 255) / 256), (uint32_t) T), dim3(256u), 0, stream,
                           split_scratch_opt, lat_out_f32, T, D_lat);
    } else {
        const dim3 g2((uint32_t) ((D_lat + 15) / 16), (uint32_t) T);
        if (sw2) {
            switch (qm2) {
                case 1:
                    hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<true, 1>), g2, dim3(32u, 8u), 0, stream,
                                       (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                       topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
                    break;
                case 2:
                    hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<true, 2>), g2, dim3(32u, 8u), 0, stream,
                                       (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                       topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
                    break;
                case 3:
                    hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<true, 3>), g2, dim3(32u, 8u), 0, stream,
                                       (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                       topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
                    break;
                case 4:
                    hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<true, 4>), g2, dim3(32u, 8u), 0, stream,
                                       (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                       topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
                    break;
                default:
                    hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<true, 0>), g2, dim3(32u, 8u), 0, stream,
                                       (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                                       topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
                    break;
            }
        } else {
            if (qm2 != 0) return false;
            hipLaunchKernelGGL((k_nc_moe_mxfp4_w2_reduce<false, 0>), g2, dim3(32u, 8u), 0, stream,
                               (const uint8_t *) W2_exps.ptr, W2_exps.expert_scales_dev, h_qs, h_d,
                               topk_ids, topk_weights, lat_out_f32, D_lat, FF_loc, topk, w2_exp_b);
        }
    }
    return true;
}

void launch_nc_concat2(const float * a, const float * b, float * out, int T, int D, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_nc_concat2, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       a, b, out, T, D);
}

void launch_nc_copy_slice(const float * src, int src_off, int src_stride, float * dst, int T, int width, hipStream_t stream) {
    if (T <= 0 || width <= 0) return;
    hipLaunchKernelGGL(k_nc_copy_slice, dim3((uint32_t) ((width + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       src, src_off, src_stride, dst, T, width);
}

void launch_nc_rmsnorm_slice(const float * x, const float * w, float * out_slice,
                             int T, int D, int slice_off, int slice_len, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0 || slice_len <= 0) return;
    hipLaunchKernelGGL(k_nc_rmsnorm_slice, dim3((uint32_t) T), dim3(256), 0, stream,
                       x, w, out_slice, T, D, slice_off, slice_len, eps);
}

void launch_nc_p2p_ar_bf16(float * local_buf, uint16_t * peer_recv, const uint16_t * local_recv,
                           uint32_t * peer_sig, uint32_t * local_sig,
                           int count, int slot, const uint32_t * d_epoch_ptr, hipStream_t stream) {
    if (count <= 0) return;
    const uint32_t nb = (uint32_t) ((count <= 8192) ? 1 : ((count <= 65536) ? 4 : 8));
    hipLaunchKernelGGL(k_nc_p2p_ar_bf16, dim3(nb), dim3(512), 0, stream,
                       local_buf, peer_recv, local_recv, peer_sig, local_sig, count, slot, d_epoch_ptr);
}

void launch_nc_p2p_ar_f32(float * local_buf, float * peer_recv, const float * local_recv,
                          uint32_t * peer_sig, uint32_t * local_sig,
                          int count, int slot, const uint32_t * d_epoch_ptr, hipStream_t stream) {
    if (count <= 0) return;
    const uint32_t nb = (uint32_t) ((count <= 8192) ? 1 : ((count <= 65536) ? 4 : 8));
    hipLaunchKernelGGL(k_nc_p2p_ar_f32, dim3(nb), dim3(512), 0, stream,
                       local_buf, peer_recv, local_recv, peer_sig, local_sig, count, slot, d_epoch_ptr);
}

void launch_nc_p2p_ar_bf16_wide_write(const float * local_buf, uint16_t * peer_recv, const uint16_t * local_recv,
                                      uint32_t * peer_sig, uint32_t * local_sig,
                                      float * H, const float * write_logit, const float * ret_logit,
                                      float max_forget, int T, int D, int n_streams,
                                      int slot, uint32_t epoch_val, const uint32_t * d_epoch_ptr, hipStream_t stream) {
    const int count = T * D;
    if (count <= 0) return;
    const uint32_t nb = (uint32_t) ((count <= 8192) ? 1 : ((count <= 65536) ? 4 : 8));
    hipLaunchKernelGGL(k_nc_p2p_ar_bf16_wide_write, dim3(nb), dim3(512), 0, stream,
                       local_buf, peer_recv, local_recv, peer_sig, local_sig,
                       H, write_logit, ret_logit, max_forget, T, D, n_streams, slot, epoch_val, d_epoch_ptr);
}

void launch_nc_p2p_ar_f32_rmsnorm_slice(const float * local_buf, float * peer_recv, const float * local_recv,
                                        uint32_t * peer_sig, uint32_t * local_sig,
                                        const float * norm_w, float * out_slice,
                                        int T, int D, int slice_off, int slice_len, float eps,
                                        int slot, uint32_t epoch_val, const uint32_t * d_epoch_ptr, hipStream_t stream) {
    if (T <= 0 || T > 16 || D <= 0 || D > 1024) return;
    hipLaunchKernelGGL(k_nc_p2p_ar_f32_rmsnorm_slice, dim3((uint32_t) T), dim3(256), 0, stream,
                       local_buf, peer_recv, local_recv, peer_sig, local_sig,
                       norm_w, out_slice, D, slice_off, slice_len, eps, slot, epoch_val, d_epoch_ptr);
}

void launch_nc_wide_read_tap(const float * H, const float * rl_opt, const float * nw_opt,
                             float * dst_feats, int T, int D, int n_streams,
                             int slot, int n_slots, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0 || slot < 0 || slot >= n_slots) return;
    hipLaunchKernelGGL(k_nc_wide_read_tap, dim3((uint32_t) T), dim3(256), 0, stream,
                       H, rl_opt, nw_opt, dst_feats, T, D, n_streams, slot, n_slots, eps);
}

void launch_nc_df2_kv_store_norope(const float * k_in, const float * v_in, const float * k_norm_w,
                                   uint16_t * k_cache, uint16_t * v_cache,
                                   int T, int pos_start, const int32_t * d_pos_ptr,
                                   int n_head_kv, int head_dim, int kv_cap, float eps, bool kv_ring,
                                   hipStream_t stream) {
    if (T <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    hipLaunchKernelGGL(k_nc_df2_kv_store_norope, dim3((uint32_t) n_head_kv, (uint32_t) T), dim3((uint32_t) head_dim), 0, stream,
                       k_in, v_in, k_norm_w, k_cache, v_cache,
                       T, pos_start, d_pos_ptr, n_head_kv, head_dim, kv_cap, eps, kv_ring ? 1 : 0);
}

} // namespace rocmfpx
