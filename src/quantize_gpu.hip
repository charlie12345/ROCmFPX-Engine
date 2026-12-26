#include "rocmfpx/kernels_ggml.hpp"
#include "rocmfpx/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rocmfpx {

namespace {

constexpr int WAVE = 32;

__device__ __forceinline__ float qg_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint16_t qg_f32_to_fp16(float f) {
    __half h = __float2half(f);
    uint16_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

__device__ __forceinline__ float qg_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __constant__ uint64_t c_qg_e8_tbl[256] = ROCME8_TABLE_U64_INIT;

__device__ __forceinline__ float qg_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = (u < 8u);
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    const float f = __uint_as_float(bits);
    return sub ? (f - (1.0f / 128.0f)) : f;
}

__device__ __forceinline__ uint8_t qg_encode_ue4m3(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= qg_ue4m3_to_f32(126u)) return 126u;
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (qg_ue4m3_to_f32((uint8_t) mid) < x) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && fabsf(qg_ue4m3_to_f32((uint8_t) (lo - 1)) - x) < fabsf(qg_ue4m3_to_f32((uint8_t) lo) - x)) {
        return (uint8_t) (lo - 1);
    }
    return (uint8_t) lo;
}

template <int J>
__device__ __forceinline__ uint32_t qg_shfl_xor_u32(uint32_t v) {
    if constexpr (J == 1) {
        return (uint32_t) __builtin_amdgcn_mov_dpp((int) v, 0xB1, 0xF, 0xF, true); // quad_perm:[1,0,3,2] = 1 cycle!
    } else if constexpr (J == 2) {
        return (uint32_t) __builtin_amdgcn_mov_dpp((int) v, 0x4E, 0xF, 0xF, true); // quad_perm:[2,3,0,1] = 1 cycle!
    } else {
        return __shfl_xor(v, J, WAVE);
    }
}

template <int J>
__device__ __forceinline__ float qg_shfl_xor_f32(float v) {
    return __uint_as_float(qg_shfl_xor_u32<J>(__float_as_uint(v)));
}

__device__ __forceinline__ float qg_warp_sum(float v) {
    v += qg_shfl_xor_f32<16>(v);
    v += qg_shfl_xor_f32<8>(v);
    v += qg_shfl_xor_f32<4>(v);
    v += qg_shfl_xor_f32<2>(v);
    v += qg_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ int8_t qg_trellis_i8(uint32_t s14, uint32_t mul_lo, uint32_t mul_hi) {
    const uint32_t u = __umul24(s14, mul_lo) + (__umul24(s14, mul_hi) << 24);
    const uint32_t bs = __builtin_amdgcn_sad_u8(u, 0u, 3u);
    return (int8_t) ((int32_t) (bs >> 2) - 128);
}

template <int K, int J>
__device__ __forceinline__ void qg_bitonic_step_pair(float & ae, uint32_t & ap,
                                                     float & be, uint32_t & bp, int lane) {
    const float    oae = qg_shfl_xor_f32<J>(ae);
    const uint32_t oap = qg_shfl_xor_u32<J>(ap);
    const float    obe = qg_shfl_xor_f32<J>(be);
    const uint32_t obp = qg_shfl_xor_u32<J>(bp);
    const bool dir_a = ((lane & K) == 0);
    const bool hi    = ((lane & J) != 0);
    const bool sw_a  = (dir_a != hi) ? (oae < ae) : (oae > ae);
    const bool sw_b  = (dir_a == hi) ? (obe < be) : (obe > be);
    if (sw_a) { ae = oae; ap = oap; }
    if (sw_b) { be = obe; bp = obp; }
}

__device__ __forceinline__ void qg_warp_bitonic_sort32_pair(float & ae, uint32_t & ap,
                                                            float & be, uint32_t & bp, int lane) {
    qg_bitonic_step_pair<2, 1>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<4, 2>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<4, 1>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<8, 4>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<8, 2>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<8, 1>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<16, 8>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<16, 4>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<16, 2>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<16, 1>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 16>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 8>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 4>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 2>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 1>(ae, ap, be, bp, lane);
}

__device__ __forceinline__ void qg_warp_bitonic_merge32_pair(float & ae, uint32_t & ap,
                                                             float & be, uint32_t & bp, int lane) {
    qg_bitonic_step_pair<32, 16>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 8>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 4>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 2>(ae, ap, be, bp, lane);
    qg_bitonic_step_pair<32, 1>(ae, ap, be, bp, lane);
}

// 1-Warp (32-lane) = 1 Block of 256 weights, B=32 Beam Viterbi with optional Hessian/imatrix weighting!
// - KB == 1: Q1_5_ROCMFPX (1.625 bpw, 13 u32/256, 2D vector trellis: 128 pairs x 3-bit sym, top-4/lane -> exact top-32/128!)
// - KB == 2: Q2_T_ROCMFPX (2.125 bpw, 17 u32/256, 1D scalar trellis: 256 steps x 2-bit sym, top-2/lane -> exact top-32/64!)
// - KB == 3: Q3_T_ROCMFPX (3.125 bpw, 25 u32/256, 1D scalar trellis: 256 steps x 3-bit sym, top-4/lane -> exact top-32/128!)
// 100% pure-register DPP + Batcher bitonic selection, ZERO inner barriers, 0 B private register spills!
template <uint32_t KB, bool SRC_IS_BF16>
__global__ void k_gpu_viterbi_trellis(const void * __restrict__ src_weights,
                                      uint32_t * __restrict__ dst_words,
                                      const float * __restrict__ d_im,
                                      int64_t n_blocks_total,
                                      int64_t nb_k,
                                      int64_t row_base,
                                      int64_t imp_plane_rows) {
    const int64_t blk_id = (int64_t) blockIdx.x;
    if (blk_id >= n_blocks_total) return;

    constexpr uint32_t NW       = (KB == 1u) ? 13u : (1u + 8u * KB);
    constexpr int      N_STEPS  = (KB == 1u) ? 128 : 256;
    constexpr uint32_t SHIFT_B  = (KB == 1u) ? 3u  : KB;
    constexpr uint32_t SHIFT_IN = 14u - SHIFT_B; // 11 for KB=1/3, 12 for KB=2
    constexpr uint32_t PRE_STEP = (SHIFT_B == 3u) ? 64u : 128u;
    constexpr float    ALPHA    = (KB == 1u) ? 1.00f : ((KB == 2u) ? 1.12f : 1.15f);

    const int lane = (int) threadIdx.x; // 0..31

    __shared__ uint16_t s_x16[SRC_IS_BF16 ? 256 : 1];
    __shared__ float    s_x32[SRC_IS_BF16 ? 1 : 256];
    __shared__ float    s_im[256];
    __shared__ uint8_t  s_bt[N_STEPS][32];
    __shared__ uint16_t s_init_pre[32];
    __shared__ uint8_t  s_syms[N_STEPS];

    auto load_x = [&](int idx) -> float {
        if constexpr (SRC_IS_BF16) return qg_bf16_to_f32(s_x16[idx]);
        else                       return s_x32[idx];
    };

    // 1. Load optional per-column (or per-expert) imatrix weights -> s_im[256] (normalized mean ~ 1, [0.10 .. 16.0])
    if (d_im) {
        const int64_t row_loc  = blk_id / nb_k;
        const int64_t bk       = blk_id - row_loc * nb_k;
        const int64_t plane_id = (imp_plane_rows > 0) ? ((row_base + row_loc) / imp_plane_rows) : 0;
        const float * imp_p    = d_im + (plane_id * nb_k + bk) * 256;
        float im_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            const float v = fmaxf(0.0f, imp_p[idx]);
            s_im[idx] = v;
            im_sum += v;
        }
        im_sum = qg_warp_sum(im_sum);
        const float inv_mean = (im_sum > 1e-12f) ? (256.0f / im_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            s_im[idx] = (inv_mean > 0.0f) ? fminf(5.0f, fmaxf(0.20f, sqrtf(s_im[idx] * inv_mean))) : 1.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_im[lane + i * 32] = 1.0f;
    }

    // 2. Load 256 weights -> LDS and compute importance-weighted block RMS
    float ss = 0.0f, sw = 0.0f;
    if constexpr (SRC_IS_BF16) {
        const uint16_t * sp = (const uint16_t *) src_weights + blk_id * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            const uint16_t bv = sp[idx];
            s_x16[idx] = bv;
            const float v  = qg_bf16_to_f32(bv);
            const float im = s_im[idx];
            ss += im * v * v;
            sw += im;
        }
    } else {
        const float * sp = (const float *) src_weights + blk_id * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            const float v  = sp[idx];
            const float im = s_im[idx];
            s_x32[idx] = v;
            ss += im * v * v;
            sw += im;
        }
    }
    ss = qg_warp_sum(ss);
    sw = qg_warp_sum(sw);
    const float rms = sqrtf(ss / fmaxf(sw, 1e-12f));
    uint16_t dh = qg_f32_to_fp16((rms * ALPHA) * (1.0f / 36.9f));
    float d = qg_fp16_to_f32(dh);

    uint32_t * out_w = dst_words + blk_id * NW;
    if (!(d > 0.0f)) {
        if (lane < (int) NW) out_w[lane] = 0u;
        return;
    }

    const float inv_d = 1.0f / d;
    __syncthreads();

    // 3. Step j = 0: each lane l tests prefix (l * PRE_STEP) across all N_SYM symbols and keeps its best!
    const uint32_t pre0 = (uint32_t) lane * PRE_STEP;
    float    cur_err = 1e30f;
    uint16_t cur_st  = 0u;
    uint8_t  best_s0 = 0u;
    if constexpr (KB == 1u) {
        const float t0  = load_x(0) * inv_d;
        const float t1  = load_x(1) * inv_d;
        const float im0 = s_im[0];
        const float im1 = s_im[1];
#pragma unroll
        for (uint32_t sym = 0; sym < 8u; ++sym) {
            const uint32_t st = pre0 | (sym << 11);
            const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
            const float e1 = t1 - (float) qg_trellis_i8(st, TRELLIS_MUL2_LO, TRELLIS_MUL2_HI);
            const float e  = im0 * e0 * e0 + im1 * e1 * e1;
            if (e < cur_err) { cur_err = e; cur_st = (uint16_t) st; best_s0 = (uint8_t) sym; }
        }
    } else if constexpr (KB == 3u) {
        const float t0  = load_x(0) * inv_d;
        const float im0 = s_im[0];
#pragma unroll
        for (uint32_t sym = 0; sym < 8u; ++sym) {
            const uint32_t st = pre0 | (sym << 11);
            const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
            const float e  = im0 * e0 * e0;
            if (e < cur_err) { cur_err = e; cur_st = (uint16_t) st; best_s0 = (uint8_t) sym; }
        }
    } else {
        const float t0  = load_x(0) * inv_d;
        const float im0 = s_im[0];
#pragma unroll
        for (uint32_t sym = 0; sym < 4u; ++sym) {
            const uint32_t st = pre0 | (sym << 12);
            const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
            const float e  = im0 * e0 * e0;
            if (e < cur_err) { cur_err = e; cur_st = (uint16_t) st; best_s0 = (uint8_t) sym; }
        }
    }
    s_init_pre[lane] = (uint16_t) pre0;
    s_bt[0][lane]    = best_s0;

    // 4. Steps j = 1 .. N_STEPS-1 (ZERO workgroup barriers inside this loop!)
    const uint32_t p_bits_hi = ((uint32_t) ((lane << 3) & 0xF8)) << 16;
    for (int j = 1; j < N_STEPS; ++j) {
        const uint32_t sh = (uint32_t) cur_st >> SHIFT_B;

        if constexpr (KB == 1u) {
            const float t0  = load_x(2 * j)     * inv_d;
            const float t1  = load_x(2 * j + 1) * inv_d;
            const float im0 = s_im[2 * j];
            const float im1 = s_im[2 * j + 1];
            float    b1_e = 1e30f, b2_e = 1e30f, b3_e = 1e30f, b4_e = 1e30f;
            uint32_t b1_p = 0u,    b2_p = 0u,    b3_p = 0u,    b4_p = 0u;
#pragma unroll
            for (uint32_t sym = 0; sym < 8u; ++sym) {
                const uint32_t st = sh | (sym << 11);
                const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
                const float e1 = t1 - (float) qg_trellis_i8(st, TRELLIS_MUL2_LO, TRELLIS_MUL2_HI);
                const float e  = cur_err + im0 * e0 * e0 + im1 * e1 * e1;
                const uint32_t p = st | p_bits_hi | (sym << 16);
                if (e < b1_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = b2_e; b3_p = b2_p;
                    b2_e = b1_e; b2_p = b1_p;
                    b1_e = e;    b1_p = p;
                } else if (e < b2_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = b2_e; b3_p = b2_p;
                    b2_e = e;    b2_p = p;
                } else if (e < b3_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = e;    b3_p = p;
                } else if (e < b4_e) {
                    b4_e = e;    b4_p = p;
                }
            }
            qg_warp_bitonic_sort32_pair(b1_e, b1_p, b2_e, b2_p, lane);
            if (b2_e < b1_e) { b1_e = b2_e; b1_p = b2_p; }
            qg_warp_bitonic_sort32_pair(b3_e, b3_p, b4_e, b4_p, lane);
            if (b4_e < b3_e) { b3_e = b4_e; b3_p = b4_p; }
            qg_warp_bitonic_merge32_pair(b1_e, b1_p, b3_e, b3_p, lane);
            if (b3_e < b1_e) { b1_e = b3_e; b1_p = b3_p; }

            cur_err       = b1_e;
            cur_st        = (uint16_t) (b1_p & 0xFFFFu);
            s_bt[j][lane] = (uint8_t) ((b1_p >> 16) & 0xFFu);
        } else if constexpr (KB == 3u) {
            const float t0  = load_x(j) * inv_d;
            const float im0 = s_im[j];
            float    b1_e = 1e30f, b2_e = 1e30f, b3_e = 1e30f, b4_e = 1e30f;
            uint32_t b1_p = 0u,    b2_p = 0u,    b3_p = 0u,    b4_p = 0u;
#pragma unroll
            for (uint32_t sym = 0; sym < 8u; ++sym) {
                const uint32_t st = sh | (sym << 11);
                const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
                const float e  = cur_err + im0 * e0 * e0;
                const uint32_t p = st | p_bits_hi | (sym << 16);
                if (e < b1_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = b2_e; b3_p = b2_p;
                    b2_e = b1_e; b2_p = b1_p;
                    b1_e = e;    b1_p = p;
                } else if (e < b2_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = b2_e; b3_p = b2_p;
                    b2_e = e;    b2_p = p;
                } else if (e < b3_e) {
                    b4_e = b3_e; b4_p = b3_p;
                    b3_e = e;    b3_p = p;
                } else if (e < b4_e) {
                    b4_e = e;    b4_p = p;
                }
            }
            qg_warp_bitonic_sort32_pair(b1_e, b1_p, b2_e, b2_p, lane);
            if (b2_e < b1_e) { b1_e = b2_e; b1_p = b2_p; }
            qg_warp_bitonic_sort32_pair(b3_e, b3_p, b4_e, b4_p, lane);
            if (b4_e < b3_e) { b3_e = b4_e; b3_p = b4_p; }
            qg_warp_bitonic_merge32_pair(b1_e, b1_p, b3_e, b3_p, lane);
            if (b3_e < b1_e) { b1_e = b3_e; b1_p = b3_p; }

            cur_err       = b1_e;
            cur_st        = (uint16_t) (b1_p & 0xFFFFu);
            s_bt[j][lane] = (uint8_t) ((b1_p >> 16) & 0xFFu);
        } else {
            const float t0  = load_x(j) * inv_d;
            const float im0 = s_im[j];
            float    b1_e = 1e30f, b2_e = 1e30f;
            uint32_t b1_p = 0u,    b2_p = 0u;
#pragma unroll
            for (uint32_t sym = 0; sym < 4u; ++sym) {
                const uint32_t st = sh | (sym << 12);
                const float e0 = t0 - (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
                const float e  = cur_err + im0 * e0 * e0;
                const uint32_t p = st | p_bits_hi | (sym << 16);
                if (e < b1_e) {
                    b2_e = b1_e; b2_p = b1_p;
                    b1_e = e;    b1_p = p;
                } else if (e < b2_e) {
                    b2_e = e;    b2_p = p;
                }
            }
            qg_warp_bitonic_sort32_pair(b1_e, b1_p, b2_e, b2_p, lane);
            if (b2_e < b1_e) { b1_e = b2_e; b1_p = b2_p; }

            cur_err       = b1_e;
            cur_st        = (uint16_t) (b1_p & 0xFFFFu);
            s_bt[j][lane] = (uint8_t) ((b1_p >> 16) & 0xFFu);
        }
    }

    // 5. Find minimum-error beam slot across the 32 lanes via 5 register shuffles!
    float best_e = cur_err;
    uint32_t best_l = (uint32_t) lane;
    {
        float oe; uint32_t ol;
        oe = qg_shfl_xor_f32<16>(best_e); ol = qg_shfl_xor_u32<16>(best_l); if (oe < best_e || (oe == best_e && ol < best_l)) { best_e = oe; best_l = ol; }
        oe = qg_shfl_xor_f32<8>(best_e);  ol = qg_shfl_xor_u32<8>(best_l);  if (oe < best_e || (oe == best_e && ol < best_l)) { best_e = oe; best_l = ol; }
        oe = qg_shfl_xor_f32<4>(best_e);  ol = qg_shfl_xor_u32<4>(best_l);  if (oe < best_e || (oe == best_e && ol < best_l)) { best_e = oe; best_l = ol; }
        oe = qg_shfl_xor_f32<2>(best_e);  ol = qg_shfl_xor_u32<2>(best_l);  if (oe < best_e || (oe == best_e && ol < best_l)) { best_e = oe; best_l = ol; }
        oe = qg_shfl_xor_f32<1>(best_e);  ol = qg_shfl_xor_u32<1>(best_l);  if (oe < best_e || (oe == best_e && ol < best_l)) { best_e = oe; best_l = ol; }
    }
    __syncthreads();

    // 6. Backtrack minimum-error path + importance-weighted closed-form optimal FP16 scale + bitstream pack!
    if (lane == 0) {
        int idx = (int) best_l;
        for (int j = N_STEPS - 1; j >= 1; --j) {
            const uint8_t ps = s_bt[j][idx];
            s_syms[j] = ps & 7u;
            idx       = (int) (ps >> 3);
        }
        s_syms[0] = s_bt[0][idx] & 7u;
        const uint16_t best_init_pre = s_init_pre[idx];

        float num = 0.0f, den = 0.0f;
        uint32_t st = best_init_pre;
        for (int j = 0; j < N_STEPS; ++j) {
            st = (j == 0) ? ((uint32_t) best_init_pre | ((uint32_t) s_syms[0] << SHIFT_IN))
                          : ((st >> SHIFT_B) | ((uint32_t) s_syms[j] << SHIFT_IN));
            if constexpr (KB == 1u) {
                const float q0 = (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
                const float q1 = (float) qg_trellis_i8(st, TRELLIS_MUL2_LO, TRELLIS_MUL2_HI);
                const float w0 = s_im[2 * j];
                const float w1 = s_im[2 * j + 1];
                num += w0 * load_x(2 * j) * q0 + w1 * load_x(2 * j + 1) * q1;
                den += w0 * q0 * q0 + w1 * q1 * q1;
            } else {
                const float q0 = (float) qg_trellis_i8(st, TRELLIS_MUL_LO, TRELLIS_MUL_HI);
                const float w0 = s_im[j];
                num += w0 * load_x(j) * q0;
                den += w0 * q0 * q0;
            }
        }
        if (den > 1e-12f && num > 0.0f) {
            const uint16_t new_dh = qg_f32_to_fp16(num / den);
            if (qg_fp16_to_f32(new_dh) > 0.0f) dh = new_dh;
        }

        const uint32_t pre_mask = (1u << SHIFT_IN) - 1u;
        const uint32_t pre_sh   = (SHIFT_B == 3u) ? 21u : 20u;
        out_w[0] = (uint32_t) dh | (((uint32_t) best_init_pre & pre_mask) << pre_sh);
        for (uint32_t w = 1u; w < NW; ++w) out_w[w] = 0u;
        for (uint32_t j = 0; j < (uint32_t) N_STEPS; ++j) {
            const uint32_t bp = 32u + j * SHIFT_B;
            const uint32_t wi = bp >> 5;
            const uint32_t sh = bp & 31u;
            const uint32_t sv = (uint32_t) s_syms[j];
            out_w[wi] |= (sv << sh);
            if (sh + SHIFT_B > 32u && wi + 1u < NW) {
                out_w[wi + 1u] |= (sv >> (32u - sh));
            }
        }
    }
}

__global__ void k_qg_q8_0_to_bf16(const uint8_t * __restrict__ src,
                                  uint16_t * __restrict__ dst_bf16,
                                  int64_t n_blocks32) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (int64_t) threadIdx.y;
    if (b >= n_blocks32) return;
    const int lane = (int) threadIdx.x; // 0..31
    const uint8_t * blk = src + (size_t) b * 34u;
    const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = qg_fp16_to_f32(dh);
    const float v = d * (float) (int8_t) blk[2 + lane];
    const uint32_t u = __float_as_uint(v);
    dst_bf16[(size_t) b * 32u + (size_t) lane] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__global__ void k_gpu_preswizzle_trellis(const uint32_t * __restrict__ src,
                                         uint32_t * __restrict__ dst,
                                         int64_t n_rows, int64_t n_blocks_k, uint32_t n_words) {
    const int64_t tile = (int64_t) blockIdx.y;
    const int64_t bk   = (int64_t) blockIdx.x;
    const int r = (int) threadIdx.x; // 0..15
    const int64_t rr = tile * 16 + r;
    const size_t row_words = (size_t) n_blocks_k * n_words;
    uint32_t * db = dst + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * n_words * 16u;
    for (uint32_t w = (uint32_t) threadIdx.y; w < n_words; w += (uint32_t) blockDim.y) {
        db[w * 16u + r] = (rr < n_rows) ? src[(size_t) rr * row_words + (size_t) bk * n_words + w] : 0u;
    }
}

struct GpuTrellisWorkspace {
    int         dev_id    = -1;
    hipStream_t st        = nullptr;
    uint8_t *   d_in      = nullptr;
    size_t      cap_in    = 0;
    uint16_t *  d_bf16    = nullptr;
    size_t      cap_bf16  = 0;
    uint32_t *  d_raw     = nullptr;
    size_t      cap_raw   = 0;
    uint32_t *  d_swiz    = nullptr;
    size_t      cap_swiz  = 0;
    float *     d_im      = nullptr;
    size_t      cap_im    = 0;

    void reset() {
        if (dev_id >= 0) (void) hipSetDevice(dev_id);
        if (d_in)   { (void) hipFree(d_in);   d_in   = nullptr; cap_in   = 0; }
        if (d_bf16) { (void) hipFree(d_bf16); d_bf16 = nullptr; cap_bf16 = 0; }
        if (d_raw)  { (void) hipFree(d_raw);  d_raw  = nullptr; cap_raw  = 0; }
        if (d_swiz) { (void) hipFree(d_swiz); d_swiz = nullptr; cap_swiz = 0; }
        if (d_im)   { (void) hipFree(d_im);   d_im   = nullptr; cap_im   = 0; }
        if (st)     { (void) hipStreamDestroy(st); st = nullptr; }
        dev_id = -1;
    }

    bool ensure(int dev, size_t need_in, size_t need_bf16, size_t need_raw, size_t need_swiz, size_t need_im) {
        if (dev_id != dev) reset();
        if (hipSetDevice(dev) != hipSuccess) return false;
        dev_id = dev;
        if (!st && hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) return false;
        auto grow = [](auto *& ptr, size_t & cap, size_t need) -> bool {
            if (need == 0 || cap >= need) return true;
            if (ptr) { (void) hipFree(ptr); ptr = nullptr; cap = 0; }
            if (hipMalloc(&ptr, need) != hipSuccess) return false;
            cap = need;
            return true;
        };
        return grow(d_in, cap_in, need_in) &&
               grow(d_bf16, cap_bf16, need_bf16) &&
               grow(d_raw, cap_raw, need_raw) &&
               grow(d_swiz, cap_swiz, need_swiz) &&
               grow(d_im, cap_im, need_im);
    }
};

GpuTrellisWorkspace g_ws;

} // namespace

int gpu_quantize_trellis_device_count() {
    int cnt = 0;
    if (hipGetDeviceCount(&cnt) != hipSuccess) return 0;
    return cnt;
}

void gpu_quantize_trellis_cleanup() {
    g_ws.reset();
}

// Public GPU Quantizer entry point (optional h_col_imp: shared [K] if imp_plane_rows==0, or [n_planes, K] if >0!).
bool gpu_quantize_trellis_rows(int device_id,
                               const uint8_t * h_src,
                               TensorType src_type,
                               uint8_t * h_dst,
                               TensorType dst_type,
                               int64_t n_rows,
                               int64_t K,
                               bool do_preswizzle,
                               const float * h_col_imp,
                               int64_t imp_plane_rows) {
    if (dst_type != TensorType::Q1_5_ROCMFPX && dst_type != TensorType::Q2_T_ROCMFPX && dst_type != TensorType::Q3_T_ROCMFPX) return false;
    if (src_type != TensorType::MXFP4 && src_type != TensorType::Q8_0 && src_type != TensorType::BF16 && src_type != TensorType::F32) return false;
    if (n_rows <= 0 || K <= 0 || (K % 256 != 0)) return false;
    if (do_preswizzle && (n_rows % 16 != 0)) return false;

    const auto dst_tr   = get_type_traits(dst_type);
    const uint32_t nw   = dst_tr.block_bytes / 4u;
    const int64_t nb_k  = K / 256;
    const size_t in_rb  = row_nbytes(src_type, K);
    const size_t out_rb = row_nbytes(dst_type, K);

    const int64_t chunk_rows = std::min<int64_t>(n_rows, 16384);
    const size_t  max_in_b   = (size_t) chunk_rows * in_rb;
    const size_t  max_bf16_b = (src_type == TensorType::MXFP4 || src_type == TensorType::Q8_0) ? ((size_t) chunk_rows * (size_t) K * sizeof(uint16_t)) : 0;
    const size_t  max_out_b  = (size_t) chunk_rows * out_rb;
    const size_t  max_swiz_b = do_preswizzle ? max_out_b : 0;
    const int64_t n_imp_planes = (h_col_imp && imp_plane_rows > 0) ? ((n_rows + imp_plane_rows - 1) / imp_plane_rows) : (h_col_imp ? 1 : 0);
    const size_t  im_b       = (size_t) n_imp_planes * (size_t) K * sizeof(float);

    if (!g_ws.ensure(device_id, max_in_b, max_bf16_b, max_out_b, max_swiz_b, im_b)) {
        g_ws.reset();
        return false;
    }

    const float * d_im_ptr = nullptr;
    if (h_col_imp && im_b > 0) {
        if (hipMemcpyAsync(g_ws.d_im, h_col_imp, im_b, hipMemcpyHostToDevice, g_ws.st) != hipSuccess) return false;
        d_im_ptr = g_ws.d_im;
    }

    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int64_t rc    = std::min(chunk_rows, n_rows - r0);
        const size_t  in_b  = (size_t) rc * in_rb;
        const size_t  out_b = (size_t) rc * out_rb;
        if (hipMemcpyAsync(g_ws.d_in, h_src + (size_t) r0 * in_rb, in_b, hipMemcpyHostToDevice, g_ws.st) != hipSuccess) {
            return false;
        }

        const void * viterbi_src = (const void *) g_ws.d_in;
        bool is_bf16 = (src_type == TensorType::BF16);
        if (src_type == TensorType::MXFP4) {
            launch_ggml_dequant_to_bf16(g_ws.d_in, g_ws.d_bf16, TensorType::MXFP4, WeightLayout::GGUF_ROW_MAJOR, rc, K, g_ws.st);
            viterbi_src = (const void *) g_ws.d_bf16;
            is_bf16     = true;
        } else if (src_type == TensorType::Q8_0) {
            const int64_t n_b32 = (rc * K) / 32;
            hipLaunchKernelGGL(k_qg_q8_0_to_bf16, dim3((uint32_t) ((n_b32 + 3) / 4)), dim3(32, 4), 0, g_ws.st,
                               g_ws.d_in, g_ws.d_bf16, n_b32);
            viterbi_src = (const void *) g_ws.d_bf16;
            is_bf16     = true;
        }

        const int64_t n_blks = rc * nb_k;
        if (dst_type == TensorType::Q1_5_ROCMFPX) {
            if (is_bf16) hipLaunchKernelGGL((k_gpu_viterbi_trellis<1u, true>),  dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
            else         hipLaunchKernelGGL((k_gpu_viterbi_trellis<1u, false>), dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
        } else if (dst_type == TensorType::Q3_T_ROCMFPX) {
            if (is_bf16) hipLaunchKernelGGL((k_gpu_viterbi_trellis<3u, true>),  dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
            else         hipLaunchKernelGGL((k_gpu_viterbi_trellis<3u, false>), dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
        } else {
            if (is_bf16) hipLaunchKernelGGL((k_gpu_viterbi_trellis<2u, true>),  dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
            else         hipLaunchKernelGGL((k_gpu_viterbi_trellis<2u, false>), dim3((uint32_t) n_blks), dim3(32), 0, g_ws.st, viterbi_src, g_ws.d_raw, d_im_ptr, n_blks, nb_k, r0, imp_plane_rows);
        }

        const void * copy_src = (const void *) g_ws.d_raw;
        if (do_preswizzle) {
            const uint32_t n_tiles = (uint32_t) ((rc + 15) / 16);
            hipLaunchKernelGGL(k_gpu_preswizzle_trellis, dim3((uint32_t) nb_k, n_tiles), dim3(16, 4), 0, g_ws.st,
                               g_ws.d_raw, g_ws.d_swiz, rc, nb_k, nw);
            copy_src = (const void *) g_ws.d_swiz;
        }

        if (hipMemcpyAsync(h_dst + (size_t) r0 * out_rb, copy_src, out_b, hipMemcpyDeviceToHost, g_ws.st) != hipSuccess ||
            hipStreamSynchronize(g_ws.st) != hipSuccess) {
            return false;
        }
    }

    return true;
}

// =============================================================================
// GPU Hessian-Weighted 8D E8 Lattice Quantizer (Q2_0_ROCME8, 9B / 32 weights)
// 1 Warp (32 lanes) = 1 Block of 32 weights (each lane tests 8 of 256 E8 codewords!)
// =============================================================================
template <bool SRC_IS_BF16, bool USE_IM>
__global__ void k_gpu_quantize_rocme8(const void * __restrict__ src_weights,
                                      uint8_t * __restrict__ dst_blocks,
                                      const float * __restrict__ d_inv_scales,
                                      const float * __restrict__ d_im,
                                      int64_t n_blocks_total,
                                      int64_t nb_k,
                                      int64_t row_base,
                                      int64_t plane_rows,
                                      int64_t imp_plane_rows) {
    const int64_t blk_id = (int64_t) blockIdx.x * (int64_t) blockDim.y + (int64_t) threadIdx.y;
    if (blk_id >= n_blocks_total) return;
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..3

    const int64_t row_loc  = blk_id / nb_k;
    const int64_t bk       = blk_id - row_loc * nb_k;
    const int64_t plane_id = (plane_rows > 0) ? ((row_base + row_loc) / plane_rows) : 0;
    const float   inv_sc   = d_inv_scales ? d_inv_scales[plane_id] : 1.0f;

    float xv;
    if constexpr (SRC_IS_BF16) {
        xv = qg_bf16_to_f32(((const uint16_t *) src_weights)[(size_t) blk_id * 32u + (size_t) lane]) * inv_sc;
    } else {
        xv = ((const float *) src_weights)[(size_t) blk_id * 32u + (size_t) lane] * inv_sc;
    }

    const uint32_t sign_mask = (uint32_t) __ballot(xv < 0.0f);
    const float axv = fabsf(xv);
    float whv = 1.0f;
    if constexpr (USE_IM) {
        const int64_t ip = (imp_plane_rows > 0) ? ((row_base + row_loc) / imp_plane_rows) : 0;
        const float raw_h = fmaxf(0.0f, d_im[((size_t) ip * (size_t) nb_k + (size_t) bk) * 32u + (size_t) lane]);
        const float im_sum = qg_warp_sum(raw_h);
        if (im_sum > 1e-12f) {
            const float h_norm = raw_h * (32.0f / im_sum);
            whv = fminf(4.0f, fmaxf(0.25f, sqrtf(h_norm)));
        }
    }

    __shared__ float s_ax[4][32];
    __shared__ float s_wh[4][32];
    s_ax[warp][lane] = axv;
    if constexpr (USE_IM) s_wh[warp][lane] = whv;
    __builtin_amdgcn_wave_barrier();

    float r_dot[4][8];
    float r_n2[USE_IM ? 4 : 1][8];
    float num = 0.0f, den = 0.0f;
    uint8_t init_idx[4];

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float a0 = s_ax[warp][g * 8 + 0], a1 = s_ax[warp][g * 8 + 1];
        const float a2 = s_ax[warp][g * 8 + 2], a3 = s_ax[warp][g * 8 + 3];
        const float a4 = s_ax[warp][g * 8 + 4], a5 = s_ax[warp][g * 8 + 5];
        const float a6 = s_ax[warp][g * 8 + 6], a7 = s_ax[warp][g * 8 + 7];
        float h0 = 1.0f, h1 = 1.0f, h2 = 1.0f, h3 = 1.0f, h4 = 1.0f, h5 = 1.0f, h6 = 1.0f, h7 = 1.0f;
        if constexpr (USE_IM) {
            h0 = s_wh[warp][g * 8 + 0]; h1 = s_wh[warp][g * 8 + 1];
            h2 = s_wh[warp][g * 8 + 2]; h3 = s_wh[warp][g * 8 + 3];
            h4 = s_wh[warp][g * 8 + 4]; h5 = s_wh[warp][g * 8 + 5];
            h6 = s_wh[warp][g * 8 + 6]; h7 = s_wh[warp][g * 8 + 7];
        }
        const float wa0 = h0 * a0, wa1 = h1 * a1, wa2 = h2 * a2, wa3 = h3 * a3;
        const float wa4 = h4 * a4, wa5 = h5 * a5, wa6 = h6 * a6, wa7 = h7 * a7;

        float best_sc = -1.0f, best_d = 0.0f, best_n2 = 1.0f;
        uint32_t best_j = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t j = (uint32_t) (k * 32 + lane);
            const uint64_t m8 = c_qg_e8_tbl[j];
            const uint32_t lo = (uint32_t) m8;
            const uint32_t hi = (uint32_t) (m8 >> 32);
            const float m0 = (float) (lo & 0xFFu),         m1 = (float) ((lo >> 8) & 0xFFu);
            const float m2 = (float) ((lo >> 16) & 0xFFu), m3 = (float) ((lo >> 24) & 0xFFu);
            const float m4 = (float) (hi & 0xFFu),         m5 = (float) ((hi >> 8) & 0xFFu);
            const float m6 = (float) ((hi >> 16) & 0xFFu), m7 = (float) ((hi >> 24) & 0xFFu);
            const float d  = wa0 * m0 + wa1 * m1 + wa2 * m2 + wa3 * m3 + wa4 * m4 + wa5 * m5 + wa6 * m6 + wa7 * m7;
            float n2;
            if constexpr (USE_IM) {
                n2 = h0 * m0 * m0 + h1 * m1 * m1 + h2 * m2 * m2 + h3 * m3 * m3
                   + h4 * m4 * m4 + h5 * m5 * m5 + h6 * m6 * m6 + h7 * m7 * m7;
                r_n2[g][k] = n2;
            } else {
                if (g == 0) {
                    n2 = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5 + m6 * m6 + m7 * m7;
                    r_n2[0][k] = n2;
                } else {
                    n2 = r_n2[0][k];
                }
            }
            r_dot[g][k] = d;
            const float sc = (n2 > 0.0f) ? (d * d / n2) : 0.0f;
            if (sc > best_sc) { best_sc = sc; best_d = d; best_n2 = n2; best_j = j; }
        }
        // Warp-reduce max best_sc across 32 lanes
        auto red_max = [&](int off) {
            const float osc = __shfl_xor(best_sc, off, WAVE);
            const float od  = __shfl_xor(best_d,  off, WAVE);
            const float on2 = __shfl_xor(best_n2, off, WAVE);
            const uint32_t oj = __shfl_xor(best_j, off, WAVE);
            if (osc > best_sc || (osc == best_sc && oj < best_j)) {
                best_sc = osc; best_d = od; best_n2 = on2; best_j = oj;
            }
        };
        red_max(16); red_max(8); red_max(4); red_max(2); red_max(1);
        num += best_d;
        den += best_n2;
        init_idx[g] = (uint8_t) best_j;
    }

    uint8_t * out = dst_blocks + (size_t) blk_id * 9u;
    const float d_opt = (den > 0.0f) ? (num / den) : 0.0f;
    if (!(d_opt > 0.0f)) {
        if (lane < 9) out[lane] = 0u;
        return;
    }

    const uint8_t u0 = qg_encode_ue4m3(d_opt / ROCME8_SCALE_SHIFT);
    uint8_t best_u = u0;
    uint8_t best_idx[4] = { init_idx[0], init_idx[1], init_idx[2], init_idx[3] };
    float   best_obj = 1e30f;
    constexpr int DU_LO = USE_IM ? -4 : -2;
    constexpr int DU_HI = USE_IM ?  4 :  2;
    for (int du = DU_LO; du <= DU_HI; ++du) {
        const int cand = (int) u0 + du;
        if (cand < 1 || cand > 126) continue;
        const float cd     = qg_ue4m3_to_f32((uint8_t) cand) * ROCME8_SCALE_SHIFT;
        const float cd2    = cd * cd;
        const float two_cd = 2.0f * cd;
        float tot_obj = 0.0f;
        uint8_t cidx[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float g_best = 1e30f;
            uint32_t g_j = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float n2  = USE_IM ? r_n2[g][k] : r_n2[0][k];
                const float obj = cd2 * n2 - two_cd * r_dot[g][k];
                const uint32_t j = (uint32_t) (k * 32 + lane);
                if (obj < g_best) { g_best = obj; g_j = j; }
            }
            auto red_min = [&](int off) {
                const float    oo = __shfl_xor(g_best, off, WAVE);
                const uint32_t oj = __shfl_xor(g_j,    off, WAVE);
                if (oo < g_best || (oo == g_best && oj < g_j)) { g_best = oo; g_j = oj; }
            };
            red_min(16); red_min(8); red_min(4); red_min(2); red_min(1);
            cidx[g] = (uint8_t) g_j;
            tot_obj += g_best;
        }
        if (tot_obj < best_obj) {
            best_obj = tot_obj;
            best_u   = (uint8_t) cand;
            best_idx[0] = cidx[0]; best_idx[1] = cidx[1]; best_idx[2] = cidx[2]; best_idx[3] = cidx[3];
        }
    }

    if (lane == 0) {
        out[0] = (uint8_t) (sign_mask & 0xFFu);
        out[1] = (uint8_t) ((sign_mask >> 8) & 0xFFu);
        out[2] = (uint8_t) ((sign_mask >> 16) & 0xFFu);
        out[3] = (uint8_t) ((sign_mask >> 24) & 0xFFu);
        out[4] = best_idx[0];
        out[5] = best_idx[1];
        out[6] = best_idx[2];
        out[7] = best_idx[3];
        out[8] = best_u;
    }
}

__global__ void k_gpu_preswizzle_rocme8(const uint8_t * __restrict__ src,
                                        uint8_t * __restrict__ dst,
                                        int64_t n_rows, int64_t n_blocks_k) {
    const int64_t tile = (int64_t) blockIdx.y;
    const int64_t bk   = (int64_t) blockIdx.x;
    const int r = (int) threadIdx.x; // 0..15
    const int64_t rr = tile * 16 + r;
    const size_t row_bytes = (size_t) n_blocks_k * 9u;
    uint8_t *  db  = dst + ((size_t) tile * (size_t) n_blocks_k + (size_t) bk) * 144u;
    uint32_t * s32 = (uint32_t *) db;
    uint32_t * i32 = (uint32_t *) (db + 64);
    uint8_t *  sc  = db + 128;
    if (rr < n_rows) {
        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 9u;
        uint32_t sv = (uint32_t) sb[0] | ((uint32_t) sb[1] << 8) | ((uint32_t) sb[2] << 16) | ((uint32_t) sb[3] << 24);
        uint32_t iv = (uint32_t) sb[4] | ((uint32_t) sb[5] << 8) | ((uint32_t) sb[6] << 16) | ((uint32_t) sb[7] << 24);
        s32[r] = sv;
        i32[r] = iv;
        sc[r]  = sb[8];
    } else {
        s32[r] = 0u;
        i32[r] = 0u;
        sc[r]  = 0u;
    }
}

bool gpu_quantize_rocme8_rows(int device_id,
                              const uint8_t * h_src,
                              TensorType src_type,
                              uint8_t * h_dst,
                              int64_t n_rows,
                              int64_t K,
                              bool do_preswizzle,
                              const float * h_inv_scales,
                              int64_t plane_rows,
                              const float * h_col_imp,
                              int64_t imp_plane_rows) {
    if (src_type != TensorType::MXFP4 && src_type != TensorType::Q8_0 && src_type != TensorType::BF16 && src_type != TensorType::F32) return false;
    if (n_rows <= 0 || K <= 0 || (K % 32 != 0)) return false;
    if (do_preswizzle && (n_rows % 16 != 0)) return false;

    const int64_t nb_k   = K / 32;
    const size_t  in_rb  = row_nbytes(src_type, K);
    const size_t  out_rb = row_nbytes(TensorType::Q2_0_ROCME8, K);

    const int64_t chunk_rows = std::min<int64_t>(n_rows, 16384);
    const size_t  max_in_b   = (size_t) chunk_rows * in_rb;
    const size_t  max_bf16_b = (src_type == TensorType::MXFP4 || src_type == TensorType::Q8_0)
                                   ? ((size_t) chunk_rows * (size_t) K * sizeof(uint16_t)) : 0;
    const size_t  max_out_b  = (size_t) chunk_rows * out_rb;
    const size_t  max_swiz_b = do_preswizzle ? max_out_b : 0;
    const int64_t n_planes   = (plane_rows > 0) ? ((n_rows + plane_rows - 1) / plane_rows) : 1;
    const int64_t n_imp_p    = (h_col_imp && imp_plane_rows > 0) ? ((n_rows + imp_plane_rows - 1) / imp_plane_rows) : (h_col_imp ? 1 : 0);
    const size_t  im_b       = (size_t) n_imp_p * (size_t) K * sizeof(float);
    const size_t  sc_b       = h_inv_scales ? ((size_t) n_planes * sizeof(float)) : 0;
    // Pack [inv_scales | imatrix] into g_ws.d_im cleanly!
    const size_t  sc_aligned = (sc_b + 63u) & ~size_t(63u);

    if (!g_ws.ensure(device_id, max_in_b, max_bf16_b, max_out_b, max_swiz_b, sc_aligned + im_b)) {
        g_ws.reset();
        return false;
    }

    const float * d_sc_ptr = nullptr;
    const float * d_im_ptr = nullptr;
    if (h_inv_scales && sc_b > 0) {
        if (hipMemcpyAsync(g_ws.d_im, h_inv_scales, sc_b, hipMemcpyHostToDevice, g_ws.st) != hipSuccess) return false;
        d_sc_ptr = g_ws.d_im;
    }
    if (h_col_imp && im_b > 0) {
        float * dst_im = (float *) ((uint8_t *) g_ws.d_im + sc_aligned);
        if (hipMemcpyAsync(dst_im, h_col_imp, im_b, hipMemcpyHostToDevice, g_ws.st) != hipSuccess) return false;
        d_im_ptr = dst_im;
    }

    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int64_t rc    = std::min(chunk_rows, n_rows - r0);
        const size_t  in_b  = (size_t) rc * in_rb;
        const size_t  out_b = (size_t) rc * out_rb;
        if (hipMemcpyAsync(g_ws.d_in, h_src + (size_t) r0 * in_rb, in_b, hipMemcpyHostToDevice, g_ws.st) != hipSuccess) {
            return false;
        }

        const void * q_src = (const void *) g_ws.d_in;
        bool is_bf16 = (src_type == TensorType::BF16);
        if (src_type == TensorType::MXFP4) {
            launch_ggml_dequant_to_bf16(g_ws.d_in, g_ws.d_bf16, TensorType::MXFP4, WeightLayout::GGUF_ROW_MAJOR, rc, K, g_ws.st);
            q_src   = (const void *) g_ws.d_bf16;
            is_bf16 = true;
        } else if (src_type == TensorType::Q8_0) {
            const int64_t n_b32 = (rc * K) / 32;
            hipLaunchKernelGGL(k_qg_q8_0_to_bf16, dim3((uint32_t) ((n_b32 + 3) / 4)), dim3(32, 4), 0, g_ws.st,
                               g_ws.d_in, g_ws.d_bf16, n_b32);
            q_src   = (const void *) g_ws.d_bf16;
            is_bf16 = true;
        }

        const int64_t n_blks = rc * nb_k;
        const dim3 grid_e8((uint32_t) ((n_blks + 3) / 4));
        const dim3 blk_e8(32, 4);
        if (is_bf16 && d_im_ptr) {
            hipLaunchKernelGGL((k_gpu_quantize_rocme8<true, true>),   grid_e8, blk_e8, 0, g_ws.st,
                               q_src, (uint8_t *) g_ws.d_raw, d_sc_ptr, d_im_ptr, n_blks, nb_k, r0, plane_rows, imp_plane_rows);
        } else if (is_bf16) {
            hipLaunchKernelGGL((k_gpu_quantize_rocme8<true, false>),  grid_e8, blk_e8, 0, g_ws.st,
                               q_src, (uint8_t *) g_ws.d_raw, d_sc_ptr, nullptr, n_blks, nb_k, r0, plane_rows, imp_plane_rows);
        } else if (d_im_ptr) {
            hipLaunchKernelGGL((k_gpu_quantize_rocme8<false, true>),  grid_e8, blk_e8, 0, g_ws.st,
                               q_src, (uint8_t *) g_ws.d_raw, d_sc_ptr, d_im_ptr, n_blks, nb_k, r0, plane_rows, imp_plane_rows);
        } else {
            hipLaunchKernelGGL((k_gpu_quantize_rocme8<false, false>), grid_e8, blk_e8, 0, g_ws.st,
                               q_src, (uint8_t *) g_ws.d_raw, d_sc_ptr, nullptr, n_blks, nb_k, r0, plane_rows, imp_plane_rows);
        }

        const void * copy_src = (const void *) g_ws.d_raw;
        if (do_preswizzle) {
            const uint32_t n_tiles = (uint32_t) ((rc + 15) / 16);
            hipLaunchKernelGGL(k_gpu_preswizzle_rocme8, dim3((uint32_t) nb_k, n_tiles), dim3(16), 0, g_ws.st,
                               (const uint8_t *) g_ws.d_raw, (uint8_t *) g_ws.d_swiz, rc, nb_k);
            copy_src = (const void *) g_ws.d_swiz;
        }

        if (hipMemcpyAsync(h_dst + (size_t) r0 * out_rb, copy_src, out_b, hipMemcpyDeviceToHost, g_ws.st) != hipSuccess ||
            hipStreamSynchronize(g_ws.st) != hipSuccess) {
            return false;
        }
    }
    return true;
}

} // namespace rocmfpx
