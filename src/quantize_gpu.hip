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
            s_im[idx] = (inv_mean > 0.0f) ? fminf(16.0f, fmaxf(0.10f, s_im[idx] * inv_mean)) : 1.0f;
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
    if (src_type != TensorType::MXFP4 && src_type != TensorType::BF16 && src_type != TensorType::F32) return false;
    if (n_rows <= 0 || K <= 0 || (K % 256 != 0)) return false;
    if (do_preswizzle && (n_rows % 16 != 0)) return false;

    const auto dst_tr   = get_type_traits(dst_type);
    const uint32_t nw   = dst_tr.block_bytes / 4u;
    const int64_t nb_k  = K / 256;
    const size_t in_rb  = row_nbytes(src_type, K);
    const size_t out_rb = row_nbytes(dst_type, K);

    const int64_t chunk_rows = std::min<int64_t>(n_rows, 16384);
    const size_t  max_in_b   = (size_t) chunk_rows * in_rb;
    const size_t  max_bf16_b = (src_type == TensorType::MXFP4) ? ((size_t) chunk_rows * (size_t) K * sizeof(uint16_t)) : 0;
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

} // namespace rocmfpx
