#include "rocmfpx/kernels_ds41.hpp"
#include "rocmfpx/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rocmfpx {

namespace {

constexpr int WAVE = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, WAVE);
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half hh = __float2half(f);
    uint16_t out;
    memcpy(&out, &hh, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// =============================================================================
// 1. mHC Expand / Mixes+Sinkhorn-20 / Pre / Pre+RMSNorm / Post / Mean Capture
// =============================================================================

__global__ void k_ds41_hc_expand(const float * __restrict__ embd,
                                 float * __restrict__ h_hc,
                                 float * __restrict__ pre_mix,
                                 int T, int D, int hc) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const float v = embd[(int64_t) t * D + d];
    float * out = h_hc + (int64_t) t * hc * D;
    for (int c = 0; c < hc; ++c) {
        out[(int64_t) c * D + d] = v;
    }
    if (d < hc) {
        pre_mix[(int64_t) t * hc + d] = (d == 0) ? 1.0f : 0.0f;
    }
}

// Parallel 24-block float4 mHC projection + RMS scaling (24 CUs in parallel -> ~4 us vs 270 us!).
// Writes scaled raw projections directly into (out_pre, out_post, out_comb) for k_ds41_hc_sinkhorn.
__global__ void k_ds41_hc_proj_rms(const float * __restrict__ h_in,
                                   const float * __restrict__ hc_fn,
                                   float * __restrict__ out_pre,
                                   float * __restrict__ out_post,
                                   float * __restrict__ out_comb,
                                   int T, int D, int hc,
                                   float norm_eps) {
    const int m = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int mix_hc = (2 + hc) * hc;
    if (t >= T || m >= mix_hc) return;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE; // 0..7
    const int hc_dim = hc * D;
    const float * x    = h_in  + (int64_t) t * hc_dim;
    const float * wrow = hc_fn + (int64_t) m * hc_dim;

    float ss  = 0.0f;
    float acc = 0.0f;
    if ((hc_dim & 3) == 0) {
        const int n4 = hc_dim >> 2;
        const float4 * x4 = (const float4 *) x;
        const float4 * w4 = (const float4 *) wrow;
        for (int i = tid; i < n4; i += 256) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            ss  += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int i = tid; i < hc_dim; i += 256) {
            const float xv = x[i];
            ss  += xv * xv;
            acc += xv * wrow[i];
        }
    }
    ss  = warp_sum(ss);
    acc = warp_sum(acc);
    __shared__ float s_ss[8];
    __shared__ float s_acc[8];
    if (lane == 0) {
        s_ss[wid]  = ss;
        s_acc[wid] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_ss = 0.0f, tot_acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot_ss  += s_ss[w];
            tot_acc += s_acc[w];
        }
        const float val = tot_acc * rsqrtf(tot_ss / (float) hc_dim + norm_eps);
        if (m < hc) {
            out_pre[(int64_t) t * hc + m] = val;
        } else if (m < 2 * hc) {
            out_post[(int64_t) t * hc + (m - hc)] = val;
        } else {
            out_comb[(int64_t) t * hc * hc + (m - 2 * hc)] = val;
        }
    }
}

// Wave 11L: 16-lane Wave32 Register-Resident Sinkhorn-Knopp (hc == 4)!
// ALL 32 lanes of the warp must enter so __shfl_xor has zero divergence; lanes 0..15 hold C[j=lane>>2][k=lane&3].
// Eliminates 1-thread serial LDS loops (~56.9 us -> ~1.5 us, 38x faster in decode!).
__device__ __forceinline__ void ds41_sinkhorn4_warp16(const float * __restrict__ hc_base,
                                                      float sc0, float sc1, float sc2,
                                                      float p_val, float o_val, float c_val,
                                                      float * __restrict__ pre4,
                                                      float * __restrict__ post4,
                                                      float * __restrict__ comb16,
                                                      int sinkhorn_iters, float hc_eps, int lane) {
    if (lane < 4) {
        const float vp = p_val * sc0 + hc_base[lane];
        pre4[lane]  = 1.0f / (1.0f + expf(-vp)) + hc_eps;
        const float vo = o_val * sc1 + hc_base[4 + lane];
        post4[lane] = 2.0f / (1.0f + expf(-vo));
    }
    float v = (lane < 16) ? (c_val * sc2 + hc_base[8 + lane]) : -1e30f;
    float rmax = fmaxf(v, __shfl_xor(v, 1, WAVE));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, WAVE));
    v = (lane < 16) ? expf(v - rmax) : 0.0f;
    float rsum = v + __shfl_xor(v, 1, WAVE);
    rsum = rsum + __shfl_xor(rsum, 2, WAVE);
    v = (lane < 16) ? (v * (1.0f / rsum) + hc_eps) : 0.0f;
    float csum = v + __shfl_xor(v, 4, WAVE);
    csum = csum + __shfl_xor(csum, 8, WAVE);
    v *= (1.0f / (csum + hc_eps));
#pragma unroll 4
    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = v + __shfl_xor(v, 1, WAVE);
        rs = rs + __shfl_xor(rs, 2, WAVE);
        v *= (1.0f / (rs + hc_eps));
        float cs = v + __shfl_xor(v, 4, WAVE);
        cs = cs + __shfl_xor(cs, 8, WAVE);
        v *= (1.0f / (cs + hc_eps));
    }
    if (lane < 16) comb16[lane] = v;
}

// In-place exact FP32 Sinkhorn-20 epilogue over 24 pre-projected mix values (~1.5 us via 16-lane register Sinkhorn!).
__global__ void k_ds41_hc_sinkhorn_only(const float * __restrict__ hc_scale,
                                        const float * __restrict__ hc_base,
                                        float * __restrict__ out_pre,
                                        float * __restrict__ out_post,
                                        float * __restrict__ out_comb,
                                        int T, int hc,
                                        int sinkhorn_iters,
                                        float hc_eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int lane = (int) threadIdx.x;
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    float * pre  = out_pre  + (int64_t) t * hc;
    float * post = out_post + (int64_t) t * hc;
    float * comb = out_comb + (int64_t) t * hc * hc;

    if (hc == 4) {
        const float pv = (lane < 4)  ? pre[lane]  : 0.0f;
        const float ov = (lane < 4)  ? post[lane] : 0.0f;
        const float cv = (lane < 16) ? comb[lane] : 0.0f;
        ds41_sinkhorn4_warp16(hc_base, sc0, sc1, sc2, pv, ov, cv, pre, post, comb, sinkhorn_iters, hc_eps, lane);
        return;
    }

    if (lane != 0) return;
    __shared__ float s_c[4][4];
    for (int j = 0; j < hc; ++j) {
        const float vp = pre[j] * sc0 + hc_base[j];
        pre[j] = 1.0f / (1.0f + expf(-vp)) + hc_eps;
        const float vo = post[j] * sc1 + hc_base[hc + j];
        post[j] = 2.0f / (1.0f + expf(-vo));
    }
    for (int j = 0; j < hc; ++j) {
        float rmax = -1e30f;
        for (int k = 0; k < hc; ++k) {
            const int idx = 2 * hc + j * hc + k;
            s_c[j][k] = comb[j * hc + k] * sc2 + hc_base[idx];
            if (s_c[j][k] > rmax) rmax = s_c[j][k];
        }
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) {
            s_c[j][k] = expf(s_c[j][k] - rmax);
            rsum += s_c[j][k];
        }
        const float inv_r = 1.0f / rsum;
        for (int k = 0; k < hc; ++k) s_c[j][k] = s_c[j][k] * inv_r + hc_eps;
    }
    for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += s_c[j][k];
        const float inv_c = 1.0f / (csum + hc_eps);
        for (int j = 0; j < hc; ++j) s_c[j][k] *= inv_c;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int j = 0; j < hc; ++j) {
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) rsum += s_c[j][k];
            const float inv_r = 1.0f / (rsum + hc_eps);
            for (int k = 0; k < hc; ++k) s_c[j][k] *= inv_r;
        }
        for (int k = 0; k < hc; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc; ++j) csum += s_c[j][k];
            const float inv_c = 1.0f / (csum + hc_eps);
            for (int j = 0; j < hc; ++j) s_c[j][k] *= inv_c;
        }
    }
    for (int j = 0; j < hc; ++j) {
        for (int k = 0; k < hc; ++k) comb[j * hc + k] = s_c[j][k];
    }
}

// Wave 11L: 4-Token Register-Tiled Single-Pass mHC Projection + RMS + Sinkhorn-20 for Prefill (T >= 32, hc == 4)!
// Loads hc_fn [24, 4*D] (1.97 MiB) ONCE per 4 tokens (4x lower L2/L3 traffic: 16.1 TB -> 4.0 TB!),
// runs 4 parallel 16-lane register Sinkhorn-20 epilogues on warps 0..3, ~55 VGPRs, 0 B spills!
__global__ void k_ds41_hc_proj_rms_sinkhorn_batched(const float * __restrict__ h_in,
                                                    const float * __restrict__ hc_fn,
                                                    const float * __restrict__ hc_scale,
                                                    const float * __restrict__ hc_base,
                                                    float * __restrict__ out_pre,
                                                    float * __restrict__ out_post,
                                                    float * __restrict__ out_comb,
                                                    int T, int D, int sinkhorn_iters,
                                                    float norm_eps, float hc_eps) {
    const int t0    = (int) blockIdx.x * 4;
    if (t0 >= T) return;
    const int t_cnt = min(4, T - t0);
    const int lane  = (int) threadIdx.x; // 0..31
    const int wid   = (int) threadIdx.y; // 0..7 -> each warp owns 3 of the 24 projections!
    const int tid   = wid * WAVE + lane; // 0..255
    const int hc_dim = 4 * D;
    const int n4     = hc_dim >> 2;

    const int ld_tk  = tid >> 6;  // 0..3 (which of the 4 tokens this thread loads)
    const int ld_idx = tid & 63;  // 0..63 (float4 offset within 64-float4 chunk)
    const float4 * x4_ld = (ld_tk < t_cnt) ? ((const float4 *) (h_in + (int64_t) (t0 + ld_tk) * hc_dim)) : nullptr;

    const int m0        = wid * 3 + 0;
    const int m1        = wid * 3 + 1;
    const int m2        = wid * 3 + 2;
    const float4 * w4_0 = (const float4 *) (hc_fn + (int64_t) m0 * hc_dim);
    const float4 * w4_1 = (const float4 *) (hc_fn + (int64_t) m1 * hc_dim);
    const float4 * w4_2 = (const float4 *) (hc_fn + (int64_t) m2 * hc_dim);

    __shared__ float4 s_x[4][64];   // 4,096 B
    __shared__ float  s_ss[4][2];   // 32 B (2 warps per token -> 64 threads per token)
    __shared__ float  s_proj[4][24];// 384 B

    float ss = 0.0f;
    float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f, a2_2 = 0.0f;
    float a0_3 = 0.0f, a1_3 = 0.0f, a2_3 = 0.0f;

    for (int base = 0; base < n4; base += 64) {
        const int idx4 = base + ld_idx;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (x4_ld && idx4 < n4) {
            xv = x4_ld[idx4];
            ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        s_x[ld_tk][ld_idx] = xv;
        __syncthreads();
        const int cnt = min(64, n4 - base);
        for (int i = lane; i < cnt; i += WAVE) {
            const float4 w0 = w4_0[base + i];
            const float4 w1 = w4_1[base + i];
            const float4 w2 = w4_2[base + i];
            const float4 v0 = s_x[0][i];
            a0_0 += v0.x * w0.x + v0.y * w0.y + v0.z * w0.z + v0.w * w0.w;
            a1_0 += v0.x * w1.x + v0.y * w1.y + v0.z * w1.z + v0.w * w1.w;
            a2_0 += v0.x * w2.x + v0.y * w2.y + v0.z * w2.z + v0.w * w2.w;
            if (t_cnt > 1) {
                const float4 v1 = s_x[1][i];
                a0_1 += v1.x * w0.x + v1.y * w0.y + v1.z * w0.z + v1.w * w0.w;
                a1_1 += v1.x * w1.x + v1.y * w1.y + v1.z * w1.z + v1.w * w1.w;
                a2_1 += v1.x * w2.x + v1.y * w2.y + v1.z * w2.z + v1.w * w2.w;
            }
            if (t_cnt > 2) {
                const float4 v2 = s_x[2][i];
                a0_2 += v2.x * w0.x + v2.y * w0.y + v2.z * w0.z + v2.w * w0.w;
                a1_2 += v2.x * w1.x + v2.y * w1.y + v2.z * w1.z + v2.w * w1.w;
                a2_2 += v2.x * w2.x + v2.y * w2.y + v2.z * w2.z + v2.w * w2.w;
            }
            if (t_cnt > 3) {
                const float4 v3 = s_x[3][i];
                a0_3 += v3.x * w0.x + v3.y * w0.y + v3.z * w0.z + v3.w * w0.w;
                a1_3 += v3.x * w1.x + v3.y * w1.y + v3.z * w1.z + v3.w * w1.w;
                a2_3 += v3.x * w2.x + v3.y * w2.y + v3.z * w2.z + v3.w * w2.w;
            }
        }
        __syncthreads();
    }

    // Notice each token's 64 loader threads are EXACTLY warps (2*ld_tk) and (2*ld_tk + 1)!
    ss = warp_sum(ss);
    if (lane == 0) s_ss[wid >> 1][wid & 1] = ss;

    a0_0 = warp_sum(a0_0); a1_0 = warp_sum(a1_0); a2_0 = warp_sum(a2_0);
    if (lane == 0) { s_proj[0][m0] = a0_0; s_proj[0][m1] = a1_0; s_proj[0][m2] = a2_0; }
    if (t_cnt > 1) {
        a0_1 = warp_sum(a0_1); a1_1 = warp_sum(a1_1); a2_1 = warp_sum(a2_1);
        if (lane == 0) { s_proj[1][m0] = a0_1; s_proj[1][m1] = a1_1; s_proj[1][m2] = a2_1; }
    }
    if (t_cnt > 2) {
        a0_2 = warp_sum(a0_2); a1_2 = warp_sum(a1_2); a2_2 = warp_sum(a2_2);
        if (lane == 0) { s_proj[2][m0] = a0_2; s_proj[2][m1] = a1_2; s_proj[2][m2] = a2_2; }
    }
    if (t_cnt > 3) {
        a0_3 = warp_sum(a0_3); a1_3 = warp_sum(a1_3); a2_3 = warp_sum(a2_3);
        if (lane == 0) { s_proj[3][m0] = a0_3; s_proj[3][m1] = a1_3; s_proj[3][m2] = a2_3; }
    }
    __syncthreads();

    // Warps 0..t_cnt-1 run 16-lane register Sinkhorn-20 in parallel (1 warp per token)!
    if (wid < t_cnt) {
        const int t = t0 + wid;
        const float tot_ss = s_ss[wid][0] + s_ss[wid][1];
        const float inv_rms = rsqrtf(tot_ss / (float) hc_dim + norm_eps);
        const float sc0 = hc_scale[0] * inv_rms;
        const float sc1 = hc_scale[1] * inv_rms;
        const float sc2 = hc_scale[2] * inv_rms;
        const float pv = (lane < 4)  ? s_proj[wid][lane]     : 0.0f;
        const float ov = (lane < 4)  ? s_proj[wid][4 + lane] : 0.0f;
        const float cv = (lane < 16) ? s_proj[wid][8 + lane] : 0.0f;
        ds41_sinkhorn4_warp16(hc_base, sc0, sc1, sc2, pv, ov, cv,
                              out_pre + (int64_t) t * 4,
                              out_post + (int64_t) t * 4,
                              out_comb + (int64_t) t * 16,
                              sinkhorn_iters, hc_eps, lane);
    }
}

// Wave 11L: Lightweight 2-in-1 Fused Prefill mHC (hc_post + hc_pre_rmsnorm) for T >= 32, hc == 4, D <= 5120!
// Eliminates hc_pre_rmsnorm's entire 640 MiB d_h_hc read with ~50 VGPRs, 128 B LDS, ZERO barriers in tile loop, 0 B spills!
__global__ void k_ds41_hc_post_pre_rmsnorm5(const float * __restrict__ sub_out,
                                            float * __restrict__ h_hc,
                                            const float * __restrict__ post_in,
                                            const float * __restrict__ comb_in,
                                            const float * __restrict__ pre_in,
                                            const float * __restrict__ norm_w,
                                            float * __restrict__ out_norm,
                                            int T, int D, float norm_eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const int n4   = D >> 2;

    __shared__ float s_mix[24];
    __shared__ float s_w[8];
    if (tid < 4)       s_mix[tid] = post_in[(int64_t) t * 4 + tid];
    else if (tid < 8)  s_mix[tid] = pre_in[(int64_t) t * 4 + (tid - 4)];
    else if (tid < 24) s_mix[tid] = comb_in[(int64_t) t * 16 + (tid - 8)];
    __syncthreads();

    const float4 * sub4 = (const float4 *) (sub_out + (int64_t) t * D);
    float4 *       h4   = (float4 *)       (h_hc    + (int64_t) t * 4 * D);
    const float4 * nw4  = (const float4 *) norm_w;
    float4 *       y4   = (float4 *)       (out_norm + (int64_t) t * D);

    float4 reg[5];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int i4 = k * 256 + tid;
        if (i4 < n4) {
            const float4 s  = sub4[i4];
            const float4 r0 = h4[0 * n4 + i4];
            const float4 r1 = h4[1 * n4 + i4];
            const float4 r2 = h4[2 * n4 + i4];
            const float4 r3 = h4[3 * n4 + i4];
            const float4 hn0 = make_float4(s_mix[0] * s.x + s_mix[8]  * r0.x + s_mix[12] * r1.x + s_mix[16] * r2.x + s_mix[20] * r3.x,
                                           s_mix[0] * s.y + s_mix[8]  * r0.y + s_mix[12] * r1.y + s_mix[16] * r2.y + s_mix[20] * r3.y,
                                           s_mix[0] * s.z + s_mix[8]  * r0.z + s_mix[12] * r1.z + s_mix[16] * r2.z + s_mix[20] * r3.z,
                                           s_mix[0] * s.w + s_mix[8]  * r0.w + s_mix[12] * r1.w + s_mix[16] * r2.w + s_mix[20] * r3.w);
            const float4 hn1 = make_float4(s_mix[1] * s.x + s_mix[9]  * r0.x + s_mix[13] * r1.x + s_mix[17] * r2.x + s_mix[21] * r3.x,
                                           s_mix[1] * s.y + s_mix[9]  * r0.y + s_mix[13] * r1.y + s_mix[17] * r2.y + s_mix[21] * r3.y,
                                           s_mix[1] * s.z + s_mix[9]  * r0.z + s_mix[13] * r1.z + s_mix[17] * r2.z + s_mix[21] * r3.z,
                                           s_mix[1] * s.w + s_mix[9]  * r0.w + s_mix[13] * r1.w + s_mix[17] * r2.w + s_mix[21] * r3.w);
            const float4 hn2 = make_float4(s_mix[2] * s.x + s_mix[10] * r0.x + s_mix[14] * r1.x + s_mix[18] * r2.x + s_mix[22] * r3.x,
                                           s_mix[2] * s.y + s_mix[10] * r0.y + s_mix[14] * r1.y + s_mix[18] * r2.y + s_mix[22] * r3.y,
                                           s_mix[2] * s.z + s_mix[10] * r0.z + s_mix[14] * r1.z + s_mix[18] * r2.z + s_mix[22] * r3.z,
                                           s_mix[2] * s.w + s_mix[10] * r0.w + s_mix[14] * r1.w + s_mix[18] * r2.w + s_mix[22] * r3.w);
            const float4 hn3 = make_float4(s_mix[3] * s.x + s_mix[11] * r0.x + s_mix[15] * r1.x + s_mix[19] * r2.x + s_mix[23] * r3.x,
                                           s_mix[3] * s.y + s_mix[11] * r0.y + s_mix[15] * r1.y + s_mix[19] * r2.y + s_mix[23] * r3.y,
                                           s_mix[3] * s.z + s_mix[11] * r0.z + s_mix[15] * r1.z + s_mix[19] * r2.z + s_mix[23] * r3.z,
                                           s_mix[3] * s.w + s_mix[11] * r0.w + s_mix[15] * r1.w + s_mix[19] * r2.w + s_mix[23] * r3.w);
            h4[0 * n4 + i4] = hn0;
            h4[1 * n4 + i4] = hn1;
            h4[2 * n4 + i4] = hn2;
            h4[3 * n4 + i4] = hn3;
            const float4 a = make_float4(
                s_mix[4] * hn0.x + s_mix[5] * hn1.x + s_mix[6] * hn2.x + s_mix[7] * hn3.x,
                s_mix[4] * hn0.y + s_mix[5] * hn1.y + s_mix[6] * hn2.y + s_mix[7] * hn3.y,
                s_mix[4] * hn0.z + s_mix[5] * hn1.z + s_mix[6] * hn2.z + s_mix[7] * hn3.z,
                s_mix[4] * hn0.w + s_mix[5] * hn1.w + s_mix[6] * hn2.w + s_mix[7] * hn3.w);
            reg[k] = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float) D + norm_eps);
    }
    __syncthreads();
    const float inv = s_w[0];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int i4 = k * 256 + tid;
        if (i4 < n4) {
            const float4 nw = nw4[i4];
            const float4 a  = reg[k];
            y4[i4] = make_float4(a.x * inv * nw.x, a.y * inv * nw.y, a.z * inv * nw.z, a.w * inv * nw.w);
        }
    }
}

// Wave 11L: 3-in-1 Fused Prefill mHC (hc_post + hc_proj_rms_sinkhorn + hc_pre_rmsnorm) for T >= 32, hc == 4, D <= 8192!
// Reads d_h_hc [T, 4, D] ONCE instead of 3x (-44% HBM traffic, 3 launches -> 1 launch, 100% alias-safe, 0 B spills!).
template <int MAX_TILES>
__global__ void k_ds41_hc_post_mix_pre_rmsnorm(const float * __restrict__ sub_out,
                                               float * __restrict__ h_hc,
                                               const float * __restrict__ post_in,
                                               const float * __restrict__ comb_in,
                                               const float * __restrict__ pre_in,
                                               const float * __restrict__ hc_fn,
                                               const float * __restrict__ hc_scale,
                                               const float * __restrict__ hc_base,
                                               const float * __restrict__ norm_w,
                                               float * __restrict__ out_pre,
                                               float * __restrict__ out_post,
                                               float * __restrict__ out_comb,
                                               float * __restrict__ out_norm,
                                               int T, int D, int sinkhorn_iters,
                                               float norm_eps, float hc_eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int lane   = (int) threadIdx.x; // 0..31
    const int wid    = (int) threadIdx.y; // 0..7
    const int tid    = wid * WAVE + lane; // 0..255
    const int n4     = D >> 2;
    const int hc_dim = 4 * D;

    __shared__ float4 s_x[256]; // 4,096 B
    __shared__ float  s_ss_hc[8];
    __shared__ float  s_ss_norm[8];
    __shared__ float  s_proj[24];
    __shared__ float  s_mix[24]; // 96 B: [0..3]=post_in, [4..7]=pre_in, [8..23]=comb_in (saves 24 SGPRs, alias-safe!)
    if (tid < 4)       s_mix[tid]      = post_in[(int64_t) t * 4 + tid];
    else if (tid < 8)  s_mix[tid]      = pre_in[(int64_t) t * 4 + (tid - 4)];
    else if (tid < 24) s_mix[tid]      = comb_in[(int64_t) t * 16 + (tid - 8)];
    __syncthreads();

    const float4 * sub4 = (const float4 *) (sub_out + (int64_t) t * D);
    float4 *       h4   = (float4 *)       (h_hc    + (int64_t) t * hc_dim);
    const float4 * nw4  = (const float4 *) norm_w;
    float4 *       y4   = (float4 *)       (out_norm + (int64_t) t * D);

    const int m0 = wid * 3 + 0;
    const int m1 = wid * 3 + 1;
    const int m2 = wid * 3 + 2;
    const float4 * w4_0 = (const float4 *) (hc_fn + (int64_t) m0 * hc_dim);
    const float4 * w4_1 = (const float4 *) (hc_fn + (int64_t) m1 * hc_dim);
    const float4 * w4_2 = (const float4 *) (hc_fn + (int64_t) m2 * hc_dim);

    float4 reg_pre[MAX_TILES];
    float ss_hc = 0.0f;
    float ss_norm = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    auto proj_stream = [&](float4 hn_j, int j, int base4, int cnt) {
        s_x[tid] = hn_j;
        __syncthreads();
        const int w_off = j * n4 + base4;
        for (int i = lane; i < cnt; i += WAVE) {
            const float4 v  = s_x[i];
            const float4 w0 = w4_0[w_off + i];
            const float4 w1 = w4_1[w_off + i];
            const float4 w2 = w4_2[w_off + i];
            a0 += v.x * w0.x + v.y * w0.y + v.z * w0.z + v.w * w0.w;
            a1 += v.x * w1.x + v.y * w1.y + v.z * w1.z + v.w * w1.w;
            a2 += v.x * w2.x + v.y * w2.y + v.z * w2.z + v.w * w2.w;
        }
        __syncthreads();
    };

#pragma unroll
    for (int k = 0; k < MAX_TILES; ++k) {
        const int base4 = k * 256;
        reg_pre[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base4 < n4) {
            const int i4 = base4 + tid;
            float4 hn0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 hn1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 hn2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 hn3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i4 < n4) {
                const float4 s  = sub4[i4];
                const float4 r0 = h4[0 * n4 + i4];
                const float4 r1 = h4[1 * n4 + i4];
                const float4 r2 = h4[2 * n4 + i4];
                const float4 r3 = h4[3 * n4 + i4];
                hn0 = make_float4(s_mix[0] * s.x + s_mix[8]  * r0.x + s_mix[12] * r1.x + s_mix[16] * r2.x + s_mix[20] * r3.x,
                                  s_mix[0] * s.y + s_mix[8]  * r0.y + s_mix[12] * r1.y + s_mix[16] * r2.y + s_mix[20] * r3.y,
                                  s_mix[0] * s.z + s_mix[8]  * r0.z + s_mix[12] * r1.z + s_mix[16] * r2.z + s_mix[20] * r3.z,
                                  s_mix[0] * s.w + s_mix[8]  * r0.w + s_mix[12] * r1.w + s_mix[16] * r2.w + s_mix[20] * r3.w);
                hn1 = make_float4(s_mix[1] * s.x + s_mix[9]  * r0.x + s_mix[13] * r1.x + s_mix[17] * r2.x + s_mix[21] * r3.x,
                                  s_mix[1] * s.y + s_mix[9]  * r0.y + s_mix[13] * r1.y + s_mix[17] * r2.y + s_mix[21] * r3.y,
                                  s_mix[1] * s.z + s_mix[9]  * r0.z + s_mix[13] * r1.z + s_mix[17] * r2.z + s_mix[21] * r3.z,
                                  s_mix[1] * s.w + s_mix[9]  * r0.w + s_mix[13] * r1.w + s_mix[17] * r2.w + s_mix[21] * r3.w);
                hn2 = make_float4(s_mix[2] * s.x + s_mix[10] * r0.x + s_mix[14] * r1.x + s_mix[18] * r2.x + s_mix[22] * r3.x,
                                  s_mix[2] * s.y + s_mix[10] * r0.y + s_mix[14] * r1.y + s_mix[18] * r2.y + s_mix[22] * r3.y,
                                  s_mix[2] * s.z + s_mix[10] * r0.z + s_mix[14] * r1.z + s_mix[18] * r2.z + s_mix[22] * r3.z,
                                  s_mix[2] * s.w + s_mix[10] * r0.w + s_mix[14] * r1.w + s_mix[18] * r2.w + s_mix[22] * r3.w);
                hn3 = make_float4(s_mix[3] * s.x + s_mix[11] * r0.x + s_mix[15] * r1.x + s_mix[19] * r2.x + s_mix[23] * r3.x,
                                  s_mix[3] * s.y + s_mix[11] * r0.y + s_mix[15] * r1.y + s_mix[19] * r2.y + s_mix[23] * r3.y,
                                  s_mix[3] * s.z + s_mix[11] * r0.z + s_mix[15] * r1.z + s_mix[19] * r2.z + s_mix[23] * r3.z,
                                  s_mix[3] * s.w + s_mix[11] * r0.w + s_mix[15] * r1.w + s_mix[19] * r2.w + s_mix[23] * r3.w);
                h4[0 * n4 + i4] = hn0;
                h4[1 * n4 + i4] = hn1;
                h4[2 * n4 + i4] = hn2;
                h4[3 * n4 + i4] = hn3;
                const float4 xp = make_float4(
                    s_mix[4] * hn0.x + s_mix[5] * hn1.x + s_mix[6] * hn2.x + s_mix[7] * hn3.x,
                    s_mix[4] * hn0.y + s_mix[5] * hn1.y + s_mix[6] * hn2.y + s_mix[7] * hn3.y,
                    s_mix[4] * hn0.z + s_mix[5] * hn1.z + s_mix[6] * hn2.z + s_mix[7] * hn3.z,
                    s_mix[4] * hn0.w + s_mix[5] * hn1.w + s_mix[6] * hn2.w + s_mix[7] * hn3.w);
                reg_pre[k] = xp;
                ss_norm += xp.x * xp.x + xp.y * xp.y + xp.z * xp.z + xp.w * xp.w;
                ss_hc   += (hn0.x * hn0.x + hn0.y * hn0.y + hn0.z * hn0.z + hn0.w * hn0.w)
                         + (hn1.x * hn1.x + hn1.y * hn1.y + hn1.z * hn1.z + hn1.w * hn1.w)
                         + (hn2.x * hn2.x + hn2.y * hn2.y + hn2.z * hn2.z + hn2.w * hn2.w)
                         + (hn3.x * hn3.x + hn3.y * hn3.y + hn3.z * hn3.z + hn3.w * hn3.w);
            }
            const int cnt = min(256, n4 - base4);
            proj_stream(hn0, 0, base4, cnt);
            proj_stream(hn1, 1, base4, cnt);
            proj_stream(hn2, 2, base4, cnt);
            proj_stream(hn3, 3, base4, cnt);
        }
    }

    ss_hc   = warp_sum(ss_hc);
    ss_norm = warp_sum(ss_norm);
    a0      = warp_sum(a0);
    a1      = warp_sum(a1);
    a2      = warp_sum(a2);
    if (lane == 0) {
        s_ss_hc[wid]   = ss_hc;
        s_ss_norm[wid] = ss_norm;
        s_proj[m0]     = a0;
        s_proj[m1]     = a1;
        s_proj[m2]     = a2;
    }
    __syncthreads();

    float tot_ss_norm = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_ss_norm += s_ss_norm[w];
    const float inv_norm = rsqrtf(tot_ss_norm / (float) D + norm_eps);
#pragma unroll
    for (int k = 0; k < MAX_TILES; ++k) {
        const int i4 = k * 256 + tid;
        if (i4 < n4) {
            const float4 nw = nw4[i4];
            const float4 xp = reg_pre[k];
            y4[i4] = make_float4(xp.x * inv_norm * nw.x, xp.y * inv_norm * nw.y,
                                 xp.z * inv_norm * nw.z, xp.w * inv_norm * nw.w);
        }
    }

    if (wid == 0) {
        float tot_ss_hc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot_ss_hc += s_ss_hc[w];
        const float inv_rms = rsqrtf(tot_ss_hc / (float) hc_dim + norm_eps);
        const float sc0 = hc_scale[0] * inv_rms;
        const float sc1 = hc_scale[1] * inv_rms;
        const float sc2 = hc_scale[2] * inv_rms;
        const float pv = (lane < 4)  ? s_proj[lane]     : 0.0f;
        const float ov = (lane < 4)  ? s_proj[4 + lane] : 0.0f;
        const float cv = (lane < 16) ? s_proj[8 + lane] : 0.0f;
        ds41_sinkhorn4_warp16(hc_base, sc0, sc1, sc2, pv, ov, cv,
                              out_pre + (int64_t) t * 4,
                              out_post + (int64_t) t * 4,
                              out_comb + (int64_t) t * 16,
                              sinkhorn_iters, hc_eps, lane);
    }
}

// Direct PCIe P2P 2-GPU F32 AllReduce (1-block ~6 us for small decode; 16-block full Gen5 BW for prefill!).
__global__ void k_ds41_p2p_allreduce_f32(float * __restrict__ local_buf,
                                         float * __restrict__ peer_recv,
                                         const float * __restrict__ local_recv,
                                         uint32_t * __restrict__ peer_sig,
                                         uint32_t * __restrict__ local_sig,
                                         int count, int slot, uint32_t epoch) {
    const int tid = (int) threadIdx.x;
    const int bid = (int) blockIdx.x;
    const int nb  = (int) gridDim.x;
    const int n4  = count >> 2;
    const int i0  = (int) (((int64_t) n4 * bid) / nb);
    const int i1  = (int) (((int64_t) n4 * (bid + 1)) / nb);
    const float4 * src4 = (const float4 *) local_buf;
    float4 *       dst4 = (float4 *) peer_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        dst4[i] = src4[i];
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            peer_recv[i] = local_buf[i];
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
    float4 *       loc4 = (float4 *) local_buf;
    const float4 * rcv4 = (const float4 *) local_recv;
    for (int i = i0 + tid; i < i1; i += 512) {
        float4 a = loc4[i];
        float4 b = rcv4[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        loc4[i] = a;
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            local_buf[i] += local_recv[i];
        }
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__global__ void k_ds41_p2p_allreduce_bf16(float * __restrict__ local_buf,
                                          uint16_t * __restrict__ peer_recv,
                                          const uint16_t * __restrict__ local_recv,
                                          uint32_t * __restrict__ peer_sig,
                                          uint32_t * __restrict__ local_sig,
                                          int count, int slot, uint32_t epoch) {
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
        const uint32_t b0 = (uint32_t) f32_to_bf16_rne(v.x) | ((uint32_t) f32_to_bf16_rne(v.y) << 16);
        const uint32_t b1 = (uint32_t) f32_to_bf16_rne(v.z) | ((uint32_t) f32_to_bf16_rne(v.w) << 16);
        dst4[i] = make_uint2(b0, b1);
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            peer_recv[i] = f32_to_bf16_rne(local_buf[i]);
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
        // Symmetric bf16(local) + bf16(peer) guarantees 0-ULP GPU[0] == GPU[1] bit-identity!
        float4 out;
        out.x = bf16_to_f32(f32_to_bf16_rne(v.x)) + bf16_to_f32((uint16_t) (p.x & 0xFFFFu));
        out.y = bf16_to_f32(f32_to_bf16_rne(v.y)) + bf16_to_f32((uint16_t) (p.x >> 16));
        out.z = bf16_to_f32(f32_to_bf16_rne(v.z)) + bf16_to_f32((uint16_t) (p.y & 0xFFFFu));
        out.w = bf16_to_f32(f32_to_bf16_rne(v.w)) + bf16_to_f32((uint16_t) (p.y >> 16));
        loc4[i] = out;
    }
    if (bid == nb - 1) {
        for (int i = (n4 << 2) + tid; i < count; i += 512) {
            local_buf[i] = bf16_to_f32(f32_to_bf16_rne(local_buf[i])) + bf16_to_f32(local_recv[i]);
        }
    }
}

__global__ void k_ds41_dequant_q5k_rows_f32(const uint8_t * __restrict__ raw_q5k,
                                            float * __restrict__ out_f32,
                                            int n_rows) {
    const int row  = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_rows) return;
    const int l    = (int) threadIdx.x; // 0..31
    const uint8_t * blk = raw_q5k + (size_t) row * 176u;
    const uint16_t d16  = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const uint16_t dm16 = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
    const float d    = f16_to_f32(d16);
    const float dmin = f16_to_f32(dm16);
    const uint8_t * s  = blk + 4;
    const uint8_t qh_l = blk[16 + l];
    const uint8_t * qs = blk + 48;
    float * out = out_f32 + (size_t) row * 256u;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint8_t q_l = qs[g * 32 + l];
        const int ib0 = 2 * g;
        const int ib1 = 2 * g + 1;
        uint32_t sc0, mn0, sc1, mn1;
        if (ib0 < 4) {
            sc0 = s[ib0] & 63u;
            mn0 = s[ib0 + 4] & 63u;
            sc1 = s[ib1] & 63u;
            mn1 = s[ib1 + 4] & 63u;
        } else {
            sc0 = (s[ib0 + 4] & 0x0Fu) | ((s[ib0 - 4] >> 6) << 4);
            mn0 = (s[ib0 + 4] >> 4)    | ((s[ib0] >> 6) << 4);
            sc1 = (s[ib1 + 4] & 0x0Fu) | ((s[ib1 - 4] >> 6) << 4);
            mn1 = (s[ib1 + 4] >> 4)    | ((s[ib1] >> 6) << 4);
        }
        const uint32_t q0 = (q_l & 0x0Fu) | (((uint32_t) (qh_l >> ib0) & 1u) << 4);
        const uint32_t q1 = (q_l >> 4)    | (((uint32_t) (qh_l >> ib1) & 1u) << 4);
        out[ib0 * 32 + l] = d * (float) sc0 * (float) q0 - dmin * (float) mn0;
        out[ib1 * 32 + l] = d * (float) sc1 * (float) q1 - dmin * (float) mn1;
    }
}

__global__ void k_ds41_hc_pre(const float * __restrict__ h_in,
                              const float * __restrict__ pre_mix,
                              float * __restrict__ out,
                              int T, int D, int hc) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const float * h = h_in + (int64_t) t * hc * D;
    const float * p = pre_mix + (int64_t) t * hc;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        acc += p[c] * h[(int64_t) c * D + d];
    }
    out[(int64_t) t * D + d] = acc;
}

__global__ void k_ds41_hc_pre_rmsnorm(const float * __restrict__ h_in,
                                      const float * __restrict__ pre_mix,
                                      const float * __restrict__ norm_w,
                                      float * __restrict__ out_norm,
                                      int T, int D, int hc, float norm_eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const float * h = h_in + (int64_t) t * hc * D;
    const float * p = pre_mix + (int64_t) t * hc;
    float * y = out_norm + (int64_t) t * D;

    const float p0 = p[0], p1 = (hc > 1) ? p[1] : 0.0f, p2 = (hc > 2) ? p[2] : 0.0f, p3 = (hc > 3) ? p[3] : 0.0f;
    __shared__ float s_w[8];

    // Fast single-pass register-cached float4 path for D <= 8192 (eliminates y[d] HBM write+read round-trip!)
    if (((D & 3) == 0) && D <= 8192) {
        const int n4 = D >> 2;
        const float4 * h0 = (const float4 *) h;
        const float4 * h1 = (const float4 *) (h + D);
        const float4 * h2 = (const float4 *) (h + 2 * D);
        const float4 * h3 = (const float4 *) (h + 3 * D);
        const float4 * w4 = (const float4 *) norm_w;
        float4 *       y4 = (float4 *) y;
        float4 reg[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 256 + tid;
            if (i < n4) {
                float4 a = h0[i];
                a.x *= p0; a.y *= p0; a.z *= p0; a.w *= p0;
                if (hc > 1) { const float4 b = h1[i]; a.x += p1 * b.x; a.y += p1 * b.y; a.z += p1 * b.z; a.w += p1 * b.w; }
                if (hc > 2) { const float4 b = h2[i]; a.x += p2 * b.x; a.y += p2 * b.y; a.z += p2 * b.z; a.w += p2 * b.w; }
                if (hc > 3) { const float4 b = h3[i]; a.x += p3 * b.x; a.y += p3 * b.y; a.z += p3 * b.z; a.w += p3 * b.w; }
                reg[k] = a;
                ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) s_w[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / (float) D + norm_eps);
        }
        __syncthreads();
        const float inv = s_w[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 256 + tid;
            if (i < n4) {
                const float4 nw = w4[i];
                const float4 a  = reg[k];
                y4[i] = make_float4(a.x * inv * nw.x, a.y * inv * nw.y, a.z * inv * nw.z, a.w * inv * nw.w);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = p0 * h[d];
        if (hc > 1) v += p1 * h[D + d];
        if (hc > 2) v += p2 * h[2 * D + d];
        if (hc > 3) v += p3 * h[3 * D + d];
        y[d] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float) D + norm_eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        y[d] = y[d] * inv * norm_w[d];
    }
}

__global__ void k_ds41_hc_post_vec4(const float * __restrict__ sub_out,
                                    const float * __restrict__ h_res,
                                    const float * __restrict__ post,
                                    const float * __restrict__ comb,
                                    float * __restrict__ h_out,
                                    int T, int D) {
    const int t  = (int) blockIdx.y;
    const int d4 = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = D >> 2;
    if (t >= T || d4 >= n4) return;
    const float4 sub = ((const float4 *) (sub_out + (int64_t) t * D))[d4];
    const float4 * hr = (const float4 *) (h_res + (int64_t) t * 4 * D);
    float4 *       ho = (float4 *)       (h_out + (int64_t) t * 4 * D);
    const float *  po = post + (int64_t) t * 4;
    const float *  cb = comb + (int64_t) t * 16;

    const float4 r0 = hr[0 * n4 + d4];
    const float4 r1 = hr[1 * n4 + d4];
    const float4 r2 = hr[2 * n4 + d4];
    const float4 r3 = hr[3 * n4 + d4];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float pj = po[j];
        const float c0 = cb[0 * 4 + j];
        const float c1 = cb[1 * 4 + j];
        const float c2 = cb[2 * 4 + j];
        const float c3 = cb[3 * 4 + j];
        ho[j * n4 + d4] = make_float4(
            pj * sub.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
            pj * sub.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
            pj * sub.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
            pj * sub.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
    }
}

__global__ void k_ds41_hc_post(const float * __restrict__ sub_out,
                               const float * __restrict__ h_res,
                               const float * __restrict__ post,
                               const float * __restrict__ comb,
                               float * __restrict__ h_out,
                               int T, int D, int hc) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const float sub = sub_out[(int64_t) t * D + d];
    const float * hr = h_res + (int64_t) t * hc * D;
    const float * po = post  + (int64_t) t * hc;
    const float * cb = comb  + (int64_t) t * hc * hc;
    float * ho = h_out + (int64_t) t * hc * D;

    // Load all residual streams into registers first so h_out may safely alias h_res!
    float r[4];
    for (int i = 0; i < hc; ++i) r[i] = hr[(int64_t) i * D + d];

    // Exact DeepSeek-V4.1 transpose: y[j, d] = post[j] * sub[d] + sum_i comb[i, j] * res[i, d]
    for (int j = 0; j < hc; ++j) {
        float acc = po[j] * sub;
        for (int i = 0; i < hc; ++i) {
            acc += cb[i * hc + j] * r[i];
        }
        ho[(int64_t) j * D + d] = acc;
    }
}

__global__ void k_ds41_hc_mean_capture(const float * __restrict__ h_in,
                                       float * __restrict__ d_feats,
                                       int T, int D, int hc,
                                       int n_slots, int slot_idx) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const float * h = h_in + (int64_t) t * hc * D;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) sum += h[(int64_t) c * D + d];
    d_feats[(int64_t) t * n_slots * D + (int64_t) slot_idx * D + d] = sum / (float) hc;
}

// =============================================================================
// 2. Engram Gate & Residual Add
// =============================================================================

__global__ void k_ds41_engram_gate_add(float * __restrict__ h_hc,
                                       const float * __restrict__ kv_out,
                                       const float * __restrict__ gate_w,
                                       int T, int D, int hc, float eps, bool slice_major) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    if (c >= hc || t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;

    float * h = h_hc + ((int64_t) t * hc + c) * D;
    const float * key = slice_major ? (kv_out + ((int64_t) c * T + t) * D)
                                    : (kv_out + ((int64_t) t * (hc + 1) + c) * D);
    const float * val = slice_major ? (kv_out + ((int64_t) hc * T + t) * D)
                                    : (kv_out + ((int64_t) t * (hc + 1) + hc) * D);
    const float * gw  = gate_w + (int64_t) c * D;

    float sh2 = 0.0f, sk2 = 0.0f, sdot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float hv = h[d];
        const float kv = key[d];
        sh2  += hv * hv;
        sk2  += kv * kv;
        sdot += hv * gw[d] * kv;
    }
    sh2  = warp_sum(sh2);
    sk2  = warp_sum(sk2);
    sdot = warp_sum(sdot);
    __shared__ float s_h2[8], s_k2[8], s_dot[8], s_gate;
    if (lane == 0) { s_h2[wid] = sh2; s_k2[wid] = sk2; s_dot[wid] = sdot; }
    __syncthreads();
    if (tid == 0) {
        float th2 = 0.0f, tk2 = 0.0f, tdot = 0.0f;
        for (int w = 0; w < 8; ++w) { th2 += s_h2[w]; tk2 += s_k2[w]; tdot += s_dot[w]; }
        const float rstd = rsqrtf(th2 / (float) D + eps) * rsqrtf(tk2 / (float) D + eps);
        const float dot  = tdot * rstd * rsqrtf((float) D);
        const float mag  = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float ss   = (dot < 0.0f) ? -mag : mag;
        s_gate = 1.0f / (1.0f + expf(-ss));
    }
    __syncthreads();
    const float g = s_gate;
    for (int d = tid; d < D; d += 256) {
        h[d] += g * val[d];
    }
}

// =============================================================================
// 3. Interleaved Tail RoPE, RMSNorm, Compressor Pool2, KV Stores
// =============================================================================

__global__ void k_ds41_rope_interleaved(float * __restrict__ x,
                                        const float * __restrict__ cos_tbl,
                                        const float * __restrict__ sin_tbl,
                                        int T, int n_head, int head_dim, int rope_dim,
                                        int pos_start, int pos_stride, bool inverse,
                                        const int32_t * __restrict__ d_pos_start) {
    if (d_pos_start) pos_start = d_pos_start[0];
    const int half = rope_dim >> 1;
    const int idx  = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * n_head * half;
    if (idx >= total) return;
    const int pair = idx % half;
    const int tmp  = idx / half;
    const int h    = tmp % n_head;
    const int t    = tmp / n_head;
    const int pos  = pos_start + t * pos_stride;
    const float c  = cos_tbl[(int64_t) pos * half + pair];
    const float s  = inverse ? -sin_tbl[(int64_t) pos * half + pair] : sin_tbl[(int64_t) pos * half + pair];
    const int base = head_dim - rope_dim + pair * 2;
    float * ptr    = x + ((int64_t) t * n_head + h) * head_dim + base;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = x0 * c - x1 * s;
    ptr[1] = x0 * s + x1 * c;
}

__global__ void k_ds41_rmsnorm(const float * __restrict__ x,
                               const float * __restrict__ w,
                               float * __restrict__ y,
                               int T, int D, float eps) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const float * xr = x + (int64_t) t * D;
    float * yr = y + (int64_t) t * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        yr[d] = xr[d] * inv * w[d];
    }
}

__global__ void k_ds41_compressor_pool2(const float * __restrict__ kv_in,
                                        const float * __restrict__ score_in,
                                        float * __restrict__ kv_state,
                                        float * __restrict__ score_state,
                                        const float * __restrict__ norm_w,
                                        float * __restrict__ latent_out,
                                        int T, int D, int start_pos, int n_out,
                                        float eps, bool commit_state) {
    // Only process completed groups 0..n_out-1 here (tail save runs in separate kernel to avoid inter-block race on kv_state!)
    const int g = (int) blockIdx.x;
    if (g >= n_out) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const bool start_odd = ((start_pos & 1) != 0);
    float * out_row = latent_out + (int64_t) g * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v0, s0, v1, s1;
        if (start_odd && g == 0) {
            v0 = kv_state[d];
            s0 = score_state[d];
            v1 = kv_in[d];
            s1 = score_in[d];
        } else {
            const int i0 = start_odd ? (2 * g - 1) : (2 * g);
            const int i1 = i0 + 1;
            v0 = kv_in[(int64_t) i0 * D + d];
            s0 = score_in[(int64_t) i0 * D + d];
            v1 = kv_in[(int64_t) i1 * D + d];
            s1 = score_in[(int64_t) i1 * D + d];
        }
        const float m  = fmaxf(s0, s1);
        const float e0 = expf(s0 - m);
        const float e1 = expf(s1 - m);
        const float pv = (v0 * e0 + v1 * e1) / (e0 + e1);
        out_row[d] = pv;
        ss += pv * pv;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        out_row[d] = out_row[d] * inv * norm_w[d];
    }
}

__global__ void k_ds41_compressor_save_tail(const float * __restrict__ kv_in,
                                            const float * __restrict__ score_in,
                                            float * __restrict__ kv_state,
                                            float * __restrict__ score_state,
                                            int T, int D) {
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D || T <= 0) return;
    const int tail = T - 1;
    kv_state[d]    = kv_in[(int64_t) tail * D + d];
    score_state[d] = score_in[(int64_t) tail * D + d];
}

__global__ void k_ds41_kv_ring_store(const float * __restrict__ kv_f32,
                                     uint16_t * __restrict__ ring_f16,
                                     int T, int D, int start_pos, int window_size) {
    const int t = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    // Only need the last min(T, window_size) tokens when T > window_size
    if (T > window_size && t < T - window_size) return;
    const int slot = (start_pos + t) % window_size;
    ring_f16[(int64_t) slot * D + d] = f32_to_f16(kv_f32[(int64_t) t * D + d]);
}

__global__ void k_ds41_kv_ring_store_batched(const float * const * __restrict__ kv_f32_ptrs,
                                             uint16_t * const * __restrict__ ring_f16_ptrs,
                                             int n_layers, int T, int D, int start_pos, int window_size) {
    const int il = (int) blockIdx.z;
    const int t  = (int) blockIdx.y;
    const int d  = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (il >= n_layers || t >= T || d >= D) return;
    if (T > window_size && t < T - window_size) return;
    const float * src = kv_f32_ptrs[il];
    uint16_t *    dst = ring_f16_ptrs[il];
    if (!src || !dst) return;
    const int slot = (start_pos + t) % window_size;
    dst[(int64_t) slot * D + d] = f32_to_f16(src[(int64_t) t * D + d]);
}

__global__ void k_ds41_f32_to_f16_store(const float * __restrict__ src_f32,
                                        uint16_t * __restrict__ dst_f16,
                                        int n_rows, int D, int dst_row_offset) {
    const int r = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || d >= D) return;
    dst_f16[(int64_t) (dst_row_offset + r) * D + d] = f32_to_f16(src_f32[(int64_t) r * D + d]);
}

// =============================================================================
// 4. Lightning Indexer: Scores + Two-Level Candidates + Exact Radix Top-K
// =============================================================================

// Grid: ((compress_len + 63) / 64, T), Block: (128) = 4 warps (RDNA Wave32).
// High-throughput 64-key tiled Lightning Indexer: loads Q[t, h, 0..127] ONCE per 64 keys (64x less Q DRAM traffic!),
// supports early causal skip AND L20 two-level candidate-mask skip (16x extra skip at 262K on L24/28/32/36!), 0 B spills!
__global__ __launch_bounds__(128, 3)
void k_ds41_indexer_scores_tiled128(const float * __restrict__ q,
                                    const uint16_t * __restrict__ k_cache,
                                    const float * __restrict__ weights,
                                    const uint8_t * __restrict__ cand_mask,
                                    float * __restrict__ out_scores,
                                    int T, int compress_len,
                                    int n_head_loc, float w_scale,
                                    int start_pos, int ratio,
                                    int cand_block_size) {
    const int c_base = (int) blockIdx.x * 64;
    const int t      = (int) blockIdx.y;
    if (c_base >= compress_len || t >= T) return;

    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;    // 0..31
    const int wid  = tid >> 5;    // 0..3

    float * out_row = out_scores + (int64_t) t * compress_len + c_base;
    const int valid_k = min(64, compress_len - c_base);

    // 1. Exact causal early-exit & partial-tile clamp (when ratio > 0): keys c >= (start_pos + t + 1) / ratio are strictly future!
    int causal_k = valid_k;
    if (ratio > 0) {
        const int comp_len_t = (start_pos + t + 1) / ratio;
        if (c_base >= comp_len_t) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
        causal_k = min(valid_k, comp_len_t - c_base);
    }

    // 2. Exact two-level block-packed candidate-mask early-exit (L24/28/32/36): skip tile if all 64 keys are masked out!
    const int cbs = (cand_block_size > 0) ? cand_block_size : 1;
    const int cand_stride = (compress_len + cbs - 1) / cbs;
    const uint8_t * cm_row = cand_mask ? (cand_mask + (int64_t) t * cand_stride) : nullptr;
    if (cm_row) {
        int my_cand = (tid < valid_k) ? (int) (cm_row[(c_base + tid) / cbs] != 0) : 0;
        if (!__syncthreads_or(my_cand)) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
    }

    // 3. Cooperatively load K tile [64, 128] FP16 -> LDS with +2 uint16 padding (stride 130 = 65 banks -> 0 bank conflicts!)
    __shared__ uint16_t s_k[64][130];
    __shared__ float    s_q[4][128];
    __shared__ float    s_sum[4][64];

    for (int i = tid; i < 64 * 128; i += 128) {
        const int ki = i >> 7;
        const int d  = i & 127;
        s_k[ki][d] = (ki < valid_k) ? k_cache[(int64_t) (c_base + ki) * 128 + d] : (uint16_t) 0u;
    }
    __syncthreads();

    const float * qt = q + (int64_t) t * n_head_loc * 128;
    const float * wt = weights + (int64_t) t * n_head_loc;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool do0 = (lane < causal_k) && (!cm_row || cm_row[(c_base + lane) / cbs] != 0);
    const bool do1 = ((lane + 32) < causal_k) && (!cm_row || cm_row[(c_base + lane + 32) / cbs] != 0);

    // 4. Each warp streams its subset of heads ONCE into s_q[wid][0..127] and scores all 64 keys (64x Q reuse!)
    for (int h = wid; h < n_head_loc; h += 4) {
        const float * qh = qt + (int64_t) h * 128;
        s_q[wid][lane +  0] = qh[lane +  0];
        s_q[wid][lane + 32] = qh[lane + 32];
        s_q[wid][lane + 64] = qh[lane + 64];
        s_q[wid][lane + 96] = qh[lane + 96];
        __builtin_amdgcn_wave_barrier();

        const float ws = wt[h] * w_scale;
        if (do0 || do1) {
            float d0 = 0.0f;
            float d1 = 0.0f;
            const uint16_t * p0 = &s_k[lane][0];
            const uint16_t * p1 = &s_k[lane + 32][0];
#pragma unroll 4
            for (int d = 0; d < 128; d += 4) {
                const float q0 = s_q[wid][d + 0];
                const float q1 = s_q[wid][d + 1];
                const float q2 = s_q[wid][d + 2];
                const float q3 = s_q[wid][d + 3];
                if (do0) {
                    d0 = fmaf(q0, f16_to_f32(p0[d + 0]), d0);
                    d0 = fmaf(q1, f16_to_f32(p0[d + 1]), d0);
                    d0 = fmaf(q2, f16_to_f32(p0[d + 2]), d0);
                    d0 = fmaf(q3, f16_to_f32(p0[d + 3]), d0);
                }
                if (do1) {
                    d1 = fmaf(q0, f16_to_f32(p1[d + 0]), d1);
                    d1 = fmaf(q1, f16_to_f32(p1[d + 1]), d1);
                    d1 = fmaf(q2, f16_to_f32(p1[d + 2]), d1);
                    d1 = fmaf(q3, f16_to_f32(p1[d + 3]), d1);
                }
            }
            if (do0 && d0 > 0.0f) acc0 = fmaf(d0, ws, acc0);
            if (do1 && d1 > 0.0f) acc1 = fmaf(d1, ws, acc1);
        }
    }

    s_sum[wid][lane]      = acc0;
    s_sum[wid][lane + 32] = acc1;
    __syncthreads();

    if (tid < valid_k) {
        out_row[tid] = s_sum[0][tid] + s_sum[1][tid] + s_sum[2][tid] + s_sum[3][tid];
    }
}

// Wave 11J: 190-TFLOPS RDNA4 FP16-WMMA 64-Key Tiled Lightning Indexer (head_dim == 128, T >= 16)!
// Grid: ((compress_len + 63) / 64, T), Block: (32, 4) -> 4 warps x 16 keys/warp.
// 8 FP16 WMMAs/warp + warp-butterfly head reduction -> ~8x faster than scalar FMA, 20.5 KB LDS, 0 B spills!
__global__ __launch_bounds__(128, 2)
void k_ds41_indexer_scores_wmma128(const float * __restrict__ q,
                                              const uint16_t * __restrict__ k_cache,
                                              const float * __restrict__ weights,
                                              const uint8_t * __restrict__ cand_mask,
                                              float * __restrict__ out_scores,
                                              int T, int compress_len,
                                              int n_head_loc, float w_scale,
                                              int start_pos, int ratio,
                                              int cand_block_size) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using ds41_f32x8 = float __attribute__((ext_vector_type(8)));
    using ds41_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    auto f32x2_to_f16x2 = [](float a, float b) -> uint32_t {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u;
        memcpy(&u, &h2, sizeof(u));
        return u;
    };
    const int c_base = (int) blockIdx.x * 64;
    const int t      = (int) blockIdx.y;
    if (c_base >= compress_len || t >= T) return;

    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..3
    const int tid  = warp * 32 + lane;  // 0..127
    const int r    = lane & 15;
    const int h    = lane >> 4;

    float * out_row = out_scores + (int64_t) t * compress_len + c_base;
    const int valid_k = min(64, compress_len - c_base);

    // 1. Exact causal early-exit
    if (ratio > 0) {
        const int comp_len_t = (start_pos + t + 1) / ratio;
        if (c_base >= comp_len_t) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
    }

    // 2. Exact two-level block-packed candidate-mask early-exit
    const int cbs = (cand_block_size > 0) ? cand_block_size : 1;
    const int cand_stride = (compress_len + cbs - 1) / cbs;
    const uint8_t * cm_row = cand_mask ? (cand_mask + (int64_t) t * cand_stride) : nullptr;
    if (cm_row) {
        const int my_cand = (tid < valid_k) ? (int) (cm_row[(c_base + tid) / cbs] != 0) : 0;
        if (!__syncthreads_or(my_cand)) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
    }

    __shared__ uint16_t s_k[64][128]; // 16,384 B (XOR swizzled by (ki & 7) * 8)
    __shared__ uint16_t s_q[16][128]; //  4,096 B (XOR swizzled by (hi & 7) * 8)
    __shared__ float    s_w[16];      //     64 B

    // Load K[64, 128] FP16 ONCE via coalesced 128-bit uint4 reads (8 loads/thread, lean VGPRs -> 0 B spills!)
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
        const int idx4 = it * 128 + tid;
        const int ki   = idx4 >> 4;
        const int c8   = (idx4 & 15) * 8;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (ki < valid_k) kv = *((const uint4 *) (k_cache + (int64_t) (c_base + ki) * 128 + c8));
        *((uint4 *) (&s_k[ki][c8 ^ ((ki & 7) * 8)])) = kv;
    }

    const float * qt = q + (int64_t) t * n_head_loc * 128;
    const float * wt = weights + (int64_t) t * n_head_loc;
    const int sw_r = (r & 7) * 8;
    const int comp_len_t = (ratio > 0) ? min(compress_len, (start_pos + t + 1) / ratio) : compress_len;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int h0 = 0; h0 < n_head_loc; h0 += 16) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx4 = it * 128 + tid;
            const int hi   = idx4 >> 4;
            const int c8   = (idx4 & 15) * 8;
            uint4 qh = make_uint4(0u, 0u, 0u, 0u);
            if (h0 + hi < n_head_loc) {
                const float4 * qp4 = (const float4 *) (qt + (int64_t) (h0 + hi) * 128 + c8);
                const float4 qa = qp4[0], qb = qp4[1];
                qh = make_uint4(
                    f32x2_to_f16x2(qa.x, qa.y), f32x2_to_f16x2(qa.z, qa.w),
                    f32x2_to_f16x2(qb.x, qb.y), f32x2_to_f16x2(qb.z, qb.w));
            }
            *((uint4 *) (&s_q[hi][c8 ^ ((hi & 7) * 8)])) = qh;
        }
        if (tid < 16) {
            s_w[tid] = (h0 + tid < n_head_loc) ? (wt[h0 + tid] * w_scale) : 0.0f;
        }
        __syncthreads();

        ds41_f32x8 d = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const int k_row = warp * 16 + r;
#pragma unroll 2
        for (int kt = 0; kt < 8; ++kt) {
            const int d_sw = (kt * 16 + h * 8) ^ sw_r;
            const ds41_f16x8 a_f = __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_k[k_row][d_sw])));
            const ds41_f16x8 b_f = __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_q[r][d_sw])));
            d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_f, b_f, d);
            __builtin_amdgcn_sched_barrier(0);
        }

        const float ws = s_w[r];
        auto red16 = [&](float x) -> float {
            float v = (x > 0.0f) ? (x * ws) : 0.0f;
            v += __shfl_xor(v, 8, WAVE);
            v += __shfl_xor(v, 4, WAVE);
            v += __shfl_xor(v, 2, WAVE);
            v += __shfl_xor(v, 1, WAVE);
            return v;
        };
        a0 += red16(d[0]); a1 += red16(d[1]); a2 += red16(d[2]); a3 += red16(d[3]);
        a4 += red16(d[4]); a5 += red16(d[5]); a6 += red16(d[6]); a7 += red16(d[7]);
        if (h0 + 16 < n_head_loc) __syncthreads();
    }

    if (r == 0) {
        const int k_base = warp * 16 + h * 8;
        auto wr_k = [&](int i, float val) {
            const int k_loc = k_base + i;
            if (k_loc < valid_k) {
                const int c_idx = c_base + k_loc;
                const bool ok_c = (c_idx < comp_len_t) && (!cm_row || cm_row[c_idx / cbs] != 0);
                out_row[k_loc] = ok_c ? val : 0.0f;
            }
        };
        wr_k(0, a0); wr_k(1, a1); wr_k(2, a2); wr_k(3, a3);
        wr_k(4, a4); wr_k(5, a5); wr_k(6, a6); wr_k(7, a7);
    }
#endif
}

// Generic fallback for non-128 head_dim
__global__ void k_ds41_indexer_scores(const float * __restrict__ q,
                                      const uint16_t * __restrict__ k_cache,
                                      const float * __restrict__ weights,
                                      float * __restrict__ out_scores,
                                      int T, int compress_len,
                                      int n_head_loc, int head_dim, float w_scale) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    if (c >= compress_len || t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE; // 0..3

    __shared__ float s_k[128];
    if (tid < head_dim) {
        s_k[tid] = f16_to_f32(k_cache[(int64_t) c * head_dim + tid]);
    }
    __syncthreads();

    const float * qt = q + (int64_t) t * n_head_loc * head_dim;
    const float * wt = weights + (int64_t) t * n_head_loc;

    float h_acc = 0.0f;
    for (int h = wid; h < n_head_loc; h += 4) {
        const float * qh = qt + (int64_t) h * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += WAVE) {
            dot += qh[d] * s_k[d];
        }
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            h_acc += dot * (wt[h] * w_scale);
        }
    }
    __shared__ float s_sum[4];
    if (lane == 0) s_sum[wid] = h_acc;
    __syncthreads();
    if (tid == 0) {
        out_scores[(int64_t) t * compress_len + c] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    }
}

// Helper device function: exact 4-pass 8-bit radix-select to find K-th largest ordered uint32 key
// among N items via callback key_fn(idx). Runs cooperatively across 256 threads with 1 KB LDS!
template <typename KeyFn>
__device__ uint32_t dev_radix_select_kth(int N, int K, KeyFn key_fn, uint32_t * s_hist) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0u;
    int rem_k = K; // 1-based rank of K-th largest remaining

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        s_hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < N; i += 256) {
            const uint32_t k = key_fn(i);
            if ((k & mask) == prefix) {
                const uint32_t b = (k >> shift) & 0xFFu;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = (int) s_hist[b];
                if (acc + cnt >= rem_k) {
                    chosen = (uint32_t) b;
                    rem_k -= acc;
                    break;
                }
                acc += cnt;
            }
            s_hist[0] = prefix | (chosen << shift);
            s_hist[1] = (uint32_t) rem_k;
        }
        __syncthreads();
        prefix = s_hist[0];
        rem_k  = (int) s_hist[1];
        __syncthreads(); // Ensure all warps read s_hist[0..1] before next pass zeros s_hist!
    }
    return prefix;
}

// Two-level candidate block selection (layer 20: block_size=8, topk_blocks=2048).
// Outputs block-packed mask [T, num_blocks] (1 byte per block_size keys -> 8x less VRAM & traffic!).
// Grid: (T), Block: (256).
__global__ void k_ds41_indexer_candidates(const float * __restrict__ scores,
                                          uint8_t * __restrict__ out_cand_mask,
                                          int T, int compress_len,
                                          int start_pos, int ratio,
                                          int block_size, int topk_blocks) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int comp_len_t = (start_pos + t + 1) / ratio;
    const int bs = (block_size > 0) ? block_size : 1;
    const int num_blocks = (compress_len + bs - 1) / bs;
    uint8_t * mask_row = out_cand_mask + (int64_t) t * num_blocks;
    const float * sc_row = scores + (int64_t) t * compress_len;

    // Fast path: all blocks fit within topk_blocks -> every reachable block is kept!
    if (num_blocks <= topk_blocks) {
        for (int b = tid; b < num_blocks; b += 256) {
            mask_row[b] = (b * bs < comp_len_t) ? (uint8_t) 1 : (uint8_t) 0;
        }
        return;
    }

    const int last_blk = (comp_len_t > 0) ? ((comp_len_t - 1) / bs) : -1;
    constexpr uint32_t K_PINF = 0xFFFFFFFFu;
    constexpr uint32_t K_NINF = 0x00000000u;
    auto blk_key = [&](int b) -> uint32_t {
        if (b == last_blk) return K_PINF;
        const int beg = b * bs;
        if (beg >= comp_len_t) return K_NINF;
        const int end = min(beg + bs, comp_len_t);
        float mx = -3.4e38f;
        for (int c = beg; c < end; ++c) mx = fmaxf(mx, sc_row[c]);
        return float_to_ordered_u32(mx);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt;
    const uint32_t pivot = dev_radix_select_kth(num_blocks, topk_blocks, blk_key, s_hist);
    const uint32_t ninf_k = K_NINF;

    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    // First pass: mark strictly greater than pivot (and > -inf)
    for (int b = tid; b < num_blocks; b += 256) {
        const uint32_t k = blk_key(b);
        const bool keep = (k > pivot) && (k > ninf_k);
        if (keep) atomicAdd(&s_cnt, 1u);
        mask_row[b] = keep ? (uint8_t) 1 : (uint8_t) 0;
    }
    __syncthreads();

    // Second pass: fill ties at pivot up to topk_blocks
    if (pivot > ninf_k) {
        for (int b = tid; b < num_blocks; b += 256) {
            const uint32_t k = blk_key(b);
            if (k == pivot) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if ((int) pos < topk_blocks) {
                    mask_row[b] = 1;
                }
            }
        }
    }
}

// Exact GPU Radix-Select Top-K (out_k <= 512) + ascending bitonic sort in LDS.
// Grid: (T), Block: (256).
__global__ void k_ds41_indexer_topk(const float * __restrict__ scores,
                                    const uint8_t * __restrict__ cand_mask,
                                    int32_t * __restrict__ out_topk,
                                    int T, int compress_len,
                                    int start_pos, int ratio, int out_k,
                                    int cand_block_size) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int comp_len_t = (start_pos + t + 1) / ratio;
    const int cbs = (cand_block_size > 0) ? cand_block_size : 1;
    const int cand_stride = (compress_len + cbs - 1) / cbs;
    const bool cbs_pow2 = ((cbs & (cbs - 1)) == 0);
    const int cbs_shift = cbs_pow2 ? (__ffs(cbs) - 1) : 0;
    const float * sc_row = scores + (int64_t) t * compress_len;
    const uint8_t * cm_row = cand_mask ? (cand_mask + (int64_t) t * cand_stride) : nullptr;
    int32_t * out_row = out_topk + (int64_t) t * out_k;

    // Fast path when compress_len <= out_k (all positions up to 512/1024 fit without selection!)
    if (compress_len <= out_k && !cm_row) {
        for (int i = tid; i < out_k; i += 256) {
            out_row[i] = (i < comp_len_t) ? i : -1;
        }
        return;
    }

    constexpr uint32_t K_NINF = 0x00000000u;

    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_idx[512];
    __shared__ int32_t  s_cblks[2048];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_nblk;

    // Fast path for two-level candidate-masked layers (L24/28/32/36 at long context):
    // compact <=2048 active candidate block IDs once in LDS so all 6 radix/collect passes only scan <=16K keys!
    bool use_compact_cands = false;
    int  n_compact_keys    = 0;
    if (cm_row && cand_stride > 256) {
        if (tid == 0) s_nblk = 0u;
        __syncthreads();
        const int max_b = (comp_len_t + cbs - 1) / cbs;
        const int lim_b = (max_b < cand_stride) ? max_b : cand_stride;
        for (int b = tid; b < lim_b; b += 256) {
            if (cm_row[b] != 0) {
                const uint32_t pos = atomicAdd(&s_nblk, 1u);
                if (pos < 2048u) s_cblks[pos] = b;
            }
        }
        __syncthreads();
        if (s_nblk <= 2048u) {
            use_compact_cands = true;
            n_compact_keys    = (int) s_nblk * cbs;
        }
    }

    if (tid == 0) s_cnt = 0u;
    for (int i = tid; i < 512; i += 256) s_idx[i] = 0x7FFFFFFF;
    __syncthreads();

    if (use_compact_cands) {
        if (n_compact_keys > 0) {
            auto cand_c = [&](int j) -> int {
                const int bi = cbs_pow2 ? (j >> cbs_shift) : (j / cbs);
                const int lo = cbs_pow2 ? (j & (cbs - 1))  : (j % cbs);
                return s_cblks[bi] * cbs + lo;
            };
            auto cand_key = [&](int j) -> uint32_t {
                const int c = cand_c(j);
                if (c >= comp_len_t) return K_NINF;
                return float_to_ordered_u32(sc_row[c]);
            };
            const uint32_t pivot = dev_radix_select_kth(n_compact_keys, out_k, cand_key, s_hist);
            if (tid == 0) s_cnt = 0u;
            __syncthreads();
            for (int j = tid; j < n_compact_keys; j += 256) {
                const int c = cand_c(j);
                if (c < comp_len_t && float_to_ordered_u32(sc_row[c]) > pivot) {
                    const uint32_t p = atomicAdd(&s_cnt, 1u);
                    if ((int) p < out_k) s_idx[p] = c;
                }
            }
            __syncthreads();
            for (int j = tid; j < n_compact_keys; j += 256) {
                const int c = cand_c(j);
                if (c < comp_len_t && float_to_ordered_u32(sc_row[c]) == pivot) {
                    const uint32_t p = atomicAdd(&s_cnt, 1u);
                    if ((int) p < out_k) s_idx[p] = c;
                }
            }
            __syncthreads();
        }
    } else {
        auto pos_key = [&](int c) -> uint32_t {
            if (c >= comp_len_t) return K_NINF;
            if (cm_row) {
                const int b = cbs_pow2 ? (c >> cbs_shift) : (c / cbs);
                if (cm_row[b] == 0) return K_NINF;
            }
            return float_to_ordered_u32(sc_row[c]);
        };

        const uint32_t pivot = dev_radix_select_kth(compress_len, out_k, pos_key, s_hist);
        if (tid == 0) s_cnt = 0u;
        __syncthreads();

        // Pass 1: collect strictly > pivot
        for (int c = tid; c < compress_len; c += 256) {
            if (pos_key(c) > pivot) {
                const uint32_t p = atomicAdd(&s_cnt, 1u);
                if ((int) p < out_k) s_idx[p] = (c < comp_len_t) ? c : 0x7FFFFFFF;
            }
        }
        __syncthreads();

        // Pass 2: collect == pivot up to out_k
        for (int c = tid; c < compress_len; c += 256) {
            if (pos_key(c) == pivot) {
                const uint32_t p = atomicAdd(&s_cnt, 1u);
                if ((int) p < out_k) s_idx[p] = (c < comp_len_t) ? c : 0x7FFFFFFF;
            }
        }
        __syncthreads();
    }

    // Sort 512 entries ascending via 9-stage bitonic sort (256 threads handle 256 compare-exchanges/stage!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = ((tid / j) * (j * 2)) + (tid % j);
            const int ixj = i ^ j;
            const bool asc = ((i & k) == 0);
            const int32_t a = s_idx[i];
            const int32_t b = s_idx[ixj];
            if ((asc && a > b) || (!asc && a < b)) {
                s_idx[i]   = b;
                s_idx[ixj] = a;
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < out_k; i += 256) {
        const int32_t v = s_idx[i];
        out_row[i] = (v < comp_len_t) ? v : -1;
    }
}

// =============================================================================
// 5. Unified Sparse + Sliding-Window Latent Attention (head_dim=512, K==V,
//    8 heads/block cooperative KV sharing, attn_sink, FUSED inverse tail RoPE!)
// =============================================================================

// Wave 11L: Vectorized 4-KV-per-barrier Sparse+SWA Attention + Split-KV Flash-Decoding for T <= 16!
// - Loads 4 KV rows simultaneously via coalesced 128-bit uint4 loads (8x wider transactions, 4x fewer barriers!).
// - Split-KV saturates all 64 R9700 CUs during T=1..8 speculative verify (~4-5x faster than 1-KV scalar loop!).
__device__ __forceinline__ void ds41_unpack_f16x8_to_s4(const uint4 hv, float * dst8) {
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &hv.x, 4); memcpy(&h1, &hv.y, 4);
    memcpy(&h2, &hv.z, 4); memcpy(&h3, &hv.w, 4);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    ((float4 *) dst8)[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    ((float4 *) dst8)[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void k_ds41_sparse_swa_attn_splitkv(const float * __restrict__ q_f32,
                                               const float * __restrict__ cur_kv_f32,
                                               const uint16_t * __restrict__ window_ring_f16,
                                               const uint16_t * __restrict__ compress_kv_f16,
                                               const int32_t * __restrict__ topk_idxs,
                                               float * __restrict__ partial_o,
                                               float * __restrict__ partial_ml,
                                               int T, int n_head_loc, int start_pos,
                                               int window_size, int n_topk,
                                               float softmax_scale, int n_splits) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE; // 0..7
    const int h    = (int) blockIdx.x * 8 + wid;
    const int t    = (int) blockIdx.y;
    const int sp   = (int) blockIdx.z;
    if (t >= T || sp >= n_splits) return;
    const bool valid_h = (h < n_head_loc);

    const int q_pos   = start_pos + t;
    const int win_beg = max(0, q_pos - window_size + 1);
    const int n_swa   = q_pos - win_beg + 1;
    const int n_sp    = (n_topk > 0 && compress_kv_f16 && topk_idxs) ? n_topk : 0;
    const int n_total = n_swa + n_sp;
    const int chunk   = (n_total + n_splits - 1) / n_splits;
    const int kv0     = sp * chunk;
    const int kv1     = min(n_total, kv0 + chunk);

    const int64_t slot_id = ((int64_t) sp * T + t) * n_head_loc + h;
    if (kv0 >= kv1) {
        if (valid_h && lane == 0) {
            partial_ml[slot_id * 2 + 0] = -1e30f;
            partial_ml[slot_id * 2 + 1] = 0.0f;
        }
        return;
    }

    float q0[8], q1[8], o0[8], o1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; }
    if (valid_h) {
        const float * qh = q_f32 + ((int64_t) t * n_head_loc + h) * 512;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            q0[j] = qh[d0];
            q1[j] = qh[d0 + 1];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { q0[j] = 0.0f; q1[j] = 0.0f; }
    }

    const int32_t * row_idx = (n_sp > 0) ? (topk_idxs + (int64_t) t * n_topk) : nullptr;
    __shared__ float s_kv[4][512]; // 8,192 B
    const int r4 = tid >> 6;       // 0..3
    const int c8 = (tid & 63) * 8; // 0, 8, ..., 504

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int base = kv0; base < kv1; base += 4) {
        bool ok4 = false;
        if (lane < 4) {
            const int idx = base + lane;
            if (idx < kv1) {
                if (idx < n_swa) ok4 = true;
                else ok4 = (row_idx[idx - n_swa] >= 0);
            }
        }
        const uint32_t vmask = (uint32_t) __ballot(ok4) & 0xFu;
        if (vmask == 0u) continue;

        if ((vmask >> r4) & 1u) {
            const int idx = base + r4;
            if (idx < n_swa) {
                const int p = win_beg + idx;
                if (p < start_pos) {
                    const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512 + c8;
                    ds41_unpack_f16x8_to_s4(*((const uint4 *) src), &s_kv[r4][c8]);
                } else {
                    const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 512 + c8);
                    float4 * dp4 = (float4 *) (&s_kv[r4][c8]);
                    dp4[0] = sp4[0];
                    dp4[1] = sp4[1];
                }
            } else {
                const int32_t cidx = row_idx[idx - n_swa];
                const uint16_t * src = compress_kv_f16 + (int64_t) cidx * 512 + c8;
                ds41_unpack_f16x8_to_s4(*((const uint4 *) src), &s_kv[r4][c8]);
            }
        }
        __syncthreads();

        if (valid_h) {
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                if (!((vmask >> rr) & 1u)) continue;
                const float * kv = s_kv[rr];
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d0 = (j * 32 + lane) * 2;
                    dot += q0[j] * kv[d0] + q1[j] * kv[d0 + 1];
                }
                dot = warp_sum(dot) * softmax_scale;
                const float new_max = fmaxf(m_max, dot);
                const float scale_old = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
                const float p = expf(dot - new_max);
                l_sum = l_sum * scale_old + p;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d0 = (j * 32 + lane) * 2;
                    o0[j] = o0[j] * scale_old + p * kv[d0];
                    o1[j] = o1[j] * scale_old + p * kv[d0 + 1];
                }
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        if (lane == 0) {
            partial_ml[slot_id * 2 + 0] = m_max;
            partial_ml[slot_id * 2 + 1] = l_sum;
        }
        float * po = partial_o + slot_id * 512;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            po[d0]     = o0[j];
            po[d0 + 1] = o1[j];
        }
    }
}

__global__ void k_ds41_sparse_swa_attn_splitkv_reduce(const float * __restrict__ partial_o,
                                                      const float * __restrict__ partial_ml,
                                                      const float * __restrict__ attn_sink,
                                                      const float * __restrict__ cos_tbl,
                                                      const float * __restrict__ sin_tbl,
                                                      float * __restrict__ out_f32,
                                                      int T, int n_head_loc, int start_pos,
                                                      int n_splits, int group_heads) {
    const int h   = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int tid = (int) threadIdx.x; // 0..255 -> pair (2*tid, 2*tid + 1) across 512 dims!
    if (h >= n_head_loc || t >= T) return;

    const int64_t ht_stride = (int64_t) T * n_head_loc;
    const int64_t ht_off    = (int64_t) t * n_head_loc + h;

    float m_all = -1e30f;
    float ms[8], ls[8];
    for (int s = 0; s < n_splits; ++s) {
        const int64_t sid = (int64_t) s * ht_stride + ht_off;
        ms[s] = partial_ml[sid * 2 + 0];
        ls[s] = partial_ml[sid * 2 + 1];
        if (ls[s] > 0.0f && ms[s] > m_all) m_all = ms[s];
    }

    float l_all = 0.0f;
    float ws[8];
    for (int s = 0; s < n_splits; ++s) {
        ws[s] = (ls[s] > 0.0f) ? expf(ms[s] - m_all) : 0.0f;
        l_all += ls[s] * ws[s];
    }
    const float sink = attn_sink[h];
    const float denom = l_all + ((m_all > -1e29f) ? expf(sink - m_all) : 1.0f);
    const float inv_l = (denom > 0.0f && m_all > -1e29f) ? (1.0f / denom) : 0.0f;

    const int d0 = tid * 2;
    float v0 = 0.0f, v1 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        if (ws[s] > 0.0f) {
            const float * po = partial_o + ((int64_t) s * ht_stride + ht_off) * 512;
            v0 += ws[s] * po[d0];
            v1 += ws[s] * po[d0 + 1];
        }
    }
    v0 *= inv_l;
    v1 *= inv_l;

    // Fused inverse interleaved RoPE on dims [448..511] (tid in [224..255], pair = tid - 224)!
    if (tid >= 224) {
        const int pair  = tid - 224;
        const int q_pos = start_pos + t;
        const float c = cos_tbl[(int64_t) q_pos * 32 + pair];
        const float s = sin_tbl[(int64_t) q_pos * 32 + pair];
        const float r0 =  v0 * c + v1 * s;
        const float r1 = -v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }

    float * oh = (group_heads > 0)
                     ? (out_f32 + (((int64_t) (h / group_heads) * T + t) * group_heads + (h % group_heads)) * 512)
                     : (out_f32 + ((int64_t) t * n_head_loc + h) * 512);
    oh[d0]     = v0;
    oh[d0 + 1] = v1;
}

// Grid: ((n_head_loc + 7) / 8, T), Block: (256) = 8 warps (1 warp per head!).
// Vectorized 4-KV-at-a-time coalesced uint4 loads (also accelerates DSpark bidirectional draft attention!).
__global__ void k_ds41_sparse_swa_attn(const float * __restrict__ q_f32,
                                       const float * __restrict__ cur_kv_f32,
                                       const uint16_t * __restrict__ window_ring_f16,
                                       const uint16_t * __restrict__ compress_kv_f16,
                                       const int32_t * __restrict__ topk_idxs,
                                       const float * __restrict__ attn_sink,
                                       const float * __restrict__ cos_tbl,
                                       const float * __restrict__ sin_tbl,
                                       float * __restrict__ out_f32,
                                       int T, int n_head_loc, int start_pos,
                                       int window_size, int n_topk,
                                       float softmax_scale,
                                       bool is_dspark_draft, int ring_end_pos,
                                       int group_heads,
                                       const int32_t * __restrict__ d_dyn_pos) {
    if (d_dyn_pos) {
        start_pos    = d_dyn_pos[0];
        ring_end_pos = d_dyn_pos[1];
    }
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE; // 0..7
    const int h    = (int) blockIdx.x * 8 + wid;
    const int t    = (int) blockIdx.y;
    if (t >= T) return;
    const bool valid_h = (h < n_head_loc);

    float q0[8], q1[8], o0[8], o1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; }

    if (valid_h) {
        const float * qh = q_f32 + ((int64_t) t * n_head_loc + h) * 512;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            q0[j] = qh[d0];
            q1[j] = qh[d0 + 1];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { q0[j] = 0.0f; q1[j] = 0.0f; }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ float s_kv[4][512]; // 8,192 B
    const int r4 = tid >> 6;       // 0..3
    const int c8 = (tid & 63) * 8; // 0, 8, ..., 504

    auto attend_row = [&](const float * kv) {
        if (!valid_h) return;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            dot += q0[j] * kv[d0] + q1[j] * kv[d0 + 1];
        }
        dot = warp_sum(dot) * softmax_scale;
        const float new_max = fmaxf(m_max, dot);
        const float scale_old = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p = expf(dot - new_max);
        l_sum = l_sum * scale_old + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            o0[j] = o0[j] * scale_old + p * kv[d0];
            o1[j] = o1[j] * scale_old + p * kv[d0 + 1];
        }
        m_max = new_max;
    };

    if (!is_dspark_draft) {
        const int q_pos   = start_pos + t;
        const int win_beg = max(0, q_pos - window_size + 1);
        const int n_swa   = q_pos - win_beg + 1;
        const int n_sp    = (n_topk > 0 && compress_kv_f16 && topk_idxs) ? n_topk : 0;
        const int n_total = n_swa + n_sp;
        const int32_t * row_idx = (n_sp > 0) ? (topk_idxs + (int64_t) t * n_topk) : nullptr;
        for (int base = 0; base < n_total; base += 4) {
            bool ok4 = false;
            if (lane < 4) {
                const int idx = base + lane;
                if (idx < n_total) ok4 = (idx < n_swa) ? true : (row_idx[idx - n_swa] >= 0);
            }
            const uint32_t vmask = (uint32_t) __ballot(ok4) & 0xFu;
            if (vmask == 0u) continue;
            if ((vmask >> r4) & 1u) {
                const int idx = base + r4;
                if (idx < n_swa) {
                    const int p = win_beg + idx;
                    if (p < start_pos) {
                        const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512 + c8;
                        ds41_unpack_f16x8_to_s4(*((const uint4 *) src), &s_kv[r4][c8]);
                    } else {
                        const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 512 + c8);
                        float4 * dp4 = (float4 *) (&s_kv[r4][c8]);
                        dp4[0] = sp4[0]; dp4[1] = sp4[1];
                    }
                } else {
                    const int32_t cidx = row_idx[idx - n_swa];
                    const uint16_t * src = compress_kv_f16 + (int64_t) cidx * 512 + c8;
                    ds41_unpack_f16x8_to_s4(*((const uint4 *) src), &s_kv[r4][c8]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                if ((vmask >> rr) & 1u) attend_row(s_kv[rr]);
            }
            __syncthreads();
        }
    } else {
        // DSpark bidirectional draft attention: vectorized 4-KV-per-barrier over ring + draft tokens!
        const int win_beg = max(0, ring_end_pos - window_size + 1);
        const int n_ring  = (ring_end_pos >= win_beg) ? (ring_end_pos - win_beg + 1) : 0;
        const int n_total = n_ring + T;
        for (int base = 0; base < n_total; base += 4) {
            const int cnt = min(4, n_total - base);
            if (r4 < cnt) {
                const int idx = base + r4;
                if (idx < n_ring) {
                    const int p = win_beg + idx;
                    const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512 + c8;
                    ds41_unpack_f16x8_to_s4(*((const uint4 *) src), &s_kv[r4][c8]);
                } else {
                    const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (idx - n_ring) * 512 + c8);
                    float4 * dp4 = (float4 *) (&s_kv[r4][c8]);
                    dp4[0] = sp4[0]; dp4[1] = sp4[1];
                }
            }
            __syncthreads();
            for (int rr = 0; rr < cnt; ++rr) attend_row(s_kv[rr]);
            __syncthreads();
        }
    }

    if (valid_h) {
        const float sink = attn_sink[h];
        const float denom = l_sum + expf(sink - m_max);
        const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o0[j] *= inv_l;
            o1[j] *= inv_l;
        }
        // Fused inverse interleaved RoPE on j=7 (EXACTLY dims [448..511], pair = lane!)
        const int q_pos = start_pos + t;
        const float c = cos_tbl[(int64_t) q_pos * 32 + lane];
        const float s = sin_tbl[(int64_t) q_pos * 32 + lane];
        const float r0 =  o0[7] * c + o1[7] * s;
        const float r1 = -o0[7] * s + o1[7] * c;
        o0[7] = r0;
        o1[7] = r1;

        float * oh = (group_heads > 0)
                         ? (out_f32 + (((int64_t) (h / group_heads) * T + t) * group_heads + (h % group_heads)) * 512)
                         : (out_f32 + ((int64_t) t * n_head_loc + h) * 512);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            oh[d0]     = o0[j];
            oh[d0 + 1] = o1[j];
        }
    }
}

// Wave 11J: Native RDNA4 GFX12 FP16 WMMA Sparse+SWA Latent Attention (D=512, H_kv=1, K==V)!
// Grid: ((n_head_loc + 31) / 32, T), Block: (32, 4) = 128 threads (4 Wave32 warps).
// - w_h = warp >> 1 (2 x 16-head groups = 32 heads/block -> loads KV tile ONCE for all 32 heads!)
// - w_d = warp & 1  (2 x 256-dim halves -> 16 WMMA tiles = 128 VGPRs/lane, 0 B register spills!)
// - Exact 32.0 KB unioned LDS (s_kv.K[32][512] / s_kv.V_T[512][32]) -> 2 blocks/CU!
// - 100% in-warp online softmax + exact attn_sink + fused inverse interleaved RoPE on dims [448..511]!
// Wave 11L: 8-Warp Resident-Q Single-Pass-KV (BKV=16) 32-Head RDNA4 FP8-E4M3 WMMA Sparse+SWA Attention!
// - 383-TFLOPs native FP8 WMMA (2x FP16) + 29.3 KB LDS (< 32 KB -> 2 workgroups/CU = 16 waves/CU)!
// - 1 warp reads 1 full 512-dim KV row -> 100% in-warp per-row FP8 scale (0 extra barriers, exact V-scale absorbed into P)!
// - Resident FP8 q_reg[8] = only 16 VGPRs -> 0 B private register spills!
__launch_bounds__(256, 2)
__global__ void k_ds41_sparse_swa_attn_wmma_fp8(const float * __restrict__ q_f32,
                                                const float * __restrict__ cur_kv_f32,
                                                const uint16_t * __restrict__ cur_kv_f16,
                                                const uint16_t * __restrict__ window_ring_f16,
                                                const uint16_t * __restrict__ compress_kv_f16,
                                                const int32_t * __restrict__ topk_idxs,
                                                const float * __restrict__ attn_sink,
                                                const float * __restrict__ cos_tbl,
                                                const float * __restrict__ sin_tbl,
                                                float * __restrict__ out_f32,
                                                int T, int n_head_loc, int start_pos,
                                                int window_size, int n_topk,
                                                float softmax_scale, int group_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using ds41_f32x8 = float __attribute__((ext_vector_type(8)));
    using ds41_i32x2 = int32_t __attribute__((ext_vector_type(2)));
    auto pack4_fp8 = [](float a, float b, float c, float d) -> uint32_t {
        uint32_t r = 0u;
        r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, r, false);
        r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
        return r;
    };
    auto f16x2_to_f32x2 = [](uint32_t u) -> float2 {
        __half2 h2;
        memcpy(&h2, &u, sizeof(h2));
        return __half22float2(h2);
    };

    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7
    const int r    = lane & 15;         // 0..15 (head within 16-head group)
    const int h    = lane >> 4;         // 0 or 1
    const int w_h  = warp >> 2;         // 0 or 1 (2 head-groups = 32 heads/blk)
    const int w_d  = warp & 3;          // 0..3 (4 x 128-dim slices)
    const int head = (int) blockIdx.x * 32 + w_h * 16 + r;
    const int t    = (int) blockIdx.y;
    if (t >= T) return;
    const bool valid_h = (head < n_head_loc);

    const int q_pos   = start_pos + t;
    const int win_beg = max(0, q_pos - window_size + 1);
    const int n_swa   = q_pos - win_beg + 1;
    const int n_sp    = (n_topk > 0 && compress_kv_f16 && topk_idxs) ? n_topk : 0;
    const int n_total = n_swa + n_sp;
    const int32_t * row_idx = (n_sp > 0) ? (topk_idxs + (int64_t) t * n_topk) : nullptr;

    const float * q_row = valid_h ? (q_f32 + ((int64_t) t * n_head_loc + head) * 512) : q_f32;
    const ds41_f32x8 z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const ds41_i32x2 zi = { 0, 0 };
    const int d_base = w_d * 128;

    ds41_f32x8 o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = z8;

    // Preload ALL 128 dims of Q for this warp ONCE into 16 VGPRs in FP8-E4M3 with per-128-dim scale!
    float q_amax = 0.0f;
    if (valid_h) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            const float4 * qp4 = (const float4 *) (q_row + d_off);
            const float4 qa = qp4[0], qb = qp4[1];
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
        }
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 16, WAVE));
    const float q_inv   = (q_amax > 0.0f) ? (448.0f / q_amax) : 0.0f;
    const float q_scale = q_amax * (1.0f / 448.0f);

    ds41_i32x2 q_reg[8];
    if (valid_h) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            const float4 * qp4 = (const float4 *) (q_row + d_off);
            const float4 qa = qp4[0], qb = qp4[1];
            q_reg[kt] = {
                (int32_t) pack4_fp8(qa.x * q_inv, qa.y * q_inv, qa.z * q_inv, qa.w * q_inv),
                (int32_t) pack4_fp8(qb.x * q_inv, qb.y * q_inv, qb.z * q_inv, qb.w * q_inv)
            };
        }
    } else {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) q_reg[kt] = zi;
    }

    float m_max   = -1e30f;
    float l_sum   = 0.0f;
    float o_scale = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = softmax_scale * LOG2E;
    const int sw_r = r * 8;

    // Total LDS = 8,192 + 12,288 + 8,704 + 132 = 29,316 B (< 32 KB -> 2 workgroups/CU = 16 waves/CU!)
    __shared__ uint8_t  s_k[16][512];         //  8,192 B (0-conflict XOR by (rr & 15) * 8)
    __shared__ uint8_t  s_v_t[512][24];       // 12,288 B (stride 24 = 0-conflict ds_load_b64!)
    __shared__ float    s_red[2][4][16][17];  //  8,704 B
    __shared__ float    s_kv_sc[16];          //     64 B (exact per-row KV FP8 scale!)
    __shared__ int32_t  s_cidx[16];           //     64 B
    __shared__ uint32_t s_valid_mask;         //      4 B

    // 1 warp (32 lanes) loads ALL 512 dims of 1 KV row (16 elems/lane) -> 100% in-warp amax with ZERO barrier!
    const int d16 = lane * 16;
    auto load_kv16_f32 = [&](int base, int rr, float v[16]) {
        const int idx = base + rr;
        if (idx < n_swa) {
            const int p = win_beg + idx;
            if (p < start_pos) {
                const uint4 * src = (const uint4 *) (window_ring_f16 + (int64_t) (p % window_size) * 512 + d16);
                const uint4 a = src[0], b = src[1];
                float2 f;
                f = f16x2_to_f32x2(a.x); v[ 0] = f.x; v[ 1] = f.y;
                f = f16x2_to_f32x2(a.y); v[ 2] = f.x; v[ 3] = f.y;
                f = f16x2_to_f32x2(a.z); v[ 4] = f.x; v[ 5] = f.y;
                f = f16x2_to_f32x2(a.w); v[ 6] = f.x; v[ 7] = f.y;
                f = f16x2_to_f32x2(b.x); v[ 8] = f.x; v[ 9] = f.y;
                f = f16x2_to_f32x2(b.y); v[10] = f.x; v[11] = f.y;
                f = f16x2_to_f32x2(b.z); v[12] = f.x; v[13] = f.y;
                f = f16x2_to_f32x2(b.w); v[14] = f.x; v[15] = f.y;
                return;
            } else if (cur_kv_f16) {
                const uint4 * src = (const uint4 *) (cur_kv_f16 + (int64_t) (p - start_pos) * 512 + d16);
                const uint4 a = src[0], b = src[1];
                float2 f;
                f = f16x2_to_f32x2(a.x); v[ 0] = f.x; v[ 1] = f.y;
                f = f16x2_to_f32x2(a.y); v[ 2] = f.x; v[ 3] = f.y;
                f = f16x2_to_f32x2(a.z); v[ 4] = f.x; v[ 5] = f.y;
                f = f16x2_to_f32x2(a.w); v[ 6] = f.x; v[ 7] = f.y;
                f = f16x2_to_f32x2(b.x); v[ 8] = f.x; v[ 9] = f.y;
                f = f16x2_to_f32x2(b.y); v[10] = f.x; v[11] = f.y;
                f = f16x2_to_f32x2(b.z); v[12] = f.x; v[13] = f.y;
                f = f16x2_to_f32x2(b.w); v[14] = f.x; v[15] = f.y;
                return;
            } else {
                const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 512 + d16);
                const float4 f0 = sp4[0], f1 = sp4[1], f2 = sp4[2], f3 = sp4[3];
                v[ 0] = f0.x; v[ 1] = f0.y; v[ 2] = f0.z; v[ 3] = f0.w;
                v[ 4] = f1.x; v[ 5] = f1.y; v[ 6] = f1.z; v[ 7] = f1.w;
                v[ 8] = f2.x; v[ 9] = f2.y; v[10] = f2.z; v[11] = f2.w;
                v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
                return;
            }
        }
        if (idx < n_total) {
            const int32_t cidx = s_cidx[rr];
            if (cidx >= 0) {
                const uint4 * src = (const uint4 *) (compress_kv_f16 + (int64_t) cidx * 512 + d16);
                const uint4 a = src[0], b = src[1];
                float2 f;
                f = f16x2_to_f32x2(a.x); v[ 0] = f.x; v[ 1] = f.y;
                f = f16x2_to_f32x2(a.y); v[ 2] = f.x; v[ 3] = f.y;
                f = f16x2_to_f32x2(a.z); v[ 4] = f.x; v[ 5] = f.y;
                f = f16x2_to_f32x2(a.w); v[ 6] = f.x; v[ 7] = f.y;
                f = f16x2_to_f32x2(b.x); v[ 8] = f.x; v[ 9] = f.y;
                f = f16x2_to_f32x2(b.y); v[10] = f.x; v[11] = f.y;
                f = f16x2_to_f32x2(b.z); v[12] = f.x; v[13] = f.y;
                f = f16x2_to_f32x2(b.w); v[14] = f.x; v[15] = f.y;
                return;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = 0.0f;
    };

    const int rr0 = warp * 2;
    const int rr1 = rr0 + 1;

    for (int base = 0; base < n_total; base += 16) {
        if (warp == 0) {
            const int idx = base + lane;
            int32_t ci = -1;
            bool ok_kv = false;
            if (lane < 16) {
                if (idx < n_swa) {
                    ok_kv = true;
                } else if (idx < n_total) {
                    ci = row_idx[idx - n_swa];
                    ok_kv = (ci >= 0);
                }
                s_cidx[lane] = ci;
            }
            const uint32_t mask = (uint32_t) __ballot(ok_kv) & 0xFFFFu;
            if (lane == 0) s_valid_mask = mask;
        }
        __syncthreads();
        const uint32_t vmask = s_valid_mask;
        if (vmask == 0u) continue;

        auto quant_row = [&](int rr, uint4 & out_fp8) {
            if (!((vmask >> rr) & 1u)) {
                out_fp8 = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) s_kv_sc[rr] = 0.0f;
                return;
            }
            float v[16];
            load_kv16_f32(base, rr, v);
            float mx = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(v[j]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, WAVE));
            if (lane == 0) s_kv_sc[rr] = mx * (1.0f / 448.0f);
            const float inv = (mx > 0.0f) ? (448.0f / mx) : 0.0f;
            out_fp8 = make_uint4(
                pack4_fp8(v[ 0] * inv, v[ 1] * inv, v[ 2] * inv, v[ 3] * inv),
                pack4_fp8(v[ 4] * inv, v[ 5] * inv, v[ 6] * inv, v[ 7] * inv),
                pack4_fp8(v[ 8] * inv, v[ 9] * inv, v[10] * inv, v[11] * inv),
                pack4_fp8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
        };
        uint4 ka, kb;
        quant_row(rr0, ka);
        quant_row(rr1, kb);

        const int sw0 = rr0 * 8;
        const int sw1 = rr1 * 8;
        *((uint2 *) (&s_k[rr0][ d16      ^ sw0])) = make_uint2(ka.x, ka.y);
        *((uint2 *) (&s_k[rr0][(d16 + 8) ^ sw0])) = make_uint2(ka.z, ka.w);
        *((uint2 *) (&s_k[rr1][ d16      ^ sw1])) = make_uint2(kb.x, kb.y);
        *((uint2 *) (&s_k[rr1][(d16 + 8) ^ sw1])) = make_uint2(kb.z, kb.w);

        auto store_vt4 = [&](int d0, uint32_t a, uint32_t b) {
            const uint32_t p01 = __builtin_amdgcn_perm(b, a, 0x05010400u);
            const uint32_t p23 = __builtin_amdgcn_perm(b, a, 0x07030602u);
            *((uint16_t *) (&s_v_t[d0 + 0][rr0])) = (uint16_t) (p01 & 0xFFFFu);
            *((uint16_t *) (&s_v_t[d0 + 1][rr0])) = (uint16_t) (p01 >> 16);
            *((uint16_t *) (&s_v_t[d0 + 2][rr0])) = (uint16_t) (p23 & 0xFFFFu);
            *((uint16_t *) (&s_v_t[d0 + 3][rr0])) = (uint16_t) (p23 >> 16);
        };
        store_vt4(d16 +  0, ka.x, kb.x);
        store_vt4(d16 +  4, ka.y, kb.y);
        store_vt4(d16 +  8, ka.z, kb.z);
        store_vt4(d16 + 12, ka.w, kb.w);
        __syncthreads();

        // Step B: 4-Way Split-D QK using Resident FP8 q_reg[0..7] (8 x 383-TFLOPs FP8 WMMAs/warp!)
        ds41_f32x8 s0 = z8;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            const int d_sw  = d_off ^ sw_r;
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                __builtin_bit_cast(ds41_i32x2, *((const uint2 *) (&s_k[r][d_sw]))), q_reg[kt], s0);
            if ((kt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }

        const int kl0 = h * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[w_h][w_d][r][kl0 + i] = s0[i] * q_scale;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum0 = (s_red[w_h][0][r][kl0 + i] + s_red[w_h][1][r][kl0 + i])
                             + (s_red[w_h][2][r][kl0 + i] + s_red[w_h][3][r][kl0 + i]);
            s0[i] = (valid_h && ((vmask >> (kl0 + i)) & 1u)) ? (sum0 * s_kv_sc[kl0 + i] * scale_log2e) : -1e30f;
        }

        const float m_loc = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                                  fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE));
        const float m_new = fmaxf(m_max, m_blk);
        const float alpha = (base == 0 || m_new <= -1e29f) ? 0.0f : exp2f(m_max - m_new);

        const float e0 = (s0[0] > -1e29f) ? exp2f(s0[0] - m_new) : 0.0f;
        const float e1 = (s0[1] > -1e29f) ? exp2f(s0[1] - m_new) : 0.0f;
        const float e2 = (s0[2] > -1e29f) ? exp2f(s0[2] - m_new) : 0.0f;
        const float e3 = (s0[3] > -1e29f) ? exp2f(s0[3] - m_new) : 0.0f;
        const float e4 = (s0[4] > -1e29f) ? exp2f(s0[4] - m_new) : 0.0f;
        const float e5 = (s0[5] > -1e29f) ? exp2f(s0[5] - m_new) : 0.0f;
        const float e6 = (s0[6] > -1e29f) ? exp2f(s0[6] - m_new) : 0.0f;
        const float e7 = (s0[7] > -1e29f) ? exp2f(s0[7] - m_new) : 0.0f;
        const float l_loc = (e0 + e1) + (e2 + e3) + (e4 + e5) + (e6 + e7);
        const float l_blk = l_loc + __shfl_xor(l_loc, 16, WAVE);
        l_sum = l_sum * alpha + l_blk;
        m_max = m_new;

        const float w0 = e0 * s_kv_sc[kl0 + 0];
        const float w1 = e1 * s_kv_sc[kl0 + 1];
        const float w2 = e2 * s_kv_sc[kl0 + 2];
        const float w3 = e3 * s_kv_sc[kl0 + 3];
        const float w4 = e4 * s_kv_sc[kl0 + 4];
        const float w5 = e5 * s_kv_sc[kl0 + 5];
        const float w6 = e6 * s_kv_sc[kl0 + 6];
        const float w7 = e7 * s_kv_sc[kl0 + 7];
        const float w_loc = fmaxf(fmaxf(fmaxf(w0, w1), fmaxf(w2, w3)),
                                  fmaxf(fmaxf(w4, w5), fmaxf(w6, w7)));
        const float w_max   = fmaxf(w_loc, __shfl_xor(w_loc, 16, WAVE));
        const float p_sc    = w_max * (1.0f / 448.0f);
        const float prev_sc = (base > 0) ? (alpha * o_scale) : 0.0f;
        const float new_sc  = fmaxf(p_sc, prev_sc * 1e-6f);
        const float p_inv   = (new_sc > 0.0f) ? (1.0f / new_sc) : 0.0f;
        const ds41_i32x2 P0 = {
            (int32_t) pack4_fp8(w0 * p_inv, w1 * p_inv, w2 * p_inv, w3 * p_inv),
            (int32_t) pack4_fp8(w4 * p_inv, w5 * p_inv, w6 * p_inv, w7 * p_inv)
        };
        if (base > 0 && prev_sc > 0.0f && new_sc > 0.0f) {
            const float r_sc = prev_sc / new_sc;
            if (r_sc != 1.0f) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[dt][i] *= r_sc;
                }
            }
        }
        o_scale = new_sc;

        const int k_base = h * 8;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = d_base + dt * 16 + r;
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                __builtin_bit_cast(ds41_i32x2, *((const uint2 *) (&s_v_t[d][k_base]))), P0, o_acc[dt]);
            if ((dt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    if (valid_h) {
        const float sink_log2 = attn_sink[head] * LOG2E;
        const float denom = l_sum + ((m_max > -1e29f) ? exp2f(sink_log2 - m_max) : 1.0f);
        const float inv_l = (denom > 0.0f && m_max > -1e29f) ? (o_scale / denom) : 0.0f;
        float * o_row = (group_heads > 0)
                            ? (out_f32 + (((int64_t) (head / group_heads) * T + t) * group_heads + (head % group_heads)) * 512)
                            : (out_f32 + ((int64_t) t * n_head_loc + head) * 512);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = d_base + dt * 16 + h * 8;
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = o_acc[dt][i] * inv_l;
            if (w_d == 3 && dt >= 4) {
                const int rp_base = (dt - 4) * 8 + h * 4;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int rp = rp_base + p;
                    const float c = cos_tbl[(int64_t) q_pos * 32 + rp];
                    const float s = sin_tbl[(int64_t) q_pos * 32 + rp];
                    const float a0 = v[2 * p + 0];
                    const float a1 = v[2 * p + 1];
                    v[2 * p + 0] =  a0 * c + a1 * s;
                    v[2 * p + 1] = -a0 * s + a1 * c;
                }
            }
            float4 * op4 = (float4 *) (o_row + d0);
            op4[0] = make_float4(v[0], v[1], v[2], v[3]);
            op4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
#else
    (void) q_f32; (void) cur_kv_f32; (void) cur_kv_f16; (void) window_ring_f16;
    (void) compress_kv_f16; (void) topk_idxs; (void) attn_sink; (void) cos_tbl; (void) sin_tbl;
    (void) out_f32; (void) T; (void) n_head_loc; (void) start_pos; (void) window_size; (void) n_topk;
    (void) softmax_scale;
#endif
}

__launch_bounds__(256, 1)
// Wave 11L: 8-Warp Resident-Q Single-Pass-KV (BKV=16) 32-Head RDNA4 FP16-WMMA Sparse+SWA Attention!
// - Zero-conflict s_v_t[512][24] + separate s_red (only 2 barriers/tile!) + direct group-major output (zero transpose)!
__global__ void k_ds41_sparse_swa_attn_wmma(const float * __restrict__ q_f32,
                                            const float * __restrict__ cur_kv_f32,
                                            const uint16_t * __restrict__ cur_kv_f16,
                                            const uint16_t * __restrict__ window_ring_f16,
                                            const uint16_t * __restrict__ compress_kv_f16,
                                            const int32_t * __restrict__ topk_idxs,
                                            const float * __restrict__ attn_sink,
                                            const float * __restrict__ cos_tbl,
                                            const float * __restrict__ sin_tbl,
                                            float * __restrict__ out_f32,
                                            int T, int n_head_loc, int start_pos,
                                            int window_size, int n_topk,
                                            float softmax_scale, int group_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using ds41_f32x8 = float __attribute__((ext_vector_type(8)));
    using ds41_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    auto f32x2_to_f16x2 = [](float a, float b) -> uint32_t {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u;
        memcpy(&u, &h2, sizeof(u));
        return u;
    };
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;  // 0..255
    const int r    = lane & 15;         // 0..15 (head within 16-head group)
    const int h    = lane >> 4;         // 0 or 1
    const int w_h  = warp >> 2;         // 0 or 1 (2 head-groups = 32 heads/blk)
    const int w_d  = warp & 3;          // 0..3 (4 x 128-dim slices)
    const int head = (int) blockIdx.x * 32 + w_h * 16 + r;
    const int t    = (int) blockIdx.y;
    if (t >= T) return;
    const bool valid_h = (head < n_head_loc);

    const int q_pos   = start_pos + t;
    const int win_beg = max(0, q_pos - window_size + 1);
    const int n_swa   = q_pos - win_beg + 1;
    const int n_sp    = (n_topk > 0 && compress_kv_f16 && topk_idxs) ? n_topk : 0;
    const int n_total = n_swa + n_sp;
    const int32_t * row_idx = (n_sp > 0) ? (topk_idxs + (int64_t) t * n_topk) : nullptr;

    const float * q_row = valid_h ? (q_f32 + ((int64_t) t * n_head_loc + head) * 512) : q_f32;
    const ds41_f32x8 z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint4      z4 = make_uint4(0u, 0u, 0u, 0u);
    const int d_base = w_d * 128;

    ds41_f32x8 o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = z8;

    // Preload ALL 128 dims of Q for this warp ONCE into 32 VGPRs (0 global Q reloads, 0 LDS for Q!)
    const int sw_r = (r & 7) * 8;
    ds41_f16x8 q_reg[8];
    if (valid_h) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            const float4 * qp4 = (const float4 *) (q_row + d_off);
            const float4 qa = qp4[0], qb = qp4[1];
            const uint4 qh = make_uint4(
                f32x2_to_f16x2(qa.x, qa.y), f32x2_to_f16x2(qa.z, qa.w),
                f32x2_to_f16x2(qb.x, qb.y), f32x2_to_f16x2(qb.z, qb.w));
            q_reg[kt] = __builtin_bit_cast(ds41_f16x8, qh);
        }
    } else {
        const ds41_f16x8 zf = __builtin_bit_cast(ds41_f16x8, z4);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) q_reg[kt] = zf;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = softmax_scale * LOG2E;

    __shared__ uint16_t s_k[16][512];         // 16,384 B (XOR swizzled by (kv & 7) * 8)
    __shared__ float    s_red[2][4][16][17];  //  8,704 B (separate from s_k -> eliminates 1 barrier/tile!)
    __shared__ uint16_t s_v_t[512][24];       // 24,576 B (0-conflict ds_load_b128!)

    const int col_w  = lane & 7;             // 0..7 -> 8 adjacent lanes = 128 B full cache-line coalesced global load!
    const int kv_q   = (lane >> 3) * 2;      // 0, 2, 4, 6 -> 4 distinct rr columns per Wave32!
    const int c8     = (warp * 8 + col_w) * 8; // 0, 8, ..., 504 (exact bijection with 8 warps x 8 cols = 64!)

    auto load_kv8 = [&](int base, int rr) -> uint4 {
        const int idx = base + rr;
        if (idx < n_swa) {
            const int p = win_beg + idx;
            if (p < start_pos) {
                const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512 + c8;
                return *((const uint4 *) src);
            } else if (cur_kv_f16) {
                const uint16_t * src = cur_kv_f16 + (int64_t) (p - start_pos) * 512 + c8;
                return *((const uint4 *) src);
            } else {
                const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 512 + c8);
                const float4 fa = sp4[0], fb = sp4[1];
                return make_uint4(
                    f32x2_to_f16x2(fa.x, fa.y), f32x2_to_f16x2(fa.z, fa.w),
                    f32x2_to_f16x2(fb.x, fb.y), f32x2_to_f16x2(fb.z, fb.w));
            }
        }
        if (idx < n_total) {
            const int32_t cidx = row_idx[idx - n_swa];
            if (cidx >= 0) {
                const uint16_t * src = compress_kv_f16 + (int64_t) cidx * 512 + c8;
                return *((const uint4 *) src);
            }
        }
        return z4;
    };

    for (int base = 0; base < n_total; base += 16) {
        bool ok_kv = false;
        if (lane < 16) {
            const int idx = base + lane;
            if (idx < n_swa) ok_kv = true;
            else if (idx < n_total) ok_kv = (row_idx[idx - n_swa] >= 0);
        }
        const uint32_t vmask = (uint32_t) __ballot(ok_kv) & 0xFFFFu;
        if (vmask == 0u) continue;

        // Step A: SINGLE-PASS coalesced 128-bit FP16 load + 0-CONFLICT XOR-permuted s_v_t store (32-way -> 0-way!)
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int rr = it * 8 + kv_q;
            const uint4 ha = ((vmask >> (rr + 0)) & 1u) ? load_kv8(base, rr + 0) : z4;
            const uint4 hb = ((vmask >> (rr + 1)) & 1u) ? load_kv8(base, rr + 1) : z4;
            *((uint4 *) (&s_k[rr + 0][c8 ^ (((rr + 0) & 7) * 8)])) = ha;
            *((uint4 *) (&s_k[rr + 1][c8 ^ (((rr + 1) & 7) * 8)])) = hb;
            uint32_t p0 = __builtin_amdgcn_perm(hb.x, ha.x, 0x05040100u);
            uint32_t p1 = __builtin_amdgcn_perm(hb.x, ha.x, 0x07060302u);
            uint32_t p2 = __builtin_amdgcn_perm(hb.y, ha.y, 0x05040100u);
            uint32_t p3 = __builtin_amdgcn_perm(hb.y, ha.y, 0x07060302u);
            uint32_t p4 = __builtin_amdgcn_perm(hb.z, ha.z, 0x05040100u);
            uint32_t p5 = __builtin_amdgcn_perm(hb.z, ha.z, 0x07060302u);
            uint32_t p6 = __builtin_amdgcn_perm(hb.w, ha.w, 0x05040100u);
            uint32_t p7 = __builtin_amdgcn_perm(hb.w, ha.w, 0x07060302u);
            auto cswap = [](bool c, uint32_t & a, uint32_t & b) {
                uint32_t ta = c ? b : a, tb = c ? a : b; a = ta; b = tb;
            };
            const bool sw4 = (col_w & 4) != 0;
            cswap(sw4, p0, p4); cswap(sw4, p1, p5); cswap(sw4, p2, p6); cswap(sw4, p3, p7);
            const bool sw2 = (col_w & 2) != 0;
            cswap(sw2, p0, p2); cswap(sw2, p1, p3); cswap(sw2, p4, p6); cswap(sw2, p5, p7);
            const bool sw1 = (col_w & 1) != 0;
            cswap(sw1, p0, p1); cswap(sw1, p2, p3); cswap(sw1, p4, p5); cswap(sw1, p6, p7);
            *((uint32_t *) (&s_v_t[c8 + (0 ^ col_w)][rr])) = p0;
            *((uint32_t *) (&s_v_t[c8 + (1 ^ col_w)][rr])) = p1;
            *((uint32_t *) (&s_v_t[c8 + (2 ^ col_w)][rr])) = p2;
            *((uint32_t *) (&s_v_t[c8 + (3 ^ col_w)][rr])) = p3;
            *((uint32_t *) (&s_v_t[c8 + (4 ^ col_w)][rr])) = p4;
            *((uint32_t *) (&s_v_t[c8 + (5 ^ col_w)][rr])) = p5;
            *((uint32_t *) (&s_v_t[c8 + (6 ^ col_w)][rr])) = p6;
            *((uint32_t *) (&s_v_t[c8 + (7 ^ col_w)][rr])) = p7;
        }
        __syncthreads();

        // Step B: 4-Way Split-D QK using Resident q_reg[0..7] (ONLY 8 FP16 WMMAs/warp, 0 global Q reads!)
        ds41_f32x8 s0 = z8;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            const int d_sw = d_off ^ sw_r;
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_k[r][d_sw]))), q_reg[kt], s0);
            if ((kt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }

        // Step B2: Exact 4-D-warp partial sum in dedicated s_red[2][4][16][17] (ZERO barrier before write!)
        const int kl0 = h * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[w_h][w_d][r][kl0 + i] = s0[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum0 = (s_red[w_h][0][r][kl0 + i] + s_red[w_h][1][r][kl0 + i])
                             + (s_red[w_h][2][r][kl0 + i] + s_red[w_h][3][r][kl0 + i]);
            s0[i] = (valid_h && ((vmask >> (kl0 + i)) & 1u)) ? (sum0 * scale_log2e) : -1e30f;
        }

        // Step C: Exact 100% In-Warp Online Softmax!
        const float m_loc = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                                  fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE));
        const float m_new = fmaxf(m_max, m_blk);
        const float alpha = (base == 0 || m_new <= -1e29f) ? 0.0f : exp2f(m_max - m_new);

        const float e0 = (s0[0] > -1e29f) ? exp2f(s0[0] - m_new) : 0.0f;
        const float e1 = (s0[1] > -1e29f) ? exp2f(s0[1] - m_new) : 0.0f;
        const float e2 = (s0[2] > -1e29f) ? exp2f(s0[2] - m_new) : 0.0f;
        const float e3 = (s0[3] > -1e29f) ? exp2f(s0[3] - m_new) : 0.0f;
        const float e4 = (s0[4] > -1e29f) ? exp2f(s0[4] - m_new) : 0.0f;
        const float e5 = (s0[5] > -1e29f) ? exp2f(s0[5] - m_new) : 0.0f;
        const float e6 = (s0[6] > -1e29f) ? exp2f(s0[6] - m_new) : 0.0f;
        const float e7 = (s0[7] > -1e29f) ? exp2f(s0[7] - m_new) : 0.0f;
        const float l_loc = (e0 + e1) + (e2 + e3) + (e4 + e5) + (e6 + e7);
        const uint4 pw = make_uint4(
            f32x2_to_f16x2(e0, e1), f32x2_to_f16x2(e2, e3),
            f32x2_to_f16x2(e4, e5), f32x2_to_f16x2(e6, e7));
        const ds41_f16x8 P0 = __builtin_bit_cast(ds41_f16x8, pw);
        const float l_blk = l_loc + __shfl_xor(l_loc, 16, WAVE);
        l_sum = l_sum * alpha + l_blk;
        m_max = m_new;

        if (base > 0 && alpha != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
        }

        // Step E: O^T += V^T @ P0^T directly from pre-loaded s_v_t (ONLY 8 FP16 WMMAs/warp!)
        const int k_base = h * 8;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = d_base + dt * 16 + r;
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_v_t[d][k_base]))), P0, o_acc[dt]);
            if ((dt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // Step F: Exact attn_sink normalization + FUSED inverse interleaved RoPE on dims [448..511] (w_d == 3, dt >= 4)!
    if (valid_h) {
        const float sink_log2 = attn_sink[head] * LOG2E;
        const float denom = l_sum + ((m_max > -1e29f) ? exp2f(sink_log2 - m_max) : 1.0f);
        const float inv_l = (denom > 0.0f && m_max > -1e29f) ? (1.0f / denom) : 0.0f;
        float * o_row = (group_heads > 0)
                            ? (out_f32 + (((int64_t) (head / group_heads) * T + t) * group_heads + (head % group_heads)) * 512)
                            : (out_f32 + ((int64_t) t * n_head_loc + head) * 512);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = d_base + dt * 16 + h * 8;
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = o_acc[dt][i] * inv_l;
            if (w_d == 3 && dt >= 4) {
                const int rp_base = (dt - 4) * 8 + h * 4;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int rp = rp_base + p;
                    const float c = cos_tbl[(int64_t) q_pos * 32 + rp];
                    const float s = sin_tbl[(int64_t) q_pos * 32 + rp];
                    const float a0 = v[2 * p + 0];
                    const float a1 = v[2 * p + 1];
                    v[2 * p + 0] =  a0 * c + a1 * s;
                    v[2 * p + 1] = -a0 * s + a1 * c;
                }
            }
            float4 * op4 = (float4 *) (o_row + d0);
            op4[0] = make_float4(v[0], v[1], v[2], v[3]);
            op4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
#endif
}

// Native RDNA3/3.5 (gfx1151) 8-D-Warp Resident-Q FP16 WMMA Sparse+SWA Prefill Attention!
// Grid: ((n_head_loc + 15) / 16, T), Block: (32, 8) -> 16 heads x 512 dims (64 dims/warp, 64 VGPRs, 0 spills!)
using ds41_f16x16    = _Float16 __attribute__((ext_vector_type(16)));
using ds41_f32x8_g11 = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ds41_f32x8_g11 ds41_wmma11_f16(ds41_f16x16 a, ds41_f16x16 b, ds41_f32x8_g11 acc) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
    (void) a; (void) b;
    return acc;
#endif
}

__device__ __forceinline__ ds41_f16x16 ds41_load_f16x16(const uint16_t * src) {
    const uint4 a = ((const uint4 *) src)[0];
    const uint4 b = ((const uint4 *) src)[1];
    uint16_t tmp[16];
    memcpy(tmp + 0, &a, 16);
    memcpy(tmp + 8, &b, 16);
    ds41_f16x16 out;
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = __builtin_bit_cast(_Float16, tmp[i]);
    return out;
}

// Native RDNA3/3.5 (gfx11) FP16 WMMA Lightning Indexer Scores (head_dim=128, 64 K-rows/block, 20.5 KB LDS -> 2 blocks/CU!):
__global__ void k_ds41_indexer_scores_wmma128_gfx11(const float * __restrict__ q,
                                                    const uint16_t * __restrict__ k_cache,
                                                    const float * __restrict__ weights,
                                                    const uint8_t * __restrict__ cand_mask,
                                                    float * __restrict__ out_scores,
                                                    int T, int compress_len,
                                                    int n_head_loc, float w_scale,
                                                    int start_pos, int ratio,
                                                    int cand_block_size) {
    auto f32x2_to_f16x2 = [](float a, float b) -> uint32_t {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u;
        memcpy(&u, &h2, sizeof(u));
        return u;
    };
    const int c_base = (int) blockIdx.x * 64;
    const int t      = (int) blockIdx.y;
    if (c_base >= compress_len || t >= T) return;

    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..3
    const int tid  = warp * 32 + lane;  // 0..127
    const int r    = lane & 15;
    const int h    = lane >> 4;

    float * out_row = out_scores + (int64_t) t * compress_len + c_base;
    const int valid_k = min(64, compress_len - c_base);

    if (ratio > 0) {
        const int comp_len_t = (start_pos + t + 1) / ratio;
        if (c_base >= comp_len_t) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
    }

    const int cbs = (cand_block_size > 0) ? cand_block_size : 1;
    const int cand_stride = (compress_len + cbs - 1) / cbs;
    const uint8_t * cm_row = cand_mask ? (cand_mask + (int64_t) t * cand_stride) : nullptr;
    if (cm_row) {
        const int my_cand = (tid < valid_k) ? (int) (cm_row[(c_base + tid) / cbs] != 0) : 0;
        if (!__syncthreads_or(my_cand)) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
    }

    __shared__ uint16_t s_k[64][128]; // 16,384 B (XOR swizzled by (ki & 7) * 8)
    __shared__ uint16_t s_q[16][128]; //  4,096 B (XOR swizzled by (hi & 7) * 8)
    __shared__ float    s_w[16];      //     64 B

#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
        const int idx4 = it * 128 + tid;
        const int ki   = idx4 >> 4;
        const int c8   = (idx4 & 15) * 8;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (ki < valid_k) kv = *((const uint4 *) (k_cache + (int64_t) (c_base + ki) * 128 + c8));
        *((uint4 *) (&s_k[ki][c8 ^ ((ki & 7) * 8)])) = kv;
    }

    const float * qt = q + (int64_t) t * n_head_loc * 128;
    const float * wt = weights + (int64_t) t * n_head_loc;
    const int sw_r = (r & 7) * 8;
    const int comp_len_t = (ratio > 0) ? min(compress_len, (start_pos + t + 1) / ratio) : compress_len;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto pack_u4x2_f16x16 = [](const uint4 & lo, const uint4 & hi) -> ds41_f16x16 {
        uint16_t tmp[16];
        memcpy(tmp,     &lo, 16);
        memcpy(tmp + 8, &hi, 16);
        ds41_f16x16 out;
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = __builtin_bit_cast(_Float16, tmp[i]);
        return out;
    };

    for (int h0 = 0; h0 < n_head_loc; h0 += 16) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx4 = it * 128 + tid;
            const int hi   = idx4 >> 4;
            const int c8   = (idx4 & 15) * 8;
            uint4 qh = make_uint4(0u, 0u, 0u, 0u);
            if (h0 + hi < n_head_loc) {
                const float4 * qp4 = (const float4 *) (qt + (int64_t) (h0 + hi) * 128 + c8);
                const float4 qa = qp4[0], qb = qp4[1];
                qh = make_uint4(
                    f32x2_to_f16x2(qa.x, qa.y), f32x2_to_f16x2(qa.z, qa.w),
                    f32x2_to_f16x2(qb.x, qb.y), f32x2_to_f16x2(qb.z, qb.w));
            }
            *((uint4 *) (&s_q[hi][c8 ^ ((hi & 7) * 8)])) = qh;
        }
        if (tid < 16) {
            s_w[tid] = (h0 + tid < n_head_loc) ? (wt[h0 + tid] * w_scale) : 0.0f;
        }
        __syncthreads();

        ds41_f32x8_g11 d = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const int k_row = warp * 16 + r;
#pragma unroll 2
        for (int kt = 0; kt < 8; ++kt) {
            const int d0_sw = (kt * 16 + 0) ^ sw_r;
            const int d1_sw = (kt * 16 + 8) ^ sw_r;
            const ds41_f16x16 a_f = pack_u4x2_f16x16(*((const uint4 *) (&s_k[k_row][d0_sw])),
                                                     *((const uint4 *) (&s_k[k_row][d1_sw])));
            const ds41_f16x16 b_f = pack_u4x2_f16x16(*((const uint4 *) (&s_q[r][d0_sw])),
                                                     *((const uint4 *) (&s_q[r][d1_sw])));
            d = ds41_wmma11_f16(a_f, b_f, d);
        }

        const float ws = s_w[r];
        auto red16 = [&](float x) -> float {
            float v = (x > 0.0f) ? (x * ws) : 0.0f;
            v += __shfl_xor(v, 8, WAVE);
            v += __shfl_xor(v, 4, WAVE);
            v += __shfl_xor(v, 2, WAVE);
            v += __shfl_xor(v, 1, WAVE);
            return v;
        };
        a0 += red16(d[0]); a1 += red16(d[1]); a2 += red16(d[2]); a3 += red16(d[3]);
        a4 += red16(d[4]); a5 += red16(d[5]); a6 += red16(d[6]); a7 += red16(d[7]);
        if (h0 + 16 < n_head_loc) __syncthreads();
    }

    // On gfx11 wmma_w32, d[i] holds M_row = i*2 + h!
    if (r == 0) {
        const int k_base = warp * 16;
        auto wr_k = [&](int i, float val) {
            const int k_loc = k_base + i * 2 + h;
            if (k_loc < valid_k) {
                const int c_idx = c_base + k_loc;
                const bool ok_c = (c_idx < comp_len_t) && (!cm_row || cm_row[c_idx / cbs] != 0);
                out_row[k_loc] = ok_c ? val : 0.0f;
            }
        };
        wr_k(0, a0); wr_k(1, a1); wr_k(2, a2); wr_k(3, a3);
        wr_k(4, a4); wr_k(5, a5); wr_k(6, a6); wr_k(7, a7);
    }
}

__global__ void k_ds41_sparse_swa_attn_wmma_gfx11(const float * __restrict__ q_f32,
                                                  const float * __restrict__ cur_kv_f32,
                                                  const uint16_t * __restrict__ cur_kv_f16,
                                                  const uint16_t * __restrict__ window_ring_f16,
                                                  const uint16_t * __restrict__ compress_kv_f16,
                                                  const int32_t * __restrict__ topk_idxs,
                                                  const float * __restrict__ attn_sink,
                                                  const float * __restrict__ cos_tbl,
                                                  const float * __restrict__ sin_tbl,
                                                  float * __restrict__ out_f32,
                                                  int T, int n_head_loc, int start_pos,
                                                  int window_size, int n_topk,
                                                  float softmax_scale, int group_heads) {
    auto f32x2_to_f16x2 = [](float a, float b) -> uint32_t {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u;
        memcpy(&u, &h2, sizeof(u));
        return u;
    };
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7 = w_d (8 x 64-dim slices)
    const int r    = lane & 15;         // 0..15 (head within 16-head block)
    const int h    = lane >> 4;         // 0 or 1
    const int head = (int) blockIdx.x * 16 + r;
    const int t    = (int) blockIdx.y;
    if (t >= T) return;
    const bool valid_h = (head < n_head_loc);

    const int q_pos   = start_pos + t;
    const int win_beg = max(0, q_pos - window_size + 1);
    const int n_swa   = q_pos - win_beg + 1;
    const int n_sp    = (n_topk > 0 && compress_kv_f16 && topk_idxs) ? n_topk : 0;
    const int n_total = n_swa + n_sp;
    const int32_t * row_idx = (n_sp > 0) ? (topk_idxs + (int64_t) t * n_topk) : nullptr;

    const float * q_row = valid_h ? (q_f32 + ((int64_t) t * n_head_loc + head) * 512) : q_f32;
    const ds41_f32x8_g11 z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint4          z4 = make_uint4(0u, 0u, 0u, 0u);
    const int d_base = warp * 64;

    ds41_f32x8_g11 o_acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = z8;

    // Preload 64 dims of Q for this warp ONCE into 4 x f16x16 (32 VGPRs, 0 global Q reloads!)
    ds41_f16x16 q_reg[4];
    if (valid_h) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const float4 * qp4 = (const float4 *) (q_row + d_base + kt * 16);
            const float4 f0 = qp4[0], f1 = qp4[1], f2 = qp4[2], f3 = qp4[3];
            q_reg[kt][ 0] = (_Float16) f0.x; q_reg[kt][ 1] = (_Float16) f0.y;
            q_reg[kt][ 2] = (_Float16) f0.z; q_reg[kt][ 3] = (_Float16) f0.w;
            q_reg[kt][ 4] = (_Float16) f1.x; q_reg[kt][ 5] = (_Float16) f1.y;
            q_reg[kt][ 6] = (_Float16) f1.z; q_reg[kt][ 7] = (_Float16) f1.w;
            q_reg[kt][ 8] = (_Float16) f2.x; q_reg[kt][ 9] = (_Float16) f2.y;
            q_reg[kt][10] = (_Float16) f2.z; q_reg[kt][11] = (_Float16) f2.w;
            q_reg[kt][12] = (_Float16) f3.x; q_reg[kt][13] = (_Float16) f3.y;
            q_reg[kt][14] = (_Float16) f3.z; q_reg[kt][15] = (_Float16) f3.w;
        }
    } else {
        ds41_f16x16 zf = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = zf;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = softmax_scale * LOG2E;

    __shared__ uint16_t s_k[16][520];      // 16,640 B (+8 uint16 pad -> 0 bank conflicts on row stride!)
    __shared__ float    s_red[8][16][17];  //  8,704 B -> Total 25,344 B (<32 KB -> 2 workgroups/CU = 16 waves/CU!)

    const int col_w = lane & 7;
    const int kv_q  = (lane >> 3) * 2;
    const int c8    = (warp * 8 + col_w) * 8;

    auto load_kv8 = [&](int base, int rr) -> uint4 {
        const int idx = base + rr;
        if (idx < n_swa) {
            const int p = win_beg + idx;
            if (p < start_pos) {
                return *((const uint4 *) (window_ring_f16 + (int64_t) (p % window_size) * 512 + c8));
            } else if (cur_kv_f16) {
                return *((const uint4 *) (cur_kv_f16 + (int64_t) (p - start_pos) * 512 + c8));
            } else {
                const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 512 + c8);
                const float4 fa = sp4[0], fb = sp4[1];
                return make_uint4(
                    f32x2_to_f16x2(fa.x, fa.y), f32x2_to_f16x2(fa.z, fa.w),
                    f32x2_to_f16x2(fb.x, fb.y), f32x2_to_f16x2(fb.z, fb.w));
            }
        }
        if (idx < n_total) {
            const int32_t cidx = row_idx[idx - n_swa];
            if (cidx >= 0) {
                return *((const uint4 *) (compress_kv_f16 + (int64_t) cidx * 512 + c8));
            }
        }
        return z4;
    };

    for (int base = 0; base < n_total; base += 16) {
        bool ok_kv = false;
        if (lane < 16) {
            const int idx = base + lane;
            if (idx < n_swa) ok_kv = true;
            else if (idx < n_total) ok_kv = (row_idx[idx - n_swa] >= 0);
        }
        const uint32_t vmask = (uint32_t) __ballot(ok_kv) & 0xFFFFu;
        if (vmask == 0u) continue;

#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int rr = it * 8 + kv_q;
            const uint4 ha = ((vmask >> (rr + 0)) & 1u) ? load_kv8(base, rr + 0) : z4;
            const uint4 hb = ((vmask >> (rr + 1)) & 1u) ? load_kv8(base, rr + 1) : z4;
            *((uint4 *) (&s_k[rr + 0][c8])) = ha;
            *((uint4 *) (&s_k[rr + 1][c8])) = hb;
        }
        __syncthreads();

        // Step B: 8-Way Split-D QK via 4 x gfx11 FP16 WMMAs/warp!
        // Output s0[i] corresponds to kv_row = i*2 + h for head = r.
        ds41_f32x8_g11 s0 = z8;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const ds41_f16x16 ka = ds41_load_f16x16(&s_k[r][d_base + kt * 16]);
            s0 = ds41_wmma11_f16(ka, q_reg[kt], s0);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp][r][i * 2 + h] = s0[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kv = i * 2 + h;
            const float sum0 = (s_red[0][r][kv] + s_red[1][r][kv] + s_red[2][r][kv] + s_red[3][r][kv])
                             + (s_red[4][r][kv] + s_red[5][r][kv] + s_red[6][r][kv] + s_red[7][r][kv]);
            s0[i] = (valid_h && ((vmask >> kv) & 1u)) ? (sum0 * scale_log2e) : -1e30f;
        }

        // Step C: Exact In-Warp Online Softmax + Shuffle-Pack P0 (f16x16)!
        const float m_loc = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                                  fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE));
        const float m_new = fmaxf(m_max, m_blk);
        const float alpha = (base == 0 || m_new <= -1e29f) ? 0.0f : exp2f(m_max - m_new);

        float e[8];
        float l_loc = 0.0f;
        ds41_f16x16 P0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            e[i] = (s0[i] > -1e29f) ? exp2f(s0[i] - m_new) : 0.0f;
            l_loc += e[i];
            const float peer_e = __shfl_xor(e[i], 16, WAVE);
            const float e_ev = (h == 0) ? e[i]   : peer_e;
            const float e_od = (h == 0) ? peer_e : e[i];
            P0[2 * i + 0] = (_Float16) e_ev;
            P0[2 * i + 1] = (_Float16) e_od;
        }
        const float l_blk = l_loc + __shfl_xor(l_loc, 16, WAVE);
        l_sum = l_sum * alpha + l_blk;
        m_max = m_new;

        if (base > 0 && alpha != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
        }

        // Step E: O^T += V^T @ P0^T via 4 x gfx11 FP16 WMMAs/warp (reads s_k directly, 0 bank conflicts, 25.3 KB LDS!)
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d = d_base + dt * 16 + r;
            ds41_f16x16 va;
#pragma unroll
            for (int kv = 0; kv < 16; ++kv) {
                va[kv] = __builtin_bit_cast(_Float16, s_k[kv][d]);
            }
            o_acc[dt] = ds41_wmma11_f16(va, P0, o_acc[dt]);
        }
        __syncthreads();
    }

    // Step F: Exact attn_sink normalization + FUSED inverse interleaved RoPE on dims [448..511] (warp == 7)!
    if (valid_h) {
        const float sink_log2 = attn_sink[head] * LOG2E;
        const float denom = l_sum + ((m_max > -1e29f) ? exp2f(sink_log2 - m_max) : 1.0f);
        const float inv_l = (denom > 0.0f && m_max > -1e29f) ? (1.0f / denom) : 0.0f;
        float * o_row = (group_heads > 0)
                            ? (out_f32 + (((int64_t) (head / group_heads) * T + t) * group_heads + (head % group_heads)) * 512)
                            : (out_f32 + ((int64_t) t * n_head_loc + head) * 512);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0 = d_base + dt * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v_me   = o_acc[dt][i] * inv_l;
                const float v_peer = __shfl_xor(v_me, 16, WAVE);
                if (h == 0) {
                    float a0 = v_me;
                    float a1 = v_peer;
                    if (warp == 7) {
                        const int rp = dt * 8 + i;
                        const float c = cos_tbl[(int64_t) q_pos * 32 + rp];
                        const float s = sin_tbl[(int64_t) q_pos * 32 + rp];
                        const float r0 =  a0 * c + a1 * s;
                        const float r1 = -a0 * s + a1 * c;
                        a0 = r0;
                        a1 = r1;
                    }
                    *((float2 *) (o_row + d0 + i * 2)) = make_float2(a0, a1);
                }
            }
        }
    }
}

// =============================================================================
// 6. Router (sqrt(softplus) + bias), Clamped SwiGLU, Gather/Scatter, DSpark Head
// =============================================================================

__global__ void k_ds41_router_sqrtsoftplus(const float * __restrict__ logits,
                                           const float * __restrict__ bias,
                                           int32_t * __restrict__ out_ids,
                                           float * __restrict__ out_weights,
                                           int T, int n_experts, int topk, float route_scale) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float * row = logits + (int64_t) t * n_experts;

    __shared__ float s_sc[512];
    __shared__ float s_sel[512];
    for (int e = tid; e < n_experts; e += 256) {
        const float z  = row[e];
        const float sp = (z > 20.0f) ? z : log1pf(expf(z));
        const float sc = sqrtf(sp);
        s_sc[e]  = sc;
        s_sel[e] = sc + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    __shared__ int32_t s_best_id[16];
    __shared__ float   s_best_w[16];
    __shared__ float   s_wsum;
    if (tid == 0) s_wsum = 0.0f;
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        if (tid < WAVE) {
            const int lane = tid;
            float bv = -1e30f;
            int   bi = 0;
            for (int e = lane; e < n_experts; e += WAVE) {
                const float v = s_sel[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
#pragma unroll
            for (int off = WAVE / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, WAVE);
                const int   oi = __shfl_xor(bi, off, WAVE);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_sel[bi]    = -1e30f;
                s_best_id[k] = bi;
                s_best_w[k]  = s_sc[bi];
                s_wsum      += s_sc[bi];
            }
        }
        __syncthreads();
    }
    if (tid < topk) {
        const float inv = (topk > 1) ? (route_scale / (s_wsum + 1e-20f)) : route_scale;
        out_ids[(int64_t) t * topk + tid]     = s_best_id[tid];
        out_weights[(int64_t) t * topk + tid] = s_best_w[tid] * inv;
    }
}

__global__ void k_ds41_clamped_swiglu(const float * __restrict__ gate,
                                      const float * __restrict__ up,
                                      float * __restrict__ out,
                                      int64_t n_elems, float lim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float g = gate[i];
    float u = up[i];
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fmaxf(-lim, fminf(u, lim));
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_ds41_gather_rows(const float * __restrict__ X,
                                   const int32_t * __restrict__ tok_ids,
                                   float * __restrict__ out,
                                   int m, int D) {
    const int r = (int) blockIdx.y;
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m || d >= D) return;
    out[(int64_t) r * D + d] = X[(int64_t) tok_ids[r] * D + d];
}

__global__ void k_ds41_scatter_add_rows(const float * __restrict__ src,
                                        const int32_t * __restrict__ tok_ids,
                                        const float * __restrict__ weights,
                                        float * __restrict__ dst,
                                        int m, int D) {
    // 1 block per column chunk: loops sequentially over m rows (no atomics needed since each d is independent!)
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    for (int r = 0; r < m; ++r) {
        dst[(int64_t) tok_ids[r] * D + d] += weights[r] * src[(int64_t) r * D + d];
    }
}

__global__ void k_ds41_transpose_groups_vec4(const float * __restrict__ src,
                                             float * __restrict__ dst,
                                             int T, int G, int D, bool to_group_major) {
    const int d4 = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = (int) blockIdx.y;
    const int g  = (int) blockIdx.z;
    const int n4 = D >> 2;
    if (d4 >= n4 || t >= T || g >= G) return;
    const float4 * s4 = (const float4 *) src;
    float4 *       o4 = (float4 *) dst;
    if (to_group_major) {
        o4[((int64_t) g * T + t) * n4 + d4] = s4[((int64_t) t * G + g) * n4 + d4];
    } else {
        o4[((int64_t) t * G + g) * n4 + d4] = s4[((int64_t) g * T + t) * n4 + d4];
    }
}

__global__ void k_ds41_transpose_groups(const float * __restrict__ src,
                                        float * __restrict__ dst,
                                        int T, int G, int D, bool to_group_major) {
    const int d = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int t = (int) blockIdx.y;
    const int g = (int) blockIdx.z;
    if (d >= D || t >= T || g >= G) return;
    if (to_group_major) {
        dst[((int64_t) g * T + t) * D + d] = src[((int64_t) t * G + g) * D + d];
    } else {
        dst[((int64_t) t * G + g) * D + d] = src[((int64_t) g * T + t) * D + d];
    }
}

// DSpark Markov Logit Bias: logits[v] += dot(markov_w2[v], markov_w1[prev_tok])
// Grid: ((vocab_size + 7) / 8), Block: (256) = 8 warps (1 warp per vocab row!).
__global__ void k_ds41_dspark_markov_bias(const uint16_t * __restrict__ markov_w1,
                                          const uint16_t * __restrict__ markov_w2,
                                          int32_t prev_tok_id,
                                          float * __restrict__ logits_row,
                                          int vocab_size, int markov_rank) {
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const int v    = (int) blockIdx.x * 8 + wid;

    __shared__ float s_emb[256];
    if (tid < markov_rank) {
        s_emb[tid] = bf16_to_f32(markov_w1[(int64_t) prev_tok_id * markov_rank + tid]);
    }
    __syncthreads();
    if (v >= vocab_size) return;

    const uint16_t * w2 = markov_w2 + (int64_t) v * markov_rank;
    float acc = 0.0f;
    if (markov_rank == 256) {
        // Coalesced 128-bit uint4 load (8 BF16s/lane x 32 lanes = 256 -> 1 single transaction, 8x wider!)
        const uint4 wv = ((const uint4 *) w2)[lane];
        const float * em = s_emb + lane * 8;
        acc = bf16_to_f32((uint16_t) (wv.x & 0xFFFFu)) * em[0] + bf16_to_f32((uint16_t) (wv.x >> 16)) * em[1]
            + bf16_to_f32((uint16_t) (wv.y & 0xFFFFu)) * em[2] + bf16_to_f32((uint16_t) (wv.y >> 16)) * em[3]
            + bf16_to_f32((uint16_t) (wv.z & 0xFFFFu)) * em[4] + bf16_to_f32((uint16_t) (wv.z >> 16)) * em[5]
            + bf16_to_f32((uint16_t) (wv.w & 0xFFFFu)) * em[6] + bf16_to_f32((uint16_t) (wv.w >> 16)) * em[7];
    } else {
        for (int r = lane; r < markov_rank; r += WAVE) {
            acc += bf16_to_f32(w2[r]) * s_emb[r];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) logits_row[v] += acc;
}

__global__ void k_ds41_dspark_conf(const uint16_t * __restrict__ markov_w1,
                                   const float * __restrict__ conf_proj,
                                   const float * __restrict__ x_unnorm,
                                   int32_t prev_tok_id,
                                   float * __restrict__ out_conf,
                                   int D, int markov_rank) {
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    float acc = 0.0f;
    for (int d = tid; d < D; d += 256) {
        acc += conf_proj[d] * x_unnorm[d];
    }
    for (int r = tid; r < markov_rank; r += 256) {
        acc += conf_proj[D + r] * bf16_to_f32(markov_w1[(int64_t) prev_tok_id * markov_rank + r]);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        *out_conf = tot;
    }
}

__global__ void k_ds41_dspark_markov_bias_ptr(const uint16_t * __restrict__ markov_w1,
                                              const uint16_t * __restrict__ markov_w2,
                                              const int32_t * __restrict__ prev_tok_ptr,
                                              float * __restrict__ logits_row,
                                              int vocab_size, int markov_rank) {
    const int32_t prev_tok_id = *prev_tok_ptr;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    const int v    = (int) blockIdx.x * 8 + wid;

    __shared__ float s_emb[256];
    if (tid < markov_rank) {
        s_emb[tid] = bf16_to_f32(markov_w1[(int64_t) prev_tok_id * markov_rank + tid]);
    }
    __syncthreads();
    if (v >= vocab_size) return;

    const uint16_t * w2 = markov_w2 + (int64_t) v * markov_rank;
    float acc = 0.0f;
    if (markov_rank == 256) {
        // Coalesced 128-bit uint4 load (8 BF16s/lane x 32 lanes = 256 -> 1 single transaction, 8x wider!)
        const uint4 wv = ((const uint4 *) w2)[lane];
        const float * em = s_emb + lane * 8;
        acc = bf16_to_f32((uint16_t) (wv.x & 0xFFFFu)) * em[0] + bf16_to_f32((uint16_t) (wv.x >> 16)) * em[1]
            + bf16_to_f32((uint16_t) (wv.y & 0xFFFFu)) * em[2] + bf16_to_f32((uint16_t) (wv.y >> 16)) * em[3]
            + bf16_to_f32((uint16_t) (wv.z & 0xFFFFu)) * em[4] + bf16_to_f32((uint16_t) (wv.z >> 16)) * em[5]
            + bf16_to_f32((uint16_t) (wv.w & 0xFFFFu)) * em[6] + bf16_to_f32((uint16_t) (wv.w >> 16)) * em[7];
    } else {
        for (int r = lane; r < markov_rank; r += WAVE) {
            acc += bf16_to_f32(w2[r]) * s_emb[r];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) logits_row[v] += acc;
}

__global__ void k_ds41_dspark_conf_ptr(const uint16_t * __restrict__ markov_w1,
                                       const float * __restrict__ conf_proj,
                                       const float * __restrict__ x_unnorm,
                                       const int32_t * __restrict__ prev_tok_ptr,
                                       float * __restrict__ out_conf,
                                       int D, int markov_rank) {
    const int32_t prev_tok_id = *prev_tok_ptr;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;
    float acc = 0.0f;
    for (int d = tid; d < D; d += 256) {
        acc += conf_proj[d] * x_unnorm[d];
    }
    for (int r = tid; r < markov_rank; r += 256) {
        acc += conf_proj[D + r] * bf16_to_f32(markov_w1[(int64_t) prev_tok_id * markov_rank + r]);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        *out_conf = tot;
    }
}

} // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================

void launch_ds41_hc_expand(const float * embd, float * h_hc, float * pre_mix,
                           int T, int D, int hc, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_hc_expand, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       embd, h_hc, pre_mix, T, D, hc);
}

void launch_ds41_hc_mixes_sinkhorn(const float * h_in, const float * hc_fn,
                                   const float * hc_scale, const float * hc_base,
                                   float * out_pre, float * out_post, float * out_comb,
                                   int T, int D, int hc, int sinkhorn_iters,
                                   float norm_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0) return;
    if (T >= 32 && hc == 4 && ((D & 3) == 0)) {
        hipLaunchKernelGGL(k_ds41_hc_proj_rms_sinkhorn_batched, dim3((uint32_t) ((T + 3) / 4)), dim3(WAVE, 8), 0, stream,
                           h_in, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb,
                           T, D, sinkhorn_iters, norm_eps, hc_eps);
        return;
    }
    const int mix_hc = (2 + hc) * hc;
    hipLaunchKernelGGL(k_ds41_hc_proj_rms, dim3((uint32_t) mix_hc, (uint32_t) T), dim3(256), 0, stream,
                       h_in, hc_fn, out_pre, out_post, out_comb, T, D, hc, norm_eps);
    hipLaunchKernelGGL(k_ds41_hc_sinkhorn_only, dim3((uint32_t) T), dim3(32), 0, stream,
                       hc_scale, hc_base, out_pre, out_post, out_comb, T, hc, sinkhorn_iters, hc_eps);
}

void launch_ds41_hc_pre(const float * h_in, const float * pre_mix, float * out,
                        int T, int D, int hc, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_hc_pre, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       h_in, pre_mix, out, T, D, hc);
}

void launch_ds41_hc_pre_rmsnorm(const float * h_in, const float * pre_mix, const float * norm_w,
                                float * out_norm, int T, int D, int hc, float norm_eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_hc_pre_rmsnorm, dim3((uint32_t) T), dim3(256), 0, stream,
                       h_in, pre_mix, norm_w, out_norm, T, D, hc, norm_eps);
}

void launch_ds41_hc_post(const float * sub_out, const float * h_res, const float * post,
                         const float * comb, float * h_out, int T, int D, int hc, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if (hc == 4 && ((D & 3) == 0)) {
        const int n4 = D >> 2;
        hipLaunchKernelGGL(k_ds41_hc_post_vec4, dim3((uint32_t) ((n4 + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                           sub_out, h_res, post, comb, h_out, T, D);
        return;
    }
    hipLaunchKernelGGL(k_ds41_hc_post, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       sub_out, h_res, post, comb, h_out, T, D, hc);
}

void launch_ds41_hc_post_pre_rmsnorm(const float * sub_out, float * h_hc,
                                     const float * post_in, const float * comb_in, const float * pre_in,
                                     const float * norm_w, float * out_norm,
                                     int T, int D, int hc, float norm_eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if (T >= 32 && hc == 4 && ((D & 3) == 0) && D <= 5120) {
        hipLaunchKernelGGL(k_ds41_hc_post_pre_rmsnorm5, dim3((uint32_t) T), dim3(256), 0, stream,
                           sub_out, h_hc, post_in, comb_in, pre_in, norm_w, out_norm, T, D, norm_eps);
        return;
    }
    launch_ds41_hc_post(sub_out, h_hc, post_in, comb_in, h_hc, T, D, hc, stream);
    launch_ds41_hc_pre_rmsnorm(h_hc, pre_in, norm_w, out_norm, T, D, hc, norm_eps, stream);
}

void launch_ds41_hc_post_mix_pre_rmsnorm(const float * sub_out, float * h_hc,
                                         const float * post_in, const float * comb_in, const float * pre_in,
                                         const float * hc_fn, const float * hc_scale, const float * hc_base,
                                         const float * norm_w,
                                         float * out_pre, float * out_post, float * out_comb, float * out_norm,
                                         int T, int D, int hc, int sinkhorn_iters,
                                         float norm_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if (T >= 32 && hc == 4 && ((D & 3) == 0) && D <= 5120) {
        hipLaunchKernelGGL((k_ds41_hc_post_mix_pre_rmsnorm<5>), dim3((uint32_t) T), dim3(WAVE, 8), 0, stream,
                           sub_out, h_hc, post_in, comb_in, pre_in, hc_fn, hc_scale, hc_base, norm_w,
                           out_pre, out_post, out_comb, out_norm, T, D, sinkhorn_iters, norm_eps, hc_eps);
        return;
    }
    if (T >= 32 && hc == 4 && ((D & 3) == 0) && D <= 8192) {
        hipLaunchKernelGGL((k_ds41_hc_post_mix_pre_rmsnorm<8>), dim3((uint32_t) T), dim3(WAVE, 8), 0, stream,
                           sub_out, h_hc, post_in, comb_in, pre_in, hc_fn, hc_scale, hc_base, norm_w,
                           out_pre, out_post, out_comb, out_norm, T, D, sinkhorn_iters, norm_eps, hc_eps);
        return;
    }
    launch_ds41_hc_post(sub_out, h_hc, post_in, comb_in, h_hc, T, D, hc, stream);
    launch_ds41_hc_mixes_sinkhorn(h_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb,
                                  T, D, hc, sinkhorn_iters, norm_eps, hc_eps, stream);
    launch_ds41_hc_pre_rmsnorm(h_hc, pre_in, norm_w, out_norm, T, D, hc, norm_eps, stream);
}

void launch_ds41_hc_mean_capture(const float * h_in, float * d_feats,
                                 int T, int D, int hc, int n_slots, int slot_idx, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_hc_mean_capture, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       h_in, d_feats, T, D, hc, n_slots, slot_idx);
}

void launch_ds41_engram_gate_add(float * h_hc, const float * kv_out, const float * gate_w,
                                 int T, int D, int hc, float eps, hipStream_t stream, bool slice_major) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_engram_gate_add, dim3((uint32_t) hc, (uint32_t) T), dim3(256), 0, stream,
                       h_hc, kv_out, gate_w, T, D, hc, eps, slice_major);
}

void launch_ds41_rope_interleaved(float * x, const float * cos_tbl, const float * sin_tbl,
                                  int T, int n_head, int head_dim, int rope_dim,
                                  int pos_start, int pos_stride, bool inverse, hipStream_t stream,
                                  const int32_t * d_pos_start) {
    const int total = T * n_head * (rope_dim >> 1);
    if (total <= 0) return;
    hipLaunchKernelGGL(k_ds41_rope_interleaved, dim3((uint32_t) ((total + 255) / 256)), dim3(256), 0, stream,
                       x, cos_tbl, sin_tbl, T, n_head, head_dim, rope_dim, pos_start, pos_stride, inverse, d_pos_start);
}

void launch_ds41_rmsnorm(const float * x, const float * w, float * y,
                         int T, int D, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_rmsnorm, dim3((uint32_t) T), dim3(256), 0, stream, x, w, y, T, D, eps);
}

void launch_ds41_compressor_pool2(const float * kv_in, const float * score_in,
                                  float * kv_state, float * score_state,
                                  const float * norm_w, float * latent_out,
                                  int T, int D, int start_pos, float eps, bool commit_state,
                                  hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    const int n_out = (start_pos + T) / 2 - start_pos / 2;
    if (n_out > 0) {
        hipLaunchKernelGGL(k_ds41_compressor_pool2, dim3((uint32_t) n_out), dim3(256), 0, stream,
                           kv_in, score_in, kv_state, score_state, norm_w, latent_out,
                           T, D, start_pos, n_out, eps, commit_state);
    }
    if (commit_state && (((start_pos + T) & 1) != 0)) {
        hipLaunchKernelGGL(k_ds41_compressor_save_tail, dim3((uint32_t) ((D + 255) / 256)), dim3(256), 0, stream,
                           kv_in, score_in, kv_state, score_state, T, D);
    }
}

void launch_ds41_kv_ring_store(const float * kv_f32, uint16_t * ring_f16,
                               int T, int D, int start_pos, int window_size, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_kv_ring_store, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       kv_f32, ring_f16, T, D, start_pos, window_size);
}

void launch_ds41_kv_ring_store_batched(const float * const * kv_f32_ptrs, uint16_t * const * ring_f16_ptrs,
                                       int n_layers, int T, int D, int start_pos, int window_size, hipStream_t stream) {
    if (n_layers <= 0 || T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_kv_ring_store_batched,
                       dim3((uint32_t) ((D + 255) / 256), (uint32_t) T, (uint32_t) n_layers),
                       dim3(256), 0, stream,
                       kv_f32_ptrs, ring_f16_ptrs, n_layers, T, D, start_pos, window_size);
}

void launch_ds41_f32_to_f16_store(const float * src_f32, uint16_t * dst_f16,
                                  int n_rows, int D, int dst_row_offset, hipStream_t stream) {
    if (n_rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_f32_to_f16_store, dim3((uint32_t) ((D + 255) / 256), (uint32_t) n_rows), dim3(256), 0, stream,
                       src_f32, dst_f16, n_rows, D, dst_row_offset);
}

static bool ds41_cur_device_is_gfx12() {
    static int cache[16] = { -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1 };
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    if (cache[dev] >= 0) return cache[dev] != 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = (prop.major == 12) || (std::strstr(prop.gcnArchName, "gfx12") != nullptr);
    }
    cache[dev] = ok ? 1 : 0;
    return ok;
}

static bool ds41_cur_device_is_gfx11() {
    static int cache[16] = { -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1 };
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    if (cache[dev] >= 0) return cache[dev] != 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = (prop.major == 11) || (std::strstr(prop.gcnArchName, "gfx11") != nullptr);
    }
    cache[dev] = ok ? 1 : 0;
    return ok;
}

void launch_ds41_indexer_scores(const float * q, const uint16_t * k_cache, const float * weights,
                                float * out_scores, int T, int compress_len,
                                int n_head_loc, int n_head_global, int head_dim, hipStream_t stream,
                                const uint8_t * cand_mask, int start_pos, int ratio, int cand_block_size) {
    if (T <= 0 || compress_len <= 0) return;
    const float w_scale = 1.0f / std::sqrt((float) head_dim * (float) n_head_global);
    static const int idx_wmma_min_T = []() {
        if (const char * e = std::getenv("ROCMFPX_DS41_IDX_WMMA_MIN_T")) return std::atoi(e);
        return 16; // Exact FP32 for decode T < 16; 190-TFLOPS FP16 WMMA for prefill T >= 16!
    }();
    if (head_dim == 128) {
        const uint32_t gx = (uint32_t) ((compress_len + 63) / 64);
        if (T >= idx_wmma_min_T && idx_wmma_min_T > 0 && ds41_cur_device_is_gfx12()) {
            hipLaunchKernelGGL(k_ds41_indexer_scores_wmma128, dim3(gx, (uint32_t) T), dim3(32, 4), 0, stream,
                               q, k_cache, weights, cand_mask, out_scores, T, compress_len, n_head_loc, w_scale,
                               start_pos, ratio, cand_block_size);
        } else if ((T >= idx_wmma_min_T || compress_len >= 4096) && idx_wmma_min_T > 0 && ds41_cur_device_is_gfx11()) {
            hipLaunchKernelGGL(k_ds41_indexer_scores_wmma128_gfx11, dim3(gx, (uint32_t) T), dim3(32, 4), 0, stream,
                               q, k_cache, weights, cand_mask, out_scores, T, compress_len, n_head_loc, w_scale,
                               start_pos, ratio, cand_block_size);
        } else {
            hipLaunchKernelGGL(k_ds41_indexer_scores_tiled128, dim3(gx, (uint32_t) T), dim3(128), 0, stream,
                               q, k_cache, weights, cand_mask, out_scores, T, compress_len, n_head_loc, w_scale,
                               start_pos, ratio, cand_block_size);
        }
    } else {
        hipLaunchKernelGGL(k_ds41_indexer_scores, dim3((uint32_t) compress_len, (uint32_t) T), dim3(128), 0, stream,
                           q, k_cache, weights, out_scores, T, compress_len, n_head_loc, head_dim, w_scale);
    }
}

void launch_ds41_indexer_candidates(const float * scores, uint8_t * out_cand_mask,
                                    int T, int compress_len, int start_pos, int ratio,
                                    int block_size, int topk_blocks, hipStream_t stream) {
    if (T <= 0 || compress_len <= 0) return;
    hipLaunchKernelGGL(k_ds41_indexer_candidates, dim3((uint32_t) T), dim3(256), 0, stream,
                       scores, out_cand_mask, T, compress_len, start_pos, ratio, block_size, topk_blocks);
}

void launch_ds41_indexer_topk(const float * scores, const uint8_t * cand_mask, int32_t * out_topk,
                              int T, int compress_len, int start_pos, int ratio, int out_k, hipStream_t stream,
                              int cand_block_size) {
    if (T <= 0 || out_k <= 0) return;
    hipLaunchKernelGGL(k_ds41_indexer_topk, dim3((uint32_t) T), dim3(256), 0, stream,
                       scores, cand_mask, out_topk, T, compress_len, start_pos, ratio, out_k, cand_block_size);
}

void launch_ds41_sparse_swa_attn(const float * q_f32, const float * cur_kv_f32,
                                 const uint16_t * window_ring_f16, const uint16_t * compress_kv_f16,
                                 const int32_t * topk_idxs, const float * attn_sink,
                                 const float * cos_tbl, const float * sin_tbl,
                                 float * out_f32, int T, int n_head_loc, int head_dim, int rope_dim,
                                 int start_pos, int window_size, int n_topk, float softmax_scale,
                                 bool is_dspark_draft, int ring_end_pos, hipStream_t stream,
                                 const uint16_t * cur_kv_f16, int group_heads,
                                 float * splitkv_scratch, size_t splitkv_scratch_bytes,
                                 const int32_t * d_dyn_pos) {
    if (T <= 0 || n_head_loc <= 0 || head_dim != 512 || rope_dim != 64) return;
    static const int wmma_min_T = []() {
        if (const char * e = std::getenv("ROCMFPX_DS41_ATTN_WMMA_MIN_T")) return std::atoi(e);
        return 16; // Exact FP32 for T < 16 decode/tests; 4-D-warp Resident-Q FP16 WMMA for prefill T >= 16!
    }();
    static const bool swa_fp8 = (std::getenv("ROCMFPX_DS41_SWA_FP8") &&
                                 std::atoi(std::getenv("ROCMFPX_DS41_SWA_FP8")) != 0);
    if (!is_dspark_draft && T >= wmma_min_T && wmma_min_T > 0 && ds41_cur_device_is_gfx12()) {
        if (swa_fp8) {
            hipLaunchKernelGGL(k_ds41_sparse_swa_attn_wmma_fp8,
                               dim3((uint32_t) ((n_head_loc + 31) / 32), (uint32_t) T), dim3(32, 8), 0, stream,
                               q_f32, cur_kv_f32, cur_kv_f16, window_ring_f16, compress_kv_f16, topk_idxs,
                               attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                               window_size, n_topk, softmax_scale, group_heads);
            return;
        }
        hipLaunchKernelGGL(k_ds41_sparse_swa_attn_wmma,
                           dim3((uint32_t) ((n_head_loc + 31) / 32), (uint32_t) T), dim3(32, 8), 0, stream,
                           q_f32, cur_kv_f32, cur_kv_f16, window_ring_f16, compress_kv_f16, topk_idxs,
                           attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                           window_size, n_topk, softmax_scale, group_heads);
        return;
    }
    if (!is_dspark_draft && T >= wmma_min_T && wmma_min_T > 0 && ds41_cur_device_is_gfx11()) {
        hipLaunchKernelGGL(k_ds41_sparse_swa_attn_wmma_gfx11,
                           dim3((uint32_t) ((n_head_loc + 15) / 16), (uint32_t) T), dim3(32, 8), 0, stream,
                           q_f32, cur_kv_f32, cur_kv_f16, window_ring_f16, compress_kv_f16, topk_idxs,
                           attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                           window_size, n_topk, softmax_scale, group_heads);
        return;
    }
    if (!is_dspark_draft && splitkv_scratch != nullptr && T <= 16) {
        const int max_n_total = std::min(start_pos + T, window_size) + ((compress_kv_f16 && topk_idxs && n_topk > 0) ? n_topk : 0);
        int n_splits = (max_n_total >= 64) ? ((T <= 4) ? 8 : ((T <= 8) ? 4 : 2)) : 1;
        while (n_splits > 1) {
            const size_t need_bytes = (size_t) n_splits * (size_t) T * (size_t) n_head_loc * 514u * sizeof(float);
            if (need_bytes <= splitkv_scratch_bytes) break;
            n_splits >>= 1;
        }
        if (n_splits > 1) {
            float * partial_o  = splitkv_scratch;
            float * partial_ml = splitkv_scratch + (size_t) n_splits * (size_t) T * (size_t) n_head_loc * 512u;
            hipLaunchKernelGGL(k_ds41_sparse_swa_attn_splitkv,
                               dim3((uint32_t) ((n_head_loc + 7) / 8), (uint32_t) T, (uint32_t) n_splits),
                               dim3(256), 0, stream,
                               q_f32, cur_kv_f32, window_ring_f16, compress_kv_f16, topk_idxs,
                               partial_o, partial_ml,
                               T, n_head_loc, start_pos, window_size, n_topk, softmax_scale, n_splits);
            hipLaunchKernelGGL(k_ds41_sparse_swa_attn_splitkv_reduce,
                               dim3((uint32_t) n_head_loc, (uint32_t) T),
                               dim3(256), 0, stream,
                               partial_o, partial_ml, attn_sink, cos_tbl, sin_tbl, out_f32,
                               T, n_head_loc, start_pos, n_splits, group_heads);
            return;
        }
    }
    hipLaunchKernelGGL(k_ds41_sparse_swa_attn,
                       dim3((uint32_t) ((n_head_loc + 7) / 8), (uint32_t) T), dim3(256), 0, stream,
                       q_f32, cur_kv_f32, window_ring_f16, compress_kv_f16, topk_idxs,
                       attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                       window_size, n_topk, softmax_scale, is_dspark_draft, ring_end_pos, group_heads, d_dyn_pos);
}

void launch_ds41_router_sqrtsoftplus(const float * logits, const float * bias,
                                     int32_t * out_ids, float * out_weights,
                                     int T, int n_experts, int topk, float route_scale, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(k_ds41_router_sqrtsoftplus, dim3((uint32_t) T), dim3(256), 0, stream,
                       logits, bias, out_ids, out_weights, T, n_experts, topk, route_scale);
}

void launch_ds41_clamped_swiglu(const float * gate, const float * up, float * out,
                                int64_t n_elems, float swiglu_limit, hipStream_t stream) {
    if (n_elems <= 0) return;
    hipLaunchKernelGGL(k_ds41_clamped_swiglu, dim3((uint32_t) ((n_elems + 255) / 256)), dim3(256), 0, stream,
                       gate, up, out, n_elems, swiglu_limit);
}

void launch_ds41_gather_rows(const float * X, const int32_t * tok_ids, float * out,
                             int m, int D, hipStream_t stream) {
    if (m <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_gather_rows, dim3((uint32_t) ((D + 255) / 256), (uint32_t) m), dim3(256), 0, stream,
                       X, tok_ids, out, m, D);
}

void launch_ds41_scatter_add_rows(const float * src, const int32_t * tok_ids, const float * weights,
                                  float * dst, int m, int D, hipStream_t stream) {
    if (m <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_scatter_add_rows, dim3((uint32_t) ((D + 255) / 256)), dim3(256), 0, stream,
                       src, tok_ids, weights, dst, m, D);
}

void launch_ds41_transpose_groups(const float * src, float * dst,
                                  int T, int G, int D, bool to_group_major, hipStream_t stream) {
    if (T <= 0 || G <= 0 || D <= 0) return;
    if ((D & 3) == 0) {
        const int n4 = D >> 2;
        hipLaunchKernelGGL(k_ds41_transpose_groups_vec4,
                           dim3((uint32_t) ((n4 + 255) / 256), (uint32_t) T, (uint32_t) G), dim3(256), 0, stream,
                           src, dst, T, G, D, to_group_major);
        return;
    }
    hipLaunchKernelGGL(k_ds41_transpose_groups,
                       dim3((uint32_t) ((D + 255) / 256), (uint32_t) T, (uint32_t) G), dim3(256), 0, stream,
                       src, dst, T, G, D, to_group_major);
}

void launch_ds41_dspark_markov_bias_and_conf(const uint16_t * markov_w1_bf16,
                                             const uint16_t * markov_w2_bf16,
                                             const float * conf_proj_f32,
                                             const float * x_unnorm_f32,
                                             int32_t prev_tok_id,
                                             float * logits_row,
                                             float * out_conf_scalar,
                                             int vocab_size, int D, int markov_rank,
                                             hipStream_t stream) {
    if (vocab_size > 0) {
        hipLaunchKernelGGL(k_ds41_dspark_markov_bias, dim3((uint32_t) ((vocab_size + 7) / 8)), dim3(256), 0, stream,
                           markov_w1_bf16, markov_w2_bf16, prev_tok_id, logits_row, vocab_size, markov_rank);
    }
    if (conf_proj_f32 && x_unnorm_f32 && out_conf_scalar) {
        hipLaunchKernelGGL(k_ds41_dspark_conf, dim3(1), dim3(256), 0, stream,
                           markov_w1_bf16, conf_proj_f32, x_unnorm_f32, prev_tok_id, out_conf_scalar, D, markov_rank);
    }
}

void launch_ds41_dspark_markov_bias_and_conf_ptr(const uint16_t * markov_w1_bf16,
                                                 const uint16_t * markov_w2_bf16,
                                                 const float * conf_proj_f32,
                                                 const float * x_unnorm_f32,
                                                 const int32_t * prev_tok_dev_ptr,
                                                 float * logits_row,
                                                 float * out_conf_scalar,
                                                 int vocab_size, int D, int markov_rank,
                                                 hipStream_t stream) {
    if (vocab_size > 0) {
        hipLaunchKernelGGL(k_ds41_dspark_markov_bias_ptr, dim3((uint32_t) ((vocab_size + 7) / 8)), dim3(256), 0, stream,
                           markov_w1_bf16, markov_w2_bf16, prev_tok_dev_ptr, logits_row, vocab_size, markov_rank);
    }
    if (conf_proj_f32 && x_unnorm_f32 && out_conf_scalar) {
        hipLaunchKernelGGL(k_ds41_dspark_conf_ptr, dim3(1), dim3(256), 0, stream,
                           markov_w1_bf16, conf_proj_f32, x_unnorm_f32, prev_tok_dev_ptr, out_conf_scalar, D, markov_rank);
    }
}

void launch_ds41_p2p_allreduce_f32(float * local_buf,
                                   float * peer_recv,
                                   const float * local_recv,
                                   uint32_t * peer_sig,
                                   uint32_t * local_sig,
                                   int count, int slot, uint32_t epoch,
                                   hipStream_t stream) {
    if (count <= 0) return;
    const uint32_t nb = (count <= 32768) ? 1u : 16u;
    hipLaunchKernelGGL(k_ds41_p2p_allreduce_f32, dim3(nb), dim3(512), 0, stream,
                       local_buf, peer_recv, local_recv, peer_sig, local_sig, count, slot, epoch);
}

void launch_ds41_p2p_allreduce_bf16(float * local_buf,
                                    uint16_t * peer_recv_bf16,
                                    const uint16_t * local_recv_bf16,
                                    uint32_t * peer_sig,
                                    uint32_t * local_sig,
                                    int count, int slot, uint32_t epoch,
                                    hipStream_t stream) {
    if (count <= 0) return;
    const uint32_t nb = (count <= 32768) ? 1u : 16u;
    hipLaunchKernelGGL(k_ds41_p2p_allreduce_bf16, dim3(nb), dim3(512), 0, stream,
                       local_buf, peer_recv_bf16, local_recv_bf16, peer_sig, local_sig, count, slot, epoch);
}

void launch_ds41_dequant_q5k_rows_f32(const uint8_t * raw_q5k,
                                      float * out_f32,
                                      int n_rows,
                                      hipStream_t stream) {
    if (n_rows <= 0) return;
    const dim3 grid((uint32_t) ((n_rows + 3) / 4));
    hipLaunchKernelGGL(k_ds41_dequant_q5k_rows_f32, grid, dim3(32, 4), 0, stream,
                       raw_q5k, out_f32, n_rows);
}

namespace {

__device__ __forceinline__ int ds41_sdot4(int a, int b, int c) {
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

__device__ __forceinline__ uint32_t ds41_trellis_mul1(uint32_t s) {
    return __umul24(s, TRELLIS_MUL_LO) + (__umul24(s, TRELLIS_MUL_HI) << 24);
}
__device__ __forceinline__ uint32_t ds41_trellis_mul2(uint32_t s) {
    return __umul24(s, TRELLIS_MUL2_LO) + (__umul24(s, TRELLIS_MUL2_HI) << 24);
}

// KB == 1 -> Q1_5_ROCMFPX (1.625 bpw, 13 u32/256, 2D vector trellis); KB == 2 -> Q2_T_ROCMFPX (2.125 bpw, 17 u32/256).
template <uint32_t KB>
__device__ __forceinline__ int32_t ds41_trellis_pack4(uint32_t bits) {
    if constexpr (KB == 1u) {
        const uint32_t s0 = bits & 0x3FFFu;
        const uint32_t s1 = __builtin_amdgcn_ubfe(bits, 3u, 14u);
        const uint32_t u0 = ds41_trellis_mul1(s0);
        const uint32_t u1 = ds41_trellis_mul2(s0);
        const uint32_t u2 = ds41_trellis_mul1(s1);
        const uint32_t u3 = ds41_trellis_mul2(s1);
        uint32_t p02 = __builtin_amdgcn_sad_u8(u0, 0u, 0x02030203u);
        p02 = __builtin_amdgcn_sad_hi_u8(u2, 0u, p02);
        uint32_t p13 = __builtin_amdgcn_sad_u8(u1, 0u, 0x02030203u);
        p13 = __builtin_amdgcn_sad_hi_u8(u3, 0u, p13);
        return (int32_t) (((p02 >> 2) & 0x00FF00FFu) | ((p13 << 6) & 0xFF00FF00u));
    } else {
        const uint32_t s0 = bits & 0x3FFFu;
        const uint32_t s1 = __builtin_amdgcn_ubfe(bits, 1u * KB, 14u);
        const uint32_t s2 = __builtin_amdgcn_ubfe(bits, 2u * KB, 14u);
        const uint32_t s3 = __builtin_amdgcn_ubfe(bits, 3u * KB, 14u);
        const uint32_t u0 = ds41_trellis_mul1(s0);
        const uint32_t u1 = ds41_trellis_mul1(s1);
        const uint32_t u2 = ds41_trellis_mul1(s2);
        const uint32_t u3 = ds41_trellis_mul1(s3);
        uint32_t p02 = __builtin_amdgcn_sad_u8(u0, 0u, 0x02030203u);
        p02 = __builtin_amdgcn_sad_hi_u8(u2, 0u, p02);
        uint32_t p13 = __builtin_amdgcn_sad_u8(u1, 0u, 0x02030203u);
        p13 = __builtin_amdgcn_sad_hi_u8(u3, 0u, p13);
        return (int32_t) (((p02 >> 2) & 0x00FF00FFu) | ((p13 << 6) & 0xFF00FF00u));
    }
}

template <uint32_t KB>
__device__ __forceinline__ float ds41_trellis_dot128_swiz(const uint32_t * __restrict__ blk,
                                                          const int32_t * __restrict__ xq,
                                                          const float * __restrict__ xd,
                                                          int half) {
    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    constexpr uint32_t STEP4 = (KB == 1u) ? 6u : (4u * KB);
    const uint32_t p0_init = (KB == 1u)
                               ? (21u + (uint32_t) (half * 32) * 6u)
                               : ((32u - 14u + KB) + (uint32_t) (half * 128) * KB);
    uint32_t cur_wi = p0_init >> 5;
    uint32_t w0 = blk[cur_wi * 16u];
    uint32_t w1 = (cur_wi + 1u < NW) ? blk[(cur_wi + 1u) * 16u] : 0u;
    float bsum = 0.0f;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        int isum = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t p  = p0_init + (uint32_t) (sb * 8 + q) * STEP4;
            const uint32_t wi = p >> 5;
            const uint32_t sh = p & 31u;
            if (wi != cur_wi) {
                w0 = (wi == cur_wi + 1u) ? w1 : blk[wi * 16u];
                w1 = (wi + 1u < NW) ? blk[(wi + 1u) * 16u] : 0u;
                cur_wi = wi;
            }
            const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
            isum = ds41_sdot4(ds41_trellis_pack4<KB>(bits), xq[sb * 8 + q], isum);
        }
        bsum += (float) isum * xd[sb];
    }
    return bsum;
}

__global__ void k_ds41_quant_f32_to_q8(const float * __restrict__ x,
                                       int32_t * __restrict__ out_qs,
                                       float * __restrict__ out_d,
                                       int64_t n_blocks) {
    const int64_t blk = (int64_t) blockIdx.x * 4 + threadIdx.y;
    if (blk >= n_blocks) return;
    const int lane = (int) threadIdx.x;
    const float v = x[blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
    const float d   = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t q  = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q1 = __shfl_down(q, 1, WAVE);
    const uint32_t q2 = __shfl_down(q, 2, WAVE);
    const uint32_t q3 = __shfl_down(q, 3, WAVE);
    if ((lane & 3) == 0) out_qs[blk * 8 + (lane >> 2)] = (int32_t) (q | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) out_d[blk] = d;
}

// Tile-16 Preswizzled Pointer-Table Fused Gate+Up -> Clamped SwiGLU -> Q8_0 (0 LUTs, 100% coalesced 64B loads!).
template <uint32_t KB>
__global__ void k_ds41_moe_trellis_gate_up_ptrs(const void * const * __restrict__ gate_ptrs,
                                                const void * const * __restrict__ up_ptrs,
                                                const int32_t * __restrict__ in_qs,
                                                const float * __restrict__ in_d,
                                                int32_t * __restrict__ h_qs,
                                                float * __restrict__ h_d,
                                                int d_ff, int d_model, int n_expert_used,
                                                float swiglu_limit) {
    const int grp32 = (int) blockIdx.x;
    const int slot  = (int) blockIdx.y;
    const int tok   = (int) blockIdx.z;
    const int entry = tok * n_expert_used + slot;
    const uint32_t * wg = (const uint32_t *) gate_ptrs[entry];
    const uint32_t * wu = (const uint32_t *) up_ptrs[entry];
    if (!wg || !wu) return;

    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    const int nb    = d_model / 256;
    const int nb32  = d_model / 32;
    const int lane  = (int) threadIdx.x;
    const int warp  = (int) threadIdx.y; // 0..3
    const int r     = lane & 15;
    const int half  = lane >> 4;
    const int32_t * xq_tok = in_qs + (int64_t) tok * nb32 * 8;
    const float *   xd_tok = in_d  + (int64_t) tok * nb32;

    __shared__ float smem_g[4][32];
    __shared__ float smem_u[4][32];
    __shared__ float s_act[32];

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tile = grp32 * 2 + pass;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int bk = warp; bk < nb; bk += 4) {
            const size_t off = ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
            const uint32_t * bg = wg + off;
            const uint32_t * bu = wu + off;
            const float dg = f16_to_f32((uint16_t) (bg[0] & 0xFFFFu));
            const float du = f16_to_f32((uint16_t) (bu[0] & 0xFFFFu));
            const int32_t * xq = xq_tok + bk * 64 + half * 32;
            const float *   xd = xd_tok + bk * 8  + half * 4;
            acc_g += dg * ds41_trellis_dot128_swiz<KB>(bg, xq, xd, half);
            acc_u += du * ds41_trellis_dot128_swiz<KB>(bu, xq, xd, half);
        }
        smem_g[warp][lane] = acc_g;
        smem_u[warp][lane] = acc_u;
        __syncthreads();
        if (warp == 0 && lane < 16) {
            float gv = (smem_g[0][r] + smem_g[0][r + 16]) + (smem_g[1][r] + smem_g[1][r + 16])
                     + (smem_g[2][r] + smem_g[2][r + 16]) + (smem_g[3][r] + smem_g[3][r + 16]);
            float uv = (smem_u[0][r] + smem_u[0][r + 16]) + (smem_u[1][r] + smem_u[1][r + 16])
                     + (smem_u[2][r] + smem_u[2][r + 16]) + (smem_u[3][r] + smem_u[3][r + 16]);
            if (swiglu_limit > 0.0f) {
                gv = fminf(gv, swiglu_limit);
                uv = fmaxf(-swiglu_limit, fminf(uv, swiglu_limit));
            }
            s_act[pass * 16 + r] = (gv / (1.0f + expf(-gv))) * uv;
        }
        __syncthreads();
    }

    if (warp == 0) {
        const float v = s_act[lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
        const float d   = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t q  = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v * inv)));
        const int64_t out_blk = (int64_t) entry * (d_ff / 32) + grp32;
        if (lane == 0) h_d[out_blk] = d;
        const uint32_t q1 = __shfl_down(q, 1, WAVE);
        const uint32_t q2 = __shfl_down(q, 2, WAVE);
        const uint32_t q3 = __shfl_down(q, 3, WAVE);
        if ((lane & 3) == 0) h_qs[out_blk * 8 + (lane >> 2)] = (int32_t) (q | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
}

// Tile-16 Preswizzled Pointer-Table Fused Down + Weighted Accumulate (0 atomics, 0 LUTs!).
template <uint32_t KB>
__global__ void k_ds41_moe_trellis_down_ptrs(const void * const * __restrict__ down_ptrs,
                                             const int32_t * __restrict__ h_qs,
                                             const float * __restrict__ h_d,
                                             const float * __restrict__ topk_weights,
                                             float * __restrict__ Y,
                                             int d_model, int d_ff, int n_expert_used,
                                             bool accumulate_y) {
    const int tile = (int) blockIdx.x;
    const int tok  = (int) blockIdx.z;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y; // 0..3
    const int r    = lane & 15;
    const int half = lane >> 4;
    const int row  = tile * 16 + r;
    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    const int nb   = d_ff / 256;
    const int nb32 = d_ff / 32;

    float tot = 0.0f;
    if (row < d_model) {
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int entry = tok * n_expert_used + slot;
            const uint32_t * wd = (const uint32_t *) down_ptrs[entry];
            if (!wd) continue;
            const float wt = topk_weights[entry];
            const int32_t * xq_e = h_qs + (int64_t) entry * nb32 * 8;
            const float *   xd_e = h_d  + (int64_t) entry * nb32;
            float s = 0.0f;
            for (int bk = warp; bk < nb; bk += 4) {
                const uint32_t * bd = wd + ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
                const float d = f16_to_f32((uint16_t) (bd[0] & 0xFFFFu));
                s += d * ds41_trellis_dot128_swiz<KB>(bd, xq_e + bk * 64 + half * 32, xd_e + bk * 8 + half * 4, half);
            }
            tot += s * wt;
        }
    }
    __shared__ float smem[4][32];
    smem[warp][lane] = tot;
    __syncthreads();
    if (warp == 0 && lane < 16 && row < d_model) {
        const float res = (smem[0][r] + smem[0][r + 16]) + (smem[1][r] + smem[1][r + 16])
                        + (smem[2][r] + smem[2][r + 16]) + (smem[3][r] + smem[3][r + 16]);
        if (accumulate_y) Y[(int64_t) tok * d_model + row] += res;
        else              Y[(int64_t) tok * d_model + row]  = res;
    }
}

} // namespace

bool launch_ds41_trellis_moe_ptrs_gpu(KernelContext & kctx,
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
                                      float swiglu_limit) {
    if ((gate_up_type != TensorType::Q1_5_ROCMFPX && gate_up_type != TensorType::Q2_T_ROCMFPX) ||
        (down_type    != TensorType::Q1_5_ROCMFPX && down_type    != TensorType::Q2_T_ROCMFPX)) {
        return false;
    }
    if (n_tokens <= 0 || n_tokens > 32 || (d_model % 256 != 0) || (d_ff % 256 != 0)) return false;
    if ((size_t) n_tokens * (size_t) d_model > kctx.q8_act_elems) return false;
    if ((size_t) n_tokens * (size_t) n_expert_used * (size_t) d_ff > kctx.moe_inter_gate_elems) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * d_model) / 32;
        hipLaunchKernelGGL(k_ds41_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
    float *   h_d  = kctx.moe_inter_out;

    const dim3 grid_gu((uint32_t) (d_ff / 32), (uint32_t) n_expert_used, (uint32_t) n_tokens);
    if (gate_up_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_moe_trellis_gate_up_ptrs<1u>), grid_gu, dim3(32, 4), 0, stream,
                           gate_ptrs_dev, up_ptrs_dev, kctx.q8_x_qs, kctx.q8_x_d,
                           h_qs, h_d, d_ff, d_model, n_expert_used, swiglu_limit);
    } else {
        hipLaunchKernelGGL((k_ds41_moe_trellis_gate_up_ptrs<2u>), grid_gu, dim3(32, 4), 0, stream,
                           gate_ptrs_dev, up_ptrs_dev, kctx.q8_x_qs, kctx.q8_x_d,
                           h_qs, h_d, d_ff, d_model, n_expert_used, swiglu_limit);
    }

    const dim3 grid_dn((uint32_t) (d_model / 16), 1u, (uint32_t) n_tokens);
    if (down_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_moe_trellis_down_ptrs<1u>), grid_dn, dim3(32, 4), 0, stream,
                           down_ptrs_dev, h_qs, h_d, kctx.moe_topk_weights,
                           Y_f32, d_model, d_ff, n_expert_used, accumulate_y);
    } else {
        hipLaunchKernelGGL((k_ds41_moe_trellis_down_ptrs<2u>), grid_dn, dim3(32, 4), 0, stream,
                           down_ptrs_dev, h_qs, h_d, kctx.moe_topk_weights,
                           Y_f32, d_model, d_ff, n_expert_used, accumulate_y);
    }
    return true;
}

namespace {

// Wave 11L: Active-Expert Deduplicated Tile-16 Preswizzled ROCmTrellis Gate+Up -> SwiGLU -> Q8_0 (4 tokens/pass)!
// Decodes gate & up weights ONCE per unique expert across up to 4 tokens per pass (halves weight/PCIe reads for cnt=3..4!).
template <uint32_t KB, int C_MAX>
__device__ __forceinline__ void ds41_trellis_gate_up_dot128_multi(const uint32_t * __restrict__ bg,
                                                                  const uint32_t * __restrict__ bu,
                                                                  const int32_t * __restrict__ in_qs,
                                                                  const float * __restrict__ in_d,
                                                                  const int * __restrict__ s_toks,
                                                                  int nb32, int bk, int half, int c_cnt,
                                                                  float dg, float du,
                                                                  float & ag0, float & au0,
                                                                  float & ag1, float & au1,
                                                                  float & ag2, float & au2,
                                                                  float & ag3, float & au3) {
    constexpr uint32_t NW    = (KB == 1u) ? 13u : (1u + 8u * KB);
    constexpr uint32_t STEP4 = (KB == 1u) ? 6u  : (4u * KB);
    const uint32_t p0_init   = (KB == 1u)
                                 ? (21u + (uint32_t) (half * 32) * 6u)
                                 : ((32u - 14u + KB) + (uint32_t) (half * 128) * KB);
    uint32_t cur_wi = p0_init >> 5;
    uint32_t g0 = bg[cur_wi * 16u];
    uint32_t g1 = (cur_wi + 1u < NW) ? bg[(cur_wi + 1u) * 16u] : 0u;
    uint32_t u0 = bu[cur_wi * 16u];
    uint32_t u1 = (cur_wi + 1u < NW) ? bu[(cur_wi + 1u) * 16u] : 0u;

    const int q_base = bk * 64 + half * 32;
    const int d_base = bk * 8  + half * 4;
    const int32_t * xq0 = in_qs + (int64_t) s_toks[0] * nb32 * 8 + q_base;
    const float *   xd0 = in_d  + (int64_t) s_toks[0] * nb32     + d_base;
    const int32_t * xq1 = (C_MAX > 1 && c_cnt > 1) ? (in_qs + (int64_t) s_toks[1] * nb32 * 8 + q_base) : xq0;
    const float *   xd1 = (C_MAX > 1 && c_cnt > 1) ? (in_d  + (int64_t) s_toks[1] * nb32     + d_base) : xd0;
    const int32_t * xq2 = (C_MAX > 2 && c_cnt > 2) ? (in_qs + (int64_t) s_toks[2] * nb32 * 8 + q_base) : xq0;
    const float *   xd2 = (C_MAX > 2 && c_cnt > 2) ? (in_d  + (int64_t) s_toks[2] * nb32     + d_base) : xd0;
    const int32_t * xq3 = (C_MAX > 3 && c_cnt > 3) ? (in_qs + (int64_t) s_toks[3] * nb32 * 8 + q_base) : xq0;
    const float *   xd3 = (C_MAX > 3 && c_cnt > 3) ? (in_d  + (int64_t) s_toks[3] * nb32     + d_base) : xd0;

    float bg0 = 0.0f, bu0 = 0.0f, bg1 = 0.0f, bu1 = 0.0f;
    float bg2 = 0.0f, bu2 = 0.0f, bg3 = 0.0f, bu3 = 0.0f;

#pragma nounroll
    for (int sb = 0; sb < 4; ++sb) {
        int ig0 = 0, iu0 = 0, ig1 = 0, iu1 = 0, ig2 = 0, iu2 = 0, ig3 = 0, iu3 = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t p  = p0_init + (uint32_t) (sb * 8 + q) * STEP4;
            const uint32_t wi = p >> 5;
            const uint32_t sh = p & 31u;
            if (wi != cur_wi) {
                g0 = (wi == cur_wi + 1u) ? g1 : bg[wi * 16u];
                g1 = (wi + 1u < NW) ? bg[(wi + 1u) * 16u] : 0u;
                u0 = (wi == cur_wi + 1u) ? u1 : bu[wi * 16u];
                u1 = (wi + 1u < NW) ? bu[(wi + 1u) * 16u] : 0u;
                cur_wi = wi;
            }
            const uint32_t bits_g = (sh != 0u) ? __builtin_amdgcn_alignbit(g1, g0, sh) : g0;
            const uint32_t bits_u = (sh != 0u) ? __builtin_amdgcn_alignbit(u1, u0, sh) : u0;
            const int32_t  wg4    = ds41_trellis_pack4<KB>(bits_g);
            const int32_t  wu4    = ds41_trellis_pack4<KB>(bits_u);
            const int      off_q  = sb * 8 + q;
            const int32_t xv0 = xq0[off_q];
            ig0 = ds41_sdot4(wg4, xv0, ig0); iu0 = ds41_sdot4(wu4, xv0, iu0);
            if constexpr (C_MAX > 1) {
                if (c_cnt > 1) { const int32_t xv1 = xq1[off_q]; ig1 = ds41_sdot4(wg4, xv1, ig1); iu1 = ds41_sdot4(wu4, xv1, iu1); }
            }
            if constexpr (C_MAX > 2) {
                if (c_cnt > 2) { const int32_t xv2 = xq2[off_q]; ig2 = ds41_sdot4(wg4, xv2, ig2); iu2 = ds41_sdot4(wu4, xv2, iu2); }
            }
            if constexpr (C_MAX > 3) {
                if (c_cnt > 3) { const int32_t xv3 = xq3[off_q]; ig3 = ds41_sdot4(wg4, xv3, ig3); iu3 = ds41_sdot4(wu4, xv3, iu3); }
            }
        }
        const float d0 = xd0[sb]; bg0 += (float) ig0 * d0; bu0 += (float) iu0 * d0;
        if constexpr (C_MAX > 1) { if (c_cnt > 1) { const float d1 = xd1[sb]; bg1 += (float) ig1 * d1; bu1 += (float) iu1 * d1; } }
        if constexpr (C_MAX > 2) { if (c_cnt > 2) { const float d2 = xd2[sb]; bg2 += (float) ig2 * d2; bu2 += (float) iu2 * d2; } }
        if constexpr (C_MAX > 3) { if (c_cnt > 3) { const float d3 = xd3[sb]; bg3 += (float) ig3 * d3; bu3 += (float) iu3 * d3; } }
    }
    ag0 += dg * bg0; au0 += du * bu0;
    if constexpr (C_MAX > 1) { if (c_cnt > 1) { ag1 += dg * bg1; au1 += du * bu1; } }
    if constexpr (C_MAX > 2) { if (c_cnt > 2) { ag2 += dg * bg2; au2 += du * bu2; } }
    if constexpr (C_MAX > 3) { if (c_cnt > 3) { ag3 += dg * bg3; au3 += du * bu3; } }
}

template <uint32_t KB>
__launch_bounds__(128, 4)
__global__ void k_ds41_moe_trellis_gate_up_dedup(const Ds41MoeUniqDesc * __restrict__ descs,
                                                 const int32_t * __restrict__ in_qs,
                                                 const float * __restrict__ in_d,
                                                 int32_t * __restrict__ h_qs,
                                                 float * __restrict__ h_d,
                                                 int d_ff, int d_model, float swiglu_limit) {
    const int grp32 = (int) blockIdx.x;
    const int uid   = (int) blockIdx.y;
    const Ds41MoeUniqDesc & desc = descs[uid];
    const uint32_t * wg = (const uint32_t *) desc.gate;
    const uint32_t * wu = (const uint32_t *) desc.up;
    const int cnt = desc.cnt;
    if (!wg || !wu || cnt <= 0) return;

    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    const int nb    = d_model / 256;
    const int nb32  = d_model / 32;
    const int lane  = (int) threadIdx.x;
    const int warp  = (int) threadIdx.y; // 0..3
    const int r     = lane & 15;
    const int half  = lane >> 4;

    __shared__ float smem_g[4][4][32];
    __shared__ float smem_u[4][4][32];
    __shared__ float s_act[4][32];
    __shared__ int   s_toks[4];
    __shared__ int   s_ents[4];

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int c_cnt = min(4, cnt - c0);
        if (warp == 0 && lane < 4) {
            s_toks[lane] = (lane < c_cnt) ? desc.toks[c0 + lane] : 0;
            s_ents[lane] = (lane < c_cnt) ? desc.entries[c0 + lane] : 0;
        }
        __syncthreads();

#pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tile = grp32 * 2 + pass;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
            for (int bk = warp; bk < nb; bk += 4) {
                const size_t off = ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
                const uint32_t * bg = wg + off;
                const uint32_t * bu = wu + off;
                const float dg = f16_to_f32((uint16_t) (bg[0] & 0xFFFFu));
                const float du = f16_to_f32((uint16_t) (bu[0] & 0xFFFFu));
                ds41_trellis_gate_up_dot128_multi<KB, 4>(bg, bu, in_qs, in_d, s_toks, nb32, bk, half, c_cnt, dg, du,
                                                         ag0, au0, ag1, au1, ag2, au2, ag3, au3);
            }
            smem_g[0][warp][lane] = ag0; smem_u[0][warp][lane] = au0;
            if (c_cnt > 1) { smem_g[1][warp][lane] = ag1; smem_u[1][warp][lane] = au1; }
            if (c_cnt > 2) { smem_g[2][warp][lane] = ag2; smem_u[2][warp][lane] = au2; }
            if (c_cnt > 3) { smem_g[3][warp][lane] = ag3; smem_u[3][warp][lane] = au3; }
            __syncthreads();
            if (warp < c_cnt && lane < 16) {
                const int c = warp;
                float gv = (smem_g[c][0][r] + smem_g[c][0][r + 16]) + (smem_g[c][1][r] + smem_g[c][1][r + 16])
                         + (smem_g[c][2][r] + smem_g[c][2][r + 16]) + (smem_g[c][3][r] + smem_g[c][3][r + 16]);
                float uv = (smem_u[c][0][r] + smem_u[c][0][r + 16]) + (smem_u[c][1][r] + smem_u[c][1][r + 16])
                         + (smem_u[c][2][r] + smem_u[c][2][r + 16]) + (smem_u[c][3][r] + smem_u[c][3][r + 16]);
                if (swiglu_limit > 0.0f) {
                    gv = fminf(gv, swiglu_limit);
                    uv = fmaxf(-swiglu_limit, fminf(uv, swiglu_limit));
                }
                s_act[c][pass * 16 + r] = (gv / (1.0f + expf(-gv))) * uv;
            }
            __syncthreads();
        }

        if (warp < c_cnt) {
            const int c = warp;
            const float v = s_act[c][lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE));
            const float d   = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const uint32_t q  = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v * inv)));
            const int64_t out_blk = (int64_t) s_ents[c] * (d_ff / 32) + grp32;
            if (lane == 0) h_d[out_blk] = d;
            const uint32_t q1 = __shfl_down(q, 1, WAVE);
            const uint32_t q2 = __shfl_down(q, 2, WAVE);
            const uint32_t q3 = __shfl_down(q, 3, WAVE);
            if ((lane & 3) == 0) h_qs[out_blk * 8 + (lane >> 2)] = (int32_t) (q | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        __syncthreads();
    }
}

template <uint32_t KB, int C_MAX>
__device__ __forceinline__ void ds41_trellis_down_dot128_multi(const uint32_t * __restrict__ bd,
                                                               const int32_t * __restrict__ h_qs,
                                                               const float * __restrict__ h_d,
                                                               const int * __restrict__ s_ents,
                                                               int c0, int nb32, int bk, int half,
                                                               int c_cnt, float d,
                                                               float & as0, float & as1,
                                                               float & as2, float & as3) {
    constexpr uint32_t NW    = (KB == 1u) ? 13u : (1u + 8u * KB);
    constexpr uint32_t STEP4 = (KB == 1u) ? 6u  : (4u * KB);
    const uint32_t p0_init   = (KB == 1u)
                                 ? (21u + (uint32_t) (half * 32) * 6u)
                                 : ((32u - 14u + KB) + (uint32_t) (half * 128) * KB);
    uint32_t cur_wi = p0_init >> 5;
    uint32_t w0 = bd[cur_wi * 16u];
    uint32_t w1 = (cur_wi + 1u < NW) ? bd[(cur_wi + 1u) * 16u] : 0u;

    const int q_base = bk * 64 + half * 32;
    const int d_base = bk * 8  + half * 4;
    const int32_t * xq0 = h_qs + (int64_t) s_ents[c0 + 0] * nb32 * 8 + q_base;
    const float *   xd0 = h_d  + (int64_t) s_ents[c0 + 0] * nb32     + d_base;
    const int32_t * xq1 = (C_MAX > 1 && c_cnt > 1) ? (h_qs + (int64_t) s_ents[c0 + 1] * nb32 * 8 + q_base) : xq0;
    const float *   xd1 = (C_MAX > 1 && c_cnt > 1) ? (h_d  + (int64_t) s_ents[c0 + 1] * nb32     + d_base) : xd0;
    const int32_t * xq2 = (C_MAX > 2 && c_cnt > 2) ? (h_qs + (int64_t) s_ents[c0 + 2] * nb32 * 8 + q_base) : xq0;
    const float *   xd2 = (C_MAX > 2 && c_cnt > 2) ? (h_d  + (int64_t) s_ents[c0 + 2] * nb32     + d_base) : xd0;
    const int32_t * xq3 = (C_MAX > 3 && c_cnt > 3) ? (h_qs + (int64_t) s_ents[c0 + 3] * nb32 * 8 + q_base) : xq0;
    const float *   xd3 = (C_MAX > 3 && c_cnt > 3) ? (h_d  + (int64_t) s_ents[c0 + 3] * nb32     + d_base) : xd0;

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

#pragma nounroll
    for (int sb = 0; sb < 4; ++sb) {
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t p  = p0_init + (uint32_t) (sb * 8 + q) * STEP4;
            const uint32_t wi = p >> 5;
            const uint32_t sh = p & 31u;
            if (wi != cur_wi) {
                w0 = (wi == cur_wi + 1u) ? w1 : bd[wi * 16u];
                w1 = (wi + 1u < NW) ? bd[(wi + 1u) * 16u] : 0u;
                cur_wi = wi;
            }
            const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
            const int32_t  wd4  = ds41_trellis_pack4<KB>(bits);
            const int      off_q = sb * 8 + q;
            i0 = ds41_sdot4(wd4, xq0[off_q], i0);
            if constexpr (C_MAX > 1) { if (c_cnt > 1) i1 = ds41_sdot4(wd4, xq1[off_q], i1); }
            if constexpr (C_MAX > 2) { if (c_cnt > 2) i2 = ds41_sdot4(wd4, xq2[off_q], i2); }
            if constexpr (C_MAX > 3) { if (c_cnt > 3) i3 = ds41_sdot4(wd4, xq3[off_q], i3); }
        }
        b0 += (float) i0 * xd0[sb];
        if constexpr (C_MAX > 1) { if (c_cnt > 1) b1 += (float) i1 * xd1[sb]; }
        if constexpr (C_MAX > 2) { if (c_cnt > 2) b2 += (float) i2 * xd2[sb]; }
        if constexpr (C_MAX > 3) { if (c_cnt > 3) b3 += (float) i3 * xd3[sb]; }
    }
    as0 += d * b0;
    if constexpr (C_MAX > 1) { if (c_cnt > 1) as1 += d * b1; }
    if constexpr (C_MAX > 2) { if (c_cnt > 2) as2 += d * b2; }
    if constexpr (C_MAX > 3) { if (c_cnt > 3) as3 += d * b3; }
}

// Wave 11E: Active-Expert Deduplicated Down + Weighted Accumulate (0 atomics, 0 nullptr waste, 0 B spills!).
// Grid: (d_model / 16, 1), Block: (32, 4). Decodes each unique expert ONCE across ALL tokens selecting it!
template <uint32_t KB>
__launch_bounds__(128, 4)
__global__ void k_ds41_moe_trellis_down_dedup(const Ds41MoeUniqDesc * __restrict__ descs,
                                              int n_uniq,
                                              const int32_t * __restrict__ h_qs,
                                              const float * __restrict__ h_d,
                                              const float * __restrict__ topk_weights,
                                              float * __restrict__ Y,
                                              int d_model, int d_ff, int n_tokens,
                                              bool accumulate_y) {
    const int tile = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y; // 0..3
    const int r    = lane & 15;
    const int half = lane >> 4;
    const int row  = tile * 16 + r;
    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    const int nb   = d_ff / 256;
    const int nb32 = d_ff / 32;

    __shared__ float s_ytok[4][8][32];
    __shared__ int   s_loc_ents[16];
    __shared__ int   s_loc_toks[16];
    __shared__ int   s_n_loc;

    for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        const int t_cnt = min(8, n_tokens - t0);
        for (int tk = 0; tk < t_cnt; ++tk) s_ytok[warp][tk][lane] = 0.0f;
        __syncthreads();

        for (int u = 0; u < n_uniq; ++u) {
            const Ds41MoeUniqDesc & desc = descs[u];
            const uint32_t * wd = (const uint32_t *) desc.down;
            const int cnt = desc.cnt;
            if (!wd || cnt <= 0) continue;

            if (warp == 0 && lane == 0) {
                int nl = 0;
                for (int i = 0; i < cnt; ++i) {
                    const int tk = desc.toks[i];
                    if (tk >= t0 && tk < t0 + t_cnt) {
                        s_loc_ents[nl] = desc.entries[i];
                        s_loc_toks[nl] = tk - t0;
                        ++nl;
                    }
                }
                s_n_loc = nl;
            }
            __syncthreads();
            const int n_loc = s_n_loc;
            if (n_loc == 0) continue;

            if (row < d_model) {
                for (int c0 = 0; c0 < n_loc; c0 += 4) {
                    const int c_cnt = min(4, n_loc - c0);
                    float as0 = 0.0f, as1 = 0.0f, as2 = 0.0f, as3 = 0.0f;
                    for (int bk = warp; bk < nb; bk += 4) {
                        const uint32_t * bd = wd + ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
                        const float d = f16_to_f32((uint16_t) (bd[0] & 0xFFFFu));
                        ds41_trellis_down_dot128_multi<KB, 4>(bd, h_qs, h_d, s_loc_ents, c0, nb32, bk, half, c_cnt, d, as0, as1, as2, as3);
                    }
                    s_ytok[warp][s_loc_toks[c0 + 0]][lane] += as0 * topk_weights[s_loc_ents[c0 + 0]];
                    if (c_cnt > 1) s_ytok[warp][s_loc_toks[c0 + 1]][lane] += as1 * topk_weights[s_loc_ents[c0 + 1]];
                    if (c_cnt > 2) s_ytok[warp][s_loc_toks[c0 + 2]][lane] += as2 * topk_weights[s_loc_ents[c0 + 2]];
                    if (c_cnt > 3) s_ytok[warp][s_loc_toks[c0 + 3]][lane] += as3 * topk_weights[s_loc_ents[c0 + 3]];
                }
            }
            __syncthreads();
        }

        if (warp == 0 && lane < 16 && row < d_model) {
            for (int tk = 0; tk < t_cnt; ++tk) {
                const float res = (s_ytok[0][tk][r] + s_ytok[0][tk][r + 16]) + (s_ytok[1][tk][r] + s_ytok[1][tk][r + 16])
                                + (s_ytok[2][tk][r] + s_ytok[2][tk][r + 16]) + (s_ytok[3][tk][r] + s_ytok[3][tk][r + 16]);
                if (accumulate_y) Y[(int64_t) (t0 + tk) * d_model + row] += res;
                else              Y[(int64_t) (t0 + tk) * d_model + row]  = res;
            }
        }
        __syncthreads();
    }
}

// Wave 11J: Parallel-U Active-Expert Deduplicated Down (grid = (d_model/16, n_uniq), 0 atomics, 0-ULP deterministic!).
// Unleashes 11x higher PCIe Gen5 Zero-Copy MLP on down_exps by computing ALL n_uniq experts concurrently into
// kctx.staging_w (unused during decode!) followed by a 5-us deterministic reduction across u = 0..n_uniq-1!
template <uint32_t KB>
__launch_bounds__(128, 4)
__global__ void k_ds41_moe_trellis_down_dedup_par(const Ds41MoeUniqDesc * __restrict__ descs,
                                                  const int32_t * __restrict__ h_qs,
                                                  const float * __restrict__ h_d,
                                                  const float * __restrict__ topk_weights,
                                                  float * __restrict__ partial_Y,
                                                  int d_model, int d_ff, int n_tokens) {
    const int tile = (int) blockIdx.x;
    const int uid  = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y; // 0..3
    const int r    = lane & 15;
    const int half = lane >> 4;
    const int row  = tile * 16 + r;
    constexpr uint32_t NW = (KB == 1u) ? 13u : (1u + 8u * KB);
    const int nb   = d_ff / 256;
    const int nb32 = d_ff / 32;

    const Ds41MoeUniqDesc & desc = descs[uid];
    const uint32_t * wd = (const uint32_t *) desc.down;
    const int cnt = desc.cnt;
    float * py_u = partial_Y + (int64_t) uid * (int64_t) n_tokens * d_model;

    if (!wd || cnt <= 0 || row >= d_model) {
        if (warp == 0 && lane < 16 && row < d_model) {
            for (int tk = 0; tk < n_tokens; ++tk) py_u[(int64_t) tk * d_model + row] = 0.0f;
        }
        return;
    }

    __shared__ float s_ytok[4][16][32];
    __shared__ int   s_ents[16];
    __shared__ int   s_toks[16];
    if (warp == 0 && lane < 16) {
        s_ents[lane] = (lane < cnt) ? desc.entries[lane] : 0;
        s_toks[lane] = (lane < cnt) ? desc.toks[lane]    : 0;
    }
    for (int tk = 0; tk < n_tokens; ++tk) s_ytok[warp][tk][lane] = 0.0f;
    __syncthreads();

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int c_cnt = min(4, cnt - c0);
        float as0 = 0.0f, as1 = 0.0f, as2 = 0.0f, as3 = 0.0f;
        for (int bk = warp; bk < nb; bk += 4) {
            const uint32_t * bd = wd + ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
            const float d = f16_to_f32((uint16_t) (bd[0] & 0xFFFFu));
            ds41_trellis_down_dot128_multi<KB, 4>(bd, h_qs, h_d, s_ents, c0, nb32, bk, half, c_cnt, d, as0, as1, as2, as3);
        }
        s_ytok[warp][s_toks[c0 + 0]][lane] += as0 * topk_weights[s_ents[c0 + 0]];
        if (c_cnt > 1) s_ytok[warp][s_toks[c0 + 1]][lane] += as1 * topk_weights[s_ents[c0 + 1]];
        if (c_cnt > 2) s_ytok[warp][s_toks[c0 + 2]][lane] += as2 * topk_weights[s_ents[c0 + 2]];
        if (c_cnt > 3) s_ytok[warp][s_toks[c0 + 3]][lane] += as3 * topk_weights[s_ents[c0 + 3]];
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        for (int tk = 0; tk < n_tokens; ++tk) {
            const float res = (s_ytok[0][tk][r] + s_ytok[0][tk][r + 16]) + (s_ytok[1][tk][r] + s_ytok[1][tk][r + 16])
                            + (s_ytok[2][tk][r] + s_ytok[2][tk][r + 16]) + (s_ytok[3][tk][r] + s_ytok[3][tk][r + 16]);
            py_u[(int64_t) tk * d_model + row] = res;
        }
    }
}

__global__ void k_ds41_moe_down_reduce(const float * __restrict__ partial_Y,
                                       float * __restrict__ Y,
                                       int n_uniq, int n_tokens, int d_model,
                                       bool accumulate_y) {
    const int d  = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int tk = (int) blockIdx.y;
    if (d >= d_model || tk >= n_tokens) return;
    const int64_t stride = (int64_t) n_tokens * d_model;
    const int64_t off    = (int64_t) tk * d_model + d;
    float sum = 0.0f;
    for (int u = 0; u < n_uniq; ++u) {
        sum += partial_Y[(int64_t) u * stride + off];
    }
    if (accumulate_y) Y[off] += sum;
    else              Y[off]  = sum;
}

} // namespace

bool launch_ds41_trellis_moe_dedup_gpu(KernelContext & kctx,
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
                                       float swiglu_limit) {
    if (n_uniq <= 0) return true;
    if ((gate_up_type != TensorType::Q1_5_ROCMFPX && gate_up_type != TensorType::Q2_T_ROCMFPX) ||
        (down_type    != TensorType::Q1_5_ROCMFPX && down_type    != TensorType::Q2_T_ROCMFPX)) {
        return false;
    }
    if (n_tokens <= 0 || n_tokens > 32 || (d_model % 256 != 0) || (d_ff % 256 != 0)) return false;
    if ((size_t) n_tokens * (size_t) d_model > kctx.q8_act_elems) return false;
    if ((size_t) n_tokens * (size_t) n_expert_used * (size_t) d_ff > kctx.moe_inter_gate_elems) return false;

    if (!reuse_q8) {
        const int64_t nblk = (n_tokens * d_model) / 32;
        hipLaunchKernelGGL(k_ds41_quant_f32_to_q8, dim3((uint32_t) ((nblk + 3) / 4)), dim3(32, 4), 0, stream,
                           X_f32, kctx.q8_x_qs, kctx.q8_x_d, nblk);
    }

    int32_t * h_qs = (int32_t *) kctx.moe_inter_up;
    float *   h_d  = kctx.moe_inter_out;

    const dim3 grid_gu((uint32_t) (d_ff / 32), (uint32_t) n_uniq);
    if (gate_up_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_moe_trellis_gate_up_dedup<1u>), grid_gu, dim3(32, 4), 0, stream,
                           uniq_descs_dev, kctx.q8_x_qs, kctx.q8_x_d, h_qs, h_d, d_ff, d_model, swiglu_limit);
    } else {
        hipLaunchKernelGGL((k_ds41_moe_trellis_gate_up_dedup<2u>), grid_gu, dim3(32, 4), 0, stream,
                           uniq_descs_dev, kctx.q8_x_qs, kctx.q8_x_d, h_qs, h_d, d_ff, d_model, swiglu_limit);
    }

    // Wave 11L: Parallel-U down_exps into kctx.bf16_weight_buf (72 MiB unused during T<=16 decode) for n_uniq >= 2!
    const size_t par_f32_elems = (size_t) n_uniq * (size_t) n_tokens * (size_t) d_model;
    const size_t staging_f32_cap = kctx.bf16_weight_elems / 2; // bf16_weight_buf holds BF16 (2 B/elem)
    if (n_uniq >= 2 && n_tokens <= 16 && kctx.bf16_weight_buf != nullptr && par_f32_elems <= staging_f32_cap) {
        float * partial_Y = (float *) kctx.bf16_weight_buf;
        const dim3 grid_par((uint32_t) (d_model / 16), (uint32_t) n_uniq);
        if (down_type == TensorType::Q1_5_ROCMFPX) {
            hipLaunchKernelGGL((k_ds41_moe_trellis_down_dedup_par<1u>), grid_par, dim3(32, 4), 0, stream,
                               uniq_descs_dev, h_qs, h_d, kctx.moe_topk_weights,
                               partial_Y, d_model, d_ff, (int) n_tokens);
        } else {
            hipLaunchKernelGGL((k_ds41_moe_trellis_down_dedup_par<2u>), grid_par, dim3(32, 4), 0, stream,
                               uniq_descs_dev, h_qs, h_d, kctx.moe_topk_weights,
                               partial_Y, d_model, d_ff, (int) n_tokens);
        }
        hipLaunchKernelGGL(k_ds41_moe_down_reduce, dim3((uint32_t) ((d_model + 255) / 256), (uint32_t) n_tokens), dim3(256), 0, stream,
                           partial_Y, Y_f32, n_uniq, (int) n_tokens, d_model, accumulate_y);
        return true;
    }

    const dim3 grid_dn((uint32_t) (d_model / 16), 1u);
    if (down_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_moe_trellis_down_dedup<1u>), grid_dn, dim3(32, 4), 0, stream,
                           uniq_descs_dev, n_uniq, h_qs, h_d, kctx.moe_topk_weights,
                           Y_f32, d_model, d_ff, (int) n_tokens, accumulate_y);
    } else {
        hipLaunchKernelGGL((k_ds41_moe_trellis_down_dedup<2u>), grid_dn, dim3(32, 4), 0, stream,
                           uniq_descs_dev, n_uniq, h_qs, h_d, kctx.moe_topk_weights,
                           Y_f32, d_model, d_ff, (int) n_tokens, accumulate_y);
    }
    return true;
}

// =============================================================================
// Wave 11L: L3-Resident Dequant-Once Zero-Atomic Batched FP8 Prefill MoE (gfx12)
// =============================================================================

namespace {

#if defined(__gfx1200__) || defined(__gfx1201__)
using ds41_pf_f32x8 = float   __attribute__((ext_vector_type(8)));
using ds41_pf_i32x2 = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t ds41_pack4_fp8(float a, float b, float c, float d) {
    uint32_t r = 0u;
    r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, r, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return r;
}

__device__ __forceinline__ uint32_t ds41_pack4_fp8_sat(float a, float b, float c, float d) {
    return ds41_pack4_fp8(
        fmaxf(-448.0f, fminf(448.0f, a)),
        fmaxf(-448.0f, fminf(448.0f, b)),
        fmaxf(-448.0f, fminf(448.0f, c)),
        fmaxf(-448.0f, fminf(448.0f, d)));
}
#endif

__global__ void k_ds41_quant_f32_to_fp8_perrow(const float * __restrict__ x,
                                               uint32_t * __restrict__ x_fp8,
                                               float * __restrict__ x_sc,
                                               int64_t N, int64_t K) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= N) return;
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;  // 0..255
    const float * xr = x     + (size_t) row * (size_t) K;
    uint32_t *   dst = x_fp8 + (size_t) row * (size_t) (K / 4);
    __shared__ float s_am[8];

    if (K <= 4096) {
        float4 r[4];
        float am = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t off = (int64_t) (p * 256 + tid) * 4;
            if (off < K) {
                r[p] = *((const float4 *) (xr + off));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(r[p].x), fabsf(r[p].y)),
                                     fmaxf(fabsf(r[p].z), fabsf(r[p].w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, WAVE));
        if (lane == 0) s_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_am[lane] : 0.0f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WAVE));
            if (lane == 0) {
                x_sc[row] = (v > 1e-12f) ? (v * (1.0f / 240.0f)) : 0.0f;
                s_am[0]   = (v > 1e-12f) ? (240.0f / v) : 0.0f;
            }
        }
        __syncthreads();
        const float inv = s_am[0];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t off = (int64_t) (p * 256 + tid) * 4;
            if (off < K) {
                dst[off >> 2] = ds41_pack4_fp8(r[p].x * inv, r[p].y * inv, r[p].z * inv, r[p].w * inv);
            }
        }
        return;
    }

    float am = 0.0f;
    for (int64_t off = (int64_t) tid * 4; off < K; off += 256 * 4) {
        const float4 v = *((const float4 *) (xr + off));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, WAVE));
    if (lane == 0) s_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_am[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WAVE));
        if (lane == 0) {
            x_sc[row] = (v > 1e-12f) ? (v * (1.0f / 240.0f)) : 0.0f;
            s_am[0]   = (v > 1e-12f) ? (240.0f / v) : 0.0f;
        }
    }
    __syncthreads();
    const float inv = s_am[0];
    for (int64_t off = (int64_t) tid * 4; off < K; off += 256 * 4) {
        const float4 v = *((const float4 *) (xr + off));
        dst[off >> 2] = ds41_pack4_fp8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
#endif
}

// Kernel 1: Batched Dequant-Once (AMD_TILE16_SWIZ ROCmTrellis -> L3-Resident Row-Major FP8-E4M3)!
// Unpacks B_sub <= 6 experts (4 * 11.25 MiB = 45 MiB <= 64 MiB R9700 Infinity Cache) ONCE per expert!
// Grid: (K / 256, M / 16, B_sub), Block: (16, 8) -> 4 KB LDS, 100% coalesced, 0 B spills!
template <uint32_t KB>
__global__ void k_ds41_pf_deq_trellis_sub_fp8(Ds41PfSubBatch sb,
                                              uint32_t * __restrict__ W_fp8_pool,
                                              int64_t n_rows, int64_t n_cols) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int bi = (int) blockIdx.z;
    if (bi >= sb.n_exp) return;
    const uint32_t * src = (const uint32_t *) sb.w[bi];
    if (!src) return;

    constexpr uint32_t NW    = (KB == 1u) ? 13u : (1u + 8u * KB);
    constexpr uint32_t STEP4 = (KB == 1u) ? 6u  : (4u * KB);
    constexpr float W_FP8_BOOST = 8.0f;

    const int64_t n_blocks_k = n_cols / 256;
    const int64_t k_u32      = n_cols / 4;
    const int64_t tile       = (int64_t) blockIdx.y;
    const int64_t bk         = (int64_t) blockIdx.x;
    const int r   = (int) threadIdx.x; // 0..15
    const int sb8 = (int) threadIdx.y; // 0..7
    const int tid = sb8 * 16 + r;      // 0..127

    uint32_t * dst_fp8 = W_fp8_pool + (size_t) bi * ((size_t) n_rows * (size_t) k_u32);
    __shared__ uint32_t sF[16][65];    // 4,160 B (+1 pad -> 0-conflict LDS stores on r = 0..15!)

    const uint32_t * blk = src + ((size_t) (tile * n_blocks_k + bk) * NW) * 16u + (uint32_t) r;
    const float d = f16_to_f32((uint16_t) (blk[0] & 0xFFFFu)) * W_FP8_BOOST;
    const uint32_t j0 = (uint32_t) (sb8 * 32);
    const uint32_t p0 = (KB == 1u) ? (21u + (j0 >> 1) * 3u) : ((32u - 14u + KB) + j0 * KB);
    uint32_t cwi = p0 >> 5;
    uint32_t w0  = blk[cwi * 16u];
    uint32_t w1  = (cwi + 1u < NW) ? blk[(cwi + 1u) * 16u] : 0u;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint32_t p  = p0 + (uint32_t) q * STEP4;
        const uint32_t wi = p >> 5;
        const uint32_t sh = p & 31u;
        if (wi != cwi) {
            w0  = (wi == cwi + 1u) ? w1 : blk[wi * 16u];
            w1  = (wi + 1u < NW) ? blk[(wi + 1u) * 16u] : 0u;
            cwi = wi;
        }
        const uint32_t bits = (sh != 0u) ? __builtin_amdgcn_alignbit(w1, w0, sh) : w0;
        const int32_t  pv   = ds41_trellis_pack4<KB>(bits);
        sF[r][sb8 * 8 + q] = ds41_pack4_fp8_sat(
            (float) ((pv << 24) >> 24) * d,
            (float) ((pv << 16) >> 24) * d,
            (float) ((pv <<  8) >> 24) * d,
            (float) ( pv        >> 24) * d);
    }
    __syncthreads();

    const int w_row = tid >> 3;      // 0..15
    const int w_col = (tid & 7) * 8; // 0, 8, ..., 56
    const int64_t grow = tile * 16 + w_row;
    if (grow < n_rows) {
        uint4 * dp = (uint4 *) (dst_fp8 + (size_t) grow * (size_t) k_u32 + (size_t) bk * 64 + w_col);
        const uint4 * sp = (const uint4 *) (&sF[w_row][w_col]);
        dp[0] = sp[0];
        dp[1] = sp[1];
    }
#endif
}

// Kernel 2: Fully Software-Pipelined L3-Resident Batched FP8 WMMA GEMM (BM=64, BN=128, BK=64, 14.5 KB LDS)!
//   MODE == 0: Gate          -> writes H_f32 (coalesced float4)
//   MODE == 1: Up+SwiGLU     -> reads H_f32 (gate), applies ClampedSwiGLU, overwrites H_f32 in place!
//   MODE == 2: Down (w*H_sc) -> writes Y_pair (coalesced float4, ZERO atomics!)
// Grid: (ceil(M / 64), tiles.n_tiles), Block: (32, 8).
template <int MODE>
__global__ __launch_bounds__(256, 3)
void k_ds41_pf_wmma_fp8_sub_gemm(Ds41PfSubBatch sb,
                                 Ds41PfSubTiles tiles,
                                 const uint32_t * __restrict__ W_fp8_pool,
                                 const uint32_t * __restrict__ X_fp8,
                                 const float * __restrict__ X_sc,
                                 const int32_t * __restrict__ pf_tids,
                                 const float * __restrict__ pf_wts,
                                 float * __restrict__ Out_f32,
                                 int M, int K, float swiglu_limit) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int ti = (int) blockIdx.y;
    if (ti >= tiles.n_tiles) return;
    const int bi  = (int) tiles.exp_idx[ti];
    const int n0  = (int) tiles.n0[ti];
    const int m_e = sb.m_e[bi];
    const int m0  = (int) blockIdx.x * 64;
    if (m0 >= M || n0 >= m_e) return;

    const int pair_off = sb.pair_off[bi];
    const int h_off    = sb.h_off[bi];
    const int k4       = K / 4;
    const uint32_t * W_fp8_e = W_fp8_pool + (size_t) bi * ((size_t) M * (size_t) k4);
    constexpr float INV_W_BOOST = 0.125f;

    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;  // 0..255
    const int wm   = warp & 3;          // 0..3 -> 4 M-warps (16M each)
    const int wn   = warp >> 2;         // 0..1 -> 2 N-warps (64N each = 4 N-tiles!)
    const int r    = lane & 15;
    const int h    = lane >> 4;

    __shared__ uint32_t sA[64][18];     // 4,608 B
    __shared__ uint32_t sB[128][18];    // 9,216 B
    __shared__ int32_t  s_tok[128];     //   512 B
    __shared__ float    s_sc[128];      //   512 B -> total 14,848 B!

    if (tid < 128) {
        if (n0 + tid < m_e) {
            if constexpr (MODE < 2) {
                const int32_t tk = pf_tids[pair_off + n0 + tid];
                s_tok[tid] = tk;
                s_sc[tid]  = X_sc[tk] * INV_W_BOOST;
            } else {
                s_tok[tid] = h_off + n0 + tid;
                s_sc[tid]  = X_sc[h_off + n0 + tid] * pf_wts[pair_off + n0 + tid] * INV_W_BOOST;
            }
        } else {
            s_tok[tid] = -1;
            s_sc[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const int r_ld = tid >> 2;          // 0..63
    const int c_ld = (tid & 3) * 4;     // 0, 4, 8, 12
    const int mA   = m0 + r_ld;
    const bool okA = (mA < M);
    const int32_t rowB0 = s_tok[r_ld];
    const int32_t rowB1 = s_tok[r_ld + 64];
    const uint32_t * pA  = okA         ? (W_fp8_e + (size_t) mA    * (size_t) k4 + c_ld) : nullptr;
    const uint32_t * pB0 = (rowB0 >= 0) ? (X_fp8   + (size_t) rowB0 * (size_t) k4 + c_ld) : nullptr;
    const uint32_t * pB1 = (rowB1 >= 0) ? (X_fp8   + (size_t) rowB1 * (size_t) k4 + c_ld) : nullptr;

    auto load_ab = [&](int k_off4, uint4 & a0, uint4 & b0, uint4 & b1) {
        a0 = pA  ? *((const uint4 *) (pA  + k_off4)) : make_uint4(0u, 0u, 0u, 0u);
        b0 = pB0 ? *((const uint4 *) (pB0 + k_off4)) : make_uint4(0u, 0u, 0u, 0u);
        b1 = pB1 ? *((const uint4 *) (pB1 + k_off4)) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_ab = [&](const uint4 & a0, const uint4 & b0, const uint4 & b1) {
        auto w2 = [](uint32_t * dst, const uint4 & q) {
            uint2 * d = (uint2 *) dst;
            d[0] = make_uint2(q.x, q.y);
            d[1] = make_uint2(q.z, q.w);
        };
        w2(&sA[r_ld][c_ld],      a0);
        w2(&sB[r_ld][c_ld],      b0);
        w2(&sB[r_ld + 64][c_ld], b1);
    };

    ds41_pf_f32x8 c0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ds41_pf_f32x8 c1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ds41_pf_f32x8 c2 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ds41_pf_f32x8 c3 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    uint4 ga0, gb0, gb1;
    load_ab(0, ga0, gb0, gb1);
    store_ab(ga0, gb0, gb1);
    __syncthreads();

    const int m_base = wm * 16;
    const int n_base = wn * 64;

    for (int k4_off = 0; k4_off < k4; k4_off += 16) {
        const bool has_next = (k4_off + 16 < k4);
        if (has_next) load_ab(k4_off + 16, ga0, gb0, gb1);

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int u2_off = ks * 2 + h;
            const uint2 ua  = ((const uint2 *) (&sA[m_base + r][0]))[u2_off];
            const ds41_pf_i32x2 av = { (int32_t) ua.x, (int32_t) ua.y };
            const uint2 ub0 = ((const uint2 *) (&sB[n_base +  0 + r][0]))[u2_off];
            const uint2 ub1 = ((const uint2 *) (&sB[n_base + 16 + r][0]))[u2_off];
            const uint2 ub2 = ((const uint2 *) (&sB[n_base + 32 + r][0]))[u2_off];
            const uint2 ub3 = ((const uint2 *) (&sB[n_base + 48 + r][0]))[u2_off];
            const ds41_pf_i32x2 b0 = { (int32_t) ub0.x, (int32_t) ub0.y };
            const ds41_pf_i32x2 b1 = { (int32_t) ub1.x, (int32_t) ub1.y };
            const ds41_pf_i32x2 b2 = { (int32_t) ub2.x, (int32_t) ub2.y };
            const ds41_pf_i32x2 b3 = { (int32_t) ub3.x, (int32_t) ub3.y };
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av, b2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av, b3, c3);
        }

        if (has_next) {
            __syncthreads();
            store_ab(ga0, gb0, gb1);
            __syncthreads();
        }
    }

    const int row0 = m0 + m_base + h * 8;
    if (row0 >= M) return;

    auto emit_n = [&](int nt, const ds41_pf_f32x8 & a) {
        const int n_loc = n_base + nt * 16 + r;
        if (n0 + n_loc >= m_e) return;
        const float sc = s_sc[n_loc];
        float * dst = Out_f32 + (size_t) (h_off + n0 + n_loc) * (size_t) M + row0;
        if constexpr (MODE == 1) {
            float4 * d4 = (float4 *) dst;
            const float4 g40 = d4[0], g41 = d4[1];
            float gv[8] = { g40.x, g40.y, g40.z, g40.w, g41.x, g41.y, g41.z, g41.w };
            float hv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = gv[i];
                float u = a[i] * sc;
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fmaxf(-swiglu_limit, fminf(u, swiglu_limit));
                }
                hv[i] = (g / (1.0f + expf(-g))) * u;
            }
            d4[0] = make_float4(hv[0], hv[1], hv[2], hv[3]);
            d4[1] = make_float4(hv[4], hv[5], hv[6], hv[7]);
        } else {
            float4 * d4 = (float4 *) dst;
            d4[0] = make_float4(a[0] * sc, a[1] * sc, a[2] * sc, a[3] * sc);
            d4[1] = make_float4(a[4] * sc, a[5] * sc, a[6] * sc, a[7] * sc);
        }
    };
    emit_n(0, c0);
    emit_n(1, c1);
    emit_n(2, c2);
    emit_n(3, c3);
#endif
}

// Kernel 3: Zero-Atomic Coalesced float4 Gather-Reduce from L3-Hot Y_pair -> Y_f32!
// Grid: (ceil((D/4) / 256), n_act_toks), Block: (256).
__global__ void k_ds41_pf_gather_reduce_rows(const float * __restrict__ Y_pair,
                                             const int32_t * __restrict__ act_tok,
                                             const int32_t * __restrict__ act_rows,
                                             const uint8_t * __restrict__ act_cnt,
                                             float * __restrict__ Y_f32,
                                             int n_act_toks, int D) {
    const int d4  = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int ai  = (int) blockIdx.y;
    const int n4  = D >> 2;
    if (ai >= n_act_toks || d4 >= n4) return;
    const int32_t tk  = act_tok[ai];
    const int     cnt = (int) act_cnt[ai];
    const int32_t * rlist = act_rows + (size_t) ai * 6u;
    const float4 * yp4 = (const float4 *) Y_pair;
    float4 *       yd4 = (float4 *) Y_f32 + (size_t) tk * (size_t) n4;
    float4 acc = yd4[d4];
    for (int j = 0; j < cnt; ++j) {
        const float4 v = yp4[(size_t) rlist[j] * (size_t) n4 + d4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    yd4[d4] = acc;
}

} // namespace

void launch_ds41_quant_f32_to_fp8_perrow(const float * X_f32,
                                         uint32_t * X_fp8,
                                         float * X_sc,
                                         int64_t N, int64_t K,
                                         hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 3) != 0) return;
    hipLaunchKernelGGL(k_ds41_quant_f32_to_fp8_perrow, dim3((uint32_t) N), dim3(WAVE, 8), 0, stream,
                       X_f32, X_fp8, X_sc, N, K);
}

bool launch_ds41_trellis_moe_prefill_l3_fp8(TensorType gate_up_type,
                                            TensorType down_type,
                                            const Ds41PfSubBatch & sb_gate,
                                            const Ds41PfSubBatch & sb_up,
                                            const Ds41PfSubBatch & sb_down,
                                            const Ds41PfSubTiles & tiles,
                                            int total_sub_pairs,
                                            const int32_t * d_pf_tids,
                                            const float * d_pf_wts,
                                            const uint32_t * X_norm_fp8,
                                            const float * X_norm_sc,
                                            uint32_t * W_fp8_pool,
                                            float * H_f32,
                                            uint32_t * H_fp8,
                                            float * H_sc,
                                            float * Y_pair,
                                            const int32_t * d_act_tok,
                                            const int32_t * d_act_rows,
                                            const uint8_t * d_act_cnt,
                                            int n_act_toks,
                                            float * Y_f32,
                                            int d_model,
                                            int d_ff,
                                            float swiglu_limit,
                                            hipStream_t stream) {
    if (sb_gate.n_exp <= 0 || tiles.n_tiles <= 0 || total_sub_pairs <= 0) return true;
    if ((gate_up_type != TensorType::Q1_5_ROCMFPX && gate_up_type != TensorType::Q2_T_ROCMFPX) ||
        (down_type    != TensorType::Q1_5_ROCMFPX && down_type    != TensorType::Q2_T_ROCMFPX)) {
        return false;
    }
    if ((d_model % 256 != 0) || (d_ff % 256 != 0)) return false;

    const dim3 g_deq_gu((uint32_t) (d_model / 256), (uint32_t) (d_ff / 16), (uint32_t) sb_gate.n_exp);
    const dim3 g_gem_gu((uint32_t) ((d_ff + 63) / 64), (uint32_t) tiles.n_tiles);

    // 1. Dequant Gate (1x VALU -> 45 MiB L3-hot) + Pipelined FP8 WMMA Gate -> H_f32
    if (gate_up_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<1u>), g_deq_gu, dim3(16, 8), 0, stream,
                           sb_gate, W_fp8_pool, d_ff, d_model);
    } else {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<2u>), g_deq_gu, dim3(16, 8), 0, stream,
                           sb_gate, W_fp8_pool, d_ff, d_model);
    }
    hipLaunchKernelGGL((k_ds41_pf_wmma_fp8_sub_gemm<0>), g_gem_gu, dim3(WAVE, 8), 0, stream,
                       sb_gate, tiles, W_fp8_pool, X_norm_fp8, X_norm_sc, d_pf_tids, d_pf_wts,
                       H_f32, d_ff, d_model, swiglu_limit);

    // 2. Dequant Up (1x VALU -> same 45 MiB L3 buffer) + Pipelined FP8 WMMA Up + Fused ClampedSwiGLU -> in-place H_f32!
    if (gate_up_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<1u>), g_deq_gu, dim3(16, 8), 0, stream,
                           sb_up, W_fp8_pool, d_ff, d_model);
    } else {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<2u>), g_deq_gu, dim3(16, 8), 0, stream,
                           sb_up, W_fp8_pool, d_ff, d_model);
    }
    hipLaunchKernelGGL((k_ds41_pf_wmma_fp8_sub_gemm<1>), g_gem_gu, dim3(WAVE, 8), 0, stream,
                       sb_up, tiles, W_fp8_pool, X_norm_fp8, X_norm_sc, d_pf_tids, d_pf_wts,
                       H_f32, d_ff, d_model, swiglu_limit);

    // 3. Quantize L3-hot H_f32 [total_sub_pairs, d_ff] -> H_fp8 + H_sc!
    launch_ds41_quant_f32_to_fp8_perrow(H_f32, H_fp8, H_sc, total_sub_pairs, d_ff, stream);

    // 4. Dequant Down (1x VALU -> same 45 MiB L3 buffer) + Pipelined FP8 WMMA Down -> L3-hot Y_pair (ZERO atomics!)
    const dim3 g_deq_dn((uint32_t) (d_ff / 256), (uint32_t) (d_model / 16), (uint32_t) sb_down.n_exp);
    const dim3 g_gem_dn((uint32_t) ((d_model + 63) / 64), (uint32_t) tiles.n_tiles);
    if (down_type == TensorType::Q1_5_ROCMFPX) {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<1u>), g_deq_dn, dim3(16, 8), 0, stream,
                           sb_down, W_fp8_pool, d_model, d_ff);
    } else {
        hipLaunchKernelGGL((k_ds41_pf_deq_trellis_sub_fp8<2u>), g_deq_dn, dim3(16, 8), 0, stream,
                           sb_down, W_fp8_pool, d_model, d_ff);
    }
    hipLaunchKernelGGL((k_ds41_pf_wmma_fp8_sub_gemm<2>), g_gem_dn, dim3(WAVE, 8), 0, stream,
                       sb_down, tiles, W_fp8_pool, H_fp8, H_sc, d_pf_tids, d_pf_wts,
                       Y_pair, d_model, d_ff, 0.0f);

    // 5. Zero-atomic coalesced float4 gather-reduce from L3-hot Y_pair -> Y_f32!
    if (n_act_toks > 0) {
        const uint32_t gx = (uint32_t) (((d_model / 4) + 255) / 256);
        hipLaunchKernelGGL(k_ds41_pf_gather_reduce_rows, dim3(gx, (uint32_t) n_act_toks), dim3(256), 0, stream,
                           Y_pair, d_act_tok, d_act_rows, d_act_cnt, Y_f32, n_act_toks, d_model);
    }
    return true;
}

} // namespace rocmfpx
