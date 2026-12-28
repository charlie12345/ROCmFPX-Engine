#include "rocmfpx/kernels_ling33.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rocmfpx {
namespace {

static constexpr int WAVE = 32;

__device__ __forceinline__ float l33_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint16_t l33_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

using l33_bf16x16   = __bf16   __attribute__((ext_vector_type(16)));
using l33_f16x16    = _Float16 __attribute__((ext_vector_type(16)));
using l33_f32x8_g11 = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ l33_f32x8_g11 l33_wmma11_bf16(l33_bf16x16 a, l33_bf16x16 b, l33_f32x8_g11 acc) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
#else
    (void) a; (void) b;
    return acc;
#endif
}

__device__ __forceinline__ l33_f32x8_g11 l33_wmma11_f16(l33_f16x16 a, l33_f16x16 b, l33_f32x8_g11 acc) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
    (void) a; (void) b;
    return acc;
#endif
}

__device__ __forceinline__ l33_bf16x16 l33_load_bf16x16(const uint16_t * src) {
    const uint4 a = ((const uint4 *) src)[0];
    const uint4 b = ((const uint4 *) src)[1];
    uint16_t tmp[16];
    memcpy(tmp + 0, &a, 16);
    memcpy(tmp + 8, &b, 16);
    l33_bf16x16 out;
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = __builtin_bit_cast(__bf16, tmp[i]);
    return out;
}

__device__ __forceinline__ l33_f16x16 l33_load_f16x16(const uint16_t * src) {
    const uint4 a = ((const uint4 *) src)[0];
    const uint4 b = ((const uint4 *) src)[1];
    uint16_t tmp[16];
    memcpy(tmp + 0, &a, 16);
    memcpy(tmp + 8, &b, 16);
    l33_f16x16 out;
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = __builtin_bit_cast(_Float16, tmp[i]);
    return out;
}

static bool l33_cur_device_is_gfx11() {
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

__device__ __forceinline__ float l33_f16_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t l33_f32_to_f16(float f) {
    __half hh = __float2half(f);
    return *reinterpret_cast<const uint16_t *>(&hh);
}

__device__ __forceinline__ float l33_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float l33_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float l33_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float l33_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

// =============================================================================
// 1. KDA Depthwise Causal Conv1D (k=4) + SiLU + Spec-Verify Commit
// =============================================================================

__global__ void k_ling33_kda_conv1d_silu(const float * __restrict__ x_in,
                                         const float * __restrict__ conv_w,
                                         float * __restrict__ conv_state,
                                         float * __restrict__ y_out,
                                         int T, int D, bool commit_state) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= D) return;

    const float w0 = conv_w[(int64_t) c * 4 + 0];
    const float w1 = conv_w[(int64_t) c * 4 + 1];
    const float w2 = conv_w[(int64_t) c * 4 + 2];
    const float w3 = conv_w[(int64_t) c * 4 + 3];

    float s0 = conv_state[(int64_t) c * 3 + 0];
    float s1 = conv_state[(int64_t) c * 3 + 1];
    float s2 = conv_state[(int64_t) c * 3 + 2];

    for (int t = 0; t < T; ++t) {
        const float x = x_in[(int64_t) t * D + c];
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        y_out[(int64_t) t * D + c] = l33_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (commit_state) {
        conv_state[(int64_t) c * 3 + 0] = s0;
        conv_state[(int64_t) c * 3 + 1] = s1;
        conv_state[(int64_t) c * 3 + 2] = s2;
    }
}

// Parallel 2D causal Conv1D (k=4) + SiLU for prefill (T >= 32): saturates all 40 CUs!
// Grid: ((D + 255) / 256, (T + 15) / 16), Block: (256)
__global__ void k_ling33_kda_conv1d_silu_prefill(const float * __restrict__ x_in,
                                                 const float * __restrict__ conv_w,
                                                 const float * __restrict__ conv_state,
                                                 float * __restrict__ y_out,
                                                 int T, int D) {
    const int c  = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int t0 = (int) blockIdx.y * 16;
    if (c >= D || t0 >= T) return;

    const float w0 = conv_w[(int64_t) c * 4 + 0];
    const float w1 = conv_w[(int64_t) c * 4 + 1];
    const float w2 = conv_w[(int64_t) c * 4 + 2];
    const float w3 = conv_w[(int64_t) c * 4 + 3];

    auto get_x = [&](int t) -> float {
        if (t >= 0) return x_in[(int64_t) t * D + c];
        return conv_state[(int64_t) c * 3 + (t + 3)]; // t=-3 -> 0, t=-2 -> 1, t=-1 -> 2
    };

    float s0 = get_x(t0 - 3);
    float s1 = get_x(t0 - 2);
    float s2 = get_x(t0 - 1);
    const int t_end = min(T, t0 + 16);
    for (int t = t0; t < t_end; ++t) {
        const float x = x_in[(int64_t) t * D + c];
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        y_out[(int64_t) t * D + c] = l33_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

__global__ void k_ling33_kda_conv1d_commit_tail(const float * __restrict__ x_in,
                                                float * __restrict__ conv_state,
                                                int T, int D) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= D) return;
    // T >= 32 guaranteed -> last 3 inputs are directly x_in[T-3], x_in[T-2], x_in[T-1]!
    conv_state[(int64_t) c * 3 + 0] = x_in[(int64_t) (T - 3) * D + c];
    conv_state[(int64_t) c * 3 + 1] = x_in[(int64_t) (T - 2) * D + c];
    conv_state[(int64_t) c * 3 + 2] = x_in[(int64_t) (T - 1) * D + c];
}

__global__ void k_ling33_kda_conv1d_commit(const float * __restrict__ saved_x,
                                           float * __restrict__ conv_state,
                                           int n_acc, int D) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= D) return;
    float s0 = conv_state[(int64_t) c * 3 + 0];
    float s1 = conv_state[(int64_t) c * 3 + 1];
    float s2 = conv_state[(int64_t) c * 3 + 2];
    for (int t = 0; t < n_acc; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = saved_x[(int64_t) t * D + c];
    }
    conv_state[(int64_t) c * 3 + 0] = s0;
    conv_state[(int64_t) c * 3 + 1] = s1;
    conv_state[(int64_t) c * 3 + 2] = s2;
}

// =============================================================================
// 2. KDA Fused Recurrent Decode / Spec-Verify Kernel (D_k = D_v = 128)
//    Grid: (H_loc, 128 / 4 = 32), Block: (32, 4)
//    Each warp owns 1 V-row; each lane owns 4 consecutive K elements (float4).
//    State S[h, v, k] stays 100% in 4 VGPRs across all T tokens!
// =============================================================================

__global__ __launch_bounds__(128, 4)
void k_ling33_kda_recurrent(const float * __restrict__ q_in,
                            const float * __restrict__ k_in,
                            const float * __restrict__ v_in,
                            const float * __restrict__ f_raw,
                            const float * __restrict__ b_raw,
                            const float * __restrict__ A_log,
                            const float * __restrict__ dt_bias,
                            float * __restrict__ state,
                            float * __restrict__ out,
                            int T, int H_loc,
                            float lower_bound,
                            bool commit_state) {
    const int h    = (int) blockIdx.x;
    const int vrow = (int) blockIdx.y * 4 + (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int k4   = lane * 4;

    const int64_t st_off = ((int64_t) h * 128 + vrow) * 128 + k4;
    float4 S = *reinterpret_cast<const float4 *>(state + st_off);

    const float a_val = expf(A_log[h]);
    const float4 dt4  = *reinterpret_cast<const float4 *>(dt_bias + (int64_t) h * 128 + k4);
    const float q_scale = 0.08838834764831844f; // 1.0 / sqrt(128.0)

    const int64_t stride_tok = (int64_t) H_loc * 128;

    for (int t = 0; t < T; ++t) {
        const int64_t base = (int64_t) t * stride_tok + (int64_t) h * 128;
        float4 q4 = *reinterpret_cast<const float4 *>(q_in + base + k4);
        float4 k4v = *reinterpret_cast<const float4 *>(k_in + base + k4);
        const float4 f4 = *reinterpret_cast<const float4 *>(f_raw + base + k4);

        const float q2 = l33_warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        const float k2 = l33_warp_sum(k4v.x * k4v.x + k4v.y * k4v.y + k4v.z * k4v.z + k4v.w * k4v.w);
        const float q_inv = rsqrtf(q2 + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(k2 + 1e-6f);

        q4.x *= q_inv; q4.y *= q_inv; q4.z *= q_inv; q4.w *= q_inv;
        k4v.x *= k_inv; k4v.y *= k_inv; k4v.z *= k_inv; k4v.w *= k_inv;

        // Exact lower_bound KDA gate: g = lower_bound * sigmoid(exp(A_log) * (f + dt_bias))
        const float g0 = lower_bound * l33_sigmoid(a_val * (f4.x + dt4.x));
        const float g1 = lower_bound * l33_sigmoid(a_val * (f4.y + dt4.y));
        const float g2 = lower_bound * l33_sigmoid(a_val * (f4.z + dt4.z));
        const float g3 = lower_bound * l33_sigmoid(a_val * (f4.w + dt4.w));

        S.x *= expf(g0);
        S.y *= expf(g1);
        S.z *= expf(g2);
        S.w *= expf(g3);

        const float v_hat = l33_warp_sum(S.x * k4v.x + S.y * k4v.y + S.z * k4v.z + S.w * k4v.w);
        const float v_t   = v_in[base + vrow];
        const float beta  = l33_sigmoid(b_raw[(int64_t) t * H_loc + h]);
        const float delta = (v_t - v_hat) * beta;

        S.x += delta * k4v.x;
        S.y += delta * k4v.y;
        S.z += delta * k4v.z;
        S.w += delta * k4v.w;

        if (out != nullptr) {
            const float o_val = l33_warp_sum(S.x * q4.x + S.y * q4.y + S.z * q4.z + S.w * q4.w);
            if (lane == 0) {
                out[base + vrow] = o_val;
            }
        }
    }

    if (commit_state) {
        *reinterpret_cast<float4 *>(state + st_off) = S;
    }
}

// =============================================================================
// 3. KDA O(T) Chunked WY Prefill (BT = 64, D = 128)
//    Stage 1 (parallel over all n_chunks x H_loc):
//      - Normalize q (* 1/sqrt(128)) & k, compute g & chunk cumsum G[t, d] <= 0
//      - Build strictly lower triangular A[i,j] = beta_i * sum_d k[i,d]*exp(G[i,d]-G[j,d])*k[j,d]
//      - Build causal M[i,j] = sum_d q[i,d]*exp(G[i,d]-G[j,d])*k[j,d]
//      - Exact lower-triangular inversion T_inv = (I + A)^-1
//      - Compute W[i,d] = sum_{j<=i} T_inv[i,j] * beta_j * k[j,d] * exp(G[j,d])
//      - Compute U[i,v] = sum_{j<=i} T_inv[i,j] * beta_j * v[j,v]
//      - Store Q_exp[i,d] = q[i,d]*exp(G[i,d]), K_end[i,d] = k[i,d]*exp(G_end[d]-G[i,d]),
//        G_end[d] = exp(G_end[d]), M[i,j].
//    Stage 2 (parallel over H_loc x 8 V-tiles of 16 rows = 256 blocks):
//      - Keeps S[16, 128] resident in LDS/registers across ALL chunks!
//      - For each chunk: V_new = U - W @ S^T; O = Q_exp @ S^T + M @ V_new;
//        S = S * G_end + V_new^T @ K_end.
// =============================================================================

static constexpr int KDA_BT = 64;

struct KdaWyScratch {
    float * Q_norm;   // [NC, H, 64, 128]
    float * K_norm;   // [NC, H, 64, 128]
    float * G_cum;    // [NC, H, 64, 128]
    float * Beta;     // [NC, H, 64]
    float * A_inv;    // [NC, H, 64, 64]
    float * M_mat;    // [NC, H, 64, 64]
    float * W_buf;    // [NC, H, 64, 128]
    float * U_buf;    // [NC, H, 64, 128]
    float * Q_exp;    // [NC, H, 64, 128]
    float * K_end;    // [NC, H, 64, 128]
    float * G_end;    // [NC, H, 128]
};

static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static KdaWyScratch layout_kda_scratch(void * base, int T, int H_loc, size_t * total_out = nullptr) {
    const size_t nc = (size_t) ((T + KDA_BT - 1) / KDA_BT);
    const size_t nh = nc * (size_t) H_loc;
    size_t off = 0;
    auto alloc = [&](size_t elems) -> float * {
        float * p = base ? reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(base) + off) : nullptr;
        off += align256(elems * sizeof(float));
        return p;
    };
    KdaWyScratch s{};
    s.Q_norm = alloc(nh * KDA_BT * 128);
    s.K_norm = alloc(nh * KDA_BT * 128);
    s.G_cum  = alloc(nh * KDA_BT * 128);
    s.Beta   = alloc(nh * KDA_BT);
    s.A_inv  = alloc(nh * KDA_BT * KDA_BT);
    s.M_mat  = alloc(nh * KDA_BT * KDA_BT);
    s.W_buf  = alloc(nh * KDA_BT * 128);
    s.U_buf  = alloc(nh * KDA_BT * 128);
    s.Q_exp  = alloc(nh * KDA_BT * 128);
    s.K_end  = alloc(nh * KDA_BT * 128);
    s.G_end  = alloc(nh * 128);
    if (total_out) *total_out = off;
    return s;
}

// Stage 1a: Normalize Q/K, compute chunk inclusive prefix-sum G_cum, Q_exp, K_end, G_end, Beta.
// Grid: (n_chunks, H_loc), Block: (128) — 1 thread per d = 0..127!
__global__ void k_kda_wy_stage1a_prep(const float * __restrict__ q_in,
                                      const float * __restrict__ k_in,
                                      const float * __restrict__ f_raw,
                                      const float * __restrict__ b_raw,
                                      const float * __restrict__ A_log,
                                      const float * __restrict__ dt_bias,
                                      float * __restrict__ Q_norm,
                                      float * __restrict__ K_norm,
                                      float * __restrict__ G_cum,
                                      float * __restrict__ Beta,
                                      float * __restrict__ Q_exp,
                                      float * __restrict__ K_end,
                                      float * __restrict__ G_end,
                                      int T, int H_loc, float lower_bound) {
    const int c = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x; // 0..127
    const int t0 = c * KDA_BT;
    const int c_len = min(KDA_BT, T - t0);
    const int64_t ch_idx = (int64_t) c * H_loc + h;
    const int64_t stride_tok = (int64_t) H_loc * 128;

    __shared__ float s_q2[4];
    __shared__ float s_k2[4];

    const float a_val = expf(A_log[h]);
    const float dt_d  = dt_bias[(int64_t) h * 128 + d];
    const float q_scale = 0.08838834764831844f;

    float g_acc = 0.0f;
    for (int i = 0; i < KDA_BT; ++i) {
        const int64_t dst = (ch_idx * KDA_BT + i) * 128 + d;
        if (i < c_len) {
            const int t = t0 + i;
            const int64_t src = (int64_t) t * stride_tok + (int64_t) h * 128 + d;
            const float qv = q_in[src];
            const float kv = k_in[src];
            const float fv = f_raw[src];

            // Reduce q^2 and k^2 across 4 warps (128 threads)
            float wq2 = l33_warp_sum(qv * qv);
            float wk2 = l33_warp_sum(kv * kv);
            if ((d & 31) == 0) {
                s_q2[d >> 5] = wq2;
                s_k2[d >> 5] = wk2;
            }
            __syncthreads();
            const float q_inv = rsqrtf(s_q2[0] + s_q2[1] + s_q2[2] + s_q2[3] + 1e-6f) * q_scale;
            const float k_inv = rsqrtf(s_k2[0] + s_k2[1] + s_k2[2] + s_k2[3] + 1e-6f);
            __syncthreads();

            const float qn = qv * q_inv;
            const float kn = kv * k_inv;
            const float g  = lower_bound * l33_sigmoid(a_val * (fv + dt_d));
            g_acc += g;

            Q_norm[dst] = qn;
            K_norm[dst] = kn;
            G_cum[dst]  = g_acc;
            Q_exp[dst]  = qn * __expf(g_acc);
            if (d == 0) {
                Beta[ch_idx * KDA_BT + i] = l33_sigmoid(b_raw[(int64_t) t * H_loc + h]);
            }
        } else {
            Q_norm[dst] = 0.0f;
            K_norm[dst] = 0.0f;
            G_cum[dst]  = g_acc;
            Q_exp[dst]  = 0.0f;
            if (d == 0) Beta[ch_idx * KDA_BT + i] = 0.0f;
        }
    }

    // Write G_end = exp(G_cum[c_len - 1]) and K_end[i, d] = K_norm[i, d] * exp(G_end_log - G_cum[i, d])
    const float g_end_log = g_acc;
    G_end[ch_idx * 128 + d] = __expf(g_end_log);
    for (int i = 0; i < KDA_BT; ++i) {
        const int64_t dst = (ch_idx * KDA_BT + i) * 128 + d;
        if (i < c_len) {
            const float diff = g_end_log - G_cum[dst]; // <= 0
            K_end[dst] = K_norm[dst] * __expf(diff);
        } else {
            K_end[dst] = 0.0f;
        }
    }
}

// Stage 1b: Build strictly-lower A[i,j] & causal M[i,j] in parallel across rows i=0..63!
// Balanced row pairing (rows i & 63-i share each block) + hardware __expf (v_exp_f32)!
// Grid: (n_chunks, H_loc, 16), Block: (32, 4) -> 4 warps, each warp computes 1 row i of A and M!
__global__ __launch_bounds__(128, 4)
void k_kda_wy_stage1b_am(const float * __restrict__ Q_norm,
                         const float * __restrict__ K_norm,
                         const float * __restrict__ G_cum,
                         const float * __restrict__ Beta,
                         float * __restrict__ A_out,
                         float * __restrict__ M_out,
                         int T, int H_loc) {
    const int c    = (int) blockIdx.x;
    const int h    = (int) blockIdx.y;
    const int wid  = (int) threadIdx.y;
    const int base_r = (int) blockIdx.z * 2 + (wid & 1); // 0..31
    const int i    = (wid < 2) ? base_r : (63 - base_r);  // balanced work per block!
    const int lane = (int) threadIdx.x; // 0..31 -> owns 4 dims k4..k4+3
    const int k4   = lane * 4;
    const int t0   = c * KDA_BT;
    const int c_len = min(KDA_BT, T - t0);
    const int64_t ch_idx = (int64_t) c * H_loc + h;

    float * a_row = A_out + (ch_idx * KDA_BT + i) * KDA_BT;
    float * m_row = M_out + (ch_idx * KDA_BT + i) * KDA_BT;

    if (i >= c_len) {
        for (int j = lane; j < KDA_BT; j += 32) {
            a_row[j] = (i == j) ? 1.0f : 0.0f;
            m_row[j] = 0.0f;
        }
        return;
    }

    const int64_t base_i = (ch_idx * KDA_BT + i) * 128 + k4;
    const float4 qi = *reinterpret_cast<const float4 *>(Q_norm + base_i);
    const float4 ki = *reinterpret_cast<const float4 *>(K_norm + base_i);
    const float4 gi = *reinterpret_cast<const float4 *>(G_cum  + base_i);
    const float bi  = Beta[ch_idx * KDA_BT + i];

    for (int j = 0; j < i; ++j) {
        const int64_t base_j = (ch_idx * KDA_BT + j) * 128 + k4;
        const float4 kj = *reinterpret_cast<const float4 *>(K_norm + base_j);
        const float4 gj = *reinterpret_cast<const float4 *>(G_cum  + base_j);

        const float e0 = __expf(gi.x - gj.x);
        const float e1 = __expf(gi.y - gj.y);
        const float e2 = __expf(gi.z - gj.z);
        const float e3 = __expf(gi.w - gj.w);

        const float dot_m = l33_warp_sum(qi.x * e0 * kj.x + qi.y * e1 * kj.y +
                                         qi.z * e2 * kj.z + qi.w * e3 * kj.w);
        const float dot_a = l33_warp_sum(ki.x * e0 * kj.x + ki.y * e1 * kj.y +
                                         ki.z * e2 * kj.z + ki.w * e3 * kj.w);
        if (lane == 0) {
            a_row[j] = bi * dot_a;
            m_row[j] = dot_m;
        }
    }
    // Diagonal j == i (exp(0) == 1)
    const float dot_diag = l33_warp_sum(qi.x * ki.x + qi.y * ki.y + qi.z * ki.z + qi.w * ki.w);
    if (lane == 0) {
        a_row[i] = 1.0f;
        m_row[i] = dot_diag;
    }
    // Zero upper triangle (j > i) coalesced across all 32 lanes
    for (int j = i + 1 + lane; j < KDA_BT; j += 32) {
        a_row[j] = 0.0f;
        m_row[j] = 0.0f;
    }
}

// Stage 1c: In-place 64x64 unit lower-triangular inversion (I + A)^-1 in 16 KB LDS,
// then 16-row register-tiled W & U synthesis (0 VGPR spills, 4x higher occupancy!).
// Grid: (n_chunks, H_loc), Block: (128) — 1 thread per dim d = 0..127!
__global__ __launch_bounds__(128, 4)
void k_kda_wy_stage1c_inv_wu(const float * __restrict__ v_in,
                             const float * __restrict__ K_norm,
                             const float * __restrict__ G_cum,
                             const float * __restrict__ Beta,
                             float * __restrict__ A_io,
                             float * __restrict__ W_out,
                             float * __restrict__ U_out,
                             int T, int H_loc) {
    const int c = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x; // 0..127
    const int t0 = c * KDA_BT;
    const int c_len = min(KDA_BT, T - t0);
    const int64_t ch_idx = (int64_t) c * H_loc + h;
    const int64_t stride_tok = (int64_t) H_loc * 128;

    __shared__ float s_Inv[KDA_BT][KDA_BT]; // 16 KB: in-place L -> L^-1
    __shared__ float s_row[KDA_BT];         // 256 B: current row of L
    __shared__ float s_beta[KDA_BT];        // 256 B

    // Load A_io (64x64 unit lower-triangular L = I + A) into s_Inv
    float * a_base = A_io + ch_idx * KDA_BT * KDA_BT;
    for (int idx = d; idx < KDA_BT * KDA_BT; idx += 128) {
        s_Inv[idx >> 6][idx & 63] = a_base[idx];
    }
    if (d < KDA_BT) s_beta[d] = Beta[ch_idx * KDA_BT + d];
    __syncthreads();

    // Exact in-place forward-substitution inversion of unit lower-triangular L:
    // At step i, rows 0..i-1 hold L^-1, row i holds L[i, :].
    for (int i = 1; i < c_len; ++i) {
        if (d < i) s_row[d] = s_Inv[i][d];
        __syncthreads();
        if (d < i) {
            float acc = s_row[d]; // k == d term (s_Inv[d][d] == 1.0)
            for (int k = d + 1; k < i; ++k) {
                acc += s_row[k] * s_Inv[k][d];
            }
            s_Inv[i][d] = -acc;
        }
        __syncthreads();
    }

    // Compute W & U in 16-row tiles (ONLY 32 accum VGPRs instead of 128 -> zero spills!)
    for (int ib = 0; ib < KDA_BT; ib += 16) {
        if (ib >= c_len) {
            for (int ii = 0; ii < 16; ++ii) {
                const int64_t off = (ch_idx * KDA_BT + ib + ii) * 128 + d;
                W_out[off] = 0.0f;
                U_out[off] = 0.0f;
            }
            continue;
        }
        float w_acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        float u_acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        const int j_lim = min(c_len, ib + 16);
        for (int j = 0; j < j_lim; ++j) {
            const int64_t off_j = (ch_idx * KDA_BT + j) * 128 + d;
            const float bj   = s_beta[j];
            const float bk_j = bj * K_norm[off_j] * __expf(G_cum[off_j]);
            const float bv_j = bj * v_in[(int64_t) (t0 + j) * stride_tok + (int64_t) h * 128 + d];
            #pragma unroll
            for (int ii = 0; ii < 16; ++ii) {
                const int i = ib + ii;
                if (i >= j && i < c_len) {
                    const float inv_ij = s_Inv[i][j];
                    w_acc[ii] += inv_ij * bk_j;
                    u_acc[ii] += inv_ij * bv_j;
                }
            }
        }
        for (int ii = 0; ii < 16; ++ii) {
            const int i = ib + ii;
            const int64_t off = (ch_idx * KDA_BT + i) * 128 + d;
            W_out[off] = (i < c_len) ? w_acc[ii] : 0.0f;
            U_out[off] = (i < c_len) ? u_acc[ii] : 0.0f;
        }
    }
}

// Stage 2: Inter-chunk state recurrence & output synthesis!
// Grid: (H_loc, 128 / 8 = 16), Block: (32, 8) = 256 threads!
// Each block owns 8 V-rows (1 warp per V-row) and keeps its ENTIRE 8 x 128 slice of S in 4 VGPRs/lane!
// Both s_vnew & s_ointer live in 4 KB LDS -> ZERO VGPR spilling, max occupancy!
__global__ __launch_bounds__(256, 4)
void k_kda_wy_stage2_scan(const float * __restrict__ W_buf,
                          const float * __restrict__ U_buf,
                          const float * __restrict__ Q_exp,
                          const float * __restrict__ K_end,
                          const float * __restrict__ G_end,
                          const float * __restrict__ M_mat,
                          float * __restrict__ state,
                          float * __restrict__ out,
                          int T, int H_loc) {
    const int h     = (int) blockIdx.x;
    const int v_loc = (int) threadIdx.y;        // 0..7
    const int vrow  = (int) blockIdx.y * 8 + v_loc;
    const int lane  = (int) threadIdx.x;        // 0..31 -> 4 K dims
    const int k4    = lane * 4;
    const int n_chunks = (T + KDA_BT - 1) / KDA_BT;
    const int64_t stride_tok = (int64_t) H_loc * 128;

    const int64_t st_off = ((int64_t) h * 128 + vrow) * 128 + k4;
    float4 S = *reinterpret_cast<const float4 *>(state + st_off);

    // 4 KB total LDS (2 KB V_new + 2 KB O_inter) -> eliminates 64-VGPR o_inter[] spill!
    __shared__ float s_vnew[8][KDA_BT];
    __shared__ float s_ointer[8][KDA_BT];

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * KDA_BT;
        const int c_len = min(KDA_BT, T - t0);
        const int64_t ch_idx = (int64_t) c * H_loc + h;
        const float * W_c = W_buf + ch_idx * KDA_BT * 128;
        const float * U_c = U_buf + ch_idx * KDA_BT * 128;
        const float * Q_c = Q_exp + ch_idx * KDA_BT * 128;
        const float * K_c = K_end + ch_idx * KDA_BT * 128;
        const float * M_c = M_mat + ch_idx * KDA_BT * KDA_BT;
        const float4 ge4  = *reinterpret_cast<const float4 *>(G_end + ch_idx * 128 + k4);

        // Pass 1: V_new[i] = U[i, vrow] - dot(W[i, :], S[vrow, :])
        //         and O_inter[i] = dot(Q_exp[i, :], S[vrow, :])
        for (int i = 0; i < c_len; ++i) {
            const float4 w4 = *reinterpret_cast<const float4 *>(W_c + (int64_t) i * 128 + k4);
            const float4 q4 = *reinterpret_cast<const float4 *>(Q_c + (int64_t) i * 128 + k4);
            const float ws = l33_warp_sum(w4.x * S.x + w4.y * S.y + w4.z * S.z + w4.w * S.w);
            const float qs = l33_warp_sum(q4.x * S.x + q4.y * S.y + q4.z * S.z + q4.w * S.w);
            if (lane == 0) {
                s_vnew[v_loc][i]   = U_c[(int64_t) i * 128 + vrow] - ws;
                s_ointer[v_loc][i] = qs;
            }
        }
        __syncthreads();

        // Pass 2: Intra-chunk output O[i] = s_ointer[i] + sum_{j<=i} M[i, j] * V_new[j]
        for (int i = lane; i < c_len; i += 32) {
            const float * mr = M_c + (int64_t) i * KDA_BT;
            float intra = 0.0f;
            for (int j = 0; j <= i; ++j) {
                intra += mr[j] * s_vnew[v_loc][j];
            }
            out[(int64_t) (t0 + i) * stride_tok + (int64_t) h * 128 + vrow] = s_ointer[v_loc][i] + intra;
        }

        // Pass 3: State update S = S * G_end + sum_{i=0}^{c_len-1} V_new[i] * K_end[i, :]
        S.x *= ge4.x; S.y *= ge4.y; S.z *= ge4.z; S.w *= ge4.w;
        for (int i = 0; i < c_len; ++i) {
            const float vn = s_vnew[v_loc][i];
            const float4 k4v = *reinterpret_cast<const float4 *>(K_c + (int64_t) i * 128 + k4);
            S.x += vn * k4v.x;
            S.y += vn * k4v.y;
            S.z += vn * k4v.z;
            S.w += vn * k4v.w;
        }
        __syncthreads();
    }

    *reinterpret_cast<float4 *>(state + st_off) = S;
}

// Stage 2 (gfx11 BF16 WMMA accelerated): Persistent FP32 State S[v_col, 0..127] in 8x f32x8 VGPRs!
// Grid: (H_loc, 2) = 64 blocks on Strix Halo (100% CU saturation!), Block: (32, 4) = 128 threads!
// Each block owns 64 V-rows (4 warps x 16 V-rows); all 4 chunk GEMMs (W@S^T, Q@S^T, M@V_new, K^T@V_new)
// execute on RDNA 3.5 BF16 WMMA matrix cores with 28.1 KB LDS (zero V_new / O_inter DRAM traffic)!
__global__ __launch_bounds__(128, 2)
void k_kda_wy_stage2_scan_wmma_gfx11(const float * __restrict__ W_buf,
                                     const float * __restrict__ U_buf,
                                     const float * __restrict__ Q_exp,
                                     const float * __restrict__ K_end,
                                     const float * __restrict__ G_end,
                                     const float * __restrict__ M_mat,
                                     float * __restrict__ state,
                                     float * __restrict__ out,
                                     int T, int H_loc) {
    const int h_head = (int) blockIdx.x;
    const int v_blk  = (int) blockIdx.y;   // 0 or 1 -> 64 V-rows each
    const int lane   = (int) threadIdx.x;  // 0..31
    const int warp   = (int) threadIdx.y;  // 0..3
    const int tid    = warp * 32 + lane;   // 0..127
    const int r      = lane & 15;          // 0..15
    const int h      = lane >> 4;          // 0 or 1
    const int v_loc  = warp * 16 + r;      // 0..63 within this block
    const int v_col  = v_blk * 64 + v_loc; // 0..127 global V row
    const int n_chunks = (T + KDA_BT - 1) / KDA_BT;
    const int64_t stride_tok = (int64_t) H_loc * 128;

    // Load S[h_head, v_col, 0..127] ONCE into 8 x f32x8 VGPR tiles (s_reg[kt][i] = S[v_col, kt*16 + i*2 + h])
    float * s_row = state + ((int64_t) h_head * 128 + v_col) * 128;
    l33_f32x8_g11 s_reg[8];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const float * sp = s_row + kt * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[kt][i] = sp[i * 2 + h];
        }
    }

    __shared__ union {
        uint16_t mat[64][136]; // 17,408 B: W[64,128], Q_exp[64,128], or M[64,64]
        uint16_t kT[128][72];  // 18,432 B: K_end^T[128,64]
    } s_buf;
    __shared__ uint16_t s_vnew_T[64][72]; // 9,216 B: V_new^T[v_loc 0..63, t 0..63]
    __shared__ float    s_gend[128];      //   512 B: G_end[0..127]

    const l33_f32x8_g11 z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    auto load_64x128_to_bf16 = [&](const float * src) {
        // 128 threads x 16 float4 = 2048 float4 = 64 * 128 floats exact!
        // tid -> col4 = (tid & 31) * 4 (0..124), r0 = tid >> 5 (0..3)
        const int col4 = (tid & 31) * 4;
        const int r0   = tid >> 5;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int rr = it * 4 + r0;
            const float4 f = *reinterpret_cast<const float4 *>(src + (int64_t) rr * 128 + col4);
            uint16_t * dst = &s_buf.mat[rr][col4];
            dst[0] = l33_f32_to_bf16(f.x);
            dst[1] = l33_f32_to_bf16(f.y);
            dst[2] = l33_f32_to_bf16(f.z);
            dst[3] = l33_f32_to_bf16(f.w);
        }
    };

    for (int c = 0; c < n_chunks; ++c) {
        const int t0    = c * KDA_BT;
        const int c_len = min(KDA_BT, T - t0);
        const int64_t ch_idx = (int64_t) c * H_loc + h_head;
        const float * W_c = W_buf + ch_idx * KDA_BT * 128;
        const float * U_c = U_buf + ch_idx * KDA_BT * 128;
        const float * Q_c = Q_exp + ch_idx * KDA_BT * 128;
        const float * K_c = K_end + ch_idx * KDA_BT * 128;
        const float * M_c = M_mat + ch_idx * KDA_BT * KDA_BT;

        s_gend[tid] = G_end[ch_idx * 128 + tid];

        // Pack S_reg -> BF16x16 ONCE (reused for BOTH W@S^T and Q_exp@S^T, 0 LDS!)
        l33_bf16x16 s_bf[8];
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float me   = s_reg[kt][i];
                const float peer = __shfl_xor(me, 16, WAVE);
                const float ev   = (h == 0) ? me   : peer;
                const float od   = (h == 0) ? peer : me;
                s_bf[kt][2 * i + 0] = __builtin_bit_cast(__bf16, l33_f32_to_bf16(ev));
                s_bf[kt][2 * i + 1] = __builtin_bit_cast(__bf16, l33_f32_to_bf16(od));
            }
        }

        // Step 1: Load W[64, 128] -> s_buf.mat -> V_new = U - W @ S^T -> s_vnew_T[v_loc][t]
        load_64x128_to_bf16(W_c);
        __syncthreads();

        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            l33_f32x8_g11 acc = z8;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const l33_bf16x16 wa = l33_load_bf16x16(&s_buf.mat[tt * 16 + r][kt * 16]);
                acc = l33_wmma11_bf16(wa, s_bf[kt], acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = tt * 16 + i * 2 + h;
                const float vn = (ti < c_len) ? (U_c[(int64_t) ti * 128 + v_col] - acc[i]) : 0.0f;
                s_vnew_T[v_loc][ti] = l33_f32_to_bf16(vn);
            }
        }
        __syncthreads();

        // Step 2: Load Q_exp[64, 128] -> s_buf.mat -> O_acc[0..3] = Q_exp @ S^T
        load_64x128_to_bf16(Q_c);
        __syncthreads();

        l33_f32x8_g11 o_acc[4];
        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            l33_f32x8_g11 acc = z8;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const l33_bf16x16 qa = l33_load_bf16x16(&s_buf.mat[tt * 16 + r][kt * 16]);
                acc = l33_wmma11_bf16(qa, s_bf[kt], acc);
            }
            o_acc[tt] = acc;
        }
        __syncthreads();

        // Step 3: Load M[64, 64] -> s_buf.mat -> O_acc += M @ V_new (ONLY 10 lower-triangular tiles!) -> Store out!
        {
            // 64 * 64 = 4096 floats = 1024 float4 -> 128 threads x 8 float4
            const int col4 = (tid & 15) * 4; // 0..60
            const int r0   = tid >> 4;       // 0..7
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int rr = it * 8 + r0;
                const float4 f = *reinterpret_cast<const float4 *>(M_c + (int64_t) rr * 64 + col4);
                uint16_t * dst = &s_buf.mat[rr][col4];
                dst[0] = l33_f32_to_bf16(f.x);
                dst[1] = l33_f32_to_bf16(f.y);
                dst[2] = l33_f32_to_bf16(f.z);
                dst[3] = l33_f32_to_bf16(f.w);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            #pragma unroll
            for (int jt = 0; jt <= tt; ++jt) {
                const l33_bf16x16 ma = l33_load_bf16x16(&s_buf.mat[tt * 16 + r][jt * 16]);
                const l33_bf16x16 vb = l33_load_bf16x16(&s_vnew_T[v_loc][jt * 16]);
                o_acc[tt] = l33_wmma11_bf16(ma, vb, o_acc[tt]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = tt * 16 + i * 2 + h;
                if (ti < c_len) {
                    out[(int64_t) (t0 + ti) * stride_tok + (int64_t) h_head * 128 + v_col] = o_acc[tt][i];
                }
            }
        }
        __syncthreads();

        // Step 4: Decay S_reg by per-channel G_end[k], load K_end^T[128, 64] -> s_buf.kT, S_reg += K_end^T @ V_new!
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_reg[kt][i] *= s_gend[kt * 16 + i * 2 + h];
            }
        }
        {
            // Transpose K_c[t 0..63, d 0..127] -> s_buf.kT[d 0..127][t 0..63]
            const int col4 = (tid & 31) * 4;
            const int r0   = tid >> 5;
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                const int ti = it * 4 + r0;
                const float4 f = *reinterpret_cast<const float4 *>(K_c + (int64_t) ti * 128 + col4);
                s_buf.kT[col4 + 0][ti] = l33_f32_to_bf16(f.x);
                s_buf.kT[col4 + 1][ti] = l33_f32_to_bf16(f.y);
                s_buf.kT[col4 + 2][ti] = l33_f32_to_bf16(f.z);
                s_buf.kT[col4 + 3][ti] = l33_f32_to_bf16(f.w);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            const l33_bf16x16 vb = l33_load_bf16x16(&s_vnew_T[v_loc][tt * 16]);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const l33_bf16x16 ka = l33_load_bf16x16(&s_buf.kT[kt * 16 + r][tt * 16]);
                s_reg[kt] = l33_wmma11_bf16(ka, vb, s_reg[kt]);
            }
        }
        __syncthreads();
    }

    // Store final S[h_head, v_col, 0..127] ONCE back to FP32 state!
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        float * sp = s_row + kt * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sp[i * 2 + h] = s_reg[kt][i];
        }
    }
}

// =============================================================================
// 4. KDA FusedRMSNormGated(D=128, activation='sigmoid')
// =============================================================================

__global__ void k_ling33_rmsnorm_gated_sigmoid(const float * __restrict__ o_in,
                                               const float * __restrict__ g_in,
                                               const float * __restrict__ norm_w,
                                               float * __restrict__ out,
                                               int T, int H_loc, int D, float eps) {
    const int th = (int) blockIdx.x; // 0 .. T*H_loc - 1
    if (th >= T * H_loc) return;
    const int lane = (int) threadIdx.x; // 0..31
    const int64_t base = (int64_t) th * D;

    float sq = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = o_in[base + d];
        sq += v * v;
    }
    const float rstd = rsqrtf(l33_warp_sum(sq) / (float) D + eps);
    for (int d = lane; d < D; d += 32) {
        const float o = o_in[base + d] * rstd * norm_w[d];
        const float g = g_in[base + d];
        out[base + d] = o * l33_sigmoid(g);
    }
}

// =============================================================================
// 5. Interleaved RoPE on LEADING rope_dim channels (for CSA Indexer queries!)
// =============================================================================

__global__ void k_ling33_rope_leading_interleaved(float * __restrict__ x,
                                                  const float * __restrict__ cos_tbl,
                                                  const float * __restrict__ sin_tbl,
                                                  int T, int n_head, int head_dim, int rope_dim,
                                                  int pos_start,
                                                  const int32_t * __restrict__ d_pos_start) {
    const int th = (int) blockIdx.x; // 0 .. T*n_head - 1
    if (th >= T * n_head) return;
    const int t = th / n_head;
    const int h = th - t * n_head;
    const int p = (int) threadIdx.x; // 0 .. rope_dim/2 - 1
    const int half = rope_dim / 2;
    if (p >= half) return;

    const int pos = (d_pos_start ? d_pos_start[0] : pos_start) + t;
    const float c = cos_tbl[(int64_t) pos * half + p];
    const float s = sin_tbl[(int64_t) pos * half + p];

    float * row = x + ((int64_t) t * n_head + h) * head_dim;
    const float x0 = row[2 * p + 0];
    const float x1 = row[2 * p + 1];
    row[2 * p + 0] = x0 * c - x1 * s;
    row[2 * p + 1] = x1 * c + x0 * s;
}

// =============================================================================
// 6. Ling-3.3 CSA Ratio-4 Weighted Pooling + LayerNorm + Leading Interleaved RoPE
// =============================================================================

__global__ void k_ling33_csa_pool4(const float * __restrict__ wk_in,
                                   const float * __restrict__ gate_in,
                                   const float * __restrict__ ape,
                                   const float * __restrict__ ln_w,
                                   const float * __restrict__ ln_b,
                                   const float * __restrict__ cos_tbl,
                                   const float * __restrict__ sin_tbl,
                                   float * __restrict__ partial_wk,
                                   float * __restrict__ partial_gate,
                                   uint16_t * __restrict__ idx_k_cache,
                                   int T, int start_pos, float eps,
                                   bool commit_state) {
    // 1 block per completed block b in [b_start .. b_end - 1], plus blockIdx.x == n_blocks updates partial state!
    const int b_start = start_pos / 4;
    const int b_end   = (start_pos + T) / 4;
    const int n_blocks = b_end - b_start;
    const int bi = (int) blockIdx.x;
    const int d  = (int) threadIdx.x; // 0..127

    if (bi < n_blocks) {
        const int b_abs = b_start + bi;
        const int p0    = b_abs * 4;
        const int rem0  = start_pos & 3;

        float k_vals[4];
        float g_vals[4];
        for (int j = 0; j < 4; ++j) {
            const int p = p0 + j;
            if (p < start_pos) {
                // Comes from partial_wk[j], partial_gate[j] (only possible for bi == 0 when rem0 > 0)
                k_vals[j] = partial_wk[(int64_t) j * 128 + d];
                g_vals[j] = partial_gate[(int64_t) j * 128 + d];
            } else {
                const int ti = p - start_pos;
                k_vals[j] = wk_in[(int64_t) ti * 128 + d];
                g_vals[j] = gate_in[(int64_t) ti * 128 + d];
            }
            g_vals[j] += ape[(int64_t) j * 128 + d];
        }

        // Softmax over j = 0..3 per channel d
        const float gm = fmaxf(fmaxf(g_vals[0], g_vals[1]), fmaxf(g_vals[2], g_vals[3]));
        const float e0 = expf(g_vals[0] - gm);
        const float e1 = expf(g_vals[1] - gm);
        const float e2 = expf(g_vals[2] - gm);
        const float e3 = expf(g_vals[3] - gm);
        const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
        const float pooled = (e0 * k_vals[0] + e1 * k_vals[1] + e2 * k_vals[2] + e3 * k_vals[3]) * inv_s;

        // Exact LayerNorm across d = 0..127 (mean & var)
        __shared__ float s_sum[4];
        __shared__ float s_sq[4];
        __shared__ float s_normed[128];

        const float w_sum = l33_warp_sum(pooled);
        if ((d & 31) == 0) s_sum[d >> 5] = w_sum;
        __syncthreads();
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        const float diff = pooled - mean;
        const float w_sq = l33_warp_sum(diff * diff);
        if ((d & 31) == 0) s_sq[d >> 5] = w_sq;
        __syncthreads();
        const float var  = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float rstd = rsqrtf(var + eps);
        s_normed[d] = diff * rstd * ln_w[d] + ln_b[d];
        __syncthreads();

        // Leading 64-dim interleaved RoPE at block's first token position p0 = b_abs * 4!
        float out_v;
        if (d < 64) {
            const int pair = d >> 1;
            const float c = cos_tbl[(int64_t) p0 * 32 + pair];
            const float s = sin_tbl[(int64_t) p0 * 32 + pair];
            const float x0 = s_normed[2 * pair + 0];
            const float x1 = s_normed[2 * pair + 1];
            out_v = ((d & 1) == 0) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        } else {
            out_v = s_normed[d];
        }
        idx_k_cache[(int64_t) b_abs * 128 + d] = l33_f32_to_f16(out_v);
    } else if (bi == n_blocks && commit_state) {
        // Update partial_wk / partial_gate for trailing incomplete block [b_end*4 .. start_pos+T-1]
        const int tail_start = b_end * 4;
        const int tail_len   = (start_pos + T) - tail_start; // 0..3
        for (int j = 0; j < tail_len; ++j) {
            const int p = tail_start + j;
            if (p >= start_pos) {
                const int ti = p - start_pos;
                partial_wk[(int64_t) j * 128 + d]   = wk_in[(int64_t) ti * 128 + d];
                partial_gate[(int64_t) j * 128 + d] = gate_in[(int64_t) ti * 128 + d];
            }
            // If p < start_pos, partial_wk[j] already holds it from before!
        }
    }
}

// =============================================================================
// 7. Absorbed MLA Projections: q @ w_kc (128->512) & ctx @ w_vc * sigmoid(g) (512->128)
// =============================================================================

// Grid: (H_loc, 512 / 8 = 64, T), Block: (32, 8)
// Each warp computes 1 output latent dim r in 0..511 for (t, h), reducing across d=0..127!
__global__ __launch_bounds__(256, 2)
void k_ling33_mla_absorb_q(const float * __restrict__ q_raw,      // [T, H_loc, 192]
                           const uint16_t * __restrict__ w_kc,    // [H_loc, 128, 512] BF16
                           float * __restrict__ q_out,            // [T, H_loc, 576]
                           int T, int H_loc) {
    const int h    = (int) blockIdx.x;
    const int r    = (int) blockIdx.y * 8 + (int) threadIdx.y; // 0..511
    const int t    = (int) blockIdx.z;
    const int lane = (int) threadIdx.x; // 0..31 -> 4 d's

    const float * qr = q_raw + ((int64_t) t * H_loc + h) * 192;
    const uint16_t * wh = w_kc + (int64_t) h * 128 * 512;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + k * 32;
        acc += qr[d] * l33_bf16_to_f32(wh[(int64_t) d * 512 + r]);
    }
    acc = l33_warp_sum(acc);

    float * qo = q_out + ((int64_t) t * H_loc + h) * 576;
    if (lane == 0) {
        qo[r] = acc;
    }
    // Copy trailing 64 rope channels once (blockIdx.y == 0, warp 0..1)
    if (blockIdx.y == 0 && threadIdx.y < 2) {
        const int rd = (int) threadIdx.y * 32 + lane;
        qo[512 + rd] = qr[128 + rd];
    }
}

// Fast tiled version for prefill (T >= 8): Grid (H_loc, 512/16=32, ceil(T/8)), Block (32, 4)
// Loads 8 tokens of q_nope into LDS (8*128 = 4 KB) and streams w_kc ONCE for all 8 tokens!
__global__ __launch_bounds__(128, 4)
void k_ling33_mla_absorb_q_tiled(const float * __restrict__ q_raw,
                                 const uint16_t * __restrict__ w_kc,
                                 float * __restrict__ q_out,
                                 int T, int H_loc) {
    const int h    = (int) blockIdx.x;
    const int r0   = (int) blockIdx.y * 16;
    const int t0   = (int) blockIdx.z * 8;
    const int t_cnt = min(8, T - t0);
    const int tid  = (int) threadIdx.y * 32 + (int) threadIdx.x; // 0..127

    __shared__ float s_q[8][128]; // 4 KB
    for (int ti = 0; ti < t_cnt; ++ti) {
        s_q[ti][tid] = q_raw[((int64_t) (t0 + ti) * H_loc + h) * 192 + tid];
    }
    if (blockIdx.y == 0 && tid < 64) {
        for (int ti = 0; ti < t_cnt; ++ti) {
            q_out[((int64_t) (t0 + ti) * H_loc + h) * 576 + 512 + tid] =
                q_raw[((int64_t) (t0 + ti) * H_loc + h) * 192 + 128 + tid];
        }
    }
    __syncthreads();

    // 16 output columns x 8 tokens: thread (col = tid & 15, d_grp = tid >> 4 [0..7])
    const int col = tid & 15;
    const int dg  = tid >> 4; // 0..7 -> owns 16 d's
    const int r   = r0 + col;
    const uint16_t * wh = w_kc + (int64_t) h * 128 * 512 + r;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int d = dg; d < 128; d += 8) {
        const float w = l33_bf16_to_f32(wh[(int64_t) d * 512]);
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            acc[ti] += s_q[ti][d] * w;
        }
    }

    // Reduce across dg=0..7 using shared memory
    __shared__ float s_red[8][16][8]; // [dg][col][ti] = 4 KB
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) s_red[dg][col][ti] = acc[ti];
    __syncthreads();

    if (dg < t_cnt) {
        const int ti = dg;
        float tot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) tot += s_red[g][col][ti];
        q_out[((int64_t) (t0 + ti) * H_loc + h) * 576 + r] = tot;
    }
}

// v_unabsorb + head-wise sigmoid gate:
// ctx [T, H_loc, 512], w_vc [H_loc, 512, 128] BF16, g_logits [T, H_loc] -> out [T, H_loc, 128]
// Grid: (H_loc, 128 / 16 = 8, ceil(T / 8)), Block: (32, 4) = 128 threads
__global__ __launch_bounds__(128, 4)
void k_ling33_mla_unabsorb_v_gated(const float * __restrict__ ctx,
                                   const uint16_t * __restrict__ w_vc,
                                   const float * __restrict__ g_logits,
                                   float * __restrict__ out,
                                   int T, int H_loc) {
    const int h     = (int) blockIdx.x;
    const int d0    = (int) blockIdx.y * 16;
    const int t0    = (int) blockIdx.z * 8;
    const int t_cnt = min(8, T - t0);
    const int tid   = (int) threadIdx.y * 32 + (int) threadIdx.x;

    __shared__ float s_ctx[8][512]; // 16 KB
    for (int ti = 0; ti < t_cnt; ++ti) {
        const float * cr = ctx + ((int64_t) (t0 + ti) * H_loc + h) * 512;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_ctx[ti][tid + k * 128] = cr[tid + k * 128];
        }
    }
    __syncthreads();

    const int col = tid & 15;
    const int rg  = tid >> 4; // 0..7 -> strides 512 by 8
    const int d   = d0 + col;
    const uint16_t * wh = w_vc + (int64_t) h * 512 * 128 + d;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = rg; r < 512; r += 8) {
        const float w = l33_bf16_to_f32(wh[(int64_t) r * 128]);
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            acc[ti] += s_ctx[ti][r] * w;
        }
    }

    __shared__ float s_red[8][16][8];
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) s_red[rg][col][ti] = acc[ti];
    __syncthreads();

    if (rg < t_cnt) {
        const int ti = rg;
        float tot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) tot += s_red[g][col][ti];
        const float gate = g_logits ? l33_sigmoid(g_logits[(int64_t) (t0 + ti) * H_loc + h]) : 1.0f;
        out[((int64_t) (t0 + ti) * H_loc + h) * 128 + d] = tot * gate;
    }
}

// 7c. Fused MLA KV-A RMSNorm on [:512] + Interleaved RoPE on [512..575] (+ optional FP16 SWA ring store!)
// Grid: (T), Block: (128) — 128 threads x 4 dims = 512 exact!
__global__ void k_ling33_mla_kv_norm_rope(float * __restrict__ kv_576,
                                          const float * __restrict__ norm_w,
                                          const float * __restrict__ cos_tbl,
                                          const float * __restrict__ sin_tbl,
                                          int T, int pos_start, float eps,
                                          const int32_t * __restrict__ d_pos_start,
                                          uint16_t * __restrict__ ring_f16,
                                          int swa_window) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x; // 0..127
    const int pos = (d_pos_start ? d_pos_start[0] : pos_start) + t;
    float * row = kv_576 + (int64_t) t * 576;

    const float x0 = row[tid + 0];
    const float x1 = row[tid + 128];
    const float x2 = row[tid + 256];
    const float x3 = row[tid + 384];

    const float wsq = l33_warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    __shared__ float s_sq[4];
    if ((tid & 31) == 0) s_sq[tid >> 5] = wsq;
    __syncthreads();
    const float rstd = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 512.0f) + eps);

    const float y0 = x0 * rstd * norm_w[tid + 0];
    const float y1 = x1 * rstd * norm_w[tid + 128];
    const float y2 = x2 * rstd * norm_w[tid + 256];
    const float y3 = x3 * rstd * norm_w[tid + 384];

    row[tid + 0]   = y0;
    row[tid + 128] = y1;
    row[tid + 256] = y2;
    row[tid + 384] = y3;

    float r_e = 0.0f, r_o = 0.0f;
    if (tid < 32) {
        const float c = cos_tbl[(int64_t) pos * 32 + tid];
        const float s = sin_tbl[(int64_t) pos * 32 + tid];
        const float k0 = row[512 + 2 * tid + 0];
        const float k1 = row[512 + 2 * tid + 1];
        r_e = k0 * c - k1 * s;
        r_o = k1 * c + k0 * s;
        row[512 + 2 * tid + 0] = r_e;
        row[512 + 2 * tid + 1] = r_o;
    }

    if (ring_f16 != nullptr && swa_window > 0) {
        const int slot = pos % swa_window;
        uint16_t * dst = ring_f16 + (int64_t) slot * 576;
        dst[tid + 0]   = l33_f32_to_f16(y0);
        dst[tid + 128] = l33_f32_to_f16(y1);
        dst[tid + 256] = l33_f32_to_f16(y2);
        dst[tid + 384] = l33_f32_to_f16(y3);
        if (tid < 32) {
            dst[512 + 2 * tid + 0] = l33_f32_to_f16(r_e);
            dst[512 + 2 * tid + 1] = l33_f32_to_f16(r_o);
        }
    }
}

// =============================================================================
// 8. Unified Ling-3.3 Absorbed MLA Attention (K=576 [512+64], V=512)
//    Supports:
//      - Mode A: CSA sparse 4-token blocks (topk_blocks[t, 0..n_topk-1]) + causal trailing incomplete block!
//      - Mode B: Dense causal (topk_blocks == nullptr, !is_dspark_draft)
//      - Mode C: DSpark SWA bidirectional draft (ring [ring_end-win+1..ring_end] + all T draft tokens!)
//    Uses Split-KV for small T (T <= 8) to saturate all 40 CUs on Strix Halo!
// =============================================================================

__device__ __forceinline__ float mla_dot_576_f16(const float * __restrict__ s_q,
                                                 const uint16_t * __restrict__ k_f16,
                                                 int lane) {
    // 32 lanes x 18 dims = 576 exact!
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 18; ++k) {
        const int idx = lane + k * 32;
        acc += s_q[idx] * l33_f16_to_f32(k_f16[idx]);
    }
    return l33_warp_sum(acc);
}

__device__ __forceinline__ float mla_dot_576_f32(const float * __restrict__ s_q,
                                                 const float * __restrict__ k_f32,
                                                 int lane) {
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 18; ++k) {
        const int idx = lane + k * 32;
        acc += s_q[idx] * k_f32[idx];
    }
    return l33_warp_sum(acc);
}

// Compute attention over a split [s_idx / n_splits] of keys for a single (t, h) query.
// Block: (32, 4) = 128 threads -> 4 warps cooperate on keys, each warp handles 1/4 of keys
// and accumulates into 16 registers per lane (16 * 32 = 512 V dims!).
// Wait: 1 warp per block (or 4 warps splitting V=512 -> 4 dims/lane = ONLY 4 VGPRs/lane!)
// Look how clean 4 warps splitting V=512 is:
//   - 128 threads total = 4 warps!
//   - Dot product K_576 · Q_576: ALL 128 threads compute 576/128 = 4.5 dims, warp-reduce + 4-float LDS reduce!
//   - Value accumulation V_512: each of 128 threads owns EXACTLY 4 V dims (4 VGPRs! Max occupancy!!)!
__global__ __launch_bounds__(128, 4)
void k_ling33_mla_attn_split(const float * __restrict__ q_f32,
                             const float * __restrict__ cur_kv_f32,
                             const uint16_t * __restrict__ kv_cache_f16,
                             const int32_t * __restrict__ topk_blocks,
                             float * __restrict__ out_f32,       // [T, H_loc, 512] (if n_splits==1)
                             float * __restrict__ split_o,       // [T, H_loc, n_splits, 512]
                             float * __restrict__ split_ml,      // [T, H_loc, n_splits, 2] (max, sum)
                             int T, int H_loc,
                             int start_pos, int n_topk_blocks,
                             float softmax_scale,
                             bool is_dspark_draft, int swa_window, int ring_end_pos,
                             int n_splits,
                             const int32_t * __restrict__ d_dyn_pos) {
    const int t    = (int) blockIdx.x;
    const int h    = (int) blockIdx.y;
    const int sp   = (int) blockIdx.z;
    const int tid  = (int) threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int eff_start = d_dyn_pos ? d_dyn_pos[0] : start_pos;
    const int eff_rend  = d_dyn_pos ? d_dyn_pos[1] : ring_end_pos;

    __shared__ float s_q[576];
    __shared__ float s_dot[4];

    const float * qr = q_f32 + ((int64_t) t * H_loc + h) * 576;
    for (int d = tid; d < 576; d += 128) s_q[d] = qr[d];
    __syncthreads();

    // Determine total logical key count for this query t
    const int q_pos = eff_start + t;
    int total_keys = 0;
    int win_lo = 0;
    int ring_cnt = 0;
    int tail_start = 0;
    int tail_cnt = 0;
    int n_sparse_keys = 0;

    if (is_dspark_draft) {
        win_lo = max(0, eff_rend - swa_window + 1);
        ring_cnt = (eff_rend >= win_lo) ? (eff_rend - win_lo + 1) : 0;
        total_keys = ring_cnt + T; // all ring history + all T bidirectional draft tokens
    } else if (topk_blocks != nullptr && n_topk_blocks > 0) {
        // Selected complete 4-token blocks + causal trailing incomplete block [4*(q_pos/4)..q_pos]
        n_sparse_keys = n_topk_blocks * 4;
        tail_start = (q_pos / 4) * 4;
        tail_cnt = q_pos - tail_start + 1; // 1..4 (note: if q_pos == 4b+3, block b is complete; check overlap below!)
        // Exact rule from modeling_bailing_moe_v3_3.py:1093:
        //   complete blocks are [0 .. (q_pos + 1)/4 - 1], trailing incomplete is [((q_pos+1)/4)*4 .. q_pos] (0..3 tokens)!
        tail_start = ((q_pos + 1) / 4) * 4;
        tail_cnt   = (q_pos + 1) - tail_start; // 0..3 tokens — ZERO overlap with complete blocks!
        total_keys = n_sparse_keys + tail_cnt;
    } else {
        total_keys = q_pos + 1;
    }

    const int k_per_split = (total_keys + n_splits - 1) / n_splits;
    const int ki_beg = sp * k_per_split;
    const int ki_end = min(total_keys, ki_beg + k_per_split);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f; // tid owns V dims {tid, tid+128, tid+256, tid+384}

    const int32_t * tb_row = (topk_blocks != nullptr) ? (topk_blocks + (int64_t) t * n_topk_blocks) : nullptr;

    for (int ki = ki_beg; ki < ki_end; ++ki) {
        int abs_pos = -1;
        bool from_cur = false;
        int cur_idx = 0;

        if (is_dspark_draft) {
            if (ki < ring_cnt) {
                abs_pos = win_lo + ki;
            } else {
                from_cur = true;
                cur_idx = ki - ring_cnt;
            }
        } else if (tb_row != nullptr) {
            if (ki < n_sparse_keys) {
                const int blk = tb_row[ki >> 2];
                if (blk < 0) continue;
                abs_pos = blk * 4 + (ki & 3);
                if (abs_pos > q_pos) continue;
            } else {
                abs_pos = tail_start + (ki - n_sparse_keys);
            }
            if (abs_pos >= eff_start) {
                from_cur = true;
                cur_idx = abs_pos - eff_start;
            }
        } else {
            abs_pos = ki;
            if (abs_pos >= eff_start) {
                from_cur = true;
                cur_idx = abs_pos - eff_start;
            }
        }

        // Compute dot(s_q[0..575], k[0..575]) across 128 threads
        float part = 0.0f;
        float v0, v1, v2, v3;
        if (from_cur) {
            const float * kf = cur_kv_f32 + (int64_t) cur_idx * 576;
            v0 = kf[tid + 0];
            v1 = kf[tid + 128];
            v2 = kf[tid + 256];
            v3 = kf[tid + 384];
            part = s_q[tid + 0] * v0 + s_q[tid + 128] * v1 + s_q[tid + 256] * v2 + s_q[tid + 384] * v3;
            if (tid < 64) part += s_q[512 + tid] * kf[512 + tid];
        } else {
            const int slot = is_dspark_draft ? (abs_pos % swa_window) : abs_pos;
            const uint16_t * kh = kv_cache_f16 + (int64_t) slot * 576;
            v0 = l33_f16_to_f32(kh[tid + 0]);
            v1 = l33_f16_to_f32(kh[tid + 128]);
            v2 = l33_f16_to_f32(kh[tid + 256]);
            v3 = l33_f16_to_f32(kh[tid + 384]);
            part = s_q[tid + 0] * v0 + s_q[tid + 128] * v1 + s_q[tid + 256] * v2 + s_q[tid + 384] * v3;
            if (tid < 64) part += s_q[512 + tid] * l33_f16_to_f32(kh[512 + tid]);
        }

        float ws = l33_warp_sum(part);
        if (lane == 0) s_dot[wid] = ws;
        __syncthreads();
        const float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * softmax_scale;
        __syncthreads();

        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float p_w   = expf(score - m_new);
        l_val = l_val * alpha + p_w;
        o0 = o0 * alpha + p_w * v0;
        o1 = o1 * alpha + p_w * v1;
        o2 = o2 * alpha + p_w * v2;
        o3 = o3 * alpha + p_w * v3;
        m_val = m_new;
    }

    if (n_splits == 1) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float * dst = out_f32 + ((int64_t) t * H_loc + h) * 512;
        dst[tid + 0]   = o0 * inv_l;
        dst[tid + 128] = o1 * inv_l;
        dst[tid + 256] = o2 * inv_l;
        dst[tid + 384] = o3 * inv_l;
    } else {
        const int64_t th_s = ((int64_t) t * H_loc + h) * n_splits + sp;
        float * dst = split_o + th_s * 512;
        dst[tid + 0]   = o0;
        dst[tid + 128] = o1;
        dst[tid + 256] = o2;
        dst[tid + 384] = o3;
        if (tid == 0) {
            split_ml[th_s * 2 + 0] = m_val;
            split_ml[th_s * 2 + 1] = l_val;
        }
    }
}

__global__ void k_ling33_mla_split_reduce(const float * __restrict__ split_o,
                                          const float * __restrict__ split_ml,
                                          float * __restrict__ out_f32,
                                          int T, int H_loc, int n_splits) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x; // 0..127 -> 4 dims each
    const int64_t base_s = ((int64_t) t * H_loc + h) * n_splits;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (split_ml[(base_s + s) * 2 + 1] > 0.0f) {
            m_max = fmaxf(m_max, split_ml[(base_s + s) * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = split_ml[(base_s + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        const float ms = split_ml[(base_s + s) * 2 + 0];
        const float w  = expf(ms - m_max);
        l_tot += ls * w;
        const float * so = split_o + (base_s + s) * 512;
        o0 += so[tid + 0]   * w;
        o1 += so[tid + 128] * w;
        o2 += so[tid + 256] * w;
        o3 += so[tid + 384] * w;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float * dst = out_f32 + ((int64_t) t * H_loc + h) * 512;
    dst[tid + 0]   = o0 * inv_l;
    dst[tid + 128] = o1 * inv_l;
    dst[tid + 256] = o2 * inv_l;
    dst[tid + 384] = o3 * inv_l;
}

// =============================================================================
// 8b. Native RDNA3/3.5 (gfx1151) 8-D-Warp Resident-Q FP16 WMMA Absorbed MLA Prefill!
//     K = 576 (512 latent + 64 RoPE), V = 512, 16 Q-heads share EVERY 16-key KV load!
//     Grid: ((H_loc + 15) / 16, T), Block: (32, 8) = 256 threads, 27.4 KB LDS (16 waves/CU)!
//     Supports BOTH dense causal AND CSA sparse top-512 4-token blocks + trailing block!
// =============================================================================

__device__ __forceinline__ uint32_t l33_f32x2_to_f16x2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

__global__ __launch_bounds__(256, 2)
void k_ling33_mla_attn_wmma_gfx11(const float * __restrict__ q_f32,
                                  const float * __restrict__ cur_kv_f32,
                                  const uint16_t * __restrict__ kv_cache_f16,
                                  const int32_t * __restrict__ topk_blocks,
                                  float * __restrict__ out_f32,
                                  int T, int H_loc,
                                  int start_pos, int n_topk_blocks,
                                  float softmax_scale) {
    const int lane = (int) threadIdx.x; // 0..31
    const int warp = (int) threadIdx.y; // 0..7 -> 8 x 64-dim slices of V=512; warps 0..3 also own 16 dims of RoPE[512..575]
    const int tid  = warp * 32 + lane;  // 0..255
    const int r    = lane & 15;         // 0..15 (head within 16-head tile)
    const int h    = lane >> 4;         // 0 or 1
    const int head = (int) blockIdx.x * 16 + r;
    const int t    = (int) blockIdx.y;
    if (t >= T) return;
    const bool valid_h = (head < H_loc);

    const int q_pos = start_pos + t;
    int n_sparse_keys = 0;
    int tail_start    = 0;
    int total_keys    = 0;
    const int32_t * tb_row = (topk_blocks != nullptr && n_topk_blocks > 0)
                                 ? (topk_blocks + (int64_t) t * n_topk_blocks)
                                 : nullptr;
    if (tb_row != nullptr) {
        n_sparse_keys = n_topk_blocks * 4;
        tail_start    = ((q_pos + 1) / 4) * 4;
        total_keys    = n_sparse_keys + ((q_pos + 1) - tail_start);
    } else {
        total_keys = q_pos + 1;
    }

    const float * q_row = valid_h ? (q_f32 + ((int64_t) t * H_loc + head) * 576) : q_f32;
    const l33_f32x8_g11 z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint4         z4 = make_uint4(0u, 0u, 0u, 0u);
    const int d_base = warp * 64;

    l33_f32x8_g11 o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = z8;

    auto load_q_tile = [&](int off) -> l33_f16x16 {
        l33_f16x16 qr{};
        if (valid_h) {
            const float4 * qp4 = (const float4 *) (q_row + off);
            const float4 f0 = qp4[0], f1 = qp4[1], f2 = qp4[2], f3 = qp4[3];
            qr[ 0] = (_Float16) f0.x; qr[ 1] = (_Float16) f0.y; qr[ 2] = (_Float16) f0.z; qr[ 3] = (_Float16) f0.w;
            qr[ 4] = (_Float16) f1.x; qr[ 5] = (_Float16) f1.y; qr[ 6] = (_Float16) f1.z; qr[ 7] = (_Float16) f1.w;
            qr[ 8] = (_Float16) f2.x; qr[ 9] = (_Float16) f2.y; qr[10] = (_Float16) f2.z; qr[11] = (_Float16) f2.w;
            qr[12] = (_Float16) f3.x; qr[13] = (_Float16) f3.y; qr[14] = (_Float16) f3.z; qr[15] = (_Float16) f3.w;
        }
        return qr;
    };

    l33_f16x16 q_reg[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) q_reg[kt] = load_q_tile(d_base + kt * 16);
    l33_f16x16 q_rope = (warp < 4) ? load_q_tile(512 + warp * 16) : l33_f16x16{};

    float m_max = -1e30f;
    float l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = softmax_scale * LOG2E;

    __shared__ uint16_t s_k[16][584];     // 18,688 B (+8 uint16 pad -> 16B aligned & 0 bank conflicts!)
    __shared__ float    s_red[8][16][17]; //  8,704 B -> 27.4 KB total (<32 KB -> 16 waves/CU!)

    auto resolve_pos = [&](int ki) -> int {
        if (ki >= total_keys) return -1;
        if (tb_row != nullptr) {
            if (ki < n_sparse_keys) {
                const int blk = tb_row[ki >> 2];
                if (blk < 0) return -1;
                const int p = blk * 4 + (ki & 3);
                return (p <= q_pos) ? p : -1;
            }
            return tail_start + (ki - n_sparse_keys);
        }
        return ki;
    };

    auto load_kv8_at = [&](int p, int c8) -> uint4 {
        if (p < 0) return z4;
        if (p < start_pos) {
            return *((const uint4 *) (kv_cache_f16 + (int64_t) p * 576 + c8));
        }
        const float4 * sp4 = (const float4 *) (cur_kv_f32 + (int64_t) (p - start_pos) * 576 + c8);
        const float4 fa = sp4[0], fb = sp4[1];
        return make_uint4(l33_f32x2_to_f16x2(fa.x, fa.y), l33_f32x2_to_f16x2(fa.z, fa.w),
                          l33_f32x2_to_f16x2(fb.x, fb.y), l33_f32x2_to_f16x2(fb.z, fb.w));
    };

    for (int base = 0; base < total_keys; base += 16) {
        const int my_p = (lane < 16) ? resolve_pos(base + lane) : -1;
        const uint32_t vmask = (uint32_t) __ballot(my_p >= 0) & 0xFFFFu;
        if (vmask == 0u) continue;

        // Cooperative coalesced load of 16 keys x 512 latent dims (4 uint4/thread)
        const int c8_lat = (tid & 63) * 8;
        const int rr0    = tid >> 6; // 0..3
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rr = it * 4 + rr0;
            const int p  = __shfl(my_p, rr, 32);
            *((uint4 *) (&s_k[rr][c8_lat])) = load_kv8_at(p, c8_lat);
        }
        // Cooperative coalesced load of 16 keys x 64 RoPE dims (warps 0..3, 1 uint4/thread)
        if (tid < 128) {
            const int rr     = tid >> 3;           // 0..15
            const int c8_rp  = 512 + (tid & 7) * 8;
            const int p      = __shfl(my_p, rr, 32);
            *((uint4 *) (&s_k[rr][c8_rp])) = load_kv8_at(p, c8_rp);
        }
        __syncthreads();

        // Step B: 8-Way Split-D QK via 4 (+1 RoPE for warps 0..3) FP16 WMMAs/warp!
        l33_f32x8_g11 s0 = z8;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const l33_f16x16 ka = l33_load_f16x16(&s_k[r][d_base + kt * 16]);
            s0 = l33_wmma11_f16(ka, q_reg[kt], s0);
        }
        if (warp < 4) {
            const l33_f16x16 kr = l33_load_f16x16(&s_k[r][512 + warp * 16]);
            s0 = l33_wmma11_f16(kr, q_rope, s0);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) s_red[warp][r][i * 2 + h] = s0[i];
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kv = i * 2 + h;
            const float sum0 = (s_red[0][r][kv] + s_red[1][r][kv] + s_red[2][r][kv] + s_red[3][r][kv])
                             + (s_red[4][r][kv] + s_red[5][r][kv] + s_red[6][r][kv] + s_red[7][r][kv]);
            s0[i] = (valid_h && ((vmask >> kv) & 1u)) ? (sum0 * scale_log2e) : -1e30f;
        }

        // Step C: Exact In-Warp Online Softmax + Shuffle-Pack P0 (f16x16)
        const float m_loc = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
                                  fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
        const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE));
        const float m_prev = m_max;
        const float m_new  = fmaxf(m_prev, m_blk);
        const float alpha  = (m_prev <= -1e29f || m_new <= -1e29f) ? 0.0f : exp2f(m_prev - m_new);

        float e[8];
        float l_loc = 0.0f;
        l33_f16x16 P0;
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

        if (m_prev > -1e29f && alpha != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
        }

        // Step E: O^T += V^T @ P0^T via 4 FP16 WMMAs/warp (V = leading 512 dims of s_k!)
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d = d_base + dt * 16 + r;
            l33_f16x16 va;
            #pragma unroll
            for (int kv = 0; kv < 16; ++kv) {
                va[kv] = __builtin_bit_cast(_Float16, s_k[kv][d]);
            }
            o_acc[dt] = l33_wmma11_f16(va, P0, o_acc[dt]);
        }
        __syncthreads();
    }

    if (valid_h) {
        const float inv_l = (l_sum > 0.0f && m_max > -1e29f) ? (1.0f / l_sum) : 0.0f;
        float * o_row = out_f32 + ((int64_t) t * H_loc + head) * 512;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0 = d_base + dt * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v_me   = o_acc[dt][i] * inv_l;
                const float v_peer = __shfl_xor(v_me, 16, WAVE);
                if (h == 0) {
                    *((float2 *) (o_row + d0 + i * 2)) = make_float2(v_me, v_peer);
                }
            }
        }
    }
}

// =============================================================================
// 9. Ling-3.3 Grouped-TopK Sigmoid + Expert Bias Router
//    Exact match to BailingMoeV3Gate (modeling_bailing_moe_v3_3.py:414-451):
//      s = sigmoid(logits)
//      sr = s + bias
//      group_score[g] = sum of top-2 sr in group g (g = 0..n_group-1)
//      keep top topk_group groups -> select top_k experts by sr
//      w_i = s[id_i] / (sum(s[id]) + 1e-20f) * route_scale
// =============================================================================

__global__ void k_ling33_router_grouped_sigmoid(const float * __restrict__ logits,
                                                const float * __restrict__ expert_bias,
                                                int32_t * __restrict__ out_ids,
                                                float * __restrict__ out_weights,
                                                int T, int n_experts, int top_k,
                                                int n_group, int topk_group,
                                                float route_scale) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid  = (int) threadIdx.x; // 0..127 (4 warps)
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ float   s_prob[512];
    __shared__ float   s_route[512];
    __shared__ float   s_grp_score[16];
    __shared__ uint8_t s_grp_keep[16];
    __shared__ float   s_wval[4];
    __shared__ int32_t s_widx[4];
    __shared__ int32_t s_sel_id[16];
    __shared__ float   s_sel_wt[16];

    const float * row = logits + (int64_t) t * n_experts;
    for (int e = tid; e < n_experts; e += 128) {
        const float p = l33_sigmoid(row[e]);
        s_prob[e]  = p;
        s_route[e] = p + (expert_bias ? expert_bias[e] : 0.0f);
    }
    __syncthreads();

    const int gsz = (n_group > 0) ? (n_experts / n_group) : n_experts;
    // Step 1: Parallel warp-per-group top-2 sum for group selection!
    if (n_group > 1 && topk_group > 0 && topk_group < n_group) {
        for (int g = wid; g < n_group; g += 4) {
            const int e0 = g * gsz;
            float m1 = -1e30f, m2 = -1e30f;
            int   i1 = -1;
            for (int j = lane; j < gsz; j += 32) {
                const float v = s_route[e0 + j];
                if (v > m1) { m2 = m1; m1 = v; i1 = j; }
                else if (v > m2) { m2 = v; }
            }
            // Warp-reduce global m1 + index i1
            float g_m1 = m1;
            int   g_i1 = i1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(g_m1, off, 32);
                const int   oi = __shfl_xor(g_i1, off, 32);
                if (ov > g_m1 || (ov == g_m1 && oi >= 0 && (g_i1 < 0 || oi < g_i1))) {
                    g_m1 = ov; g_i1 = oi;
                }
            }
            // Exclude winner g_i1 to find global m2
            float cand2 = (i1 == g_i1) ? m2 : m1;
            float g_m2 = cand2;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g_m2 = fmaxf(g_m2, __shfl_xor(g_m2, off, 32));
            }
            if (lane == 0) {
                s_grp_score[g] = g_m1 + g_m2;
                s_grp_keep[g]  = 0;
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int kg = 0; kg < topk_group; ++kg) {
                int best_g = -1;
                float best_v = -1e30f;
                for (int g = 0; g < n_group; ++g) {
                    if (!s_grp_keep[g] && s_grp_score[g] > best_v) {
                        best_v = s_grp_score[g];
                        best_g = g;
                    }
                }
                if (best_g >= 0) s_grp_keep[best_g] = 1;
            }
        }
        __syncthreads();
        // Mask out rejected groups once so Step 2 needs zero division inside loop!
        for (int e = tid; e < n_experts; e += 128) {
            if (!s_grp_keep[e / gsz]) s_route[e] = -1e30f;
        }
        __syncthreads();
    }

    // Step 2: Parallel 128-thread top_k selection (4 elems/thread/iter vs 512 serial!)
    for (int k = 0; k < top_k; ++k) {
        float lv = -1e30f;
        int   le = n_experts;
        for (int e = tid; e < n_experts; e += 128) {
            const float v = s_route[e];
            if (v > lv || (v == lv && e < le)) { lv = v; le = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(lv, off, 32);
            const int   oe = __shfl_xor(le, off, 32);
            if (ov > lv || (ov == lv && oe < le)) { lv = ov; le = oe; }
        }
        if (lane == 0) { s_wval[wid] = lv; s_widx[wid] = le; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wval[0];
            int   be = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < be)) {
                    bv = s_wval[w]; be = s_widx[w];
                }
            }
            if (be >= n_experts) be = 0;
            s_sel_id[k] = be;
            s_sel_wt[k] = s_prob[be];
            s_route[be] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += s_sel_wt[k];
        const float inv = (top_k > 1) ? (route_scale / (wsum + 1e-20f)) : route_scale;
        int32_t * o_id = out_ids     + (int64_t) t * top_k;
        float *   o_wt = out_weights + (int64_t) t * top_k;
        for (int k = 0; k < top_k; ++k) {
            o_id[k] = s_sel_id[k];
            o_wt[k] = s_sel_wt[k] * inv;
        }
    }
}

// =============================================================================
// 10. SwiGLU-Step (post-SiLU clamp: min(silu(g), lim) * clamp(u, -lim, lim))
// =============================================================================

__global__ void k_ling33_swiglu_step(const float * __restrict__ gate,
                                     const float * __restrict__ up,
                                     float * __restrict__ out,
                                     int64_t n_elems, float swiglu_limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float g = l33_silu(gate[i]);
    float u = up[i];
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fmaxf(-swiglu_limit, fminf(u, swiglu_limit));
    }
    out[i] = g * u;
}

// =============================================================================
// 11. Concat3 + DSpark Markov Bias + Confidence Head WITH Bias + Helpers
// =============================================================================

__global__ void k_ling33_concat3(const float * __restrict__ h0,
                                 const float * __restrict__ h1,
                                 const float * __restrict__ h2,
                                 float * __restrict__ out,
                                 int T, int D) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) T * D;
    if (idx >= tot) return;
    const int t = (int) (idx / D);
    const int d = (int) (idx - (int64_t) t * D);
    float * dst = out + (int64_t) t * (3 * D);
    dst[0 * D + d] = h0[idx];
    dst[1 * D + d] = h1[idx];
    dst[2 * D + d] = h2[idx];
}

// Exact Ling-3.3 DSpark Markov logit bias + confidence head (with conf_bias!).
// Grid: ((vocab_size + 3) / 4 + 1), Block: (32, 4):
//   Blocks 0 .. n_vblk-1: each warp adds dot(markov_w2[v], markov_w1[prev_tok]) to logits[v]
//   Last block (blockIdx.x == n_vblk): computes conf = dot(conf_w[0..D-1], x_norm) + dot(conf_w[D..D+R-1], m_emb) + conf_b[0]!
__global__ __launch_bounds__(128, 4)
void k_ling33_dspark_markov_conf_ptr(const uint16_t * __restrict__ markov_w1,
                                     const uint16_t * __restrict__ markov_w2,
                                     const float * __restrict__ conf_w,
                                     const float * __restrict__ conf_b,
                                     const float * __restrict__ x_norm,
                                     const int32_t * __restrict__ prev_tok_ptr,
                                     float * __restrict__ logits_row,
                                     float * __restrict__ out_conf,
                                     int vocab_size, int D, int markov_rank,
                                     int n_vblks) {
    const int bid  = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int wid  = (int) threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int32_t prev_tok = *prev_tok_ptr;

    __shared__ float s_emb[256];
    const uint16_t * w1_row = markov_w1 + (int64_t) prev_tok * markov_rank;
    for (int r = tid; r < markov_rank; r += 128) {
        s_emb[r] = l33_bf16_to_f32(w1_row[r]);
    }
    __syncthreads();

    if (bid < n_vblks) {
        const int v = bid * 4 + wid;
        if (v >= vocab_size) return;
        const uint16_t * w2_row = markov_w2 + (int64_t) v * markov_rank;
        float acc = 0.0f;
        if ((markov_rank & 7) == 0) {
            const uint4 * w4 = reinterpret_cast<const uint4 *>(w2_row);
            const int n8 = markov_rank >> 3;
            for (int r8 = lane; r8 < n8; r8 += 32) {
                const uint4 u = w4[r8];
                const int b = r8 << 3;
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.x & 0xFFFFu)), s_emb[b + 0], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.x >> 16)),     s_emb[b + 1], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.y & 0xFFFFu)), s_emb[b + 2], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.y >> 16)),     s_emb[b + 3], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.z & 0xFFFFu)), s_emb[b + 4], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.z >> 16)),     s_emb[b + 5], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.w & 0xFFFFu)), s_emb[b + 6], acc);
                acc = fmaf(l33_bf16_to_f32((uint16_t) (u.w >> 16)),     s_emb[b + 7], acc);
            }
        } else {
            for (int r = lane; r < markov_rank; r += 32) {
                acc += l33_bf16_to_f32(w2_row[r]) * s_emb[r];
            }
        }
        acc = l33_warp_sum(acc);
        if (lane == 0) {
            logits_row[v] += acc;
        }
    } else if (bid == n_vblks && out_conf != nullptr) {
        float acc = 0.0f;
        for (int d = tid; d < D; d += 128) {
            acc += conf_w[d] * x_norm[d];
        }
        for (int r = tid; r < markov_rank; r += 128) {
            acc += conf_w[D + r] * s_emb[r];
        }
        acc = l33_warp_sum(acc);
        __shared__ float s_c[4];
        if (lane == 0) s_c[wid] = acc;
        __syncthreads();
        if (tid == 0) {
            *out_conf = s_c[0] + s_c[1] + s_c[2] + s_c[3] + (conf_b ? conf_b[0] : 0.0f);
        }
    }
}

__global__ void k_ling33_add_inplace(float * __restrict__ dst,
                                     const float * __restrict__ src,
                                     int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Small F32 linear: Y[T, M] = X[T, K] @ W[M, K]^T
// Grid: (ceil(M/4), T), Block: (32, 4) — 1 warp per output row (for T < 8)!
__global__ __launch_bounds__(128, 4)
void k_ling33_f32_linear(const float * __restrict__ X,
                         const float * __restrict__ W,
                         float * __restrict__ Y,
                         int T, int M, int K) {
    const int m    = (int) blockIdx.x * 4 + (int) threadIdx.y;
    const int t    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (m >= M || t >= T) return;

    const float * xr = X + (int64_t) t * K;
    const float * wr = W + (int64_t) m * K;
    float acc = 0.0f;
    const int k4 = K / 4;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    const float4 * w4 = reinterpret_cast<const float4 *>(wr);
    for (int i = lane; i < k4; i += 32) {
        const float4 a = x4[i];
        const float4 b = w4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int i = k4 * 4 + lane; i < K; i += 32) {
        acc += xr[i] * wr[i];
    }
    acc = l33_warp_sum(acc);
    if (lane == 0) Y[(int64_t) t * M + m] = acc;
}

// 8-Token Register-Tiled F32 Linear for Prefill (T >= 8, K % 4 == 0):
// Streams W[m, :] ONCE for 8 tokens -> 8x lower weight bandwidth on 512E router!
// Grid: (ceil(M/4), ceil(T/8)), Block: (32, 4)
__global__ __launch_bounds__(128, 4)
void k_ling33_f32_linear_tiled8(const float * __restrict__ X,
                                const float * __restrict__ W,
                                float * __restrict__ Y,
                                int T, int M, int K) {
    const int m    = (int) blockIdx.x * 4 + (int) threadIdx.y;
    const int t0   = (int) blockIdx.y * 8;
    const int lane = (int) threadIdx.x;
    if (m >= M || t0 >= T) return;

    const int tc = min(8, T - t0);
    const int k4 = K / 4;
    const float4 * w4 = reinterpret_cast<const float4 *>(W + (int64_t) m * K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (tc == 8) {
        const float4 * x0 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 0) * K);
        const float4 * x1 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 1) * K);
        const float4 * x2 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 2) * K);
        const float4 * x3 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 3) * K);
        const float4 * x4 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 4) * K);
        const float4 * x5 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 5) * K);
        const float4 * x6 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 6) * K);
        const float4 * x7 = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + 7) * K);
        for (int i = lane; i < k4; i += 32) {
            const float4 b = w4[i];
            float4 a;
            a = x0[i]; acc[0] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x1[i]; acc[1] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x2[i]; acc[2] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x3[i]; acc[3] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x4[i]; acc[4] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x5[i]; acc[5] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x6[i]; acc[6] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            a = x7[i]; acc[7] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = lane; i < k4; i += 32) {
            const float4 b = w4[i];
            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                if (ti < tc) {
                    const float4 a = reinterpret_cast<const float4 *>(X + (int64_t) (t0 + ti) * K)[i];
                    acc[ti] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < tc) {
            const float s = l33_warp_sum(acc[ti]);
            if (lane == 0) Y[(int64_t) (t0 + ti) * M + m] = s;
        }
    }
}

__global__ void k_ling33_embed_bf16(const uint16_t * __restrict__ embd,
                                    const int32_t * __restrict__ tok_ids,
                                    float * __restrict__ out,
                                    int T, int D) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) T * D;
    if (idx >= tot) return;
    const int t = (int) (idx / D);
    const int d = (int) (idx - (int64_t) t * D);
    const int32_t tid = tok_ids[t];
    out[idx] = l33_bf16_to_f32(embd[(int64_t) tid * D + d]);
}

} // namespace

// =============================================================================
// Public Launchers
// =============================================================================

void launch_ling33_kda_conv1d_silu(const float * x_in, const float * conv_w,
                                   float * conv_state, float * y_out,
                                   int T, int D, bool commit_state, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if (T >= 32) {
        hipLaunchKernelGGL(k_ling33_kda_conv1d_silu_prefill,
                           dim3((uint32_t) ((D + 255) / 256), (uint32_t) ((T + 15) / 16)), dim3(256), 0, stream,
                           x_in, conv_w, conv_state, y_out, T, D);
        if (commit_state) {
            hipLaunchKernelGGL(k_ling33_kda_conv1d_commit_tail,
                               dim3((uint32_t) ((D + 255) / 256)), dim3(256), 0, stream,
                               x_in, conv_state, T, D);
        }
        return;
    }
    hipLaunchKernelGGL(k_ling33_kda_conv1d_silu, dim3((uint32_t) ((D + 255) / 256)), dim3(256), 0, stream,
                       x_in, conv_w, conv_state, y_out, T, D, commit_state);
}

void launch_ling33_kda_conv1d_commit(const float * saved_x, float * conv_state,
                                     int n_acc, int D, hipStream_t stream) {
    if (n_acc <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ling33_kda_conv1d_commit, dim3((uint32_t) ((D + 255) / 256)), dim3(256), 0, stream,
                       saved_x, conv_state, n_acc, D);
}

void launch_ling33_kda_recurrent(const float * q_in, const float * k_in,
                                 const float * v_in, const float * f_raw,
                                 const float * b_raw, const float * A_log,
                                 const float * dt_bias, float * state, float * out,
                                 int T, int H_loc, float lower_bound,
                                 bool commit_state, hipStream_t stream) {
    if (T <= 0 || H_loc <= 0) return;
    hipLaunchKernelGGL(k_ling33_kda_recurrent, dim3((uint32_t) H_loc, 32), dim3(32, 4), 0, stream,
                       q_in, k_in, v_in, f_raw, b_raw, A_log, dt_bias, state, out,
                       T, H_loc, lower_bound, commit_state);
}

size_t ling33_kda_chunk_scratch_bytes(int T, int H_loc) {
    size_t tot = 0;
    (void) layout_kda_scratch(nullptr, std::max(T, 1), std::max(H_loc, 1), &tot);
    return tot;
}

void launch_ling33_kda_chunk_prefill(const float * q_in, const float * k_in,
                                     const float * v_in, const float * f_raw,
                                     const float * b_raw, const float * A_log,
                                     const float * dt_bias, float * state, float * out,
                                     void * scratch_dev, int T, int H_loc,
                                     float lower_bound, hipStream_t stream) {
    if (T <= 0 || H_loc <= 0) return;
    if (T <= 32 || !scratch_dev) {
        launch_ling33_kda_recurrent(q_in, k_in, v_in, f_raw, b_raw, A_log, dt_bias,
                                    state, out, T, H_loc, lower_bound, true, stream);
        return;
    }
    // Loop in KDA_WY_SUB=512 sub-chunks so scratch stays 134 MiB even when PF_CHUNK=2048!
    constexpr int KDA_WY_SUB = 512;
    const int64_t stride_tok = (int64_t) H_loc * 128;
    for (int t0 = 0; t0 < T; t0 += KDA_WY_SUB) {
        const int sub_T = std::min(KDA_WY_SUB, T - t0);
        const float * qs = q_in  + (int64_t) t0 * stride_tok;
        const float * ks = k_in  + (int64_t) t0 * stride_tok;
        const float * vs = v_in  + (int64_t) t0 * stride_tok;
        const float * fs = f_raw + (int64_t) t0 * stride_tok;
        const float * bs = b_raw + (int64_t) t0 * H_loc;
        float *       os = out   + (int64_t) t0 * stride_tok;

        if (sub_T <= 32) {
            launch_ling33_kda_recurrent(qs, ks, vs, fs, bs, A_log, dt_bias,
                                        state, os, sub_T, H_loc, lower_bound, true, stream);
            continue;
        }
        const int n_chunks = (sub_T + KDA_BT - 1) / KDA_BT;
        KdaWyScratch s = layout_kda_scratch(scratch_dev, sub_T, H_loc);
        static const bool prof_kda = (std::getenv("ROCMFPX_PROF_KDA") && std::atoi(std::getenv("ROCMFPX_PROF_KDA")) != 0);
        hipEvent_t pe[5] = {};
        if (prof_kda && t0 == 0) {
            for (int i = 0; i < 5; ++i) (void) hipEventCreate(&pe[i]);
            (void) hipEventRecord(pe[0], stream);
        }

        hipLaunchKernelGGL(k_kda_wy_stage1a_prep, dim3((uint32_t) n_chunks, (uint32_t) H_loc), dim3(128), 0, stream,
                           qs, ks, fs, bs, A_log, dt_bias,
                           s.Q_norm, s.K_norm, s.G_cum, s.Beta, s.Q_exp, s.K_end, s.G_end,
                           sub_T, H_loc, lower_bound);
        if (prof_kda && t0 == 0) (void) hipEventRecord(pe[1], stream);

        hipLaunchKernelGGL(k_kda_wy_stage1b_am, dim3((uint32_t) n_chunks, (uint32_t) H_loc, 16), dim3(32, 4), 0, stream,
                           s.Q_norm, s.K_norm, s.G_cum, s.Beta, s.A_inv, s.M_mat, sub_T, H_loc);
        if (prof_kda && t0 == 0) (void) hipEventRecord(pe[2], stream);

        hipLaunchKernelGGL(k_kda_wy_stage1c_inv_wu, dim3((uint32_t) n_chunks, (uint32_t) H_loc), dim3(128), 0, stream,
                           vs, s.K_norm, s.G_cum, s.Beta, s.A_inv, s.W_buf, s.U_buf, sub_T, H_loc);
        if (prof_kda && t0 == 0) (void) hipEventRecord(pe[3], stream);

        static const bool no_kda_wmma = (std::getenv("ROCMFPX_LING33_NO_KDA_WMMA") &&
                                         std::atoi(std::getenv("ROCMFPX_LING33_NO_KDA_WMMA")) != 0);
        if (!no_kda_wmma && l33_cur_device_is_gfx11()) {
            hipLaunchKernelGGL(k_kda_wy_stage2_scan_wmma_gfx11, dim3((uint32_t) H_loc, 2), dim3(32, 4), 0, stream,
                               s.W_buf, s.U_buf, s.Q_exp, s.K_end, s.G_end, s.M_mat,
                               state, os, sub_T, H_loc);
        } else {
            hipLaunchKernelGGL(k_kda_wy_stage2_scan, dim3((uint32_t) H_loc, 16), dim3(32, 8), 0, stream,
                               s.W_buf, s.U_buf, s.Q_exp, s.K_end, s.G_end, s.M_mat,
                               state, os, sub_T, H_loc);
        }
        if (prof_kda && t0 == 0) {
            (void) hipEventRecord(pe[4], stream);
            (void) hipEventSynchronize(pe[4]);
            float dt[4];
            for (int i = 0; i < 4; ++i) (void) hipEventElapsedTime(&dt[i], pe[i], pe[i + 1]);
            std::fprintf(stderr, "  [PROF_KDA sub_T=%d H=%d] 1a=%.2fms 1b=%.2fms 1c=%.2fms 2=%.2fms (tot=%.2fms)\n",
                         sub_T, H_loc, dt[0], dt[1], dt[2], dt[3], dt[0] + dt[1] + dt[2] + dt[3]);
            for (int i = 0; i < 5; ++i) (void) hipEventDestroy(pe[i]);
        }
    }
}

void launch_ling33_rmsnorm_gated_sigmoid(const float * o_in, const float * g_in,
                                         const float * norm_w, float * out,
                                         int T, int H_loc, int D, float eps, hipStream_t stream) {
    if (T <= 0 || H_loc <= 0) return;
    hipLaunchKernelGGL(k_ling33_rmsnorm_gated_sigmoid, dim3((uint32_t) (T * H_loc)), dim3(32), 0, stream,
                       o_in, g_in, norm_w, out, T, H_loc, D, eps);
}

void launch_ling33_rope_leading_interleaved(float * x, const float * cos_tbl, const float * sin_tbl,
                                            int T, int n_head, int head_dim, int rope_dim,
                                            int pos_start, hipStream_t stream,
                                            const int32_t * d_pos_start) {
    if (T <= 0 || n_head <= 0) return;
    hipLaunchKernelGGL(k_ling33_rope_leading_interleaved,
                       dim3((uint32_t) (T * n_head)), dim3((uint32_t) (rope_dim / 2)), 0, stream,
                       x, cos_tbl, sin_tbl, T, n_head, head_dim, rope_dim, pos_start, d_pos_start);
}

void launch_ling33_csa_pool4(const float * wk_in, const float * gate_in,
                             const float * ape, const float * ln_w, const float * ln_b,
                             const float * cos_tbl, const float * sin_tbl,
                             float * partial_wk, float * partial_gate,
                             uint16_t * idx_k_cache,
                             int T, int start_pos, float eps,
                             bool commit_state, hipStream_t stream) {
    if (T <= 0) return;
    const int n_blocks = (start_pos + T) / 4 - start_pos / 4;
    const int grid_x = n_blocks + (commit_state ? 1 : 0);
    if (grid_x <= 0) return;
    hipLaunchKernelGGL(k_ling33_csa_pool4, dim3((uint32_t) grid_x), dim3(128), 0, stream,
                       wk_in, gate_in, ape, ln_w, ln_b, cos_tbl, sin_tbl,
                       partial_wk, partial_gate, idx_k_cache, T, start_pos, eps, commit_state);
}

void launch_ling33_csa_pool4_commit(const float * saved_wk, const float * saved_gate,
                                    const float * ape, const float * ln_w, const float * ln_b,
                                    const float * cos_tbl, const float * sin_tbl,
                                    float * partial_wk, float * partial_gate,
                                    uint16_t * idx_k_cache,
                                    int n_acc, int start_pos, float eps, hipStream_t stream) {
    launch_ling33_csa_pool4(saved_wk, saved_gate, ape, ln_w, ln_b, cos_tbl, sin_tbl,
                            partial_wk, partial_gate, idx_k_cache, n_acc, start_pos, eps, true, stream);
}

void launch_ling33_mla_absorb_q(const float * q_raw, const uint16_t * w_kc_bf16,
                                float * q_out, int T, int H_loc, hipStream_t stream) {
    if (T <= 0 || H_loc <= 0) return;
    if (T >= 8) {
        hipLaunchKernelGGL(k_ling33_mla_absorb_q_tiled,
                           dim3((uint32_t) H_loc, 32, (uint32_t) ((T + 7) / 8)), dim3(32, 4), 0, stream,
                           q_raw, w_kc_bf16, q_out, T, H_loc);
    } else {
        hipLaunchKernelGGL(k_ling33_mla_absorb_q,
                           dim3((uint32_t) H_loc, 64, (uint32_t) T), dim3(32, 8), 0, stream,
                           q_raw, w_kc_bf16, q_out, T, H_loc);
    }
}

void launch_ling33_mla_unabsorb_v_gated(const float * ctx, const uint16_t * w_vc_bf16,
                                        const float * g_logits, float * out,
                                        int T, int H_loc, hipStream_t stream) {
    if (T <= 0 || H_loc <= 0) return;
    hipLaunchKernelGGL(k_ling33_mla_unabsorb_v_gated,
                       dim3((uint32_t) H_loc, 8, (uint32_t) ((T + 7) / 8)), dim3(32, 4), 0, stream,
                       ctx, w_vc_bf16, g_logits, out, T, H_loc);
}

void launch_ling33_mla_kv_norm_rope(float * kv_576, const float * kv_a_norm_w,
                                    const float * cos_tbl, const float * sin_tbl,
                                    int T, int pos_start, float eps, hipStream_t stream,
                                    const int32_t * d_pos_start, uint16_t * ring_f16, int swa_window) {
    if (T <= 0) return;
    hipLaunchKernelGGL(k_ling33_mla_kv_norm_rope, dim3((uint32_t) T), dim3(128), 0, stream,
                       kv_576, kv_a_norm_w, cos_tbl, sin_tbl, T, pos_start, eps,
                       d_pos_start, ring_f16, swa_window);
}

void launch_ling33_mla_attn(const float * q_f32, const float * cur_kv_f32,
                            const uint16_t * kv_cache_f16, const int32_t * topk_blocks,
                            float * out_f32, int T, int H_loc,
                            int start_pos, int n_topk_blocks, float softmax_scale,
                            bool is_dspark_draft, int swa_window, int ring_end_pos,
                            float * splitkv_scratch, size_t splitkv_scratch_bytes,
                            hipStream_t stream, const int32_t * d_dyn_pos) {
    if (T <= 0 || H_loc <= 0) return;

    // Native RDNA3/3.5 (gfx1151) 16-head shared-KV FP16 WMMA prefill path (300x faster at 128K!)
    static const bool no_wmma = (std::getenv("ROCMFPX_LING33_NO_MLA_WMMA") &&
                                 std::atoi(std::getenv("ROCMFPX_LING33_NO_MLA_WMMA")) != 0);
    if (!is_dspark_draft && !no_wmma && d_dyn_pos == nullptr && T >= 16 && l33_cur_device_is_gfx11()) {
        hipLaunchKernelGGL(k_ling33_mla_attn_wmma_gfx11,
                           dim3((uint32_t) ((H_loc + 15) / 16), (uint32_t) T), dim3(32, 8), 0, stream,
                           q_f32, cur_kv_f32, kv_cache_f16, topk_blocks, out_f32,
                           T, H_loc, start_pos, n_topk_blocks, softmax_scale);
        return;
    }

    int n_splits = 1;
    const int est_keys = is_dspark_draft
        ? (d_dyn_pos ? (swa_window + T) : (std::min(swa_window, std::max(ring_end_pos + 1, 0)) + T))
        : ((topk_blocks && n_topk_blocks > 0) ? (n_topk_blocks * 4 + 3) : (start_pos + T));
    if (T <= 8 && est_keys >= 256 && splitkv_scratch != nullptr && (d_dyn_pos == nullptr || is_dspark_draft)) {
        int cand = (T == 1) ? 8 : 4;
        const size_t need = (size_t) T * (size_t) H_loc * (size_t) cand * (512u + 2u) * sizeof(float);
        if (need <= splitkv_scratch_bytes) n_splits = cand;
    }

    float * split_o  = (n_splits > 1) ? splitkv_scratch : nullptr;
    float * split_ml = (n_splits > 1) ? (splitkv_scratch + (size_t) T * H_loc * n_splits * 512) : nullptr;

    hipLaunchKernelGGL(k_ling33_mla_attn_split,
                       dim3((uint32_t) T, (uint32_t) H_loc, (uint32_t) n_splits), dim3(128), 0, stream,
                       q_f32, cur_kv_f32, kv_cache_f16, topk_blocks, out_f32, split_o, split_ml,
                       T, H_loc, start_pos, n_topk_blocks, softmax_scale,
                       is_dspark_draft, swa_window, ring_end_pos, n_splits, d_dyn_pos);

    if (n_splits > 1) {
        hipLaunchKernelGGL(k_ling33_mla_split_reduce,
                           dim3((uint32_t) T, (uint32_t) H_loc), dim3(128), 0, stream,
                           split_o, split_ml, out_f32, T, H_loc, n_splits);
    }
}

void launch_ling33_router_grouped_sigmoid(const float * logits, const float * expert_bias,
                                          int32_t * out_ids, float * out_weights,
                                          int T, int n_experts, int top_k,
                                          int n_group, int topk_group, float route_scale,
                                          hipStream_t stream) {
    if (T <= 0 || n_experts <= 0) return;
    hipLaunchKernelGGL(k_ling33_router_grouped_sigmoid, dim3((uint32_t) T), dim3(128), 0, stream,
                       logits, expert_bias, out_ids, out_weights,
                       T, n_experts, top_k, n_group, topk_group, route_scale);
}

void launch_ling33_swiglu_step(const float * gate, const float * up, float * out,
                               int64_t n_elems, float swiglu_limit, hipStream_t stream) {
    if (n_elems <= 0) return;
    hipLaunchKernelGGL(k_ling33_swiglu_step, dim3((uint32_t) ((n_elems + 255) / 256)), dim3(256), 0, stream,
                       gate, up, out, n_elems, swiglu_limit);
}

void launch_ling33_concat3(const float * h0, const float * h1, const float * h2,
                           float * out, int T, int D, hipStream_t stream) {
    const int64_t tot = (int64_t) T * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_ling33_concat3, dim3((uint32_t) ((tot + 255) / 256)), dim3(256), 0, stream,
                       h0, h1, h2, out, T, D);
}

void launch_ling33_dspark_markov_bias_and_conf_ptr(const uint16_t * markov_w1_bf16,
                                                   const uint16_t * markov_w2_bf16,
                                                   const float * conf_w_f32,
                                                   const float * conf_b_f32,
                                                   const float * x_norm_f32,
                                                   const int32_t * prev_tok_dev_ptr,
                                                   float * logits_row,
                                                   float * out_conf_scalar,
                                                   int vocab_size, int D, int markov_rank,
                                                   hipStream_t stream) {
    if (vocab_size <= 0) return;
    const int n_vblks = (vocab_size + 3) / 4;
    hipLaunchKernelGGL(k_ling33_dspark_markov_conf_ptr,
                       dim3((uint32_t) (n_vblks + 1)), dim3(32, 4), 0, stream,
                       markov_w1_bf16, markov_w2_bf16, conf_w_f32, conf_b_f32, x_norm_f32,
                       prev_tok_dev_ptr, logits_row, out_conf_scalar,
                       vocab_size, D, markov_rank, n_vblks);
}

void launch_ling33_add_inplace(float * dst, const float * src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_ling33_add_inplace, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream,
                       dst, src, n);
}

void launch_ling33_f32_linear(const float * X, const float * W, float * Y,
                              int T, int M, int K, hipStream_t stream) {
    if (T <= 0 || M <= 0 || K <= 0) return;
    if (T >= 2 && (K & 3) == 0) {
        hipLaunchKernelGGL(k_ling33_f32_linear_tiled8,
                           dim3((uint32_t) ((M + 3) / 4), (uint32_t) ((T + 7) / 8)), dim3(32, 4), 0, stream,
                           X, W, Y, T, M, K);
    } else {
        hipLaunchKernelGGL(k_ling33_f32_linear, dim3((uint32_t) ((M + 3) / 4), (uint32_t) T), dim3(32, 4), 0, stream,
                           X, W, Y, T, M, K);
    }
}

void launch_ling33_embed_bf16(const uint16_t * embd_bf16, const int32_t * tok_ids,
                              float * out_f32, int T, int D, hipStream_t stream) {
    const int64_t tot = (int64_t) T * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_ling33_embed_bf16, dim3((uint32_t) ((tot + 255) / 256)), dim3(256), 0, stream,
                       embd_bf16, tok_ids, out_f32, T, D);
}

// =============================================================================
// 16. Ling-3.3 Native Qwen3-MoE-ViT Vision Encoder Kernels (27L, D=1152, 16x72)
// =============================================================================

__global__ void k_ling33_vis_f32_to_bf16(const float * __restrict__ src,
                                         uint16_t * __restrict__ dst,
                                         int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = l33_f32_to_bf16(src[i]);
}

__global__ __launch_bounds__(256, 2)
void k_ling33_vis_layernorm(const float * __restrict__ x,
                            const float * __restrict__ w,
                            const float * __restrict__ b,
                            float * __restrict__ y_f32,
                            uint16_t * __restrict__ y_bf16,
                            int N, int D, float eps) {
    const int r = (int) blockIdx.x;
    if (r >= N) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const float * xr = x + (int64_t) r * D;

    float s = 0.0f;
    for (int d = tid; d < D; d += 256) s += xr[d];
    s = l33_warp_sum(s);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = l33_warp_sum(t);
        if (lane == 0) sm[0] = t / (float) D;
    }
    __syncthreads();
    const float mean = sm[0];

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xr[d] - mean;
        sq += v * v;
    }
    sq = l33_warp_sum(sq);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = l33_warp_sum(t);
        if (lane == 0) sm[0] = rsqrtf(t / (float) D + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    float * yr = y_f32 ? (y_f32 + (int64_t) r * D) : nullptr;
    uint16_t * yb = y_bf16 ? (y_bf16 + (int64_t) r * D) : nullptr;
    for (int d = tid; d < D; d += 256) {
        const float val = (xr[d] - mean) * inv * w[d] + b[d];
        if (yr) yr[d] = val;
        if (yb) yb[d] = l33_f32_to_bf16(val);
    }
}

__global__ void k_ling33_vis_pos_embed_add(float * __restrict__ x,
                                           const float * __restrict__ pos_embed,
                                           int grid_h, int grid_w, int side, int D) {
    const int p = (int) blockIdx.x;
    const int N_p = grid_h * grid_w;
    if (p >= N_p) return;
    const int gw_m = grid_w / 2;
    const int blk  = p >> 2;
    const int sub  = p & 3;
    const int ih   = (blk / gw_m) * 2 + (sub >> 1);
    const int iw   = (blk % gw_m) * 2 + (sub & 1);

    const float hf = (grid_h > 1) ? ((float) ih * (float) (side - 1) / (float) (grid_h - 1)) : 0.0f;
    const float wf = (grid_w > 1) ? ((float) iw * (float) (side - 1) / (float) (grid_w - 1)) : 0.0f;
    const int h0 = (int) hf;
    const int w0 = (int) wf;
    const int h1 = min(h0 + 1, side - 1);
    const int w1 = min(w0 + 1, side - 1);
    const float dh = hf - (float) h0;
    const float dw = wf - (float) w0;
    const float w11 = dh * dw;
    const float w10 = dh - w11;
    const float w01 = dw - w11;
    const float w00 = 1.0f - dh - w01;

    const float * p00 = pos_embed + (int64_t) (h0 * side + w0) * D;
    const float * p01 = pos_embed + (int64_t) (h0 * side + w1) * D;
    const float * p10 = pos_embed + (int64_t) (h1 * side + w0) * D;
    const float * p11 = pos_embed + (int64_t) (h1 * side + w1) * D;
    float * xr = x + (int64_t) p * D;
    for (int d = (int) threadIdx.x; d < D; d += (int) blockDim.x) {
        xr[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
    }
}

__global__ void k_ling33_vis_rope_split_qkv(const float * __restrict__ qkv,
                                            const float * __restrict__ bias,
                                            float * __restrict__ Q,
                                            float * __restrict__ K,
                                            float * __restrict__ V,
                                            int grid_h, int grid_w, int H, int D) {
    const int p = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int N_p = grid_h * grid_w;
    if (p >= N_p || h >= H) return;
    const int half = D >> 1; // 36
    const int qtr  = half >> 1; // 18
    const int i = (int) threadIdx.x;
    if (i >= half) return;

    const int gw_m = grid_w / 2;
    const int blk  = p >> 2;
    const int sub  = p & 3;
    const int ih   = (blk / gw_m) * 2 + (sub >> 1);
    const int iw   = (blk % gw_m) * 2 + (sub & 1);

    const int dim_tot = H * D; // 1152
    const int64_t row_off = (int64_t) p * (int64_t) (3 * dim_tot);
    const int c0 = h * D + i;
    const int c1 = c0 + half;

    const float q0 = qkv[row_off + c0] + bias[c0];
    const float q1 = qkv[row_off + c1] + bias[c1];
    const float k0 = qkv[row_off + dim_tot + c0] + bias[dim_tot + c0];
    const float k1 = qkv[row_off + dim_tot + c1] + bias[dim_tot + c1];
    const float v0 = qkv[row_off + 2 * dim_tot + c0] + bias[2 * dim_tot + c0];
    const float v1 = qkv[row_off + 2 * dim_tot + c1] + bias[2 * dim_tot + c1];

    const int fi = (i < qtr) ? i : (i - qtr);
    const float coord = (i < qtr) ? (float) ih : (float) iw;
    const float inv_f = powf(10000.0f, -((float) (2 * fi)) / (float) half);
    const float ang = coord * inv_f;
    float s_v, c_v;
    sincosf(ang, &s_v, &c_v);

    const int64_t out_off = ((int64_t) h * (int64_t) N_p + (int64_t) p) * D;
    Q[out_off + i]        = q0 * c_v - q1 * s_v;
    Q[out_off + i + half] = q1 * c_v + q0 * s_v;
    K[out_off + i]        = k0 * c_v - k1 * s_v;
    K[out_off + i + half] = k1 * c_v + k0 * s_v;
    V[out_off + i]        = v0;
    V[out_off + i + half] = v1;
}

// Tiled Bidirectional FlashAttention for Vision ViT (D <= 96, specialized for D=72, O(N_p) VRAM!)
// Grid: (ceil(N_p / 4), H), Block: (32, 4)
__global__ __launch_bounds__(128, 2)
void k_ling33_vis_flash_attn(const float * __restrict__ Q,
                             const float * __restrict__ K,
                             const float * __restrict__ V,
                             uint16_t * __restrict__ O_bf16,
                             int N_p, int H, int D) {
    const int h    = (int) blockIdx.y;
    const int wid  = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int q_r  = (int) blockIdx.x * 4 + wid;
    const int tid  = wid * 32 + lane;
    if (h >= H) return;

    const float scale = rsqrtf((float) D);
    const float * Qh = Q + (int64_t) h * (int64_t) N_p * D;
    const float * Kh = K + (int64_t) h * (int64_t) N_p * D;
    const float * Vh = V + (int64_t) h * (int64_t) N_p * D;

    float qr0 = 0.0f, qr1 = 0.0f, qr2 = 0.0f;
    if (q_r < N_p) {
        const float * qp = Qh + (int64_t) q_r * D;
        if (lane < D)      qr0 = qp[lane] * scale;
        if (lane + 32 < D) qr1 = qp[lane + 32] * scale;
        if (lane + 64 < D) qr2 = qp[lane + 64] * scale;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    constexpr int BK = 32;
    __shared__ float s_k[BK][76]; // padded to avoid bank conflicts
    __shared__ float s_v[BK][76];

    for (int k0 = 0; k0 < N_p; k0 += BK) {
        const int kc = min(BK, N_p - k0);
        const int total_el = kc * D;
        for (int idx = tid; idx < total_el; idx += 128) {
            const int kr = idx / D;
            const int kd = idx % D;
            s_k[kr][kd] = Kh[(int64_t) (k0 + kr) * D + kd];
            s_v[kr][kd] = Vh[(int64_t) (k0 + kr) * D + kd];
        }
        __syncthreads();

        if (q_r < N_p) {
            for (int kr = 0; kr < kc; ++kr) {
                float dot = 0.0f;
                if (lane < D)      dot = fmaf(qr0, s_k[kr][lane], dot);
                if (lane + 32 < D) dot = fmaf(qr1, s_k[kr][lane + 32], dot);
                if (lane + 64 < D) dot = fmaf(qr2, s_k[kr][lane + 64], dot);
                const float sc = l33_warp_sum(dot);

                const float m_new = fmaxf(m_i, sc);
                const float a = expf(m_i - m_new);
                const float b = expf(sc - m_new);
                l_i = l_i * a + b;
                if (lane < D)      o0 = o0 * a + b * s_v[kr][lane];
                if (lane + 32 < D) o1 = o1 * a + b * s_v[kr][lane + 32];
                if (lane + 64 < D) o2 = o2 * a + b * s_v[kr][lane + 64];
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_r < N_p) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t * op = O_bf16 + (int64_t) q_r * (int64_t) (H * D) + (int64_t) h * D;
        if (lane < D)      op[lane]      = l33_f32_to_bf16(o0 * inv_l);
        if (lane + 32 < D) op[lane + 32] = l33_f32_to_bf16(o1 * inv_l);
        if (lane + 64 < D) op[lane + 64] = l33_f32_to_bf16(o2 * inv_l);
    }
}

__global__ void k_ling33_vis_bias_gelu_bf16(const float * __restrict__ x,
                                            const float * __restrict__ bias,
                                            uint16_t * __restrict__ out_bf16,
                                            int N, int D, int use_tanh) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) N * D;
    if (idx >= tot) return;
    const int c = (int) (idx % D);
    const float v = x[idx] + bias[c];
    float g;
    if (use_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        g = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    out_bf16[idx] = l33_f32_to_bf16(g);
}

__global__ void k_ling33_vis_bias_add(float * __restrict__ dst,
                                      const float * __restrict__ sub,
                                      const float * __restrict__ bias,
                                      uint16_t * __restrict__ opt_bf16,
                                      int N, int D, int add_sub) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) N * D;
    if (idx >= tot) return;
    const int c = (int) (idx % D);
    const float val = (add_sub ? (dst[idx] + sub[idx]) : dst[idx]) + (bias ? bias[c] : 0.0f);
    dst[idx] = val;
    if (opt_bf16) opt_bf16[idx] = l33_f32_to_bf16(val);
}

__global__ void k_ling33_scatter_vis_embeds_bf16(float * __restrict__ d_h,
                                                 const uint16_t * __restrict__ d_vis_bf16,
                                                 const int32_t * __restrict__ d_tok_slots,
                                                 int cur_T, int D) {
    const int t = (int) blockIdx.x;
    if (t >= cur_T) return;
    const int slot = d_tok_slots[t];
    if (slot < 0) return;
    const uint16_t * src = d_vis_bf16 + (int64_t) slot * D;
    float * dst = d_h + (int64_t) t * D;
    for (int d = (int) threadIdx.x; d < D; d += (int) blockDim.x) {
        dst[d] = l33_bf16_to_f32(src[d]);
    }
}

void launch_ling33_vis_f32_to_bf16(const float * src_f32, uint16_t * dst_bf16, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_f32_to_bf16, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, stream,
                       src_f32, dst_bf16, n);
}

void launch_ling33_vis_layernorm(const float * x, const float * w, const float * b,
                                 float * y_f32, uint16_t * y_bf16,
                                 int N, int D, float eps, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_layernorm, dim3((uint32_t) N), dim3(256), 0, stream,
                       x, w, b, y_f32, y_bf16, N, D, eps);
}

void launch_ling33_vis_pos_embed_add(float * x, const float * pos_embed,
                                     int grid_h, int grid_w, int side, int D, hipStream_t stream) {
    const int N_p = grid_h * grid_w;
    if (N_p <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_pos_embed_add, dim3((uint32_t) N_p), dim3(256), 0, stream,
                       x, pos_embed, grid_h, grid_w, side, D);
}

void launch_ling33_vis_rope_split_qkv(const float * qkv_f32, const float * qkv_bias,
                                      float * Q_hnd, float * K_hnd, float * V_hnd,
                                      int grid_h, int grid_w, int H, int D, hipStream_t stream) {
    const int N_p = grid_h * grid_w;
    if (N_p <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_rope_split_qkv, dim3((uint32_t) N_p, (uint32_t) H), dim3((uint32_t) (D / 2)), 0, stream,
                       qkv_f32, qkv_bias, Q_hnd, K_hnd, V_hnd, grid_h, grid_w, H, D);
}

void launch_ling33_vis_flash_attn(const float * Q_hnd, const float * K_hnd, const float * V_hnd,
                                  uint16_t * O_nd_bf16, int N_p, int H, int D, hipStream_t stream) {
    if (N_p <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_flash_attn, dim3((uint32_t) ((N_p + 3) / 4), (uint32_t) H), dim3(32, 4), 0, stream,
                       Q_hnd, K_hnd, V_hnd, O_nd_bf16, N_p, H, D);
}

void launch_ling33_vis_bias_gelu_bf16(const float * x_f32, const float * bias, uint16_t * out_bf16,
                                      int N, int D, bool use_tanh_approx, hipStream_t stream) {
    const int64_t tot = (int64_t) N * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_bias_gelu_bf16, dim3((uint32_t) ((tot + 255) / 256)), dim3(256), 0, stream,
                       x_f32, bias, out_bf16, N, D, use_tanh_approx ? 1 : 0);
}

void launch_ling33_vis_bias_add(float * dst_f32, const float * sub_f32, const float * bias,
                                uint16_t * opt_dst_bf16, int N, int D, bool add_sub, hipStream_t stream) {
    const int64_t tot = (int64_t) N * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_ling33_vis_bias_add, dim3((uint32_t) ((tot + 255) / 256)), dim3(256), 0, stream,
                       dst_f32, sub_f32, bias, opt_dst_bf16, N, D, add_sub ? 1 : 0);
}

void launch_ling33_scatter_vis_embeds_bf16(float * d_h_f32, const uint16_t * d_vis_bf16,
                                           const int32_t * d_tok_slots, int cur_T, int D, hipStream_t stream) {
    if (cur_T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ling33_scatter_vis_embeds_bf16, dim3((uint32_t) cur_T), dim3(256), 0, stream,
                       d_h_f32, d_vis_bf16, d_tok_slots, cur_T, D);
}

} // namespace rocmfpx
