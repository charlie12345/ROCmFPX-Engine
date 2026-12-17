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

// In-place exact FP32 Sinkhorn-20 epilogue over 24 pre-projected mix values (< 1.5 us!).
__global__ void k_ds41_hc_sinkhorn_only(const float * __restrict__ hc_scale,
                                        const float * __restrict__ hc_base,
                                        float * __restrict__ out_pre,
                                        float * __restrict__ out_post,
                                        float * __restrict__ out_comb,
                                        int T, int hc,
                                        int sinkhorn_iters,
                                        float hc_eps) {
    const int t = (int) blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    __shared__ float s_c[4][4];
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    float * pre  = out_pre  + (int64_t) t * hc;
    float * post = out_post + (int64_t) t * hc;
    float * comb = out_comb + (int64_t) t * hc * hc;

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
        for (int k = 0; k < hc; ++k) {
            s_c[j][k] = s_c[j][k] * inv_r + hc_eps;
        }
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
        for (int k = 0; k < hc; ++k) {
            comb[j * hc + k] = s_c[j][k];
        }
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

    float p0 = p[0], p1 = (hc > 1) ? p[1] : 0.0f, p2 = (hc > 2) ? p[2] : 0.0f, p3 = (hc > 3) ? p[3] : 0.0f;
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
    __shared__ float s_w[8];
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
                                       int T, int D, int hc, float eps) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    if (c >= hc || t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & (WAVE - 1);
    const int wid  = tid / WAVE;

    float * h = h_hc + ((int64_t) t * hc + c) * D;
    const float * key = kv_out + ((int64_t) t * (hc + 1) + c) * D;
    const float * val = kv_out + ((int64_t) t * (hc + 1) + hc) * D;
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
                                        int pos_start, int pos_stride, bool inverse) {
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

    // 1. Exact causal early-exit (when ratio > 0): keys c >= (start_pos + t + 1) / ratio are strictly future!
    if (ratio > 0) {
        const int comp_len_t = (start_pos + t + 1) / ratio;
        if (c_base >= comp_len_t) {
            if (tid < valid_k) out_row[tid] = 0.0f;
            return;
        }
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
    const bool do0 = (lane < valid_k) && (!cm_row || cm_row[(c_base + lane) / cbs] != 0);
    const bool do1 = ((lane + 32) < valid_k) && (!cm_row || cm_row[(c_base + lane + 32) / cbs] != 0);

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
    auto pos_key = [&](int c) -> uint32_t {
        if (c >= comp_len_t) return K_NINF;
        if (cm_row) {
            const int b = cbs_pow2 ? (c >> cbs_shift) : (c / cbs);
            if (cm_row[b] == 0) return K_NINF;
        }
        return float_to_ordered_u32(sc_row[c]);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_idx[512];
    __shared__ uint32_t s_cnt;

    const uint32_t pivot = dev_radix_select_kth(compress_len, out_k, pos_key, s_hist);
    if (tid == 0) s_cnt = 0u;
    for (int i = tid; i < 512; i += 256) s_idx[i] = 0x7FFFFFFF;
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

// Grid: ((n_head_loc + 7) / 8, T), Block: (256) = 8 warps (1 warp per head!).
// Each lane l in [0..31] holds 8 adjacent pairs: j=0..7 -> d0 = (j*32 + l)*2, d1 = d0 + 1.
// Notice j=7 is EXACTLY dims [448..511] (the 64 RoPE dims, pair l = 0..31)!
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
                                       bool is_dspark_draft, int ring_end_pos) {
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
    __shared__ float s_kv[512];

    auto attend_s_kv = [&]() {
        if (!valid_h) return;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            dot += q0[j] * s_kv[d0] + q1[j] * s_kv[d0 + 1];
        }
        dot = warp_sum(dot) * softmax_scale;
        const float new_max = fmaxf(m_max, dot);
        const float scale_old = expf(m_max - new_max);
        const float p = expf(dot - new_max);
        l_sum = l_sum * scale_old + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = (j * 32 + lane) * 2;
            o0[j] = o0[j] * scale_old + p * s_kv[d0];
            o1[j] = o1[j] * scale_old + p * s_kv[d0 + 1];
        }
        m_max = new_max;
    };

    if (!is_dspark_draft) {
        // (a) Causal sliding window [win_beg .. q_pos]
        const int q_pos   = start_pos + t;
        const int win_beg = max(0, q_pos - window_size + 1);
        for (int p = win_beg; p <= q_pos; ++p) {
            if (p < start_pos) {
                const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512;
                s_kv[tid]       = f16_to_f32(src[tid]);
                s_kv[tid + 256] = f16_to_f32(src[tid + 256]);
            } else {
                const float * src = cur_kv_f32 + (int64_t) (p - start_pos) * 512;
                s_kv[tid]       = src[tid];
                s_kv[tid + 256] = src[tid + 256];
            }
            __syncthreads();
            attend_s_kv();
            __syncthreads();
        }
        // (b) Sparse compressed KV positions from topk_idxs[t, 0..n_topk-1]
        if (n_topk > 0 && compress_kv_f16 && topk_idxs) {
            const int32_t * row_idx = topk_idxs + (int64_t) t * n_topk;
            for (int i = 0; i < n_topk; ++i) {
                const int32_t cidx = row_idx[i];
                if (cidx < 0) continue;
                const uint16_t * src = compress_kv_f16 + (int64_t) cidx * 512;
                s_kv[tid]       = f16_to_f32(src[tid]);
                s_kv[tid + 256] = f16_to_f32(src[tid + 256]);
                __syncthreads();
                attend_s_kv();
                __syncthreads();
            }
        }
    } else {
        // DSpark bidirectional draft attention: all valid window_ring slots [win_beg..ring_end_pos] + all T draft slots
        const int win_beg = max(0, ring_end_pos - window_size + 1);
        for (int p = win_beg; p <= ring_end_pos; ++p) {
            const uint16_t * src = window_ring_f16 + (int64_t) (p % window_size) * 512;
            s_kv[tid]       = f16_to_f32(src[tid]);
            s_kv[tid + 256] = f16_to_f32(src[tid + 256]);
            __syncthreads();
            attend_s_kv();
            __syncthreads();
        }
        for (int s = 0; s < T; ++s) {
            const float * src = cur_kv_f32 + (int64_t) s * 512;
            s_kv[tid]       = src[tid];
            s_kv[tid + 256] = src[tid + 256];
            __syncthreads();
            attend_s_kv();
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

        float * oh = out_f32 + ((int64_t) t * n_head_loc + h) * 512;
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
__launch_bounds__(128, 2)
// Wave 11J: Single-Pass-KV (BKV=16) 32-Head Split-D-QK RDNA4 FP16-WMMA Sparse+SWA Latent Attention!
// Grid: ((n_head_loc + 31) / 32, T), Block: (32, 4) -> 2 head-groups (32 heads/blk) x 2 D-warps (256 dims/warp).
// Loads EVERY KV row ONCE from VRAM into BOTH s_k.K[16][512] AND s_v_t[512][24] simultaneously ->
// ELIMINATES Step-D global KV reload (2.0x less KV VRAM traffic!), splits QK across 2 D-warps (2x fewer Q reads),
// uses pre-converted cur_kv_f16, only 3 barriers/tile, 40 KB LDS, 0 B spills!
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
                                            float softmax_scale) {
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
    const int warp = (int) threadIdx.y; // 0..3
    const int tid  = warp * 32 + lane;  // 0..127
    const int r    = lane & 15;         // 0..15 (head within 16-head group)
    const int h    = lane >> 4;         // 0 or 1
    const int w_h  = warp >> 1;         // 0 or 1 (2 head-groups = 32 heads/blk)
    const int w_d  = warp & 1;          // 0 (dims 0..255) or 1 (dims 256..511)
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
    const int d_base = w_d * 256;

    ds41_f32x8 o_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt] = z8;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = softmax_scale * LOG2E;

    __shared__ union {
        uint16_t K[16][512];        // 16,384 B (XOR swizzled by (kv & 7) * 8)
        float    red[2][2][16][17]; //  4,352 B (2 head-groups x 2 D-warps partial score sum)
    } s_k;
    __shared__ uint16_t s_v_t[512][24]; // 24,576 B (16-B aligned, low bank conflicts, ZERO Step-D reload!)
    __shared__ uint32_t s_valid_mask;
    __shared__ int32_t  s_cidx[16];

    const int c8     = (tid & 63) * 8; // 0, 8, ..., 504 (64 threads cover full 512-dim row)
    const int r_pair = (tid >> 6) * 2; // 0 or 2
    const int sw_r   = (r & 7) * 8;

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
            const int32_t cidx = s_cidx[rr];
            if (cidx >= 0) {
                const uint16_t * src = compress_kv_f16 + (int64_t) cidx * 512 + c8;
                return *((const uint4 *) src);
            }
        }
        return z4;
    };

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

        // Step A: SINGLE-PASS coalesced 128-bit FP16 load of 16 KV rows -> BOTH s_k.K AND s_v_t simultaneously!
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rr = it * 4 + r_pair;
            const uint4 ha = ((vmask >> (rr + 0)) & 1u) ? load_kv8(base, rr + 0) : z4;
            const uint4 hb = ((vmask >> (rr + 1)) & 1u) ? load_kv8(base, rr + 1) : z4;
            *((uint4 *) (&s_k.K[rr + 0][c8 ^ (((rr + 0) & 7) * 8)])) = ha;
            *((uint4 *) (&s_k.K[rr + 1][c8 ^ (((rr + 1) & 7) * 8)])) = hb;
            *((uint32_t *) (&s_v_t[c8 + 0][rr])) = __builtin_amdgcn_perm(hb.x, ha.x, 0x05040100u);
            *((uint32_t *) (&s_v_t[c8 + 1][rr])) = __builtin_amdgcn_perm(hb.x, ha.x, 0x07060302u);
            *((uint32_t *) (&s_v_t[c8 + 2][rr])) = __builtin_amdgcn_perm(hb.y, ha.y, 0x05040100u);
            *((uint32_t *) (&s_v_t[c8 + 3][rr])) = __builtin_amdgcn_perm(hb.y, ha.y, 0x07060302u);
            *((uint32_t *) (&s_v_t[c8 + 4][rr])) = __builtin_amdgcn_perm(hb.z, ha.z, 0x05040100u);
            *((uint32_t *) (&s_v_t[c8 + 5][rr])) = __builtin_amdgcn_perm(hb.z, ha.z, 0x07060302u);
            *((uint32_t *) (&s_v_t[c8 + 6][rr])) = __builtin_amdgcn_perm(hb.w, ha.w, 0x05040100u);
            *((uint32_t *) (&s_v_t[c8 + 7][rr])) = __builtin_amdgcn_perm(hb.w, ha.w, 0x07060302u);
        }
        __syncthreads();

        // Step B: Split-D QK (w_d=0: dims 0..255, w_d=1: dims 256..511 -> ONLY 16 WMMAs/warp!)
        ds41_f32x8 s0 = z8;
#pragma nounroll
        for (int kt = 0; kt < 16; ++kt) {
            const int d_off = d_base + kt * 16 + h * 8;
            ds41_f16x8 q_f;
            if (valid_h) {
                const float4 * qp4 = (const float4 *) (q_row + d_off);
                const float4 qa = qp4[0], qb = qp4[1];
                const uint4 qh = make_uint4(
                    f32x2_to_f16x2(qa.x, qa.y), f32x2_to_f16x2(qa.z, qa.w),
                    f32x2_to_f16x2(qb.x, qb.y), f32x2_to_f16x2(qb.z, qb.w));
                q_f = __builtin_bit_cast(ds41_f16x8, qh);
            } else {
                q_f = __builtin_bit_cast(ds41_f16x8, z4);
            }
            const int d_sw = d_off ^ sw_r;
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_k.K[r][d_sw]))), q_f, s0);
        }
        __syncthreads();

        // Step B2: Exact 2-D-warp partial sum in reused s_k.red[2][2][16][17]
        const int kl0 = h * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_k.red[w_h][w_d][r][kl0 + i] = s0[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum0 = s_k.red[w_h][0][r][kl0 + i] + s_k.red[w_h][1][r][kl0 + i];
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
            for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
        }

        // Step E: O^T += V^T @ P0^T directly from pre-loaded s_v_t (ZERO global KV reload, 16 FP16 WMMAs/warp!)
        const int k_base = h * 8;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = d_base + dt * 16 + r;
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(ds41_f16x8, *((const uint4 *) (&s_v_t[d][k_base]))), P0, o_acc[dt]);
            if ((dt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // Step F: Exact attn_sink normalization + FUSED inverse interleaved RoPE on dims [448..511] (w_d == 1, dt >= 12)!
    if (valid_h) {
        const float sink_log2 = attn_sink[head] * LOG2E;
        const float denom = l_sum + ((m_max > -1e29f) ? exp2f(sink_log2 - m_max) : 1.0f);
        const float inv_l = (denom > 0.0f && m_max > -1e29f) ? (1.0f / denom) : 0.0f;
        float * o_row = out_f32 + ((int64_t) t * n_head_loc + head) * 512;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = d_base + dt * 16 + h * 8;
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = o_acc[dt][i] * inv_l;
            if (w_d == 1 && dt >= 12) {
                const int rp_base = (dt - 12) * 8 + h * 4;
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

    if (tid == 0) {
        int32_t best_id[16];
        float   best_w[16];
        float   wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int bi = 0;
            float bv = -1e30f;
            for (int e = 0; e < n_experts; ++e) {
                if (s_sel[e] > bv) { bv = s_sel[e]; bi = e; }
            }
            s_sel[bi] = -1e30f;
            best_id[k] = bi;
            best_w[k]  = s_sc[bi];
            wsum += s_sc[bi];
        }
        const float inv = (topk > 1) ? (route_scale / (wsum + 1e-20f)) : route_scale;
        int32_t * oid = out_ids     + (int64_t) t * topk;
        float *   ow  = out_weights + (int64_t) t * topk;
        for (int k = 0; k < topk; ++k) {
            oid[k] = best_id[k];
            ow[k]  = best_w[k] * inv;
        }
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
    for (int r = lane; r < markov_rank; r += WAVE) {
        acc += bf16_to_f32(w2[r]) * s_emb[r];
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
    for (int r = lane; r < markov_rank; r += WAVE) {
        acc += bf16_to_f32(w2[r]) * s_emb[r];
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
    hipLaunchKernelGGL(k_ds41_hc_post, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       sub_out, h_res, post, comb, h_out, T, D, hc);
}

void launch_ds41_hc_mean_capture(const float * h_in, float * d_feats,
                                 int T, int D, int hc, int n_slots, int slot_idx, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_hc_mean_capture, dim3((uint32_t) ((D + 255) / 256), (uint32_t) T), dim3(256), 0, stream,
                       h_in, d_feats, T, D, hc, n_slots, slot_idx);
}

void launch_ds41_engram_gate_add(float * h_hc, const float * kv_out, const float * gate_w,
                                 int T, int D, int hc, float eps, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_ds41_engram_gate_add, dim3((uint32_t) hc, (uint32_t) T), dim3(256), 0, stream,
                       h_hc, kv_out, gate_w, T, D, hc, eps);
}

void launch_ds41_rope_interleaved(float * x, const float * cos_tbl, const float * sin_tbl,
                                  int T, int n_head, int head_dim, int rope_dim,
                                  int pos_start, int pos_stride, bool inverse, hipStream_t stream) {
    const int total = T * n_head * (rope_dim >> 1);
    if (total <= 0) return;
    hipLaunchKernelGGL(k_ds41_rope_interleaved, dim3((uint32_t) ((total + 255) / 256)), dim3(256), 0, stream,
                       x, cos_tbl, sin_tbl, T, n_head, head_dim, rope_dim, pos_start, pos_stride, inverse);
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
                                 const uint16_t * cur_kv_f16) {
    if (T <= 0 || n_head_loc <= 0 || head_dim != 512 || rope_dim != 64) return;
    static const int wmma_min_T = []() {
        if (const char * e = std::getenv("ROCMFPX_DS41_ATTN_WMMA_MIN_T")) return std::atoi(e);
        return 16; // Exact FP32 for T < 16 decode/tests; 4-D-warp Resident-Q FP16 WMMA for prefill T >= 16!
    }();
    if (!is_dspark_draft && T >= wmma_min_T && wmma_min_T > 0 && ds41_cur_device_is_gfx12()) {
        hipLaunchKernelGGL(k_ds41_sparse_swa_attn_wmma,
                           dim3((uint32_t) ((n_head_loc + 31) / 32), (uint32_t) T), dim3(32, 4), 0, stream,
                           q_f32, cur_kv_f32, cur_kv_f16, window_ring_f16, compress_kv_f16, topk_idxs,
                           attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                           window_size, n_topk, softmax_scale);
        return;
    }
    hipLaunchKernelGGL(k_ds41_sparse_swa_attn,
                       dim3((uint32_t) ((n_head_loc + 7) / 8), (uint32_t) T), dim3(256), 0, stream,
                       q_f32, cur_kv_f32, window_ring_f16, compress_kv_f16, topk_idxs,
                       attn_sink, cos_tbl, sin_tbl, out_f32, T, n_head_loc, start_pos,
                       window_size, n_topk, softmax_scale, is_dspark_draft, ring_end_pos);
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

// Wave 11E: Active-Expert Deduplicated Tile-16 Preswizzled ROCmTrellis Gate+Up -> SwiGLU -> Q8_0!
// Decodes gate & up weights ONCE per unique expert across up to 4 tokens per pass (loops if cnt > 4),
// loads each token's xq ONCE and reuses it for BOTH gate and up, and skips all nullptr slots!
template <uint32_t KB, int C_MAX>
__device__ __forceinline__ void ds41_trellis_gate_up_dot128_multi(const uint32_t * __restrict__ bg,
                                                                  const uint32_t * __restrict__ bu,
                                                                  const int32_t * __restrict__ in_qs,
                                                                  const float * __restrict__ in_d,
                                                                  const int * __restrict__ s_toks,
                                                                  int nb32, int bk, int half, int c_cnt,
                                                                  float dg, float du,
                                                                  float & ag0, float & au0,
                                                                  float & ag1, float & au1) {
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

    float bg0 = 0.0f, bu0 = 0.0f, bg1 = 0.0f, bu1 = 0.0f;

#pragma nounroll
    for (int sb = 0; sb < 4; ++sb) {
        int ig0 = 0, iu0 = 0, ig1 = 0, iu1 = 0;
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
        }
        const float d0 = xd0[sb]; bg0 += (float) ig0 * d0; bu0 += (float) iu0 * d0;
        if constexpr (C_MAX > 1) {
            if (c_cnt > 1) { const float d1 = xd1[sb]; bg1 += (float) ig1 * d1; bu1 += (float) iu1 * d1; }
        }
    }
    ag0 += dg * bg0; au0 += du * bu0;
    if constexpr (C_MAX > 1) {
        if (c_cnt > 1) { ag1 += dg * bg1; au1 += du * bu1; }
    }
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

    __shared__ float smem_g[2][4][32];
    __shared__ float smem_u[2][4][32];
    __shared__ float s_act[2][32];
    __shared__ int   s_toks[2];
    __shared__ int   s_ents[2];

    for (int c0 = 0; c0 < cnt; c0 += 2) {
        const int c_cnt = min(2, cnt - c0);
        if (warp == 0 && lane < 2) {
            s_toks[lane] = (lane < c_cnt) ? desc.toks[c0 + lane] : 0;
            s_ents[lane] = (lane < c_cnt) ? desc.entries[c0 + lane] : 0;
        }
        __syncthreads();

#pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tile = grp32 * 2 + pass;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int bk = warp; bk < nb; bk += 4) {
                const size_t off = ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
                const uint32_t * bg = wg + off;
                const uint32_t * bu = wu + off;
                const float dg = f16_to_f32((uint16_t) (bg[0] & 0xFFFFu));
                const float du = f16_to_f32((uint16_t) (bu[0] & 0xFFFFu));
                ds41_trellis_gate_up_dot128_multi<KB, 2>(bg, bu, in_qs, in_d, s_toks, nb32, bk, half, c_cnt, dg, du, ag0, au0, ag1, au1);
            }
            smem_g[0][warp][lane] = ag0; smem_u[0][warp][lane] = au0;
            if (c_cnt > 1) { smem_g[1][warp][lane] = ag1; smem_u[1][warp][lane] = au1; }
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
                                                               float & as0, float & as1) {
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

    float b0 = 0.0f, b1 = 0.0f;

#pragma nounroll
    for (int sb = 0; sb < 4; ++sb) {
        int i0 = 0, i1 = 0;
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
            if constexpr (C_MAX > 1) {
                if (c_cnt > 1) i1 = ds41_sdot4(wd4, xq1[off_q], i1);
            }
        }
        b0 += (float) i0 * xd0[sb];
        if constexpr (C_MAX > 1) {
            if (c_cnt > 1) b1 += (float) i1 * xd1[sb];
        }
    }
    as0 += d * b0;
    if constexpr (C_MAX > 1) {
        if (c_cnt > 1) as1 += d * b1;
    }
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
                for (int c0 = 0; c0 < n_loc; c0 += 2) {
                    const int c_cnt = min(2, n_loc - c0);
                    float as0 = 0.0f, as1 = 0.0f;
                    for (int bk = warp; bk < nb; bk += 4) {
                        const uint32_t * bd = wd + ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
                        const float d = f16_to_f32((uint16_t) (bd[0] & 0xFFFFu));
                        ds41_trellis_down_dot128_multi<KB, 2>(bd, h_qs, h_d, s_loc_ents, c0, nb32, bk, half, c_cnt, d, as0, as1);
                    }
                    s_ytok[warp][s_loc_toks[c0 + 0]][lane] += as0 * topk_weights[s_loc_ents[c0 + 0]];
                    if (c_cnt > 1) s_ytok[warp][s_loc_toks[c0 + 1]][lane] += as1 * topk_weights[s_loc_ents[c0 + 1]];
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

    for (int c0 = 0; c0 < cnt; c0 += 2) {
        const int c_cnt = min(2, cnt - c0);
        float as0 = 0.0f, as1 = 0.0f;
        for (int bk = warp; bk < nb; bk += 4) {
            const uint32_t * bd = wd + ((size_t) tile * (size_t) nb + (size_t) bk) * NW * 16u + (size_t) r;
            const float d = f16_to_f32((uint16_t) (bd[0] & 0xFFFFu));
            ds41_trellis_down_dot128_multi<KB, 2>(bd, h_qs, h_d, s_ents, c0, nb32, bk, half, c_cnt, d, as0, as1);
        }
        s_ytok[warp][s_toks[c0 + 0]][lane] += as0 * topk_weights[s_ents[c0 + 0]];
        if (c_cnt > 1) s_ytok[warp][s_toks[c0 + 1]][lane] += as1 * topk_weights[s_ents[c0 + 1]];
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

    // Parallel-U down_exps into kctx.bf16_weight_buf (72 MiB unused during T<=16 decode) on wide bursts (n_uniq >= 10)!
    const size_t par_f32_elems = (size_t) n_uniq * (size_t) n_tokens * (size_t) d_model;
    const size_t staging_f32_cap = kctx.bf16_weight_elems / 2; // bf16_weight_buf holds BF16 (2 B/elem)
    if (n_uniq >= 10 && n_tokens <= 16 && kctx.bf16_weight_buf != nullptr && par_f32_elems <= staging_f32_cap) {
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

} // namespace rocmfpx
