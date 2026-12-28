// Fast OpenMP C++20 Quantizer Helper for Ling-3.3-flash -> ROCmFPX (AMD_TILE16_SWIZ)
// Produces bit-exact GGML MXFP4 (17B/32, MSE-optimal E8M0), Q8_0 (34B/32), and
// Q4_16_UNIQ (18B/32, dual per-16 UE4M3 via external Apache-2.0 libuniq_quant.so plugin)
// pre-swizzled identically to MemoryManager::preswizzle_tile16() in src/memory.cpp.
//
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC -Iinclude scripts/ling33_quant_helper.cpp -ldl -o build/libling33_quant.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <omp.h>
#include <vector>

#include "rocmfpx/uniq_plugin.h"

namespace {

// Exact GGML_KVALUES_MXFP4_INIT (doubled E2M1 integer grid: {-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12})
static constexpr int8_t k_mxfp4_val[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Midpoints between positive magnitudes {0, 1, 2, 3, 4, 6, 8, 12}:
// {0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0}
static inline uint8_t encode_mxfp4_nibble(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t mag;
    if (a < 3.5f) {
        if (a < 1.5f)      mag = (a < 0.5f) ? 0u : 1u;
        else               mag = (a < 2.5f) ? 2u : 3u;
    } else {
        if (a < 7.0f)      mag = (a < 5.0f) ? 4u : 5u;
        else               mag = (a < 10.0f) ? 6u : 7u;
    }
    return (mag == 0u) ? 0u : (uint8_t) (sign | mag);
}

static inline float e8m0_half_to_f32(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Convert IEEE FP32 -> IEEE FP16 (round-to-nearest-even)
static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mag  = x & 0x7FFFFFFFu;
    if (mag >= 0x47800000u) {
        if (mag > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
        return (uint16_t) (sign | 0x7BFFu);
    }
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return (uint16_t) sign;
        const int exp = (int) (mag >> 23);
        const uint32_t mant = (mag & 0x7FFFFFu) | 0x800000u;
        const int shift = 126 - exp;
        const uint32_t half = (shift > 0 && shift < 25) ? (1u << (shift - 1)) : 0u;
        const uint32_t m = (mant + half + ((mant >> shift) & 1u) - 1u) >> shift;
        return (uint16_t) (sign | m);
    }
    const uint32_t e = ((mag >> 23) - 112u) << 10;
    const uint32_t m = mag & 0x7FFFFFu;
    const uint32_t round_bit = 0x1000u;
    const uint32_t rounded = (m + round_bit - 1u + ((m >> 13) & 1u)) >> 13;
    return (uint16_t) (sign | (e + rounded));
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = (float) mant * (1.0f / 16777216.0f);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// IEEE FP8-E4M3FN lookup table (256 entries, exact!)
static float g_fp8_e4m3_lut[256];
static bool  g_fp8_lut_init = false;

static void init_fp8_lut() {
    if (g_fp8_lut_init) return;
    for (int i = 0; i < 256; ++i) {
        const int sign = (i >> 7) & 1;
        const int exp  = (i >> 3) & 0xF;
        const int mant = i & 0x7;
        float val;
        if (exp == 0xF && mant == 0x7) {
            val = 0.0f; // NaN -> safe 0
        } else if (exp == 0) {
            val = std::ldexp((float) mant / 8.0f, -6);
        } else {
            val = std::ldexp(1.0f + (float) mant / 8.0f, exp - 7);
        }
        g_fp8_e4m3_lut[i] = sign ? -val : val;
    }
    g_fp8_lut_init = true;
}

// Quantize one 32-element FP32 block to MSE-optimal GGML MXFP4 (1B E8M0 + 16B split-half qs).
// Evaluates candidate E8M0 exponents {e_ceil, e_ceil - 1, e_ceil + 1} to pick strictly minimum MSE!
static inline void quant_block_mxfp4_mse(const float * __restrict__ x,
                                         uint8_t & out_e,
                                         uint8_t * __restrict__ out_qs,
                                         double & sum_sig2,
                                         double & sum_err2) {
    float amax = 0.0f;
    double sig2 = 0.0;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        const float av = std::fabs(v);
        if (av > amax) amax = av;
        sig2 += (double) v * (double) v;
    }
    sum_sig2 += sig2;

    if (amax < 1e-30f) {
        out_e = 0u;
        std::memset(out_qs, 0, 16);
        return;
    }

    // Target scale d = amax / 12.0; e8m0_half_to_f32(e) = 2^(e - 128) for e >= 2.
    // So e_base = ceil(log2(amax / 12.0)) + 128.
    int exp_f = 0;
    const float mant = std::frexp(amax / 12.0f, &exp_f); // amax/12 = mant * 2^exp_f, mant in [0.5, 1)
    // 2^(exp_f - 1) <= amax/12 < 2^exp_f, so e_ceil = exp_f + 128
    const int e_ceil = std::clamp(exp_f + 128 + (mant == 0.5f ? -1 : 0), 2, 254);

    // Search {e_ceil - 1, e_ceil, e_ceil + 1} for strictly lowest squared error
    int best_e = e_ceil;
    double best_err = 1e300;
    uint8_t best_q[32];

    const int cand_lo = std::max(2, e_ceil - 1);
    const int cand_hi = std::min(254, e_ceil + 1);
    for (int ec = cand_lo; ec <= cand_hi; ++ec) {
        const float d = e8m0_half_to_f32((uint8_t) ec);
        const float inv_d = 1.0f / d;
        double err = 0.0;
        uint8_t qtmp[32];
        for (int i = 0; i < 32; ++i) {
            const uint8_t nib = encode_mxfp4_nibble(x[i] * inv_d);
            qtmp[i] = nib;
            const float recon = d * (float) k_mxfp4_val[nib];
            const double diff = (double) x[i] - (double) recon;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_e = ec;
            std::memcpy(best_q, qtmp, 32);
        }
    }

    out_e = (uint8_t) best_e;
    for (int j = 0; j < 16; ++j) {
        out_qs[j] = (uint8_t) ((best_q[j] & 0x0Fu) | ((best_q[j + 16] & 0x0Fu) << 4));
    }
    sum_err2 += best_err;
}

// Quantize one 32-element FP32 block to exact GGML Q8_0 (2B fp16 d + 32B int8 qs).
static inline void quant_block_q8_0(const float * __restrict__ x,
                                    uint16_t & out_d16,
                                    int8_t * __restrict__ out_qs,
                                    double & sum_sig2,
                                    double & sum_err2) {
    float amax = 0.0f;
    double sig2 = 0.0;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        const float av = std::fabs(v);
        if (av > amax) amax = av;
        sig2 += (double) v * (double) v;
    }
    sum_sig2 += sig2;

    if (amax < 1e-30f) {
        out_d16 = 0u;
        std::memset(out_qs, 0, 32);
        return;
    }

    const float d_f32 = amax / 127.0f;
    const uint16_t d16 = f32_to_f16(d_f32);
    const float d = f16_to_f32(d16);
    if (d <= 0.0f) {
        out_d16 = 0u;
        std::memset(out_qs, 0, 32);
        sum_err2 += sig2;
        return;
    }
    const float inv_d = 1.0f / d;
    double err = 0.0;
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::lrintf(x[i] * inv_d);
        if (q > 127)  q = 127;
        if (q < -127) q = -127;
        out_qs[i] = (int8_t) q;
        const double diff = (double) x[i] - (double) (d * (float) q);
        err += diff * diff;
    }
    out_d16 = d16;
    sum_err2 += err;
}

// External Apache-2.0 UniQ plugin handle (loaded dynamically via ROCMFPX_UNIQ_PLUGIN / libuniq_quant.so)
static void * g_uniq_dl = nullptr;
static const RocmfpxUniqPluginAPI * g_uniq_api = nullptr;

static inline float ue4m3_to_f32_host(uint8_t x) {
    const uint32_t u = (x < 0x7Fu) ? (uint32_t) x : 0u;
    const bool sub = (u < 8u);
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return sub ? (f - (1.0f / 128.0f)) : f;
}

// Quantize a contiguous FP32 [n_rows, n_cols] matrix into Q4_16_UNIQ AMD_TILE16_SWIZ
// using the loaded Apache-2.0 UniQ plugin (16-phase sub-UE4M3 plane .scale + per-16 MSE UE4M3).
static double quant_matrix_f32_to_uniq4_tile16_impl(const float * src,
                                                    uint8_t * dst_swiz,
                                                    int n_rows, int n_cols,
                                                    float * out_plane_scale,
                                                    int parallel) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles    = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 18u;
    const size_t total_elems = (size_t) n_rows * (size_t) n_cols;

    float amax = 0.0f;
    double tot_sig2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(max:amax) reduction(+:tot_sig2) if(parallel)
    for (size_t i = 0; i < total_elems; ++i) {
        const float v = src[i];
        const float av = std::fabs(v);
        if (av > amax) amax = av;
        tot_sig2 += (double) v * (double) v;
    }

    if (amax < 1e-30f || !g_uniq_api) {
        std::memset(dst_swiz, 0, (size_t) n_tiles * (size_t) n_blocks_k * tile_blk_bytes);
        if (out_plane_scale) *out_plane_scale = 1.0f;
        return 99.9;
    }

    // Place amax/7.5 near 128.0 (middle of UE4M3 normal range [0.0078125 .. 240.0])
    const float base_sc = std::max(amax / (7.5f * 128.0f), 1e-7f);
    int32_t kp_lo = -7, kp_hi = 8;
    float pow_denom = 128.0f;
    if (g_uniq_api->plane_scale_grid) {
        g_uniq_api->plane_scale_grid(&kp_lo, &kp_hi, &pow_denom);
    }

    const int n_kp = kp_hi - kp_lo + 1;
    const int step_r = std::max(1, n_rows / 64);
    std::vector<double> kp_err((size_t) n_kp, 1e300);
    std::vector<float>  kp_sc((size_t) n_kp, base_sc);

    #pragma omp parallel for schedule(static) if(parallel)
    for (int ki = 0; ki < n_kp; ++ki) {
        const int32_t kp = kp_lo + ki;
        const float mult = std::pow(2.0f, (float) kp / pow_denom);
        const float cand_sc = base_sc * mult;
        if (amax / cand_sc > 7.5f * 235.0f) continue;
        const float cand_inv = 1.0f / cand_sc;
        std::vector<float> scaled((size_t) n_cols);
        double pe = 0.0;
        for (int r = 0; r < n_rows; r += step_r) {
            const float * sr = src + (size_t) r * (size_t) n_cols;
            for (int c = 0; c < n_cols; ++c) scaled[(size_t) c] = sr[c] * cand_inv;
            double re = 0.0;
            g_uniq_api->quantize_row_uniq4_16(scaled.data(), nullptr, n_cols, nullptr, &re);
            pe += re * (double) cand_sc * (double) cand_sc;
        }
        kp_sc[(size_t) ki]  = cand_sc;
        kp_err[(size_t) ki] = pe;
    }

    float best_sc = base_sc;
    double best_pe = 1e300;
    for (int ki = 0; ki < n_kp; ++ki) {
        if (kp_err[(size_t) ki] < best_pe) {
            best_pe = kp_err[(size_t) ki];
            best_sc = kp_sc[(size_t) ki];
        }
    }
    if (out_plane_scale) *out_plane_scale = best_sc;

    const float inv_sc = 1.0f / best_sc;
    const double sc2 = (double) best_sc * (double) best_sc;
    double tot_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_err2) if(parallel)
    for (int t = 0; t < n_tiles; ++t) {
        std::vector<float>   scaled((size_t) n_cols);
        std::vector<uint8_t> lin_row((size_t) n_blocks_k * 18u);
        uint8_t * dt = dst_swiz + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        for (int r = 0; r < 16; ++r) {
            const int rr = t * 16 + r;
            if (rr < n_rows) {
                const float * sr = src + (size_t) rr * (size_t) n_cols;
                for (int c = 0; c < n_cols; ++c) scaled[(size_t) c] = sr[c] * inv_sc;
                double re = 0.0;
                g_uniq_api->quantize_row_uniq4_16(scaled.data(), lin_row.data(), n_cols, nullptr, &re);
                tot_err2 += re * sc2;
                for (int bk = 0; bk < n_blocks_k; ++bk) {
                    const uint8_t * lb = lin_row.data() + (size_t) bk * 18u;
                    uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
                    uint32_t * q32  = (uint32_t *) db;
                    uint16_t * sc16 = (uint16_t *) (db + 256);
                    uint32_t w[4];
                    std::memcpy(w, lb, 16);
                    q32[0 * 16 + r] = w[0];
                    q32[1 * 16 + r] = w[1];
                    q32[2 * 16 + r] = w[2];
                    q32[3 * 16 + r] = w[3];
                    sc16[r] = (uint16_t) lb[16] | ((uint16_t) lb[17] << 8);
                }
            } else {
                for (int bk = 0; bk < n_blocks_k; ++bk) {
                    uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
                    uint32_t * q32  = (uint32_t *) db;
                    uint16_t * sc16 = (uint16_t *) (db + 256);
                    q32[0 * 16 + r] = 0u;
                    q32[1 * 16 + r] = 0u;
                    q32[2 * 16 + r] = 0u;
                    q32[3 * 16 + r] = 0u;
                    sc16[r] = 0u;
                }
            }
        }
    }

    if (tot_err2 <= 1e-30) return 99.9;
    return 10.0 * std::log10(tot_sig2 / tot_err2);
}

static void transform_and_quant_expert_f32_uniq4(const float * G_in,
                                                 const float * U_in,
                                                 const float * D_in,
                                                 int ff_loc, int H, int ff_stride_D, int ff_off_D,
                                                 int allow_sinq,
                                                 uint8_t * dst_g, uint8_t * dst_u, uint8_t * dst_d,
                                                 float * out_sg, float * out_su, float * out_sd,
                                                 double * out_sqnr_g, double * out_sqnr_u, double * out_sqnr_d) {
    // 1. Compute per-neuron column max (down) and row max (up) for Paired MoE Permutation + SINQ Balancing
    std::vector<float> w_dn_max((size_t) ff_loc, 0.0f);
    std::vector<float> w_up_max((size_t) ff_loc, 0.0f);
    float up_amax = 0.0f;

    #pragma omp parallel for schedule(static) reduction(max:up_amax)
    for (int j = 0; j < ff_loc; ++j) {
        const float * ur = U_in + (size_t) j * (size_t) H;
        float um = 0.0f;
        for (int c = 0; c < H; ++c) {
            const float av = std::fabs(ur[c]);
            if (av > um) um = av;
        }
        w_up_max[(size_t) j] = um;
        if (um > up_amax) up_amax = um;

        float dm = 0.0f;
        const int col = ff_off_D + j;
        for (int r = 0; r < H; ++r) {
            const float av = std::fabs(D_in[(size_t) r * (size_t) ff_stride_D + (size_t) col]);
            if (av > dm) dm = av;
        }
        w_dn_max[(size_t) j] = dm;
    }

    std::vector<uint16_t> perm((size_t) ff_loc);
    std::vector<float> alpha((size_t) ff_loc, 1.0f);
    std::vector<float> h_dn_out((size_t) ff_loc, 1.0f);
    if (g_uniq_api && g_uniq_api->compute_expert_transform) {
        g_uniq_api->compute_expert_transform(ff_loc, w_dn_max.data(), w_up_max.data(), up_amax,
                                             nullptr, perm.data(), alpha.data(), h_dn_out.data());
    } else {
        for (int j = 0; j < ff_loc; ++j) perm[(size_t) j] = (uint16_t) j;
    }
    // Layers with post-SiLU swiglu_limit > 0 (Ling-3.3 L64..L71) must keep alpha=1.0 so clamp([-lim,lim]) stays exact!
    // Paired permutation perm[] remains 100% mathematically invariant on ALL layers.
    if (!allow_sinq) {
        std::fill(alpha.begin(), alpha.end(), 1.0f);
    }

    // 2. Materialize permuted + SINQ-balanced local matrices
    std::vector<float> G_loc((size_t) ff_loc * (size_t) H);
    std::vector<float> U_loc((size_t) ff_loc * (size_t) H);
    std::vector<float> D_loc((size_t) H * (size_t) ff_loc);

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < ff_loc; ++k) {
        const int j = (int) perm[(size_t) k];
        const float a = alpha[(size_t) j];
        std::memcpy(G_loc.data() + (size_t) k * (size_t) H,
                    G_in + (size_t) j * (size_t) H,
                    (size_t) H * sizeof(float));
        const float * ur = U_in + (size_t) j * (size_t) H;
        float * ud = U_loc.data() + (size_t) k * (size_t) H;
        for (int c = 0; c < H; ++c) ud[c] = ur[c] * a;
    }

    std::vector<float> inv_alpha_perm((size_t) ff_loc);
    for (int k = 0; k < ff_loc; ++k) {
        const int j = (int) perm[(size_t) k];
        inv_alpha_perm[(size_t) k] = 1.0f / alpha[(size_t) j];
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        const float * dr = D_in + (size_t) r * (size_t) ff_stride_D + (size_t) ff_off_D;
        float * dd = D_loc.data() + (size_t) r * (size_t) ff_loc;
        for (int k = 0; k < ff_loc; ++k) {
            dd[k] = dr[perm[(size_t) k]] * inv_alpha_perm[(size_t) k];
        }
    }

    // 3. Quantize G_loc, U_loc, D_loc -> Q4_16_UNIQ AMD_TILE16_SWIZ + per-expert FP32 .scale
    const double sg = quant_matrix_f32_to_uniq4_tile16_impl(G_loc.data(), dst_g, ff_loc, H, out_sg, 1);
    const double su = quant_matrix_f32_to_uniq4_tile16_impl(U_loc.data(), dst_u, ff_loc, H, out_su, 1);
    const double sd = quant_matrix_f32_to_uniq4_tile16_impl(D_loc.data(), dst_d, H, ff_loc, out_sd, 1);
    if (out_sqnr_g) *out_sqnr_g = sg;
    if (out_sqnr_u) *out_sqnr_u = su;
    if (out_sqnr_d) *out_sqnr_d = sd;
}

} // namespace

extern "C" {

// Dequantize HF Block-128x128 FP8-E4M3FN matrix [rows, cols] -> FP32 [rows, cols]
void dequant_fp8_b128_to_f32(const uint8_t * fp8, const float * scale_inv,
                             float * out_f32, int rows, int cols,
                             int block_r, int block_c) {
    init_fp8_lut();
    const int sc_cols = (cols + block_c - 1) / block_c;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint8_t * srow = fp8 + (size_t) r * cols;
        float * drow = out_f32 + (size_t) r * cols;
        const float * sc_row = scale_inv + (size_t) (r / block_r) * sc_cols;
        for (int c0 = 0; c0 < cols; c0 += block_c) {
            const float sc = sc_row[c0 / block_c];
            const int c1 = std::min(cols, c0 + block_c);
            for (int c = c0; c < c1; ++c) {
                drow[c] = g_fp8_e4m3_lut[srow[c]] * sc;
            }
        }
    }
}

// Quantize FP32 [n_rows, n_cols] -> MXFP4 AMD_TILE16_SWIZ directly!
// Exact tile layout (src/memory.cpp:1963):
//   tile_blk_bytes = 16 * 17 = 272B
//   q32[k * 16 + r] for k=0..3, r=0..15 (bytes 0..255)
//   sc[r]           for r=0..15         (bytes 256..271)
// Returns SQNR in dB (10 * log10(sig2 / err2)).
double quant_f32_to_mxfp4_tile16(const float * src, uint8_t * dst,
                                 int n_rows, int n_cols,
                                 int src_row_stride, int parallel) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles    = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 17u;
    double tot_sig2 = 0.0;
    double tot_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_sig2,tot_err2) if(parallel)
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
            uint32_t * q32 = (uint32_t *) db;
            uint8_t *  sc  = db + 256;
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr < n_rows) {
                    uint8_t e = 0;
                    uint8_t qs[16];
                    quant_block_mxfp4_mse(src + (size_t) rr * src_row_stride + (size_t) bk * 32,
                                          e, qs, tot_sig2, tot_err2);
                    sc[r] = e;
                    uint32_t w[4];
                    std::memcpy(w, qs, 16);
                    q32[0 * 16 + r] = w[0];
                    q32[1 * 16 + r] = w[1];
                    q32[2 * 16 + r] = w[2];
                    q32[3 * 16 + r] = w[3];
                } else {
                    sc[r] = 0u;
                    q32[0 * 16 + r] = 0u;
                    q32[1 * 16 + r] = 0u;
                    q32[2 * 16 + r] = 0u;
                    q32[3 * 16 + r] = 0u;
                }
            }
        }
    }
    if (tot_err2 <= 1e-30) return 99.9;
    return 10.0 * std::log10(tot_sig2 / tot_err2);
}

// Quantize FP32 [n_rows, n_cols] -> Q8_0 AMD_TILE16_SWIZ directly!
// Exact tile layout (src/memory.cpp:1936):
//   tile_blk_bytes = 16 * 34 = 544B
//   q32[k * 16 + r] for k=0..7, r=0..15 (bytes 0..511)
//   d16[r]          for r=0..15         (bytes 512..543)
double quant_f32_to_q8_tile16(const float * src, uint8_t * dst,
                              int n_rows, int n_cols,
                              int src_row_stride, int parallel) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles    = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 34u;
    double tot_sig2 = 0.0;
    double tot_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_sig2,tot_err2) if(parallel)
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
            uint32_t * q32 = (uint32_t *) db;
            uint16_t * d16 = (uint16_t *) (db + 512);
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr < n_rows) {
                    uint16_t d = 0;
                    int8_t qs[32];
                    quant_block_q8_0(src + (size_t) rr * src_row_stride + (size_t) bk * 32,
                                     d, qs, tot_sig2, tot_err2);
                    d16[r] = d;
                    uint32_t w[8];
                    std::memcpy(w, qs, 32);
                    for (int k = 0; k < 8; ++k) q32[k * 16 + r] = w[k];
                } else {
                    d16[r] = 0u;
                    for (int k = 0; k < 8; ++k) q32[k * 16 + r] = 0u;
                }
            }
        }
    }
    if (tot_err2 <= 1e-30) return 99.9;
    return 10.0 * std::log10(tot_sig2 / tot_err2);
}

// Direct fused FP8-B128 -> TP=2 Split MXFP4 AMD_TILE16_SWIZ (zero large F32 temp buffer!)
// split_dim = 0: row split [0:rows/2] -> dst_r0, [rows/2:rows] -> dst_r1 (for gate_proj / up_proj)
// split_dim = 1: col split [:, 0:cols/2] -> dst_r0, [:, cols/2:cols] -> dst_r1 (for down_proj)
void quant_fp8_b128_tp2_mxfp4_tile16(const uint8_t * fp8, const float * scale_inv,
                                     uint8_t * dst_r0, uint8_t * dst_r1,
                                     int rows, int cols, int split_dim,
                                     double * out_sqnr_r0, double * out_sqnr_r1) {
    init_fp8_lut();
    const int sc_cols = (cols + 127) / 128;
    const size_t tile_blk_bytes = 16u * 17u;

    if (split_dim == 0) {
        const int half_r = rows / 2;
        const int n_blocks_k = cols / 32;
        const int n_tiles_half = (half_r + 15) / 16;
        double sig[2] = {0.0, 0.0};
        double err[2] = {0.0, 0.0};

        #pragma omp parallel for schedule(static) reduction(+:sig[:2],err[:2])
        for (int rank_t = 0; rank_t < 2 * n_tiles_half; ++rank_t) {
            const int rk = (rank_t < n_tiles_half) ? 0 : 1;
            const int t  = (rk == 0) ? rank_t : (rank_t - n_tiles_half);
            const int row_base = rk * half_r + t * 16;
            uint8_t * dst = (rk == 0) ? dst_r0 : dst_r1;
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            float xbuf[32];
            for (int bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint8_t *  sc  = db + 256;
                const int c0 = bk * 32;
                const int sc_c = c0 / 128;
                for (int r = 0; r < 16; ++r) {
                    const int rr_loc = t * 16 + r;
                    if (rr_loc < half_r) {
                        const int rr = row_base + r;
                        const uint8_t * srow = fp8 + (size_t) rr * cols + c0;
                        const float s = scale_inv[(size_t) (rr / 128) * sc_cols + sc_c];
                        for (int j = 0; j < 32; ++j) xbuf[j] = g_fp8_e4m3_lut[srow[j]] * s;
                        uint8_t e = 0;
                        uint8_t qs[16];
                        quant_block_mxfp4_mse(xbuf, e, qs, sig[rk], err[rk]);
                        sc[r] = e;
                        uint32_t w[4];
                        std::memcpy(w, qs, 16);
                        q32[0 * 16 + r] = w[0];
                        q32[1 * 16 + r] = w[1];
                        q32[2 * 16 + r] = w[2];
                        q32[3 * 16 + r] = w[3];
                    } else {
                        sc[r] = 0u;
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = 0u;
                    }
                }
            }
        }
        *out_sqnr_r0 = (err[0] <= 1e-30) ? 99.9 : 10.0 * std::log10(sig[0] / err[0]);
        *out_sqnr_r1 = (err[1] <= 1e-30) ? 99.9 : 10.0 * std::log10(sig[1] / err[1]);
    } else {
        // split_dim == 1: col split
        const int half_c = cols / 2;
        const int n_blocks_k = half_c / 32;
        const int n_tiles = (rows + 15) / 16;
        double sig[2] = {0.0, 0.0};
        double err[2] = {0.0, 0.0};

        #pragma omp parallel for schedule(static) reduction(+:sig[:2],err[:2])
        for (int rank_t = 0; rank_t < 2 * n_tiles; ++rank_t) {
            const int rk = (rank_t < n_tiles) ? 0 : 1;
            const int t  = (rk == 0) ? rank_t : (rank_t - n_tiles);
            const int col_base = rk * half_c;
            uint8_t * dst = (rk == 0) ? dst_r0 : dst_r1;
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            float xbuf[32];
            for (int bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint8_t *  sc  = db + 256;
                const int c0 = col_base + bk * 32;
                const int sc_c = c0 / 128;
                for (int r = 0; r < 16; ++r) {
                    const int rr = t * 16 + r;
                    if (rr < rows) {
                        const uint8_t * srow = fp8 + (size_t) rr * cols + c0;
                        const float s = scale_inv[(size_t) (rr / 128) * sc_cols + sc_c];
                        for (int j = 0; j < 32; ++j) xbuf[j] = g_fp8_e4m3_lut[srow[j]] * s;
                        uint8_t e = 0;
                        uint8_t qs[16];
                        quant_block_mxfp4_mse(xbuf, e, qs, sig[rk], err[rk]);
                        sc[r] = e;
                        uint32_t w[4];
                        std::memcpy(w, qs, 16);
                        q32[0 * 16 + r] = w[0];
                        q32[1 * 16 + r] = w[1];
                        q32[2 * 16 + r] = w[2];
                        q32[3 * 16 + r] = w[3];
                    } else {
                        sc[r] = 0u;
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = 0u;
                    }
                }
            }
        }
        *out_sqnr_r0 = (err[0] <= 1e-30) ? 99.9 : 10.0 * std::log10(sig[0] / err[0]);
        *out_sqnr_r1 = (err[1] <= 1e-30) ? 99.9 : 10.0 * std::log10(sig[1] / err[1]);
    }
}

// Direct BF16 -> MXFP4 AMD_TILE16_SWIZ (for DSpark 128E BF16 experts, unsharded!)
double quant_bf16_to_mxfp4_tile16(const uint16_t * bf16, uint8_t * dst,
                                  int n_rows, int n_cols) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 17u;
    double tot_sig2 = 0.0;
    double tot_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_sig2,tot_err2)
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        float xbuf[32];
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
            uint32_t * q32 = (uint32_t *) db;
            uint8_t *  sc  = db + 256;
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr < n_rows) {
                    const uint16_t * srow = bf16 + (size_t) rr * n_cols + (size_t) bk * 32;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = (uint32_t) srow[j] << 16;
                        std::memcpy(&xbuf[j], &u, 4);
                    }
                    uint8_t e = 0;
                    uint8_t qs[16];
                    quant_block_mxfp4_mse(xbuf, e, qs, tot_sig2, tot_err2);
                    sc[r] = e;
                    uint32_t w[4];
                    std::memcpy(w, qs, 16);
                    for (int k = 0; k < 4; ++k) q32[k * 16 + r] = w[k];
                } else {
                    sc[r] = 0u;
                    for (int k = 0; k < 4; ++k) q32[k * 16 + r] = 0u;
                }
            }
        }
    }
    if (tot_err2 <= 1e-30) return 99.9;
    return 10.0 * std::log10(tot_sig2 / tot_err2);
}

// Direct BF16 -> Q8_0 AMD_TILE16_SWIZ (for lm_head, DSpark MLA linears, etc.)
double quant_bf16_to_q8_tile16(const uint16_t * bf16, uint8_t * dst,
                               int n_rows, int n_cols) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 34u;
    double tot_sig2 = 0.0;
    double tot_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_sig2,tot_err2)
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        float xbuf[32];
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
            uint32_t * q32 = (uint32_t *) db;
            uint16_t * d16 = (uint16_t *) (db + 512);
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr < n_rows) {
                    const uint16_t * srow = bf16 + (size_t) rr * n_cols + (size_t) bk * 32;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = (uint32_t) srow[j] << 16;
                        std::memcpy(&xbuf[j], &u, 4);
                    }
                    uint16_t d = 0;
                    int8_t qs[32];
                    quant_block_q8_0(xbuf, d, qs, tot_sig2, tot_err2);
                    d16[r] = d;
                    uint32_t w[8];
                    std::memcpy(w, qs, 32);
                    for (int k = 0; k < 8; ++k) q32[k * 16 + r] = w[k];
                } else {
                    d16[r] = 0u;
                    for (int k = 0; k < 8; ++k) q32[k * 16 + r] = 0u;
                }
            }
        }
    }
    if (tot_err2 <= 1e-30) return 99.9;
    return 10.0 * std::log10(tot_sig2 / tot_err2);
}

// Host verification dequantizer from MXFP4 AMD_TILE16_SWIZ -> FP32 (for bit-exact self-test!)
void dequant_mxfp4_tile16_to_f32(const uint8_t * src, float * dst, int n_rows, int n_cols) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 17u;
    for (int t = 0; t < n_tiles; ++t) {
        const uint8_t * dt = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
            const uint32_t * q32 = (const uint32_t *) db;
            const uint8_t *  sc  = db + 256;
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr >= n_rows) continue;
                const float d = e8m0_half_to_f32(sc[r]);
                uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                uint8_t qs[16];
                std::memcpy(qs, w, 16);
                float * y = dst + (size_t) rr * n_cols + (size_t) bk * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * (float) k_mxfp4_val[qs[j] & 0x0Fu];
                    y[j + 16] = d * (float) k_mxfp4_val[qs[j] >> 4];
                }
            }
        }
    }
}

// Load external Apache-2.0 UniQ quantizer plugin (`libuniq_quant.so`) via ROCMFPX_UNIQ_PLUGIN C ABI.
// Returns 1 on success, 0 on failure.
int init_uniq_plugin(const char * explicit_path) {
    if (g_uniq_api) return 1;
    const char * env_p = std::getenv("ROCMFPX_UNIQ_PLUGIN");
    const char * cands[5] = {
        (explicit_path && *explicit_path) ? explicit_path : nullptr,
        (env_p && *env_p) ? env_p : nullptr,
        "/home/caf/uniq-super-quant/native/build/libuniq_quant.so",
        "./libuniq_quant.so",
        "libuniq_quant.so",
    };
    for (const char * p : cands) {
        if (!p) continue;
        void * h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto fn = reinterpret_cast<RocmfpxUniqPluginGetApiFn>(dlsym(h, ROCMFPX_UNIQ_PLUGIN_ENTRY_SYMBOL));
        if (!fn) { dlclose(h); continue; }
        const RocmfpxUniqPluginAPI * api = fn();
        if (!api || api->abi_version != ROCMFPX_UNIQ_PLUGIN_ABI_VERSION || !api->quantize_row_uniq4_16) {
            dlclose(h);
            continue;
        }
        g_uniq_dl  = h;
        g_uniq_api = api;
        std::fprintf(stderr, "[uniq-plugin] Loaded %s (%s, %s) from %s\n",
                     api->quantizer_name ? api->quantizer_name : "UniQ",
                     api->format_str ? api->format_str : "Q4_16_UNIQ",
                     api->license_str ? api->license_str : "Apache-2.0", p);
        return 1;
    }
    return 0;
}

// Quantize standalone FP32 [n_rows, n_cols] -> Q4_16_UNIQ AMD_TILE16_SWIZ + plane_scale (for self-test & general use)
double quant_f32_to_uniq4_tile16(const float * src, uint8_t * dst,
                                 int n_rows, int n_cols,
                                 float * out_plane_scale, int parallel) {
    return quant_matrix_f32_to_uniq4_tile16_impl(src, dst, n_rows, n_cols, out_plane_scale, parallel);
}

// Host verification dequantizer from Q4_16_UNIQ AMD_TILE16_SWIZ + plane_scale -> FP32
void dequant_uniq4_tile16_to_f32(const uint8_t * src, float plane_scale,
                                 float * dst, int n_rows, int n_cols) {
    const int n_blocks_k = n_cols / 32;
    const int n_tiles = (n_rows + 15) / 16;
    const size_t tile_blk_bytes = 16u * 18u;
    for (int t = 0; t < n_tiles; ++t) {
        const uint8_t * dt = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
        for (int bk = 0; bk < n_blocks_k; ++bk) {
            const uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
            const uint32_t * q32  = (const uint32_t *) db;
            const uint16_t * sc16 = (const uint16_t *) (db + 256);
            for (int r = 0; r < 16; ++r) {
                const int rr = t * 16 + r;
                if (rr >= n_rows) continue;
                const uint16_t ev = sc16[r];
                const float d0 = ue4m3_to_f32_host((uint8_t) (ev & 0xFFu)) * plane_scale;
                const float d1 = ue4m3_to_f32_host((uint8_t) (ev >> 8))    * plane_scale;
                uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                uint8_t qs[16];
                std::memcpy(qs, w, 16);
                float * y = dst + (size_t) rr * (size_t) n_cols + (size_t) bk * 32;
                for (int j = 0; j < 16; ++j) {
                    int qlo = (int) (qs[j] & 0x0Fu); if (qlo >= 8) qlo -= 16;
                    int qhi = (int) (qs[j] >> 4);    if (qhi >= 8) qhi -= 16;
                    y[j]      = d0 * (float) qlo;
                    y[j + 16] = d1 * (float) qhi;
                }
            }
        }
    }
}

// Fused FP8-B128 Expert Triple (gate, up, down) -> TP=2 Split Q4_16_UNIQ AMD_TILE16_SWIZ
// with Paired MoE Neuron Permutation + Tightened SINQ Diagonal Balancing (when allow_sinq != 0)
// + 16-Phase Sub-UE4M3 Per-Expert Plane Scales via Apache-2.0 libuniq_quant.so!
void quant_expert_fp8_tp2_uniq4_tile16(const uint8_t * g_fp8, const float * g_sc,
                                       const uint8_t * u_fp8, const float * u_sc,
                                       const uint8_t * d_fp8, const float * d_sc,
                                       int ff_full, int H, int allow_sinq,
                                       uint8_t * r0_g, uint8_t * r0_u, uint8_t * r0_d,
                                       uint8_t * r1_g, uint8_t * r1_u, uint8_t * r1_d,
                                       float * out_sc6,     // [r0_g, r0_u, r0_d, r1_g, r1_u, r1_d]
                                       double * out_sqnr6)  // [r0_g, r0_u, r0_d, r1_g, r1_u, r1_d]
{
    init_fp8_lut();
    const int ff_loc = ff_full / 2;
    std::vector<float> G_f32((size_t) ff_full * (size_t) H);
    std::vector<float> U_f32((size_t) ff_full * (size_t) H);
    std::vector<float> D_f32((size_t) H * (size_t) ff_full);
    dequant_fp8_b128_to_f32(g_fp8, g_sc, G_f32.data(), ff_full, H, 128, 128);
    dequant_fp8_b128_to_f32(u_fp8, u_sc, U_f32.data(), ff_full, H, 128, 128);
    dequant_fp8_b128_to_f32(d_fp8, d_sc, D_f32.data(), H, ff_full, 128, 128);

    transform_and_quant_expert_f32_uniq4(
        G_f32.data(), U_f32.data(), D_f32.data(),
        ff_loc, H, ff_full, 0, allow_sinq,
        r0_g, r0_u, r0_d,
        &out_sc6[0], &out_sc6[1], &out_sc6[2],
        &out_sqnr6[0], &out_sqnr6[1], &out_sqnr6[2]);

    transform_and_quant_expert_f32_uniq4(
        G_f32.data() + (size_t) ff_loc * (size_t) H,
        U_f32.data() + (size_t) ff_loc * (size_t) H,
        D_f32.data(),
        ff_loc, H, ff_full, ff_loc, allow_sinq,
        r1_g, r1_u, r1_d,
        &out_sc6[3], &out_sc6[4], &out_sc6[5],
        &out_sqnr6[3], &out_sqnr6[4], &out_sqnr6[5]);
}

// Fused BF16 Expert Triple (unsharded, for DSpark 128E) -> Q4_16_UNIQ AMD_TILE16_SWIZ
void quant_expert_bf16_uniq4_tile16(const uint16_t * g_bf16,
                                    const uint16_t * u_bf16,
                                    const uint16_t * d_bf16,
                                    int ff, int H, int allow_sinq,
                                    uint8_t * dst_g, uint8_t * dst_u, uint8_t * dst_d,
                                    float * out_sc3,
                                    double * out_sqnr3) {
    const size_t n_gu = (size_t) ff * (size_t) H;
    std::vector<float> G_f32(n_gu), U_f32(n_gu), D_f32(n_gu);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_gu; ++i) {
        uint32_t ug = (uint32_t) g_bf16[i] << 16; std::memcpy(&G_f32[i], &ug, 4);
        uint32_t uu = (uint32_t) u_bf16[i] << 16; std::memcpy(&U_f32[i], &uu, 4);
        uint32_t ud = (uint32_t) d_bf16[i] << 16; std::memcpy(&D_f32[i], &ud, 4);
    }
    transform_and_quant_expert_f32_uniq4(
        G_f32.data(), U_f32.data(), D_f32.data(),
        ff, H, ff, 0, allow_sinq,
        dst_g, dst_u, dst_d,
        &out_sc3[0], &out_sc3[1], &out_sc3[2],
        &out_sqnr3[0], &out_sqnr3[1], &out_sqnr3[2]);
}

} // extern "C"
