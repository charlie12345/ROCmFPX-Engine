#include "win_compat.h"
#include "rocmfpx/ggml_codebooks.hpp"
#include "rocmfpx/gguf.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/memory.hpp"
#include "rocmfpx/types.hpp"
#include "rocmfpx/uniq_plugin.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <dlfcn.h>
#endif

using namespace rocmfpx;

namespace rocmfpx {
int  gpu_quantize_trellis_device_count();
void gpu_quantize_trellis_cleanup();
bool gpu_quantize_trellis_rows(int device_id,
                               const uint8_t * h_src,
                               TensorType src_type,
                               uint8_t * h_dst,
                               TensorType dst_type,
                               int64_t n_rows,
                               int64_t K,
                               bool do_preswizzle,
                               const float * h_col_imp = nullptr,
                               int64_t imp_plane_rows = 0);
bool gpu_quantize_rocme8_rows(int device_id,
                              const uint8_t * h_src,
                              TensorType src_type,
                              uint8_t * h_dst,
                              int64_t n_rows,
                              int64_t K,
                              bool do_preswizzle,
                              const float * h_inv_scales = nullptr,
                              int64_t plane_rows = 0,
                              const float * h_col_imp = nullptr,
                              int64_t imp_plane_rows = 0);
} // namespace rocmfpx

namespace {

uint16_t f32_to_fp16_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
}

// Exact nearest-UE4M3 encoder matching ue4m3_to_f32_host().
struct Ue4m3Table {
    float vals[127];
    Ue4m3Table() {
        for (int i = 0; i < 127; ++i) vals[i] = ue4m3_to_f32_host((uint8_t) i);
    }
    uint8_t encode(float x) const {
        if (x <= 0.0f) return 0;
        if (x >= vals[126]) return 126;
        int lo = 0, hi = 126;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (vals[mid] < x) lo = mid + 1;
            else hi = mid;
        }
        if (lo > 0 && std::abs(vals[lo - 1] - x) < std::abs(vals[lo] - x)) return (uint8_t) (lo - 1);
        return (uint8_t) lo;
    }
};

const Ue4m3Table & ue4m3_lut() {
    static const Ue4m3Table t;
    return t;
}

// Precomputed 256-entry 8D spherical/E8 magnitude table for exact Q2_0_ROCME8 quantization.
struct RocmE8Table {
    float mag[256][8];
    float norm2[256];
    float inv_norm[256];
    RocmE8Table() {
        static const uint64_t raw[256] = ROCME8_TABLE_U64_INIT;
        for (int j = 0; j < 256; ++j) {
            const uint64_t v = raw[j];
            float n2 = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const float m = (float) ((v >> (8 * i)) & 0xFFu);
                mag[j][i] = m;
                n2 += m * m;
            }
            norm2[j]    = n2;
            inv_norm[j] = 1.0f / std::sqrt(n2);
        }
    }
};

const RocmE8Table & rocme8_lut() {
    static const RocmE8Table t;
    return t;
}

// Exact ROCmTrellis 14-bit codebook LUTs (Channel 1 + Channel 2 for 2D Vector Q1_5_ROCMFPX).
const std::array<int8_t, 16384> & trellis_lut() {
    static const std::array<int8_t, 16384> lut = []() {
        std::array<int8_t, 16384> a{};
        for (uint32_t s = 0; s < 16384u; ++s) a[s] = trellis_decode_i8_host(s);
        return a;
    }();
    return lut;
}

const std::array<int8_t, 16384> & trellis_lut2() {
    static const std::array<int8_t, 16384> lut = []() {
        std::array<int8_t, 16384> a{};
        for (uint32_t s = 0; s < 16384u; ++s) a[s] = trellis_decode_i8_c2_host(s);
        return a;
    }();
    return lut;
}

inline float e8m0_half_to_f32_host(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Deterministic Rademacher +/-1 signs for Prism Hadamard-256.
std::vector<int8_t> make_hadamard_signs(uint32_t width) {
    std::vector<int8_t> s(width);
    uint64_t state = 0x524F434D46505831ull ^ ((uint64_t) width * 0x9E3779B97F4A7C15ull);
    for (uint32_t i = 0; i < width; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t r = state * 0x2545F4914F6CDD1Dull;
        s[i] = (r & 1u) ? 1 : -1;
    }
    return s;
}

// Exact orthogonal FWHT-256 in-place (matches GPU k_fwht256_f32: H_256 * (S * x)).
void fwht256_row_inplace(float * row, const int8_t * signs, int64_t K) {
    constexpr float inv16 = 1.0f / 16.0f;
    for (int64_t b = 0; b < K; b += 256) {
        float * v = row + b;
        if (signs) {
            for (int i = 0; i < 256; ++i) v[i] *= (float) signs[b + i];
        }
        for (int len = 1; len < 256; len <<= 1) {
            for (int i = 0; i < 256; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float c = v[i + j + len];
                    v[i + j]       = a + c;
                    v[i + j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < 256; ++i) v[i] *= inv16;
    }
}

void decode_row_to_f32(const uint8_t * src, TensorType type, int64_t K, float * dst) {
    if (type == TensorType::F32) {
        std::memcpy(dst, src, (size_t) K * 4);
    } else if (type == TensorType::BF16) {
        const uint16_t * p = (const uint16_t *) src;
        for (int64_t i = 0; i < K; ++i) dst[i] = bf16_to_f32_host(p[i]);
    } else if (type == TensorType::F16) {
        const uint16_t * p = (const uint16_t *) src;
        for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_f32_host(p[i]);
    } else if (type == TensorType::Q8_0) {
        const int64_t nb = K / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (size_t) b * 34;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_to_f32_host(dh);
            const int8_t * qs = (const int8_t *) (blk + 2);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float) qs[i];
        }
    } else if (type == TensorType::MXFP4) {
        static const int8_t kvals[16] = GGML_KVALUES_MXFP4_INIT;
        const int64_t nb = K / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (size_t) b * 17;
            const float d = e8m0_half_to_f32_host(blk[0]);
            const uint8_t * qs = blk + 1;
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i]      = d * (float) kvals[qs[i] & 0x0Fu];
                dst[b * 32 + i + 16] = d * (float) kvals[qs[i] >> 4];
            }
        }
    } else {
        std::memset(dst, 0, (size_t) K * 4);
    }
}

// Quantize a single FP32 row (length K % 32 == 0) -> Q4_0_ROCMI4 (17B per 32 weights)
// with optional 512K-token Hessian channel importance weights `h_w[K]` for finer scale selection!
void quantize_row_rocmi4_w(const float * x, uint8_t * dst, int64_t K,
                           const float * h_w = nullptr, double * out_werr = nullptr) {
    const auto & lut = ue4m3_lut();
    const int64_t nb = K / 32;
    const int du_lo = h_w ? -8 : -1;
    const int du_hi = h_w ?  8 :  1;
    double tot_err = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        const float * hb = h_w ? (h_w + b * 32) : nullptr;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(xb[i]));
        uint8_t sc_u8 = lut.encode(amax / 7.5f);
        float d = ue4m3_to_f32_host(sc_u8);
        double best_err = 0.0;
        if (amax > 0.0f) {
            uint8_t best_u = sc_u8;
            best_err = 1e300;
            for (int du = du_lo; du <= du_hi; ++du) {
                int cand = (int) sc_u8 + du;
                if (cand < 1 || cand > 126) continue;
                float cd = ue4m3_to_f32_host((uint8_t) cand);
                float inv = 1.0f / cd;
                double err = 0.0;
                for (int i = 0; i < 32; ++i) {
                    int q = (int) std::lrintf(xb[i] * inv);
                    q = std::max(-8, std::min(7, q));
                    double diff = (double) xb[i] - (double) q * (double) cd;
                    double w = hb ? (double) hb[i] : 1.0;
                    err += w * diff * diff;
                }
                if (err < best_err) { best_err = err; best_u = (uint8_t) cand; }
            }
            sc_u8 = best_u;
            d = ue4m3_to_f32_host(sc_u8);
        }
        tot_err += best_err;
        if (dst != nullptr) {
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t * out = dst + (size_t) b * 17;
            for (int i = 0; i < 16; ++i) {
                int q0 = (int) std::lrintf(xb[i]      * inv_d);
                int q1 = (int) std::lrintf(xb[i + 16] * inv_d);
                q0 = std::max(-8, std::min(7, q0));
                q1 = std::max(-8, std::min(7, q1));
                out[i] = (uint8_t) ((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
            out[16] = sc_u8;
        }
    }
    if (out_werr) *out_werr = tot_err;
}

void quantize_row_rocmi4(const float * x, uint8_t * dst, int64_t K) {
    quantize_row_rocmi4_w(x, dst, K, nullptr, nullptr);
}

// Quantize a single FP32 row (length K % 32 == 0) -> Q2_0_ROCME8 (9B per 32 weights, 2.25 bpw).
// Exact globally optimal 8D spherical/E8 lattice search across all 256 codebook vectors x 5-point UE4M3 refinement!
void quantize_row_rocme8_w(const float * x, uint8_t * dst, int64_t K,
                           const float * h_w = nullptr, double * out_werr = nullptr) {
    const auto & u_lut = ue4m3_lut();
    const auto & e8    = rocme8_lut();
    const int64_t nb   = K / 32;
    float dots[4][256];
    float wnorm2[4][256];
    double tot_err = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        const float * hb = h_w ? (h_w + b * 32) : nullptr;
        uint8_t * out    = dst ? (dst + (size_t) b * 9) : nullptr;
        uint8_t signs[4] = {};
        uint8_t init_idx[4] = {};
        float   num = 0.0f, den = 0.0f;
        float   blk_wxx = 0.0f;
        float blk_wh[32];
        if (hb) {
            float im_sum = 0.0f;
            for (int i = 0; i < 32; ++i) im_sum += std::max(0.0f, hb[i]);
            const float inv_m = (im_sum > 1e-12f) ? (32.0f / im_sum) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (inv_m > 0.0f) {
                    const float hn = std::max(0.0f, hb[i]) * inv_m;
                    blk_wh[i] = std::min(4.0f, std::max(0.25f, std::sqrt(hn)));
                } else {
                    blk_wh[i] = 1.0f;
                }
            }
        } else {
            for (int i = 0; i < 32; ++i) blk_wh[i] = 1.0f;
        }
        for (int g = 0; g < 4; ++g) {
            const float * xg = xb + g * 8;
            const float * hg = hb ? (blk_wh + g * 8) : nullptr;
            float ax[8], wh[8];
            uint8_t sb = 0;
            for (int i = 0; i < 8; ++i) {
                const float wi = hg ? hg[i] : 1.0f;
                wh[i] = wi;
                if (xg[i] < 0.0f) {
                    sb |= (uint8_t) (1u << i);
                    ax[i] = -xg[i];
                } else {
                    ax[i] = xg[i];
                }
                blk_wxx += wi * ax[i] * ax[i];
            }
            signs[g] = sb;
            float best_score = -1.0f;
            int   best_j     = 0;
            float * dg = dots[g];
            float * ng = wnorm2[g];
            if (hg) {
                float wax[8];
                for (int i = 0; i < 8; ++i) wax[i] = wh[i] * ax[i];
                for (int j = 0; j < 256; ++j) {
                    const float * m = e8.mag[j];
                    const float d = wax[0] * m[0] + wax[1] * m[1] + wax[2] * m[2] + wax[3] * m[3] +
                                    wax[4] * m[4] + wax[5] * m[5] + wax[6] * m[6] + wax[7] * m[7];
                    const float n2 = wh[0] * m[0] * m[0] + wh[1] * m[1] * m[1] + wh[2] * m[2] * m[2] + wh[3] * m[3] * m[3] +
                                     wh[4] * m[4] * m[4] + wh[5] * m[5] * m[5] + wh[6] * m[6] * m[6] + wh[7] * m[7] * m[7];
                    dg[j] = d;
                    ng[j] = n2;
                    const float sc = (n2 > 0.0f) ? (d * d / n2) : 0.0f;
                    if (sc > best_score) {
                        best_score = sc;
                        best_j     = j;
                    }
                }
                num += dg[best_j];
                den += ng[best_j];
            } else {
                for (int j = 0; j < 256; ++j) {
                    const float * m = e8.mag[j];
                    const float d = ax[0] * m[0] + ax[1] * m[1] + ax[2] * m[2] + ax[3] * m[3] +
                                    ax[4] * m[4] + ax[5] * m[5] + ax[6] * m[6] + ax[7] * m[7];
                    dg[j] = d;
                    const float cs = d * e8.inv_norm[j];
                    if (cs > best_score) {
                        best_score = cs;
                        best_j     = j;
                    }
                }
                num += dg[best_j];
                den += e8.norm2[best_j];
            }
            init_idx[g] = (uint8_t) best_j;
        }
        const float d_opt = (den > 0.0f) ? (num / den) : 0.0f;
        if (d_opt <= 0.0f) {
            if (out) std::memset(out, 0, 9);
            if (out_werr) tot_err += (double) blk_wxx;
            continue;
        }
        const uint8_t u0 = u_lut.encode(d_opt / ROCME8_SCALE_SHIFT);
        uint8_t best_u = u0;
        uint8_t best_idx[4] = { init_idx[0], init_idx[1], init_idx[2], init_idx[3] };
        float   best_obj = 1e30f;
        const int du_lo = hb ? -4 : -2;
        const int du_hi = hb ?  4 :  2;
        for (int du = du_lo; du <= du_hi; ++du) {
            const int cand = (int) u0 + du;
            if (cand < 1 || cand > 126) continue;
            const float cd  = ue4m3_to_f32_host((uint8_t) cand) * ROCME8_SCALE_SHIFT;
            const float cd2 = cd * cd;
            const float two_cd = 2.0f * cd;
            float tot_obj = 0.0f;
            uint8_t cidx[4];
            for (int g = 0; g < 4; ++g) {
                const float * dg = dots[g];
                const float * ng = hb ? wnorm2[g] : e8.norm2;
                float g_best = 1e30f;
                int   g_j    = 0;
                for (int j = 0; j < 256; ++j) {
                    const float obj = cd2 * ng[j] - two_cd * dg[j];
                    if (obj < g_best) {
                        g_best = obj;
                        g_j    = j;
                    }
                }
                cidx[g] = (uint8_t) g_j;
                tot_obj += g_best;
            }
            if (tot_obj < best_obj) {
                best_obj = tot_obj;
                best_u   = (uint8_t) cand;
                for (int g = 0; g < 4; ++g) best_idx[g] = cidx[g];
            }
        }
        if (out_werr) tot_err += std::max(0.0, (double) blk_wxx + (double) best_obj);
        if (out) {
            for (int g = 0; g < 4; ++g) {
                out[g]     = signs[g];
                out[4 + g] = best_idx[g];
            }
            out[8] = best_u;
        }
    }
    if (out_werr) *out_werr = tot_err;
}

void quantize_row_rocme8(const float * x, uint8_t * dst, int64_t K) {
    quantize_row_rocme8_w(x, dst, K, nullptr, nullptr);
}

// Quantize a single FP32 row (length K % 32 == 0) -> Q6_0_ROCMFPX (26B per 32 weights, per-16 UE4M3 scales)
// with optional 512K-token Hessian channel importance weights `h_w[K]` for finer scale selection!
void quantize_row_rocmfp6_w(const float * x, uint8_t * dst, int64_t K,
                            const float * h_w = nullptr, double * out_werr = nullptr) {
    const auto & lut = ue4m3_lut();
    const int64_t nb = K / 32;
    const int du_lo = h_w ? -6 : -1;
    const int du_hi = h_w ?  6 :  1;
    auto enc6 = [](int q) -> uint32_t {
        if (q >= 0) return (uint32_t) q;
        if (q <= -32) return 32u;
        return 32u | (uint32_t) (-q);
    };
    double tot_err = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t * out = dst ? (dst + (size_t) b * 26) : nullptr;
        for (int half = 0; half < 2; ++half) {
            const float * xh = x + b * 32 + half * 16;
            const float * hh = h_w ? (h_w + b * 32 + half * 16) : nullptr;
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::abs(xh[i]));
            uint8_t sc_u8 = lut.encode(amax / 31.5f);
            float d = ue4m3_to_f32_host(sc_u8);
            double best_err = 0.0;
            if (amax > 0.0f) {
                uint8_t best_u = sc_u8;
                best_err = 1e300;
                for (int du = du_lo; du <= du_hi; ++du) {
                    int cand = (int) sc_u8 + du;
                    if (cand < 1 || cand > 126) continue;
                    float cd = ue4m3_to_f32_host((uint8_t) cand);
                    float inv = 1.0f / cd;
                    double err = 0.0;
                    for (int i = 0; i < 16; ++i) {
                        int q = (int) std::lrintf(xh[i] * inv);
                        q = std::max(-32, std::min(31, q));
                        double diff = (double) xh[i] - (double) q * (double) cd;
                        double w = hh ? (double) hh[i] : 1.0;
                        err += w * diff * diff;
                    }
                    if (err < best_err) { best_err = err; best_u = (uint8_t) cand; }
                }
                sc_u8 = best_u;
                d = ue4m3_to_f32_host(sc_u8);
            }
            tot_err += best_err;
            if (out != nullptr) {
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[24 + half] = sc_u8;
                uint8_t * p = out + half * 12;
                for (int g = 0; g < 4; ++g) {
                    uint32_t c[4];
                    for (int i = 0; i < 4; ++i) {
                        int q = (int) std::lrintf(xh[g * 4 + i] * inv_d);
                        q = std::max(-32, std::min(31, q));
                        c[i] = enc6(q);
                    }
                    const uint32_t v = c[0] | (c[1] << 6) | (c[2] << 12) | (c[3] << 18);
                    p[g * 3 + 0] = (uint8_t) (v & 0xFFu);
                    p[g * 3 + 1] = (uint8_t) ((v >> 8) & 0xFFu);
                    p[g * 3 + 2] = (uint8_t) ((v >> 16) & 0xFFu);
                }
            }
        }
    }
    if (out_werr) *out_werr = tot_err;
}

void quantize_row_rocmfp6(const float * x, uint8_t * dst, int64_t K) {
    quantize_row_rocmfp6_w(x, dst, K, nullptr, nullptr);
}

// Quantize a single FP32 row (length K % 32 == 0) -> Q8_0 (34B per 32 weights) with optional weighted MSE scoring.
void quantize_row_q8_0_w(const float * x, uint8_t * dst, int64_t K,
                         const float * h_w = nullptr, double * out_werr = nullptr) {
    const int64_t nb = K / 32;
    double tot_err = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        const float * hb = h_w ? (h_w + b * 32) : nullptr;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(xb[i]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_fp16_host(d);
        const float d_eff = fp16_to_f32_host(dh);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t * out = dst ? (dst + (size_t) b * 34) : nullptr;
        if (out) std::memcpy(out, &dh, 2);
        int8_t * qs = out ? (int8_t *) (out + 2) : nullptr;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(xb[i] * inv_d);
            q = std::max(-127, std::min(127, q));
            if (qs) qs[i] = (int8_t) q;
            if (out_werr) {
                const double diff = (double) xb[i] - (double) q * (double) d_eff;
                const double w = hb ? (double) hb[i] : 1.0;
                tot_err += w * diff * diff;
            }
        }
    }
    if (out_werr) *out_werr = tot_err;
}

void quantize_row_q8_0(const float * x, uint8_t * dst, int64_t K) {
    quantize_row_q8_0_w(x, dst, K, nullptr, nullptr);
}

// Quantize a single FP32 row (length K % 256 == 0) -> ROCmTrellis Q2_T / Q3_T / Q4_T using Beam Viterbi.
// Bitstream matches cpu_dequant_trellis() and GPU k_dequant_trellis_to_bf16() BIT-FOR-BIT!
template <uint32_t K_BITS>
void quantize_row_trellis(const float * x, uint8_t * dst, int64_t K, int beam_w) {
    constexpr uint32_t NWORDS   = 1u + 8u * K_BITS;
    constexpr uint32_t N_SYM    = 1u << K_BITS;
    constexpr uint32_t SHIFT_IN = 14u - K_BITS;
    constexpr uint32_t PRE_MASK = (1u << SHIFT_IN) - 1u;
    const auto & lut = trellis_lut();
    const int B = std::max(1, std::min(beam_w, 64));

    struct BeamNode {
        float    err;
        uint16_t state;
        uint16_t parent;
        uint8_t  sym;
    };

    std::vector<BeamNode> cur(B), nxt_cand(B * N_SYM);
    std::vector<uint16_t> bt_parent(256 * (size_t) B);
    std::vector<uint8_t>  bt_sym(256 * (size_t) B);
    uint8_t best_syms[256];

    const int64_t nb = K / 256;
    for (int64_t bk = 0; bk < nb; ++bk) {
        const float * xb = x + bk * 256;
        // Scale estimate matching Gaussian trellis range (sigma * ~2.6 or amax / 110).
        double sq = 0.0;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            sq += (double) xb[i] * (double) xb[i];
            amax = std::max(amax, std::abs(xb[i]));
        }
        const float rms = (float) std::sqrt(sq / 256.0);
        // Trellis codebook std is ~36.9 in int8 units (mean 0, uniform-sum-of-4 Gaussian-like).
        float d_init = std::max(rms / 36.9f, amax / 120.0f);
        uint16_t dh  = f32_to_fp16_host(d_init);
        float d      = fp16_to_f32_host(dh);
        if (d <= 0.0f) {
            std::memset(dst + (size_t) bk * NWORDS * 4, 0, NWORDS * 4);
            continue;
        }
        const float inv_d = 1.0f / d;

        float target[256];
        for (int i = 0; i < 256; ++i) target[i] = xb[i] * inv_d;

        // Initialize beam at step 0 with zero initial prefix (state_pre = 0) or top-B initial prefixes.
        // Using state_pre = 0 for deterministic zero-padded w[0] upper bits; try B spread seeds for higher quality!
        int cur_n = 1;
        cur[0] = { 0.0f, 0u, 0u, 0u };
        uint16_t init_pre = 0;

        // First pick best single initial prefix + sym0 across small spread of prefixes (fits in w[0] bits [18+K_BITS..31]).
        {
            const uint32_t stride = std::max<uint32_t>(1u, (PRE_MASK + 1u) / 32u);
            int nc = 0;
            nxt_cand.clear();
            for (uint32_t pre = 0; pre <= PRE_MASK; pre += stride) {
                for (uint32_t sym = 0; sym < N_SYM; ++sym) {
                    const uint32_t st = pre | (sym << SHIFT_IN);
                    const float diff = target[0] - (float) lut[st];
                    nxt_cand.push_back({ diff * diff, (uint16_t) st, (uint16_t) pre, (uint8_t) sym });
                    ++nc;
                }
            }
            const int keep = std::min(B, nc);
            std::nth_element(nxt_cand.begin(), nxt_cand.begin() + keep, nxt_cand.end(),
                             [](const BeamNode & a, const BeamNode & b) { return a.err < b.err; });
            cur_n = keep;
            for (int k = 0; k < keep; ++k) {
                cur[k] = nxt_cand[k];
                bt_parent[k] = cur[k].parent; // stores initial prefix for j=0!
                bt_sym[k]    = cur[k].sym;
            }
        }

        // Steps j = 1..255
        for (int j = 1; j < 256; ++j) {
            const float tj = target[j];
            nxt_cand.clear();
            for (int b = 0; b < cur_n; ++b) {
                const uint32_t shifted = (uint32_t) cur[b].state >> K_BITS;
                const float base_err   = cur[b].err;
                for (uint32_t sym = 0; sym < N_SYM; ++sym) {
                    const uint32_t st = shifted | (sym << SHIFT_IN);
                    const float diff  = tj - (float) lut[st];
                    nxt_cand.push_back({ base_err + diff * diff, (uint16_t) st, (uint16_t) b, (uint8_t) sym });
                }
            }
            const int keep = std::min(B, (int) nxt_cand.size());
            std::nth_element(nxt_cand.begin(), nxt_cand.begin() + keep, nxt_cand.end(),
                             [](const BeamNode & a, const BeamNode & b) { return a.err < b.err; });
            cur_n = keep;
            for (int k = 0; k < keep; ++k) {
                cur[k] = nxt_cand[k];
                bt_parent[(size_t) j * (size_t) B + (size_t) k] = cur[k].parent;
                bt_sym[(size_t) j * (size_t) B + (size_t) k]    = cur[k].sym;
            }
        }

        // Backtrack minimum-error path
        int best_k = 0;
        for (int k = 1; k < cur_n; ++k) {
            if (cur[k].err < cur[best_k].err) best_k = k;
        }
        int idx = best_k;
        for (int j = 255; j >= 1; --j) {
            best_syms[j] = bt_sym[(size_t) j * (size_t) B + (size_t) idx];
            idx          = bt_parent[(size_t) j * (size_t) B + (size_t) idx];
        }
        best_syms[0] = bt_sym[(size_t) idx];
        init_pre     = bt_parent[(size_t) idx];

        // Closed-form optimal FP16 scale refinement for the chosen trellis sequence!
        double num = 0.0, den = 0.0;
        uint32_t st = init_pre;
        for (int j = 0; j < 256; ++j) {
            st = (j == 0) ? (init_pre | ((uint32_t) best_syms[0] << SHIFT_IN))
                          : ((st >> K_BITS) | ((uint32_t) best_syms[j] << SHIFT_IN));
            const double q = (double) lut[st];
            num += (double) xb[j] * q;
            den += q * q;
        }
        if (den > 1e-12 && num > 0.0) {
            dh = f32_to_fp16_host((float) (num / den));
        }

        // Pack exact bitstream: w[0] = dh | (init_pre << (18 + K_BITS)), w[1..NWORDS-1] = 256 x K_BITS symbols!
        uint32_t words[NWORDS];
        std::memset(words, 0, sizeof(words));
        words[0] = (uint32_t) dh | ((uint32_t) (init_pre & PRE_MASK) << (18u + K_BITS));
        for (uint32_t j = 0; j < 256u; ++j) {
            const uint32_t bp = 32u + j * K_BITS;
            const uint32_t wi = bp >> 5;
            const uint32_t sh = bp & 31u;
            const uint32_t sv = (uint32_t) best_syms[j];
            words[wi] |= (sv << sh);
            if (sh + K_BITS > 32u && wi + 1u < NWORDS) {
                words[wi + 1u] |= (sv >> (32u - sh));
            }
        }
        std::memcpy(dst + (size_t) bk * NWORDS * 4, words, sizeof(words));
    }
}

// CPU fallback for Q1_5_ROCMFPX (1.625 bpw, 52 B / 256, 2D vector trellis, 128 pairs x 3-bit symbols).
void quantize_row_trellis_q15(const float * x, uint8_t * dst, int64_t K, int beam_w) {
    constexpr uint32_t NWORDS   = 13u;
    constexpr uint32_t N_SYM    = 8u;
    constexpr uint32_t SHIFT_IN = 11u;
    constexpr uint32_t PRE_MASK = (1u << SHIFT_IN) - 1u;
    const auto & lut1 = trellis_lut();
    const auto & lut2 = trellis_lut2();
    const int B = std::max(1, std::min(beam_w, 64));

    struct BeamNode { float err; uint16_t state; uint16_t parent; uint8_t sym; };
    std::vector<BeamNode> cur(B), nxt_cand(B * N_SYM);
    std::vector<uint16_t> bt_parent(128 * (size_t) B);
    std::vector<uint8_t>  bt_sym(128 * (size_t) B);
    uint8_t best_syms[128];

    const int64_t nb = K / 256;
    for (int64_t bk = 0; bk < nb; ++bk) {
        const float * xb = x + bk * 256;
        double sq = 0.0;
        for (int i = 0; i < 256; ++i) sq += (double) xb[i] * (double) xb[i];
        const float rms = (float) std::sqrt(sq / 256.0);
        uint16_t dh = f32_to_fp16_host((rms * 0.935f) / 36.9f);
        float d     = fp16_to_f32_host(dh);
        if (!(d > 0.0f)) {
            std::memset(dst + (size_t) bk * NWORDS * 4, 0, NWORDS * 4);
            continue;
        }
        uint16_t init_pre = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const float inv_d = 1.0f / d;
            float target[256];
            for (int i = 0; i < 256; ++i) target[i] = xb[i] * inv_d;

            nxt_cand.clear();
            const uint32_t stride = std::max<uint32_t>(1u, (PRE_MASK + 1u) / 32u);
            for (uint32_t pre = 0; pre <= PRE_MASK; pre += stride) {
                for (uint32_t sym = 0; sym < N_SYM; ++sym) {
                    const uint32_t st = pre | (sym << SHIFT_IN);
                    const float e0 = target[0] - (float) lut1[st];
                    const float e1 = target[1] - (float) lut2[st];
                    nxt_cand.push_back({ e0 * e0 + e1 * e1, (uint16_t) st, (uint16_t) pre, (uint8_t) sym });
                }
            }
            int cur_n = std::min(B, (int) nxt_cand.size());
            std::nth_element(nxt_cand.begin(), nxt_cand.begin() + cur_n, nxt_cand.end(),
                             [](const BeamNode & a, const BeamNode & b) { return a.err < b.err; });
            for (int k = 0; k < cur_n; ++k) {
                cur[k] = nxt_cand[k];
                bt_parent[k] = cur[k].parent;
                bt_sym[k]    = cur[k].sym;
            }
            for (int j = 1; j < 128; ++j) {
                const float t0 = target[2 * j], t1 = target[2 * j + 1];
                nxt_cand.clear();
                for (int b = 0; b < cur_n; ++b) {
                    const uint32_t sh = (uint32_t) cur[b].state >> 3;
                    const float be = cur[b].err;
                    for (uint32_t sym = 0; sym < N_SYM; ++sym) {
                        const uint32_t st = sh | (sym << SHIFT_IN);
                        const float e0 = t0 - (float) lut1[st];
                        const float e1 = t1 - (float) lut2[st];
                        nxt_cand.push_back({ be + e0 * e0 + e1 * e1, (uint16_t) st, (uint16_t) b, (uint8_t) sym });
                    }
                }
                cur_n = std::min(B, (int) nxt_cand.size());
                std::nth_element(nxt_cand.begin(), nxt_cand.begin() + cur_n, nxt_cand.end(),
                                 [](const BeamNode & a, const BeamNode & b) { return a.err < b.err; });
                for (int k = 0; k < cur_n; ++k) {
                    cur[k] = nxt_cand[k];
                    bt_parent[(size_t) j * (size_t) B + (size_t) k] = cur[k].parent;
                    bt_sym[(size_t) j * (size_t) B + (size_t) k]    = cur[k].sym;
                }
            }
            int best_k = 0;
            for (int k = 1; k < cur_n; ++k) if (cur[k].err < cur[best_k].err) best_k = k;
            int idx = best_k;
            for (int j = 127; j >= 1; --j) {
                best_syms[j] = bt_sym[(size_t) j * (size_t) B + (size_t) idx];
                idx          = bt_parent[(size_t) j * (size_t) B + (size_t) idx];
            }
            best_syms[0] = bt_sym[(size_t) idx];
            init_pre     = bt_parent[(size_t) idx];

            double num = 0.0, den = 0.0;
            uint32_t st = init_pre;
            for (int j = 0; j < 128; ++j) {
                st = (j == 0) ? (init_pre | ((uint32_t) best_syms[0] << SHIFT_IN))
                              : ((st >> 3) | ((uint32_t) best_syms[j] << SHIFT_IN));
                const double q0 = (double) lut1[st], q1 = (double) lut2[st];
                num += (double) xb[2 * j] * q0 + (double) xb[2 * j + 1] * q1;
                den += q0 * q0 + q1 * q1;
            }
            if (den > 1e-12 && num > 0.0) {
                uint16_t ndh = f32_to_fp16_host((float) (num / den));
                float nd = fp16_to_f32_host(ndh);
                if (nd > 0.0f) { dh = ndh; d = nd; }
            }
        }
        uint32_t words[NWORDS] = {};
        words[0] = (uint32_t) dh | ((uint32_t) (init_pre & PRE_MASK) << 21u);
        for (uint32_t j = 0; j < 128u; ++j) {
            const uint32_t bp = 32u + j * 3u;
            const uint32_t wi = bp >> 5;
            const uint32_t sh = bp & 31u;
            const uint32_t sv = (uint32_t) best_syms[j];
            words[wi] |= (sv << sh);
            if (sh + 3u > 32u && wi + 1u < NWORDS) words[wi + 1u] |= (sv >> (32u - sh));
        }
        std::memcpy(dst + (size_t) bk * NWORDS * 4, words, sizeof(words));
    }
}

void dequant_row_trellis_host(const uint8_t * src, TensorType tt, int64_t K, float * dst) {
    const auto & lut1 = trellis_lut();
    const auto & lut2 = trellis_lut2();
    const int64_t nb = K / 256;
    const uint32_t nw = (tt == TensorType::Q1_5_ROCMFPX) ? 13u : 17u;
    const uint32_t * wp = (const uint32_t *) src;
    for (int64_t bk = 0; bk < nb; ++bk) {
        const uint32_t * w = wp + bk * nw;
        const float d = fp16_to_f32_host((uint16_t) (w[0] & 0xFFFFu));
        auto get_s14 = [&](uint32_t bp) -> uint32_t {
            const uint32_t wi = bp >> 5;
            const uint32_t sh = bp & 31u;
            uint32_t v = w[wi] >> sh;
            if (sh + 14u > 32u && wi + 1u < nw) v |= (w[wi + 1u] << (32u - sh));
            return v & 0x3FFFu;
        };
        if (tt == TensorType::Q1_5_ROCMFPX) {
            for (uint32_t j = 0; j < 128u; ++j) {
                const uint32_t st = get_s14(21u + j * 3u);
                dst[bk * 256 + 2 * j]     = d * (float) lut1[st];
                dst[bk * 256 + 2 * j + 1] = d * (float) lut2[st];
            }
        } else {
            for (uint32_t j = 0; j < 256u; ++j) {
                const uint32_t st = get_s14(20u + j * 2u);
                dst[bk * 256 + j] = d * (float) lut1[st];
            }
        }
    }
}

int parse_blk_layer_idx(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::atoi(name.substr(4, dot - 4).c_str());
}

bool is_sensitive_tensor(const std::string & name) {
    if (name.find("norm") != std::string::npos) return true;
    if (name.find("bias") != std::string::npos) return true;
    if (name.find("scale") != std::string::npos) return true;
    if (name.find("layer_scalar") != std::string::npos) return true;
    if (name.find("ffn_gate_inp") != std::string::npos) return true;
    if (name.find("exp_probs_b") != std::string::npos) return true;
    if (name.find("ssm_conv1d") != std::string::npos) return true;
    if (name.find("ssm_dt") != std::string::npos) return true;
    if (name.find("ssm_a") != std::string::npos) return true;
    if (name.find("ple_") != std::string::npos) return true;
    if (name.find("per_layer_token_embd") != std::string::npos) return true;
    return false;
}

bool should_preswizzle_tensor(const std::string & name, TensorType type, uint32_t n_dims, const int64_t ne[4]) {
    if (name == "token_embd.weight") return false; // row-indexed embedding table!
    if (name.find("per_layer_token_embd") != std::string::npos) return false;
    if (name.find("ssm_alpha") != std::string::npos) return false;
    if (name.find("ssm_beta.weight") != std::string::npos) return false;
    if (name.find("ffn_gate_inp") != std::string::npos) return false;
    if (name.find("_inject.weight") != std::string::npos) return false;
    if (name.find("attn_kv_b.weight") != std::string::npos) return false; // MLA W_kv_b consumed row-major!
    if (type != TensorType::Q1_5_ROCMFPX &&
        type != TensorType::Q2_T_ROCMFPX && type != TensorType::Q3_T_ROCMFPX &&
        type != TensorType::Q4_T_ROCMFPX && type != TensorType::Q4_0_ROCMI4 &&
        type != TensorType::Q4_16_UNIQ &&
        type != TensorType::Q4_0_ROCMFP4_FAST &&
        type != TensorType::Q2_0_ROCME8 && type != TensorType::Q2_0_ROCMFPX &&
        type != TensorType::Q6_0_ROCMFPX &&
        type != TensorType::MXFP4 &&
        type != TensorType::Q8_0 && type != TensorType::Q6_K) {
        return false;
    }
    return ((n_dims == 2 && ne[1] >= 16) || (n_dims == 3 && (ne[1] % 16 == 0)));
}

TensorType parse_quant_type(const std::string & s, bool & is_copy, int & hybrid_mode) {
    is_copy = false;
    hybrid_mode = 0;
    std::string u = s;
    for (char & c : u) c = (char) std::toupper((unsigned char) c);
    if (u == "COPY" || u == "REPACK" || u == "AUTO") { is_copy = true; return TensorType::UNKNOWN; }
    // Canonical Standardized ROCmFPX Quant Tiers (FPX-1.8, FPX-2, FPX-3, FPX-4, FPX-4-HQ, FPX-6, FPX-8)
    // plus full backward-compatible legacy & raw-codec aliases:
    if (u == "FPX-1.8" || u == "FPX_1.8" || u == "FPX18" || u == "FPX-1.85" ||
        u == "DS41_TRELLIS" || u == "DS41-TRELLIS" || u == "DS41_T172" || u == "ROCMFPX_T172" || u == "T172") {
        hybrid_mode = 3;
        return TensorType::Q1_5_ROCMFPX;
    }
    if (u == "FPX-2.75" || u == "FPX_2.75" || u == "FPX275" ||
        u == "NC_TRELLIS_275" || u == "NC-TRELLIS-275" || u == "TRELLIS_275" || u == "TRELLIS-2.75") {
        hybrid_mode = 4;
        return TensorType::Q2_T_ROCMFPX;
    }
    if (u == "FPX-2" || u == "FPX_2" || u == "FPX2" ||
        u == "ROCME8_MOE" || u == "ROCME8-MOE" || u == "HYBRID_E8_ALL" || u == "E8_MOE") {
        hybrid_mode = 2;
        return TensorType::Q4_0_ROCMI4;
    }
    if (u == "FPX-3" || u == "FPX_3" || u == "FPX3" ||
        u == "HYBRID_I4_E8" || u == "HYBRID-I4-E8" || u == "HYBRID_E8_I4" || u == "I4_E8") {
        hybrid_mode = 1;
        return TensorType::Q4_0_ROCMI4;
    }
    if (u == "FPX-4" || u == "FPX_4" || u == "FPX4" ||
        u == "Q4_0_ROCMI4" || u == "ROCMI4" || u == "Q4_I4") return TensorType::Q4_0_ROCMI4;
    if (u == "UNIQ-4" || u == "UNIQ4" || u == "Q4_16_UNIQ" || u == "SQ4_16" || u == "FPX-4.5") return TensorType::Q4_16_UNIQ;
    if (u == "FPX-4-HQ" || u == "FPX_4_HQ" || u == "FPX4-HQ" || u == "FPX4HQ" ||
        u == "Q4_T_ROCMFPX" || u == "Q4_T" || u == "TRELLIS4") return TensorType::Q4_T_ROCMFPX;
    if (u == "FPX-6" || u == "FPX_6" || u == "FPX6" ||
        u == "Q6_0_ROCMFPX" || u == "ROCMFP6" || u == "Q6_FP6") return TensorType::Q6_0_ROCMFPX;
    if (u == "FPX-8" || u == "FPX_8" || u == "FPX8" || u == "Q8_0") return TensorType::Q8_0;
    // Raw low-level codec names (kept for advanced / research usage):
    if (u == "Q2_0_ROCME8" || u == "ROCME8" || u == "Q2_E8") return TensorType::Q2_0_ROCME8;
    if (u == "Q3_T_ROCMFPX" || u == "Q3_T" || u == "TRELLIS3") return TensorType::Q3_T_ROCMFPX;
    if (u == "Q2_T_ROCMFPX" || u == "Q2_T" || u == "TRELLIS2") return TensorType::Q2_T_ROCMFPX;
    if (u == "Q1_5_ROCMFPX" || u == "Q1_5" || u == "TRELLIS15") return TensorType::Q1_5_ROCMFPX;
    return TensorType::UNKNOWN;
}

const char * st_dtype_for(TensorType t, bool swizzled) {
    if (!swizzled) {
        if (t == TensorType::F32)  return "F32";
        if (t == TensorType::F16)  return "F16";
        if (t == TensorType::BF16) return "BF16";
    }
    return "U8";
}

struct OutputPlanItem {
    std::string name;
    const GgufTensorInfo * src_ti = nullptr; // null for synthetic metadata/vocab/sign blobs
    std::vector<uint8_t>   inline_bytes;     // non-empty for synthetic blobs
    TensorType out_type = TensorType::F32;
    uint32_t   n_dims   = 1;
    int64_t    ne[4]    = { 1, 1, 1, 1 };
    bool       will_quantize       = false;
    bool       will_hadamard       = false;
    bool       will_preswizzle     = false;
    bool       has_companion_scale = false;
    bool       is_scale_for_prev   = false;
    uint64_t   rel_begin = 0;
    uint64_t   rel_end   = 0;
    const char * st_dtype = "U8";
};

void print_usage() {
    std::printf(
        "rocmfpx-quantize - Native Pre-Swizzled ROCmFPX .safetensors Quantizer & Repacker (MIT)\n"
        "Usage:\n"
        "  rocmfpx-quantize -i <input.gguf|input.safetensors|hf_dir> -o <out.safetensors> [options]\n"
        "Standard ROCmFPX Quant Tiers (-t / --type):\n"
        "  FPX-1.8                 ~1.85 bpw | Frontier 400B-600B+ MoEs (Trellis Q1_5/Q2_T MoE + Q6_0 trunk)\n"
        "  FPX-2.75                ~2.55 bpw | 14-bit Trellis MoE hybrid (Q3_T sensitive + Q2_T MoE, 100%% 32GB VRAM NemoChonk)\n"
        "  FPX-2                   ~2.50 bpw | Large MoEs (E8-lattice Q2_0_ROCME8 MoE + Q4_0_ROCMI4 trunk + Q8_0 core)\n"
        "  FPX-3                   ~3.05 bpw | High-throughput balanced (Q2_0_ROCME8 gate/up + Q4_0_ROCMI4 down/trunk)\n"
        "  FPX-4                   ~4.25 bpw | Everyday sweet spot: max speed native AMD INT4 (Q4_0_ROCMI4 + Q8_0 core)\n"
        "  UNIQ-4 (plugin)         ~4.50 bpw | External UniQ plugin via ROCMFPX_UNIQ_PLUGIN / libuniq_quant.so (Q4_16_UNIQ)\n"
        "  FPX-4-HQ                ~4.30 bpw | Near-lossless 4-bit ROCmTrellis codebook (Q4_T_ROCMFPX + Q8_0 core)\n"
        "  FPX-6                   ~6.25 bpw | High-precision branchless SWAR 6-bit (Q6_0_ROCMFPX + Q8_0 core)\n"
        "  FPX-8                   ~8.50 bpw | Near-lossless reference / drafters (Q8_0 pre-swizzled)\n"
        "  copy                    Lossless repack (GGUF/HF -> pre-swizzled AMD_TILE16_SWIZ .safetensors)\n"
        "  (Legacy/raw codec aliases also accepted: DS41_TRELLIS, ROCME8_MOE, HYBRID_I4_E8, Q4_0_ROCMI4, Q4_T_ROCMFPX, Q3_T_ROCMFPX, Q2_T_ROCMFPX, Q1_5_ROCMFPX, Q2_0_ROCME8, Q6_0_ROCMFPX, Q8_0)\n"
        "Options:\n"
        "  -i, --input <path>      Input GGUF, .safetensors file, or Hugging Face model directory\n"
        "  -o, --output <path>     Output pre-swizzled ROCmFPX .safetensors file\n"
        "  -t, --type <tier|fmt>   Standard tier (FPX-1.8..FPX-8, copy) or raw codec alias\n"
        "  --ple <path>            Attach external GGUF PLE/Engram shard (allows skipping missing split PLE shard)\n"
        "  --skip-ple              Do not emit per_layer_token_embd.weight in output (reuse external --ple shard)\n"
        "  --imatrix <path>        Optional FPXI0001 calibration importance matrix for Hessian-weighted quant\n"
        "  --error-budget-gb <GB>  Rank every neuron/group by 512K-token error & promote top groups to Q6_0_ROCMFPX up to GB\n"
        "  --uniq-opt              (External UniQ plugin) Enable per-expert transform via libuniq_quant.so\n"
        "  --uniq-budget-gb <GB>   (External UniQ plugin) Budgeted 4-rung allocation (Q4->Q4_16->Q6->Q8) via libuniq_quant.so\n"
        "  --bf16-core             (External UniQ plugin) Keep always-active core (attn/ssm/hc/shexp/lm_head) in source BF16/F16\n"
        "  --error-report <json>   Optional JSON output path for 512K-token per-neuron/group error ranking report\n"
        "  --gpu <id>              GPU device ID for accelerated Viterbi Trellis quantization (-1=CPU, default: GPU 1 if >=2 GPUs else 0)\n"
        "  --verify-gpu-viterbi    Run fast GPU Viterbi SQNR + preswizzle parity check on input model and exit\n"
        "  --hadamard <0|256>      Enable Prism Hadamard-256 weight rotation when quantizing (default 0)\n"
        "  --trellis-beam <N>      Viterbi beam width for Q2_T/Q3_T/Q4_T (default 8, higher = better PPL)\n"
        "  --no-preswizzle         Store weights row-major instead of AMD_TILE16_SWIZ\n"
        "  --lm-head-q4            Quantize output.weight (LM head) to Q4_0_ROCMI4 instead of Q8_0 (~2x faster LM head)\n"
        "  --threads <N>           CPU worker threads (default hardware_concurrency)\n"
        "  --json-progress         Emit newline-delimited JSON progress events for Web UI\n"
    );
}

const RocmfpxUniqPluginAPI * load_uniq_plugin(const char * argv0, std::string & loaded_from) {
    std::vector<std::string> candidates;
    if (const char * env_p = std::getenv("ROCMFPX_UNIQ_PLUGIN"); env_p && *env_p) {
        candidates.emplace_back(env_p);
    }
    if (argv0 && *argv0) {
        std::filesystem::path self_dir = std::filesystem::path(argv0).parent_path();
        if (!self_dir.empty()) {
#ifdef _WIN32
            candidates.push_back((self_dir / "uniq_quant.dll").string());
#else
            candidates.push_back((self_dir / "libuniq_quant.so").string());
#endif
        }
    }
#ifdef _WIN32
    candidates.emplace_back("uniq_quant.dll");
#else
    candidates.emplace_back("libuniq_quant.so");
#endif

    for (const std::string & cand : candidates) {
        if (cand.empty()) continue;
#ifdef _WIN32
        HMODULE h = ::LoadLibraryA(cand.c_str());
        if (!h) continue;
        auto fn = reinterpret_cast<RocmfpxUniqPluginGetApiFn>(::GetProcAddress(h, ROCMFPX_UNIQ_PLUGIN_ENTRY_SYMBOL));
#else
        void * h = ::dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto fn = reinterpret_cast<RocmfpxUniqPluginGetApiFn>(::dlsym(h, ROCMFPX_UNIQ_PLUGIN_ENTRY_SYMBOL));
#endif
        if (!fn) continue;
        const RocmfpxUniqPluginAPI * api = fn();
        if (api &&
            api->abi_version == ROCMFPX_UNIQ_PLUGIN_ABI_VERSION &&
            api->quantize_row_uniq4_16 &&
            api->compute_expert_transform &&
            api->solve_mckp_4rung &&
            api->plane_scale_grid &&
            api->classify_core_tier) {
            loaded_from = cand;
            return api;
        }
    }
    return nullptr;
}

} // namespace

int main(int argc, char ** argv) {
    std::string in_path;
    std::string out_path;
    std::string ple_path;
    std::string imatrix_path;
    std::string error_report_path;
    double error_budget_gb = 0.0;
    double uniq_budget_gb  = 0.0;
    bool   uniq_opt        = false;
    bool   bf16_core       = false;
    std::string type_str = "auto";
    int hadamard_blk = 0;
    int trellis_beam = 8;
    int gpu_dev = -2; // -2 = auto (GPU 1 if >=2 GPUs else GPU 0), -1 = CPU only
    bool do_preswizzle = true;
    bool lm_head_q4    = false;
    bool skip_ple      = false;
    bool verify_gpu    = false;
    int n_threads = (int) std::max<unsigned>(1u, std::thread::hardware_concurrency());
    bool json_progress = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if ((a == "-i" || a == "--input") && need(1))   in_path = argv[++i];
        else if ((a == "-o" || a == "--output") && need(1))  out_path = argv[++i];
        else if ((a == "-t" || a == "--type") && need(1))    type_str = argv[++i];
        else if (a == "--ple" && need(1))                    ple_path = argv[++i];
        else if (a == "--skip-ple")                          skip_ple = true;
        else if (a == "--imatrix" && need(1))                imatrix_path = argv[++i];
        else if (a == "--error-budget-gb" && need(1))        error_budget_gb = std::atof(argv[++i]);
        else if (a == "--uniq-budget-gb" && need(1))         { uniq_budget_gb = std::atof(argv[++i]); uniq_opt = true; }
        else if (a == "--uniq-opt")                          uniq_opt = true;
        else if (a == "--bf16-core")                         bf16_core = true;
        else if (a == "--error-report" && need(1))           error_report_path = argv[++i];
        else if (a == "--gpu" && need(1))                    gpu_dev = std::atoi(argv[++i]);
        else if (a == "--verify-gpu-viterbi")                verify_gpu = true;
        else if (a == "--hadamard" && need(1))               hadamard_blk = std::atoi(argv[++i]);
        else if (a == "--trellis-beam" && need(1))           trellis_beam = std::max(1, std::atoi(argv[++i]));
        else if (a == "--no-preswizzle")                     do_preswizzle = false;
        else if (a == "--lm-head-q4")                        lm_head_q4 = true;
        else if (a == "--threads" && need(1))                n_threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--json-progress")                     json_progress = true;
    }

    if (gpu_dev == -2) {
        const int ng = gpu_quantize_trellis_device_count();
        gpu_dev = (ng >= 2) ? 1 : (ng == 1 ? 0 : -1);
    }

    if (in_path.empty() || (!verify_gpu && out_path.empty())) {
        print_usage();
        return 1;
    }

    bool copy_mode = false;
    int hybrid_mode = 0;
    TensorType req_type = verify_gpu ? TensorType::Q1_5_ROCMFPX : parse_quant_type(type_str, copy_mode, hybrid_mode);
    if (!verify_gpu && !copy_mode && req_type == TensorType::UNKNOWN) {
        std::fprintf(stderr, "rocmfpx-quantize: unknown target type '%s'\n", type_str.c_str());
        return 1;
    }

    const RocmfpxUniqPluginAPI * uniq_api = nullptr;
    std::string uniq_plugin_path;
    if (!verify_gpu && !copy_mode &&
        (req_type == TensorType::Q4_16_UNIQ || uniq_opt || uniq_budget_gb > 0.0)) {
        uniq_api = load_uniq_plugin(argc > 0 ? argv[0] : "", uniq_plugin_path);
        if (!uniq_api) {
            std::fprintf(
                stderr,
                "rocmfpx-quantize: UniQ runtime kernels (Q4_16_UNIQ) are built into rocmfpx-engine,\n"
                "                  but UniQ quantization requires the external plugin library (`libuniq_quant.so`).\n"
                "                  Set ROCMFPX_UNIQ_PLUGIN=/path/to/libuniq_quant.so or place it next to rocmfpx-quantize.\n");
            return 2;
        }
        std::fprintf(stderr, "rocmfpx-quantize: loaded external plugin %s (%s) from %s\n",
                     uniq_api->quantizer_name ? uniq_api->quantizer_name : "UniQ",
                     uniq_api->license_str    ? uniq_api->license_str    : "unknown",
                     uniq_plugin_path.c_str());
    }

    // Native Mistral 5 / NemoChonk-Nano-95B-A7B direct safetensors -> rocmfpx_v1 packer!
    // Keeps ALL 28+1 layers x 512 routed MoE experts 100% BIT-EXACT LOSSLESS native MXFP4 (AMD_TILE16_SWIZ),
    // quantizes 2D trunk weights to Q8_0 (AMD_TILE16_SWIZ), keeps norms/gates/conv/wide-residual in F32,
    // and embeds Tekken v15 vocabulary directly in one self-contained .safetensors file.
    {
        std::error_code ec;
        const std::string params_p = in_path + "/params.json";
        const std::string idx_p    = in_path + "/consolidated.safetensors.index.json";
        if (std::filesystem::is_directory(std::filesystem::path(in_path), ec) &&
            std::filesystem::exists(std::filesystem::path(params_p), ec) &&
            std::filesystem::exists(std::filesystem::path(idx_p), ec)) {
            auto read_all_str = [](const std::string & p, std::string & out) -> bool {
                std::ifstream f(p, std::ios::binary);
                if (!f) return false;
                f.seekg(0, std::ios::end);
                const std::streamoff sz = f.tellg();
                if (sz <= 0) return false;
                out.resize((size_t) sz);
                f.seekg(0, std::ios::beg);
                return (bool) f.read(out.data(), sz);
            };
            std::string params_raw, idx_raw;
            if (!read_all_str(params_p, params_raw) || !read_all_str(idx_p, idx_raw)) {
                std::fprintf(stderr, "rocmfpx-quantize: failed reading Mistral params.json / index.json\n");
                return 1;
            }
            Json jpar, jidx;
            if (!JsonParser(params_raw).parse(jpar) || !jpar.is_obj() ||
                !JsonParser(idx_raw).parse(jidx) || !jidx.is_obj()) {
                std::fprintf(stderr, "rocmfpx-quantize: invalid JSON in Mistral params.json / index.json\n");
                return 1;
            }
            const std::string pat = jpar.str_or("hybrid_layer_pattern", "");
            if (pat.empty()) {
                std::fprintf(stderr, "rocmfpx-quantize: params.json missing hybrid_layer_pattern\n");
                return 1;
            }

            // Build ModelConfig from params.json
            ModelConfig nc;
            nc.architecture = "nemochonk";
            nc.name         = "NemoChonk-Nano-95B-A7B";
            nc.is_nemochonk = true;
            nc.n_embd       = (uint32_t) jpar.int_or("dim", 3072);
            nc.n_ff         = (uint32_t) jpar.int_or("hidden_dim", 12288);
            nc.n_head       = (uint32_t) jpar.int_or("n_heads", 16);
            nc.n_head_kv    = (uint32_t) jpar.int_or("n_kv_heads", 1);
            nc.head_dim_k   = (uint32_t) jpar.int_or("head_dim", 256);
            nc.head_dim_v   = nc.head_dim_k;
            nc.n_vocab      = (uint32_t) jpar.int_or("vocab_size", 262144);
            nc.n_ctx_train  = (uint32_t) jpar.int_or("max_position_embeddings", 1048576);
            nc.rms_eps      = (float) jpar.num_or("norm_eps", 1e-5);
            nc.tied_embeddings = jpar.bool_or("tied_embeddings", false);
            nc.nc_clamp_scale  = (float) jpar.num_or("squared_relu_tanh_clamp_scale", 16.0);
            if (const Json * dsa = jpar.get("dsa"); dsa && dsa->is_obj()) {
                nc.index_topk      = (uint32_t) dsa->int_or("topk", 2048);
                nc.index_n_heads   = (uint32_t) dsa->int_or("n_heads", 4);
                nc.index_head_dim  = (uint32_t) dsa->int_or("head_dim", 128);
                nc.nc_idx_norm_eps = (float) dsa->num_or("norm_eps", 1e-6);
            }
            if (const Json * moe = jpar.get("moe"); moe && moe->is_obj()) {
                nc.n_expert                  = (uint32_t) moe->int_or("num_experts", 512);
                nc.n_expert_used             = (uint32_t) moe->int_or("num_experts_per_tok", 10);
                nc.n_ff_exp                  = (uint32_t) moe->int_or("expert_hidden_dim", 4096);
                nc.n_ff_shexp                = nc.n_ff_exp * (uint32_t) moe->int_or("num_shared_experts", 1);
                nc.routed_expert_hidden_size = (uint32_t) moe->int_or("expert_latent_dim", 768);
                nc.moe_routed_scale          = (float) moe->num_or("routed_scale", 3.16);
                nc.moe_use_sigmoid           = true;
                nc.moe_norm_topk_prob        = true;
            }
            if (const Json * gdp = jpar.get("gdp"); gdp && gdp->is_obj()) {
                nc.nc_gdp_qk_heads = (uint32_t) gdp->int_or("n_qk_heads", 24);
                nc.nc_gdp_v_heads  = (uint32_t) gdp->int_or("n_v_heads", 24);
                nc.nc_gdp_qk_hd    = (uint32_t) gdp->int_or("qk_head_dim", 128);
                nc.nc_gdp_v_hd     = (uint32_t) gdp->int_or("v_head_dim", 64);
                nc.nc_gdp_conv_k   = (uint32_t) gdp->int_or("conv_kernel_size", 4);
                nc.nc_gdp_num_hh   = (uint32_t) gdp->int_or("num_householder", 3);
            }
            if (const Json * res = jpar.get("residual"); res && res->is_obj()) {
                if (const Json * wr = res->get("wide_residual"); wr && wr->is_obj()) {
                    nc.nc_num_residuals = (uint32_t) wr->int_or("num_residuals", 3);
                    if (const Json * ret = wr->get("retention"); ret && ret->is_obj()) {
                        nc.nc_max_forget = (float) ret->num_or("max_forget", 0.1);
                    }
                }
            }
            nc.nc_has_mtp = (jpar.get("mtp") != nullptr && jpar.get("mtp")->is_obj());

            struct NcBlockSpec { int block; int mixer_sub; int ffn_sub; uint8_t mixer; uint8_t ffn; };
            std::vector<NcBlockSpec> blocks;
            for (size_t i = 0; i < pat.size(); ++i) {
                char ch = pat[i];
                if (ch == 'M' || ch == '*') {
                    blocks.push_back({ (int) blocks.size(), (int) i, -1, (uint8_t) (ch == '*' ? 1 : 0), 0 });
                } else if (ch == '-' || ch == 'E') {
                    blocks.back().ffn     = (uint8_t) (ch == 'E' ? 2 : 1);
                    blocks.back().ffn_sub = (int) i;
                }
            }
            nc.n_layer     = (uint32_t) blocks.size();
            nc.n_layer_all = nc.n_layer;
            nc.n_layer_nextn = nc.nc_has_mtp ? 1u : 0u;
            nc.nc_block_mixer.resize(blocks.size());
            nc.nc_block_ffn.resize(blocks.size());
            for (size_t i = 0; i < blocks.size(); ++i) {
                nc.nc_block_mixer[i] = blocks[i].mixer;
                nc.nc_block_ffn[i]   = blocks[i].ffn;
            }

            // Load Tekken v15 tokenizer
            SimpleTokenizer tok;
            if (!load_tekken_json_file(in_path + "/tekken.json", nc, tok)) {
                std::fprintf(stderr, "rocmfpx-quantize: failed to parse %s/tekken.json\n", in_path.c_str());
                return 1;
            }

            // Mmap all official shards and build raw tensor lookup table
            struct RawShard { int fd = -1; void * base = nullptr; size_t sz = 0; uint64_t data_off = 0; };
            struct RawTensor { int shard = 0; uint64_t abs_off = 0; size_t nbytes = 0; std::string dt; std::vector<int64_t> sh; };
            std::vector<RawShard> rshards;
            std::unordered_map<std::string, int> fn_to_idx;
            std::unordered_map<std::string, RawTensor> rmap;

            const Json * wm = jidx.get("weight_map");
            if (!wm || !wm->is_obj()) { std::fprintf(stderr, "rocmfpx-quantize: missing weight_map\n"); return 1; }
            std::vector<std::string> shard_fns;
            for (const auto & v : wm->vals) {
                if (v.is_str() && fn_to_idx.find(v.sval) == fn_to_idx.end()) {
                    fn_to_idx[v.sval] = (int) shard_fns.size();
                    shard_fns.push_back(v.sval);
                }
            }
            auto cleanup_shards = [&]() {
                for (auto & s : rshards) {
                    if (s.base) fpx::unmap(s.base, s.sz);
                    if (s.fd >= 0) fpx::close_file(s.fd);
                }
            };
            for (size_t si = 0; si < shard_fns.size(); ++si) {
                const std::string sp = in_path + "/" + shard_fns[si];
                RawShard rs;
                rs.fd = fpx::open_read(sp.c_str());
                if (rs.fd < 0) { std::fprintf(stderr, "rocmfpx-quantize: failed open %s\n", sp.c_str()); cleanup_shards(); return 1; }
                const int64_t fsz = fpx::file_size(rs.fd);
                rs.sz = (size_t) fsz;
                rs.base = fpx::map_read(rs.fd, rs.sz);
                if (!rs.base) { fpx::close_file(rs.fd); cleanup_shards(); return 1; }
                uint64_t hl = 0;
                std::memcpy(&hl, rs.base, 8);
                rs.data_off = 8 + hl;
                std::string hs((const char *) rs.base + 8, (size_t) hl);
                Json hdr;
                if (!JsonParser(hs).parse(hdr) || !hdr.is_obj()) { cleanup_shards(); return 1; }
                for (size_t k = 0; k < hdr.keys.size(); ++k) {
                    if (hdr.keys[k] == "__metadata__") continue;
                    const Json & ent = hdr.vals[k];
                    const Json * offs = ent.get("data_offsets");
                    const Json * shp  = ent.get("shape");
                    if (!offs || !offs->is_arr() || offs->arr.size() != 2 || !shp || !shp->is_arr()) continue;
                    RawTensor rt;
                    rt.shard   = (int) si;
                    rt.abs_off = rs.data_off + (uint64_t) offs->arr[0].ival;
                    rt.nbytes  = (size_t) (offs->arr[1].ival - offs->arr[0].ival);
                    rt.dt      = ent.str_or("dtype", "");
                    for (const auto & d : shp->arr) rt.sh.push_back(d.ival);
                    rmap.emplace(hdr.keys[k], std::move(rt));
                }
                rshards.push_back(rs);
            }

            // Output plan for NemoChonk rocmfpx_v1
            enum class NcSrcKind : uint8_t { INLINE_BYTES = 0, F32_CONVERT = 1, Q8_LINEAR = 2, MXFP4_EXPS = 3 };
            struct NcOutItem {
                std::string name;
                NcSrcKind   kind = NcSrcKind::F32_CONVERT;
                std::string src_key;     // single source tensor key (F32_CONVERT / Q8_LINEAR)
                std::string exp_prefix;  // prefix for 512 experts e.g. "layers.5.experts."
                std::string exp_which;   // "w1" or "w2"
                TensorType  out_type = TensorType::F32;
                uint32_t    n_dims = 1;
                int64_t     ne[4]  = { 1, 1, 1, 1 };
                bool        preswizzle = false;
                const char * st_dtype = "F32";
                std::vector<uint8_t> inline_bytes;
                uint64_t    rel_begin = 0;
                uint64_t    rel_end   = 0;
            };
            std::vector<NcOutItem> plan;
            plan.reserve(1024);

            auto add_f32 = [&](const std::string & dst_name, const std::string & src_name) -> bool {
                auto it = rmap.find(src_name);
                if (it == rmap.end()) {
                    std::fprintf(stderr, "rocmfpx-quantize: missing required tensor %s\n", src_name.c_str());
                    return false;
                }
                const auto & rt = it->second;
                NcOutItem item;
                item.name     = dst_name;
                item.kind     = NcSrcKind::F32_CONVERT;
                item.src_key  = src_name;
                item.out_type = TensorType::F32;
                item.st_dtype = "F32";
                item.n_dims   = (uint32_t) std::min<size_t>(rt.sh.size(), 4);
                size_t elems  = 1;
                for (uint32_t d = 0; d < item.n_dims; ++d) {
                    item.ne[d] = rt.sh[item.n_dims - 1 - d]; // reverse PyTorch -> GGML ne[0]=K
                    elems *= (size_t) item.ne[d];
                }
                item.rel_end = elems * 4ull;
                plan.push_back(std::move(item));
                return true;
            };
            auto add_q8 = [&](const std::string & dst_name, const std::string & src_name, bool swiz) -> bool {
                auto it = rmap.find(src_name);
                if (it == rmap.end()) {
                    std::fprintf(stderr, "rocmfpx-quantize: missing required tensor %s\n", src_name.c_str());
                    return false;
                }
                const auto & rt = it->second;
                if (rt.sh.size() != 2 || (rt.sh[1] % 32 != 0)) {
                    return add_f32(dst_name, src_name);
                }
                NcOutItem item;
                item.name       = dst_name;
                item.kind       = NcSrcKind::Q8_LINEAR;
                item.src_key    = src_name;
                item.out_type   = TensorType::Q8_0;
                item.n_dims     = 2;
                item.ne[0]      = rt.sh[1]; // K
                item.ne[1]      = rt.sh[0]; // M
                item.preswizzle = swiz && do_preswizzle && (item.ne[1] >= 16);
                item.st_dtype   = "U8";
                const int64_t rows = item.preswizzle ? ((item.ne[1] + 15) & ~15ll) : item.ne[1];
                item.rel_end    = (uint64_t) rows * (uint64_t) row_nbytes(TensorType::Q8_0, item.ne[0]);
                plan.push_back(std::move(item));
                return true;
            };
            auto add_mxfp4_exps = [&](const std::string & dst_name, const std::string & exp_pfx,
                                      const std::string & which, int64_t K, int64_t M, int64_t E) -> bool {
                const std::string probe_w = exp_pfx + "0." + which + ".weight";
                const std::string probe_s = exp_pfx + "0." + which + ".weight_scale";
                if (rmap.find(probe_w) == rmap.end() || rmap.find(probe_s) == rmap.end()) {
                    std::fprintf(stderr, "rocmfpx-quantize: missing MXFP4 expert tensor %s\n", probe_w.c_str());
                    return false;
                }
                NcOutItem item;
                item.name       = dst_name;
                item.kind       = NcSrcKind::MXFP4_EXPS;
                item.exp_prefix = exp_pfx;
                item.exp_which  = which;
                item.out_type   = TensorType::MXFP4;
                item.n_dims     = 3;
                item.ne[0]      = K;
                item.ne[1]      = M;
                item.ne[2]      = E;
                item.preswizzle = do_preswizzle && ((M % 16) == 0);
                item.st_dtype   = "U8";
                item.rel_end    = (uint64_t) E * (uint64_t) M * (uint64_t) row_nbytes(TensorType::MXFP4, K);
                plan.push_back(std::move(item));
                return true;
            };

            bool ok_plan = true;
            // Global tensors
            ok_plan &= add_q8("token_embd.weight", "tok_embeddings.weight", /*swiz=*/false);
            ok_plan &= add_f32("output_norm.weight", "norm.weight");
            ok_plan &= add_f32("wide_readout.read_logit", "wide_residual_readout.read_logit");
            ok_plan &= add_q8("output.weight", "output.weight", /*swiz=*/true);

            // 40 decoder blocks
            for (const auto & b : blocks) {
                const std::string bp = "blk." + std::to_string(b.block) + ".";
                const std::string mp = "layers." + std::to_string(b.mixer_sub) + ".";
                ok_plan &= add_f32(bp + "attn_norm.weight", mp + "attention_norm.weight");
                ok_plan &= add_f32(bp + "attn_wr.read_logit", mp + "attention_connection.reader.read_logit");
                ok_plan &= add_f32(bp + "attn_wr.write_logit", mp + "attention_connection.writer.write_logit");
                ok_plan &= add_f32(bp + "attn_wr.retention_logit", mp + "attention_connection.writer.discount.retention_logit");

                if (b.mixer == 0) {
                    // GDP
                    ok_plan &= add_q8(bp + "gdp_wq.weight", mp + "attention.wq.weight", true);
                    ok_plan &= add_q8(bp + "gdp_wk.weight", mp + "attention.wk.weight", true);
                    ok_plan &= add_q8(bp + "gdp_wv.weight", mp + "attention.wv.weight", true);
                    ok_plan &= add_q8(bp + "gdp_wo_gate.weight", mp + "attention.wo_gate.weight", true);
                    ok_plan &= add_q8(bp + "gdp_wo.weight", mp + "attention.wo.weight", true);
                    ok_plan &= add_f32(bp + "gdp_w_decay.weight", mp + "attention.w_decay.weight");
                    ok_plan &= add_f32(bp + "gdp_w_beta.weight", mp + "attention.w_beta.weight");
                    ok_plan &= add_f32(bp + "gdp_q_conv1d.weight", mp + "attention.q_conv1d.weight");
                    ok_plan &= add_f32(bp + "gdp_k_conv1d.weight", mp + "attention.k_conv1d.weight");
                    ok_plan &= add_f32(bp + "gdp_v_conv1d.weight", mp + "attention.v_conv1d.weight");
                    ok_plan &= add_f32(bp + "gdp_o_norm.weight", mp + "attention.o_norm.weight");
                    ok_plan &= add_f32(bp + "gdp_a_log", mp + "attention.decay.A_log");
                    ok_plan &= add_f32(bp + "gdp_dt_bias", mp + "attention.decay.dt_bias");
                } else {
                    // DSA Sparse MQA
                    ok_plan &= add_q8(bp + "dsa_wq.weight", mp + "attention.wq.weight", true);
                    ok_plan &= add_q8(bp + "dsa_wk.weight", mp + "attention.wk.weight", true);
                    ok_plan &= add_q8(bp + "dsa_wv.weight", mp + "attention.wv.weight", true);
                    ok_plan &= add_q8(bp + "dsa_wo.weight", mp + "attention.wo.weight", true);
                    ok_plan &= add_f32(bp + "idx_q_in_norm.weight", mp + "attention.indexer.q_input_norm.weight");
                    ok_plan &= add_f32(bp + "idx_q_in_norm.bias", mp + "attention.indexer.q_input_norm.bias");
                    ok_plan &= add_f32(bp + "idx_k_norm.weight", mp + "attention.indexer.k_norm.weight");
                    ok_plan &= add_f32(bp + "idx_k_norm.bias", mp + "attention.indexer.k_norm.bias");
                    ok_plan &= add_q8(bp + "idx_wq_b.weight", mp + "attention.indexer.wq_b.weight", true);
                    ok_plan &= add_q8(bp + "idx_wk.weight", mp + "attention.indexer.wk.weight", true);
                    ok_plan &= add_f32(bp + "idx_w_proj.weight", mp + "attention.indexer.weights_proj.weight");
                }

                if (b.ffn == 1) {
                    const std::string fp = "layers." + std::to_string(b.ffn_sub) + ".";
                    ok_plan &= add_f32(bp + "ffn_norm.weight", fp + "ffn_norm.weight");
                    ok_plan &= add_f32(bp + "ffn_wr.read_logit", fp + "ffn_connection.reader.read_logit");
                    ok_plan &= add_f32(bp + "ffn_wr.write_logit", fp + "ffn_connection.writer.write_logit");
                    ok_plan &= add_f32(bp + "ffn_wr.retention_logit", fp + "ffn_connection.writer.discount.retention_logit");
                    ok_plan &= add_q8(bp + "ffn_w1.weight", fp + "ffn.ffn.w1.weight", true);
                    ok_plan &= add_q8(bp + "ffn_w2.weight", fp + "ffn.ffn.w2.weight", true);
                } else if (b.ffn == 2) {
                    ok_plan &= add_f32(bp + "ffn_norm.weight", mp + "ffn_norm.weight");
                    ok_plan &= add_f32(bp + "ffn_wr.read_logit", mp + "ffn_connection.reader.read_logit");
                    ok_plan &= add_f32(bp + "ffn_wr.write_logit", mp + "ffn_connection.writer.write_logit");
                    ok_plan &= add_f32(bp + "ffn_wr.retention_logit", mp + "ffn_connection.writer.discount.retention_logit");
                    ok_plan &= add_f32(bp + "sc_norm.weight", mp + "shortcut_moe_pre_norm.weight");
                    ok_plan &= add_f32(bp + "sc_wr.read_logit", mp + "shortcut_moe_reader.read_logit");
                    ok_plan &= add_f32(bp + "moe_gate.weight", mp + "gate.weight");
                    ok_plan &= add_f32(bp + "moe_router_bias", mp + "router_biases");
                    ok_plan &= add_q8(bp + "moe_down_proj.weight", mp + "routed_expert_down_proj.weight", true);
                    ok_plan &= add_f32(bp + "moe_lat_norm.weight", mp + "routed_expert_norm.weight");
                    ok_plan &= add_q8(bp + "moe_up_proj.weight", mp + "routed_expert_up_proj.weight", true);
                    ok_plan &= add_q8(bp + "shexp_w1.weight", mp + "shared_experts.w1.weight", true);
                    ok_plan &= add_q8(bp + "shexp_w2.weight", mp + "shared_experts.w2.weight", true);
                    ok_plan &= add_mxfp4_exps(bp + "moe_w1_exps.weight", mp + "experts.", "w1",
                                              (int64_t) nc.routed_expert_hidden_size, (int64_t) nc.n_ff_exp, (int64_t) nc.n_expert);
                    ok_plan &= add_mxfp4_exps(bp + "moe_w2_exps.weight", mp + "experts.", "w2",
                                              (int64_t) nc.n_ff_exp, (int64_t) nc.routed_expert_hidden_size, (int64_t) nc.n_expert);
                }
            }

            // Built-in MTP layer (single-residual DSA + Shortcut Latent MoE)
            if (nc.nc_has_mtp && rmap.find("mtp_linear.weight") != rmap.end()) {
                const std::string mp = "mtp_layers.0.";
                ok_plan &= add_f32("mtp.norm_e.weight", "mtp_norm_e.weight");
                ok_plan &= add_f32("mtp.norm_h.weight", "mtp_norm_h.weight");
                ok_plan &= add_f32("mtp.norm.weight", "mtp_norm.weight");
                ok_plan &= add_q8("mtp.linear.weight", "mtp_linear.weight", true);
                ok_plan &= add_f32("mtp.attn_norm.weight", mp + "attention_norm.weight");
                ok_plan &= add_q8("mtp.dsa_wq.weight", mp + "attention.wq.weight", true);
                ok_plan &= add_q8("mtp.dsa_wk.weight", mp + "attention.wk.weight", true);
                ok_plan &= add_q8("mtp.dsa_wv.weight", mp + "attention.wv.weight", true);
                ok_plan &= add_q8("mtp.dsa_wo.weight", mp + "attention.wo.weight", true);
                ok_plan &= add_f32("mtp.idx_q_in_norm.weight", mp + "attention.indexer.q_input_norm.weight");
                ok_plan &= add_f32("mtp.idx_q_in_norm.bias", mp + "attention.indexer.q_input_norm.bias");
                ok_plan &= add_f32("mtp.idx_k_norm.weight", mp + "attention.indexer.k_norm.weight");
                ok_plan &= add_f32("mtp.idx_k_norm.bias", mp + "attention.indexer.k_norm.bias");
                ok_plan &= add_q8("mtp.idx_wq_b.weight", mp + "attention.indexer.wq_b.weight", true);
                ok_plan &= add_q8("mtp.idx_wk.weight", mp + "attention.indexer.wk.weight", true);
                ok_plan &= add_f32("mtp.idx_w_proj.weight", mp + "attention.indexer.weights_proj.weight");
                ok_plan &= add_f32("mtp.ffn_norm.weight", mp + "ffn_norm.weight");
                ok_plan &= add_f32("mtp.sc_norm.weight", mp + "shortcut_moe_pre_norm.weight");
                ok_plan &= add_f32("mtp.moe_gate.weight", mp + "gate.weight");
                ok_plan &= add_f32("mtp.moe_router_bias", mp + "router_biases");
                ok_plan &= add_q8("mtp.moe_down_proj.weight", mp + "routed_expert_down_proj.weight", true);
                ok_plan &= add_f32("mtp.moe_lat_norm.weight", mp + "routed_expert_norm.weight");
                ok_plan &= add_q8("mtp.moe_up_proj.weight", mp + "routed_expert_up_proj.weight", true);
                ok_plan &= add_q8("mtp.shexp_w1.weight", mp + "shared_experts.w1.weight", true);
                ok_plan &= add_q8("mtp.shexp_w2.weight", mp + "shared_experts.w2.weight", true);
                ok_plan &= add_mxfp4_exps("mtp.moe_w1_exps.weight", mp + "experts.", "w1",
                                          (int64_t) nc.routed_expert_hidden_size, (int64_t) nc.n_ff_exp, (int64_t) nc.n_expert);
                ok_plan &= add_mxfp4_exps("mtp.moe_w2_exps.weight", mp + "experts.", "w2",
                                          (int64_t) nc.n_ff_exp, (int64_t) nc.routed_expert_hidden_size, (int64_t) nc.n_expert);
            }
            if (!ok_plan) { cleanup_shards(); return 1; }

            // Embed Tekken v15 vocab + special flags directly in safetensors!
            {
                NcOutItem item;
                item.name         = "__rocmfpx__.vocab_tokens";
                item.kind         = NcSrcKind::INLINE_BYTES;
                item.out_type     = TensorType::UNKNOWN;
                item.st_dtype     = "U8";
                item.inline_bytes = pack_string_list_blob(tok.id_to_token);
                item.ne[0]        = (int64_t) item.inline_bytes.size();
                item.rel_end      = item.inline_bytes.size();
                plan.push_back(std::move(item));
            }
            {
                NcOutItem item;
                item.name         = "__rocmfpx__.vocab_special";
                item.kind         = NcSrcKind::INLINE_BYTES;
                item.out_type     = TensorType::UNKNOWN;
                item.st_dtype     = "U8";
                item.inline_bytes = tok.token_is_special;
                item.ne[0]        = (int64_t) item.inline_bytes.size();
                item.rel_end      = item.inline_bytes.size();
                plan.push_back(std::move(item));
            }

            // Build 64B-aligned safetensors header
            uint64_t cur_off = 0;
            Json tm_obj = Json::make_obj();
            Json hdr    = Json::make_obj();
            hdr.set("__metadata__", Json::make_obj());
            for (auto & item : plan) {
                const uint64_t sz = item.rel_end;
                cur_off = (cur_off + 63ull) & ~63ull;
                item.rel_begin = cur_off;
                item.rel_end   = cur_off + sz;
                cur_off        = item.rel_end;

                Json entry = Json::make_obj();
                entry.set("dtype", Json::make_str(item.st_dtype));
                Json shp = Json::make_arr();
                if (std::strcmp(item.st_dtype, "U8") == 0) {
                    shp.arr.push_back(Json::make_int((int64_t) sz));
                } else {
                    for (int d = (int) item.n_dims - 1; d >= 0; --d) shp.arr.push_back(Json::make_int(item.ne[d]));
                }
                entry.set("shape", std::move(shp));
                Json offs = Json::make_arr();
                offs.arr.push_back(Json::make_int((int64_t) item.rel_begin));
                offs.arr.push_back(Json::make_int((int64_t) item.rel_end));
                entry.set("data_offsets", std::move(offs));
                hdr.set(item.name, std::move(entry));

                if (item.kind != NcSrcKind::INLINE_BYTES) {
                    Json tma = Json::make_arr();
                    tma.arr.push_back(Json::make_int((int64_t) (uint32_t) item.out_type));
                    tma.arr.push_back(Json::make_int((int64_t) item.n_dims));
                    tma.arr.push_back(Json::make_int(item.ne[0]));
                    tma.arr.push_back(Json::make_int(item.ne[1]));
                    tma.arr.push_back(Json::make_int(item.ne[2]));
                    tma.arr.push_back(Json::make_int(item.ne[3]));
                    tma.arr.push_back(Json::make_int(item.preswizzle ? 1 : 0));
                    tm_obj.set(item.name, std::move(tma));
                }
            }

            Json meta = Json::make_obj();
            meta.set("format", Json::make_str("rocmfpx_v1"));
            meta.set("rocmfpx.architecture", Json::make_str(nc.architecture));
            meta.set("rocmfpx.name", Json::make_str(nc.name));
            meta.set("rocmfpx.layout", Json::make_str(do_preswizzle ? "AMD_TILE16_SWIZ" : "GGUF_ROW_MAJOR"));
            meta.set("rocmfpx.config_json", Json::make_str(serialize_model_config_json(nc, false, true, tok.tekken_num_special)));
            meta.set("rocmfpx.tensor_meta", Json::make_str(json_dump(tm_obj)));
            hdr.set("__metadata__", std::move(meta));

            std::string hdr_str = json_dump(hdr);
            while (((8ull + hdr_str.size()) & 63ull) != 0) hdr_str.push_back(' ');
            const uint64_t hdr_len = (uint64_t) hdr_str.size();
            const uint64_t total_payload = cur_off;

            FILE * fout = std::fopen(out_path.c_str(), "wb");
            if (!fout) {
                std::fprintf(stderr, "rocmfpx-quantize: failed to create '%s'\n", out_path.c_str());
                cleanup_shards();
                return 1;
            }
            if (std::fwrite(&hdr_len, 8, 1, fout) != 1 || std::fwrite(hdr_str.data(), 1, hdr_str.size(), fout) != hdr_str.size()) {
                std::fclose(fout); cleanup_shards(); return 1;
            }

            auto t_start = std::chrono::steady_clock::now();
            std::printf("rocmfpx-quantize [NemoChonk]: %s -> %s (%zu tensors, %.2f GiB payload, MXFP4 lossless experts + Q8_0 trunk, preswizzle=%s, threads=%d)\n",
                        in_path.c_str(), out_path.c_str(), plan.size(),
                        (double) total_payload / (1024.0 * 1024.0 * 1024.0),
                        do_preswizzle ? "ON" : "OFF", n_threads);
            std::fflush(stdout);

            uint64_t written = 0;
            uint8_t zero_pad[64] = {};
            for (size_t idx = 0; idx < plan.size(); ++idx) {
                const auto & item = plan[idx];
                if (item.rel_begin > written) {
                    const size_t pad = (size_t) (item.rel_begin - written);
                    if (std::fwrite(zero_pad, 1, pad, fout) != pad) { std::fclose(fout); cleanup_shards(); return 1; }
                    written += pad;
                }
                const size_t out_sz = (size_t) (item.rel_end - item.rel_begin);
                if (item.kind == NcSrcKind::INLINE_BYTES) {
                    if (std::fwrite(item.inline_bytes.data(), 1, out_sz, fout) != out_sz) { std::fclose(fout); cleanup_shards(); return 1; }
                } else if (item.kind == NcSrcKind::F32_CONVERT) {
                    const auto & rt = rmap.at(item.src_key);
                    const uint8_t * src_p = (const uint8_t *) rshards[(size_t) rt.shard].base + rt.abs_off;
                    const size_t elems = out_sz / 4;
                    std::vector<float> fbuf(elems);
                    if (rt.dt == "F32") {
                        std::memcpy(fbuf.data(), src_p, out_sz);
                    } else if (rt.dt == "BF16") {
                        const uint16_t * p16 = (const uint16_t *) src_p;
                        for (size_t i = 0; i < elems; ++i) fbuf[i] = bf16_to_f32_host(p16[i]);
                    } else if (rt.dt == "F16") {
                        const uint16_t * p16 = (const uint16_t *) src_p;
                        for (size_t i = 0; i < elems; ++i) fbuf[i] = fp16_to_f32_host(p16[i]);
                    }
                    if (std::fwrite(fbuf.data(), 1, out_sz, fout) != out_sz) { std::fclose(fout); cleanup_shards(); return 1; }
                } else if (item.kind == NcSrcKind::Q8_LINEAR) {
                    const auto & rt = rmap.at(item.src_key);
                    const uint8_t * src_p = (const uint8_t *) rshards[(size_t) rt.shard].base + rt.abs_off;
                    const int64_t K = item.ne[0], M = item.ne[1];
                    const size_t out_rb = row_nbytes(TensorType::Q8_0, K);
                    std::vector<uint8_t> q_row((size_t) M * out_rb);
                    const TensorType src_tt = (rt.dt == "F32") ? TensorType::F32 : (rt.dt == "F16" ? TensorType::F16 : TensorType::BF16);
                    const size_t in_rb = row_nbytes(src_tt, K);
                    const int use_thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, M / 16));
                    std::vector<std::thread> workers;
                    for (int tw = 0; tw < use_thr; ++tw) {
                        const int64_t r0 = M * tw / use_thr, r1 = M * (tw + 1) / use_thr;
                        workers.emplace_back([&, r0, r1]() {
                            std::vector<float> frow((size_t) K);
                            for (int64_t r = r0; r < r1; ++r) {
                                decode_row_to_f32(src_p + (size_t) r * in_rb, src_tt, K, frow.data());
                                quantize_row_q8_0(frow.data(), q_row.data() + (size_t) r * out_rb, K);
                            }
                        });
                    }
                    for (auto & th : workers) th.join();
                    if (item.preswizzle) {
                        std::vector<uint8_t> sw_buf(out_sz);
                        MemoryManager::preswizzle_tile16(q_row.data(), sw_buf.data(), TensorType::Q8_0, M, K);
                        if (std::fwrite(sw_buf.data(), 1, out_sz, fout) != out_sz) { std::fclose(fout); cleanup_shards(); return 1; }
                    } else {
                        if (std::fwrite(q_row.data(), 1, out_sz, fout) != out_sz) { std::fclose(fout); cleanup_shards(); return 1; }
                    }
                } else if (item.kind == NcSrcKind::MXFP4_EXPS) {
                    // Bit-exact lossless OCP MXFP4 (interleaved nibbles + E8M0) -> GGML MXFP4 (split-half + E8M0) + Tile-16 preswizzle!
                    // Stream in batches of 32 experts so peak host RAM stays < 100 MiB!
                    const int64_t K = item.ne[0], M = item.ne[1], E = item.ne[2];
                    const int64_t nb = K / 32;
                    const size_t  rb = (size_t) nb * 17;
                    const size_t  exp_bytes = (size_t) M * rb;
                    const int64_t batch_e = 32;
                    std::vector<uint8_t> chunk_out((size_t) batch_e * exp_bytes);
                    for (int64_t e0 = 0; e0 < E; e0 += batch_e) {
                        const int64_t ec_n = std::min(batch_e, E - e0);
                        const int use_thr = (int) std::min<int64_t>(n_threads, ec_n);
                        std::vector<std::thread> workers;
                        for (int tw = 0; tw < use_thr; ++tw) {
                            const int64_t i0 = ec_n * tw / use_thr, i1 = ec_n * (tw + 1) / use_thr;
                            workers.emplace_back([&, i0, i1]() {
                                std::vector<uint8_t> raw_ggml(exp_bytes);
                                for (int64_t i = i0; i < i1; ++i) {
                                    const int64_t e = e0 + i;
                                    const std::string wn = item.exp_prefix + std::to_string(e) + "." + item.exp_which + ".weight";
                                    const std::string sn = item.exp_prefix + std::to_string(e) + "." + item.exp_which + ".weight_scale";
                                    const auto & rtw = rmap.at(wn);
                                    const auto & rts = rmap.at(sn);
                                    const uint8_t * wp = (const uint8_t *) rshards[(size_t) rtw.shard].base + rtw.abs_off;
                                    const uint8_t * sp = (const uint8_t *) rshards[(size_t) rts.shard].base + rts.abs_off;
                                    const size_t w_stride = (size_t) (K / 2);
                                    const size_t s_stride = (size_t) nb;
                                    for (int64_t r = 0; r < M; ++r) {
                                        const uint8_t * wr = wp + (size_t) r * w_stride;
                                        const uint8_t * sr = sp + (size_t) r * s_stride;
                                        uint8_t * dr = raw_ggml.data() + (size_t) r * rb;
                                        for (int64_t b = 0; b < nb; ++b) {
                                            const uint8_t * p = wr + (size_t) b * 16;
                                            uint8_t * dst = dr + (size_t) b * 17;
                                            dst[0] = sr[b]; // exact E8M0 scale!
                                            for (int q = 0; q < 8; ++q) {
                                                const uint8_t lo0 = p[q] & 0x0Fu,     lo1 = p[q] >> 4;
                                                const uint8_t hi0 = p[8 + q] & 0x0Fu, hi1 = p[8 + q] >> 4;
                                                dst[1 + 2 * q]     = (uint8_t) (lo0 | (hi0 << 4));
                                                dst[1 + 2 * q + 1] = (uint8_t) (lo1 | (hi1 << 4));
                                            }
                                        }
                                    }
                                    uint8_t * out_e = chunk_out.data() + (size_t) i * exp_bytes;
                                    if (item.preswizzle) {
                                        MemoryManager::preswizzle_tile16(raw_ggml.data(), out_e, TensorType::MXFP4, M, K);
                                    } else {
                                        std::memcpy(out_e, raw_ggml.data(), exp_bytes);
                                    }
                                }
                            });
                        }
                        for (auto & th : workers) th.join();
                        const size_t wb = (size_t) ec_n * exp_bytes;
                        if (std::fwrite(chunk_out.data(), 1, wb, fout) != wb) { std::fclose(fout); cleanup_shards(); return 1; }
                    }
                }
                written += out_sz;
                if ((idx & 15) == 0 || idx + 1 == plan.size() || item.kind == NcSrcKind::MXFP4_EXPS) {
                    const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    const double pct  = 100.0 * (double) written / (double) std::max<uint64_t>(1, total_payload);
                    std::printf("\r  [%4zu/%4zu] %5.1f%% | %.2f / %.2f GiB | %.1fs | %-34s",
                                idx + 1, plan.size(), pct,
                                (double) written / (1024.0 * 1024.0 * 1024.0),
                                (double) total_payload / (1024.0 * 1024.0 * 1024.0),
                                el_s, item.name.c_str());
                    std::fflush(stdout);
                }
            }
            std::fclose(fout);
            cleanup_shards();
            const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::printf("\nDONE [NemoChonk]: wrote %s (%.2f GiB) in %.1fs!\n",
                        out_path.c_str(), (double) (8 + hdr_len + total_payload) / (1024.0 * 1024.0 * 1024.0), tot_s);
            return 0;
        }
    }

    const bool use_mmap = (ple_path.empty() && hybrid_mode != 3 && hybrid_mode != 4 && !verify_gpu);
    GgufFile src;
    if (!src.open(in_path, use_mmap, ple_path)) {
        std::fprintf(stderr, "rocmfpx-quantize: failed to open input '%s'\n", in_path.c_str());
        return 1;
    }

    // Load optional FPXI0001 calibration imatrix (per-layer gate/up + per-expert down channel importance!)
    // plus optional companion FPXM0001 (.meta) with per-expert routing counts & Attn/GDN channel Hessian.
    uint32_t im_nl = 0, im_ne = 0, im_D = 0, im_ff = 0;
    uint64_t im_total_tokens = 0;
    std::vector<float>    im_gu_data, im_dn_data, im_attn_data;
    std::vector<uint64_t> im_dn_cnt;
    if (!imatrix_path.empty()) {
        FILE * fim = std::fopen(imatrix_path.c_str(), "rb");
        if (!fim) {
            std::fprintf(stderr, "rocmfpx-quantize: failed to open imatrix '%s'\n", imatrix_path.c_str());
            return 1;
        }
        char magic[8] = {};
        uint32_t hdr[4] = {};
        bool ok_im = (std::fread(magic, 1, 8, fim) == 8 && std::memcmp(magic, "FPXI0001", 8) == 0 &&
                      std::fread(hdr, 4, 4, fim) == 4);
        if (ok_im) {
            im_nl = hdr[0]; im_ne = hdr[1]; im_D = hdr[2]; im_ff = hdr[3];
            im_gu_data.resize((size_t) im_nl * im_D);
            im_dn_data.resize((size_t) im_nl * im_ne * im_ff);
            ok_im = (std::fread(im_gu_data.data(), sizeof(float), im_gu_data.size(), fim) == im_gu_data.size() &&
                     std::fread(im_dn_data.data(), sizeof(float), im_dn_data.size(), fim) == im_dn_data.size());
        }
        std::fclose(fim);
        if (!ok_im) {
            std::fprintf(stderr, "rocmfpx-quantize: invalid FPXI0001 imatrix '%s'\n", imatrix_path.c_str());
            return 1;
        }
        // Optional companion .meta (FPXM0001)
        const std::string mpath = imatrix_path + ".meta";
        if (FILE * fm = std::fopen(mpath.c_str(), "rb")) {
            char mm[8] = {};
            uint32_t mhdr[4] = {};
            if (std::fread(mm, 1, 8, fm) == 8 && std::memcmp(mm, "FPXM0001", 8) == 0 &&
                std::fread(mhdr, 4, 4, fm) == 4 &&
                mhdr[0] == im_nl && mhdr[1] == im_ne && mhdr[2] == im_D && mhdr[3] == im_ff) {
                im_dn_cnt.resize((size_t) im_nl * im_ne);
                im_attn_data.resize((size_t) im_nl * im_D);
                if (std::fread(&im_total_tokens, sizeof(uint64_t), 1, fm) != 1 ||
                    std::fread(im_dn_cnt.data(), sizeof(uint64_t), im_dn_cnt.size(), fm) != im_dn_cnt.size() ||
                    std::fread(im_attn_data.data(), sizeof(float), im_attn_data.size(), fm) != im_attn_data.size()) {
                    im_dn_cnt.clear();
                    im_attn_data.clear();
                    im_total_tokens = 0;
                }
            }
            std::fclose(fm);
        }
        std::fprintf(stderr, "rocmfpx-quantize: loaded calibration imatrix %s (%ux%u D=%u FF=%u, tokens=%llu, meta=%s)\n",
                     imatrix_path.c_str(), im_nl, im_ne, im_D, im_ff,
                     (unsigned long long) im_total_tokens, im_dn_cnt.empty() ? "NO" : "YES");
    }

    if (verify_gpu) {
        if (gpu_dev < 0) {
            std::fprintf(stderr, "rocmfpx-quantize: no GPU available for --verify-gpu-viterbi\n");
            return 1;
        }
        std::printf("[VERIFY GPU VITERBI] GPU[%d] | input=%s\n", gpu_dev, in_path.c_str());
        struct Case { const char * tname; TensorType dst_t; double min_sqnr; };
        const Case cases[] = {
            { "blk.20.ffn_gate_exps.weight", TensorType::Q1_5_ROCMFPX, 7.70 },
            { "blk.20.ffn_down_exps.weight", TensorType::Q2_T_ROCMFPX, 9.70 },
        };
        bool all_ok = true;
        double q15_ms_per_mblk = 0.0, q2t_ms_per_mblk = 0.0;
        for (const auto & cs : cases) {
            const auto * ti = src.find_tensor(cs.tname);
            if (!ti) {
                std::fprintf(stderr, "  MISSING tensor %s\n", cs.tname);
                all_ok = false;
                continue;
            }
            const int64_t K = ti->ne[0];
            const int64_t n_rows = std::min<int64_t>(4096, ti->ne[1] * ti->ne[2]); // 4096 rows = 256 tiles (multi-expert boundary!)
            const size_t in_rb  = row_nbytes(ti->type, K);
            const size_t out_rb = row_nbytes(cs.dst_t, K);
            std::vector<uint8_t> h_in((size_t) n_rows * in_rb);
            if (!src.read_tensor_slice(*ti, 0, h_in.data(), h_in.size())) {
                std::fprintf(stderr, "  READ FAILED %s\n", cs.tname);
                all_ok = false;
                continue;
            }
            std::vector<uint8_t> h_raw((size_t) n_rows * out_rb);
            std::vector<uint8_t> h_swiz((size_t) n_rows * out_rb);
            // Warmup + timed GPU run (preswizzled)
            if (!gpu_quantize_trellis_rows(gpu_dev, h_in.data(), ti->type, h_raw.data(), cs.dst_t, n_rows, K, false)) {
                std::fprintf(stderr, "  GPU RAW FAILED %s\n", cs.tname);
                all_ok = false;
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            const bool ok_sw = gpu_quantize_trellis_rows(gpu_dev, h_in.data(), ti->type, h_swiz.data(), cs.dst_t, n_rows, K, true);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!ok_sw) {
                std::fprintf(stderr, "  GPU SWIZ FAILED %s\n", cs.tname);
                all_ok = false;
                continue;
            }
            // Bit-exact check: GPU preswizzle vs CPU MemoryManager::preswizzle_tile16(h_raw)
            std::vector<uint8_t> ref_swiz((size_t) n_rows * out_rb);
            MemoryManager::preswizzle_tile16(h_raw.data(), ref_swiz.data(), cs.dst_t, n_rows, K);
            const bool swiz_exact = (std::memcmp(h_swiz.data(), ref_swiz.data(), h_swiz.size()) == 0);

            // Unswizzle h_swiz -> CPU dequant -> exact SQNR (dB) vs MXFP4 FP32 reference!
            std::vector<uint8_t> unsw((size_t) n_rows * out_rb);
            MemoryManager::unswizzle_tile16(h_swiz.data(), unsw.data(), cs.dst_t, n_rows, K);
            std::vector<float> ref_f((size_t) K), dec_f((size_t) K);
            double sig = 0.0, err = 0.0;
            int n_bad = 0;
            for (int64_t r = 0; r < n_rows; ++r) {
                decode_row_to_f32(h_in.data() + (size_t) r * in_rb, ti->type, K, ref_f.data());
                dequant_row_trellis_host(unsw.data() + (size_t) r * out_rb, cs.dst_t, K, dec_f.data());
                for (int64_t c = 0; c < K; ++c) {
                    const float a = ref_f[(size_t) c], b = dec_f[(size_t) c];
                    if (!std::isfinite(b)) ++n_bad;
                    sig += (double) a * (double) a;
                    const double d = (double) a - (double) b;
                    err += d * d;
                }
            }
            const double sqnr = (err > 0.0) ? 10.0 * std::log10(sig / err) : 99.0;
            const double n_blks = (double) n_rows * (double) (K / 256);
            const double mblk_s = (n_blks / 1e6) / (ms / 1e3);
            if (cs.dst_t == TensorType::Q1_5_ROCMFPX) q15_ms_per_mblk = ms / (n_blks / 1e6);
            else q2t_ms_per_mblk = ms / (n_blks / 1e6);
            const bool pass = swiz_exact && (n_bad == 0) && (sqnr >= cs.min_sqnr);
            if (!pass) all_ok = false;
            std::printf("  %-30s %-13s | SQNR=%.3f dB (>=%.2f) | swiz_exact=%s | bad=%d | %.1f ms (%.2f Mblk/s) | %s\n",
                        cs.tname, get_type_traits(cs.dst_t).name, sqnr, cs.min_sqnr,
                        swiz_exact ? "YES" : "NO", n_bad, ms, mblk_s, pass ? "PASS" : "FAIL");
        }
        // Estimate full DeepSeek-V4.1-Flash-1214 (95 Q1_5 + 25 Q2_T MoE tensors = 1.681G Q1_5 blks + 0.442G Q2_T blks)
        const double est_s = (1681.3 * q15_ms_per_mblk + 442.4 * q2t_ms_per_mblk) / 1000.0;
        std::printf("  Estimated full 544B MoE GPU quantize time on GPU[%d]: %.1f s (%.1f min) | Overall: %s\n",
                    gpu_dev, est_s, est_s / 60.0, all_ok ? "ALL PASS" : "FAIL");
        gpu_quantize_trellis_cleanup();
        return all_ok ? 0 : 1;
    }

    // Auto mode: if input already contains quantized weights, repack zero-loss; if BF16/F16/F32, quantize to Q4_T_ROCMFPX.
    if (type_str == "auto") {
        bool has_quant = false;
        for (const auto & ti : src.tensors()) {
            if (ti.type != TensorType::F32 && ti.type != TensorType::F16 && ti.type != TensorType::BF16) {
                has_quant = true;
                break;
            }
        }
        if (has_quant) {
            copy_mode = true;
        } else {
            copy_mode = false;
            req_type  = TensorType::Q4_T_ROCMFPX;
        }
    }

    ModelConfig out_cfg = src.config();
    if (!copy_mode && hadamard_blk == 256) {
        out_cfg.hadamard_block_size = 256;
    }

    // Helper: resolve 512K-token Hessian channel vector h_w[K] for (tensor_name, plane/expert p).
    auto resolve_imatrix_h = [&](const std::string & tname, int64_t K, int64_t n_planes, int64_t plane_idx) -> const float * {
        if (im_gu_data.empty()) return nullptr;
        const int lid = parse_blk_layer_idx(tname);
        if (lid < 0 || (uint32_t) lid >= im_nl) return nullptr;
        if ((tname.find("ffn_down_exps.weight") != std::string::npos) &&
            (int64_t) im_ff == K && (int64_t) im_ne == n_planes && plane_idx >= 0 && plane_idx < n_planes) {
            return im_dn_data.data() + ((size_t) lid * im_ne + (size_t) plane_idx) * im_ff;
        }
        if ((int64_t) im_D == K) {
            if (tname.find("ffn_gate_exps.weight") != std::string::npos ||
                tname.find("ffn_up_exps.weight")   != std::string::npos ||
                tname.find("ffn_gate_shexp.weight") != std::string::npos ||
                tname.find("ffn_up_shexp.weight")   != std::string::npos) {
                return im_gu_data.data() + (size_t) lid * im_D;
            }
            if (!im_attn_data.empty() &&
                (tname.find("attn_") != std::string::npos ||
                 tname.find("ssm_in") != std::string::npos ||
                 tname.find("ssm_ba") != std::string::npos)) {
                return im_attn_data.data() + (size_t) lid * im_D;
            }
        }
        return nullptr;
    };

    // External UniQ plugin host hooks (0.00% runtime overhead when plugin is not active).
    struct UniqLayerXform {
        int64_t               n_exp = 0;
        int64_t               ff    = 0;
        std::vector<uint16_t> perm;   // [n_exp * ff]: new_idx k -> orig_idx j
        std::vector<float>    alpha;  // [n_exp * ff]: indexed by orig_idx j
        std::vector<float>    h_dn;   // [n_exp * ff]: indexed by new_idx k
    };
    std::unordered_map<int, UniqLayerXform> uniq_xform_by_l;
    if (uniq_api && uniq_opt && !copy_mode) {
        std::unordered_map<int, const GgufTensorInfo *> ug_by_l, uu_by_l, ud_by_l;
        for (const auto & ti : src.tensors()) {
            const int lid = parse_blk_layer_idx(ti.name);
            const bool is_f = (ti.type == TensorType::F32 || ti.type == TensorType::F16 || ti.type == TensorType::BF16);
            if (lid >= 0 && is_f && ti.n_dims == 3 && (ti.ne[0] % 32 == 0)) {
                if (ti.name.find("ffn_gate_exps.weight") != std::string::npos)      ug_by_l[lid] = &ti;
                else if (ti.name.find("ffn_up_exps.weight") != std::string::npos)   uu_by_l[lid] = &ti;
                else if (ti.name.find("ffn_down_exps.weight") != std::string::npos) ud_by_l[lid] = &ti;
            }
        }
        std::vector<int> xlids;
        for (const auto & kv : ud_by_l) {
            if (ug_by_l.count(kv.first) && uu_by_l.count(kv.first)) xlids.push_back(kv.first);
        }
        std::sort(xlids.begin(), xlids.end());
        const double t_u0 = (double) std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        for (int lid : xlids) {
            const GgufTensorInfo & tu = *uu_by_l[lid];
            const GgufTensorInfo & td = *ud_by_l[lid];
            const int64_t ff    = td.ne[0];
            const int64_t d_mod = td.ne[1];
            const int64_t n_exp = td.ne[2] * td.ne[3];
            if (tu.ne[1] != ff || tu.ne[2] * tu.ne[3] != n_exp || ff > 65535) continue;

            UniqLayerXform xf;
            xf.n_exp = n_exp;
            xf.ff    = ff;
            xf.perm.resize((size_t) n_exp * (size_t) ff);
            xf.alpha.resize((size_t) n_exp * (size_t) ff, 1.0f);
            xf.h_dn.resize((size_t) n_exp * (size_t) ff, 1.0f);

            const size_t u_rb = row_nbytes(tu.type, tu.ne[0]);
            const size_t d_rb = row_nbytes(td.type, ff);
            std::vector<uint8_t> u_buf, d_buf;
            const uint8_t * u_raw = (const uint8_t *) src.mapped_ptr(tu);
            if (!u_raw) { u_buf.resize(tu.nbytes); if (!src.read_tensor_slice(tu, 0, u_buf.data(), tu.nbytes)) continue; u_raw = u_buf.data(); }
            const uint8_t * d_raw = (const uint8_t *) src.mapped_ptr(td);
            if (!d_raw) { d_buf.resize(td.nbytes); if (!src.read_tensor_slice(td, 0, d_buf.data(), td.nbytes)) continue; d_raw = d_buf.data(); }

            const int thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_exp));
            std::vector<std::thread> ws;
            ws.reserve((size_t) thr);
            for (int tw = 0; tw < thr; ++tw) {
                const int64_t e0 = n_exp * tw / thr;
                const int64_t e1 = n_exp * (tw + 1) / thr;
                ws.emplace_back([&, e0, e1]() {
                    std::vector<float> urow((size_t) tu.ne[0]);
                    std::vector<float> drow((size_t) ff);
                    std::vector<float> w_dn_max((size_t) ff), w_up_max((size_t) ff);
                    for (int64_t e = e0; e < e1; ++e) {
                        std::fill(w_dn_max.begin(), w_dn_max.end(), 0.0f);
                        for (int64_t m = 0; m < d_mod; ++m) {
                            decode_row_to_f32(d_raw + (size_t) (e * d_mod + m) * d_rb, td.type, ff, drow.data());
                            for (int64_t j = 0; j < ff; ++j) {
                                float a = std::abs(drow[(size_t) j]);
                                if (a > w_dn_max[(size_t) j]) w_dn_max[(size_t) j] = a;
                            }
                        }
                        float up_amax = 0.0f;
                        for (int64_t j = 0; j < ff; ++j) {
                            decode_row_to_f32(u_raw + (size_t) (e * ff + j) * u_rb, tu.type, tu.ne[0], urow.data());
                            float rm = 0.0f;
                            for (int64_t c = 0; c < tu.ne[0]; ++c) rm = std::max(rm, std::abs(urow[(size_t) c]));
                            w_up_max[(size_t) j] = rm;
                            if (rm > up_amax) up_amax = rm;
                        }
                        const float * h_dn = resolve_imatrix_h(td.name, ff, n_exp, e);
                        const size_t base = (size_t) e * (size_t) ff;
                        uniq_api->compute_expert_transform(
                            ff, w_dn_max.data(), w_up_max.data(), up_amax, h_dn,
                            xf.perm.data() + base, xf.alpha.data() + base, xf.h_dn.data() + base);
                    }
                });
            }
            for (auto & th : ws) th.join();
            uniq_xform_by_l[lid] = std::move(xf);
        }
        const double t_u1 = (double) std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        if (!uniq_xform_by_l.empty()) {
            std::fprintf(stderr, "[UNIQ-PLUGIN] Prepared %zu MoE layer transforms in %.2fs\n",
                         uniq_xform_by_l.size(), (t_u1 - t_u0) * 1e-3);
        }
    }

    auto resolve_eff_imatrix_h = [&](const std::string & tname, int64_t K, int64_t n_planes, int64_t plane_idx) -> const float * {
        if (!uniq_xform_by_l.empty() && tname.find("ffn_down_exps.weight") != std::string::npos) {
            const int lid = parse_blk_layer_idx(tname);
            auto it = uniq_xform_by_l.find(lid);
            if (it != uniq_xform_by_l.end() && it->second.ff == K && it->second.n_exp == n_planes &&
                plane_idx >= 0 && plane_idx < n_planes) {
                return it->second.h_dn.data() + (size_t) plane_idx * (size_t) K;
            }
        }
        return resolve_imatrix_h(tname, K, n_planes, plane_idx);
    };

    auto decode_uniq_row = [&](const std::string & tname, const uint8_t * raw_in, TensorType stype,
                               int64_t K, int64_t M_plane, size_t in_rb,
                               int64_t p_idx, int64_t m_idx, float * dst, std::vector<float> & tmp) {
        if (!uniq_xform_by_l.empty()) {
            const int lid = parse_blk_layer_idx(tname);
            auto it = uniq_xform_by_l.find(lid);
            if (it != uniq_xform_by_l.end() && p_idx >= 0 && p_idx < it->second.n_exp) {
                const auto & xf = it->second;
                const size_t base = (size_t) p_idx * (size_t) xf.ff;
                if (tname.find("ffn_gate_exps.weight") != std::string::npos && M_plane == xf.ff) {
                    const int64_t src_m = (int64_t) xf.perm[base + (size_t) m_idx];
                    decode_row_to_f32(raw_in + (size_t) (p_idx * M_plane + src_m) * in_rb, stype, K, dst);
                    return;
                }
                if (tname.find("ffn_up_exps.weight") != std::string::npos && M_plane == xf.ff) {
                    const int64_t src_m = (int64_t) xf.perm[base + (size_t) m_idx];
                    const float a = xf.alpha[base + (size_t) src_m];
                    decode_row_to_f32(raw_in + (size_t) (p_idx * M_plane + src_m) * in_rb, stype, K, dst);
                    for (int64_t c = 0; c < K; ++c) dst[c] *= a;
                    return;
                }
                if (tname.find("ffn_down_exps.weight") != std::string::npos && K == xf.ff) {
                    if ((int64_t) tmp.size() < K) tmp.resize((size_t) K);
                    decode_row_to_f32(raw_in + (size_t) (p_idx * M_plane + m_idx) * in_rb, stype, K, tmp.data());
                    for (int64_t k = 0; k < K; ++k) {
                        const uint16_t j = xf.perm[base + (size_t) k];
                        dst[k] = tmp[j] / xf.alpha[base + (size_t) j];
                    }
                    return;
                }
            }
        }
        decode_row_to_f32(raw_in + (size_t) (p_idx * M_plane + m_idx) * in_rb, stype, K, dst);
    };

    std::unordered_map<std::string, TensorType> uniq_assigned_type;
    if (uniq_api && uniq_budget_gb > 0.0 && !copy_mode) {
        std::fprintf(stderr, "\n[UNIQ-PLUGIN] Evaluating 4-rung MoE error across Q4_0 / Q4_16_UNIQ / Q6_0 / Q8_0 (budget=%.2f GiB, bf16_core=%s)...\n",
                     uniq_budget_gb, bf16_core ? "ON" : "OFF");
        std::vector<double> exp_prob;
        if (!im_dn_cnt.empty() && im_nl > 0 && im_ne > 0) {
            exp_prob.assign((size_t) im_nl * im_ne, 1.0 / (double) im_ne);
            for (uint32_t il = 0; il < im_nl; ++il) {
                double sum = 0.0;
                for (uint32_t e = 0; e < im_ne; ++e) sum += (double) im_dn_cnt[(size_t) il * im_ne + e];
                if (sum > 0.0) {
                    for (uint32_t e = 0; e < im_ne; ++e) {
                        exp_prob[(size_t) il * im_ne + e] = (double) im_dn_cnt[(size_t) il * im_ne + e] / sum;
                    }
                }
            }
        }

        size_t base_gpu_bytes = 0;
        std::unordered_map<int, const GgufTensorInfo *> gate_by_l, up_by_l, down_by_l;
        for (const auto & ti : src.tensors()) {
            if (ti.name.rfind("__rocmfpx__.", 0) == 0) continue;
            if (ti.name.find("per_layer_token_embd") != std::string::npos) continue;
            const int lid = parse_blk_layer_idx(ti.name);
            const bool is_float = (ti.type == TensorType::F32 || ti.type == TensorType::F16 || ti.type == TensorType::BF16);
            if (is_float && ti.n_dims == 3 && (ti.ne[0] % 32 == 0)) {
                if (ti.name.find("ffn_gate_exps.weight") != std::string::npos)      gate_by_l[lid] = &ti;
                else if (ti.name.find("ffn_up_exps.weight") != std::string::npos)   up_by_l[lid]   = &ti;
                else if (ti.name.find("ffn_down_exps.weight") != std::string::npos) down_by_l[lid] = &ti;
            }
            const bool is_moe_exp = (ti.n_dims == 3 &&
                                     (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                      ti.name.find("ffn_up_exps.weight")   != std::string::npos ||
                                      ti.name.find("ffn_down_exps.weight") != std::string::npos));
            TensorType bt = ti.type;
            if (is_float && !is_sensitive_tensor(ti.name) && (ti.n_dims == 2 || ti.n_dims == 3) && ti.ne[1] >= 16 && (ti.ne[0] % 32 == 0)) {
                if (is_moe_exp) bt = TensorType::Q4_0_ROCMI4;
                else if (!bf16_core && (ti.name == "token_embd.weight" || ti.name == "output.weight" ||
                         ti.name.find("attn_q") != std::string::npos || ti.name.find("attn_k") != std::string::npos ||
                         ti.name.find("attn_v") != std::string::npos || ti.name.find("attn_output") != std::string::npos ||
                         ti.name.find("nextn.") != std::string::npos)) bt = TensorType::Q8_0;
                else {
                    const int32_t cls = uniq_api->classify_core_tier(ti.name.c_str(), 1, bf16_core ? 1 : 0);
                    if (cls == 0) bt = ti.type;
                    else if (cls == 2) bt = TensorType::Q6_0_ROCMFPX;
                    else if (cls == 3) bt = TensorType::Q8_0;
                    else bt = TensorType::Q4_16_UNIQ;
                }
            }
            const int64_t np = ti.ne[2] * ti.ne[3];
            const int64_t rp = (should_preswizzle_tensor(ti.name, bt, ti.n_dims, ti.ne) && do_preswizzle)
                                   ? ((ti.ne[1] + 15) & ~15ll) : ti.ne[1];
            base_gpu_bytes += (size_t) np * (size_t) rp * row_nbytes(bt, ti.ne[0]);
        }

        auto eval_moe_4rung = [&](const GgufTensorInfo & ti, int lid,
                                  double & s_q4, double & s_q416, double & s_q6, double & s_q8) {
            const int64_t K        = ti.ne[0];
            const int64_t M_plane  = ti.ne[1];
            const int64_t n_planes = ti.ne[2] * ti.ne[3];
            const size_t  in_rb    = row_nbytes(ti.type, K);
            std::vector<uint8_t> raw_buf;
            const uint8_t * raw_in = (const uint8_t *) src.mapped_ptr(ti);
            if (!raw_in) { raw_buf.resize(ti.nbytes); if (!src.read_tensor_slice(ti, 0, raw_buf.data(), ti.nbytes)) return; raw_in = raw_buf.data(); }
            const int thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_planes));
            std::vector<double> t4((size_t) thr, 0.0), t416((size_t) thr, 0.0), t6((size_t) thr, 0.0), t8((size_t) thr, 0.0);
            std::vector<std::thread> ws;
            ws.reserve((size_t) thr);
            for (int tw = 0; tw < thr; ++tw) {
                const int64_t p0 = n_planes * tw / thr;
                const int64_t p1 = n_planes * (tw + 1) / thr;
                ws.emplace_back([&, tw, p0, p1]() {
                    std::vector<float> frow((size_t) K), tmp((size_t) K), srow((size_t) K);
                    double l4 = 0.0, l416 = 0.0, l6 = 0.0, l8 = 0.0;
                    for (int64_t p = p0; p < p1; ++p) {
                        const float * hw = resolve_eff_imatrix_h(ti.name, K, n_planes, p);
                        const double p_wt = (!exp_prob.empty() && lid >= 0 && (uint32_t) lid < im_nl && p < (int64_t) im_ne)
                                                ? exp_prob[(size_t) lid * im_ne + (size_t) p]
                                                : (1.0 / (double) std::max<int64_t>(1, n_planes));
                        float am = 0.0f;
                        for (int64_t m = 0; m < M_plane; ++m) {
                            decode_uniq_row(ti.name, raw_in, ti.type, K, M_plane, in_rb, p, m, frow.data(), tmp);
                            for (int64_t c = 0; c < K; ++c) am = std::max(am, std::abs(frow[(size_t) c]));
                        }
                        const float sc4 = (am > 0.0f) ? std::max(am / (7.5f  * 128.0f), 1e-7f) : 1.0f;
                        const float sc6 = (am > 0.0f) ? std::max(am / (31.5f * 128.0f), 1e-7f) : 1.0f;
                        const float inv4 = 1.0f / sc4;
                        const float inv6 = 1.0f / sc6;
                        const int64_t step_m = std::max<int64_t>(1, M_plane / 64);
                        double e4 = 0.0, e416 = 0.0, e6 = 0.0, e8 = 0.0;
                        int64_t n_samp = 0;
                        for (int64_t m = 0; m < M_plane; m += step_m) {
                            decode_uniq_row(ti.name, raw_in, ti.type, K, M_plane, in_rb, p, m, frow.data(), tmp);
                            for (int64_t c = 0; c < K; ++c) srow[(size_t) c] = frow[(size_t) c] * inv4;
                            double r4 = 0.0, r416 = 0.0, r6 = 0.0, r8 = 0.0;
                            quantize_row_rocmi4_w(srow.data(), nullptr, K, hw, &r4);
                            uniq_api->quantize_row_uniq4_16(srow.data(), nullptr, K, hw, &r416);
                            for (int64_t c = 0; c < K; ++c) srow[(size_t) c] = frow[(size_t) c] * inv6;
                            quantize_row_rocmfp6_w(srow.data(), nullptr, K, hw, &r6);
                            quantize_row_q8_0_w(frow.data(), nullptr, K, hw, &r8);
                            e4   += r4   * (double) sc4 * (double) sc4;
                            e416 += r416 * (double) sc4 * (double) sc4;
                            e6   += r6   * (double) sc6 * (double) sc6;
                            e8   += r8;
                            ++n_samp;
                        }
                        const double scale_m = (n_samp > 0) ? ((double) M_plane / (double) n_samp) : 1.0;
                        l4   += p_wt * e4   * scale_m;
                        l416 += p_wt * e416 * scale_m;
                        l6   += p_wt * e6   * scale_m;
                        l8   += p_wt * e8   * scale_m;
                    }
                    t4[(size_t) tw] = l4; t416[(size_t) tw] = l416; t6[(size_t) tw] = l6; t8[(size_t) tw] = l8;
                });
            }
            for (auto & th : ws) th.join();
            for (int tw = 0; tw < thr; ++tw) {
                s_q4 += t4[(size_t) tw]; s_q416 += t416[(size_t) tw]; s_q6 += t6[(size_t) tw]; s_q8 += t8[(size_t) tw];
            }
        };

        std::vector<int> lids;
        for (const auto & kv : down_by_l) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        std::vector<RocmfpxUniqMckpItem> items;
        std::vector<std::vector<std::string>> item_names;
        auto bytes_of = [&](const GgufTensorInfo & ti, TensorType tt) -> int64_t {
            const int64_t np = ti.ne[2] * ti.ne[3];
            const int64_t rp = (should_preswizzle_tensor(ti.name, tt, ti.n_dims, ti.ne) && do_preswizzle)
                                   ? ((ti.ne[1] + 15) & ~15ll) : ti.ne[1];
            return np * rp * (int64_t) row_nbytes(tt, ti.ne[0]);
        };
        for (int lid : lids) {
            if (gate_by_l.count(lid) && up_by_l.count(lid)) {
                const auto & tg = *gate_by_l[lid];
                const auto & tu = *up_by_l[lid];
                RocmfpxUniqMckpItem it{};
                it.layer   = lid;
                it.is_down = 0;
                it.bytes_q4    = bytes_of(tg, TensorType::Q4_0_ROCMI4) + bytes_of(tu, TensorType::Q4_0_ROCMI4);
                it.bytes_uniq4 = bytes_of(tg, TensorType::Q4_16_UNIQ)  + bytes_of(tu, TensorType::Q4_16_UNIQ);
                it.bytes_q6    = bytes_of(tg, TensorType::Q6_0_ROCMFPX)+ bytes_of(tu, TensorType::Q6_0_ROCMFPX);
                it.bytes_q8    = bytes_of(tg, TensorType::Q8_0)        + bytes_of(tu, TensorType::Q8_0);
                eval_moe_4rung(tg, lid, it.err_q4, it.err_uniq4, it.err_q6, it.err_q8);
                eval_moe_4rung(tu, lid, it.err_q4, it.err_uniq4, it.err_q6, it.err_q8);
                items.push_back(it);
                item_names.push_back({ tg.name, tu.name });
            }
            if (down_by_l.count(lid)) {
                const auto & td = *down_by_l[lid];
                RocmfpxUniqMckpItem it{};
                it.layer   = lid;
                it.is_down = 1;
                it.bytes_q4    = bytes_of(td, TensorType::Q4_0_ROCMI4);
                it.bytes_uniq4 = bytes_of(td, TensorType::Q4_16_UNIQ);
                it.bytes_q6    = bytes_of(td, TensorType::Q6_0_ROCMFPX);
                it.bytes_q8    = bytes_of(td, TensorType::Q8_0);
                eval_moe_4rung(td, lid, it.err_q4, it.err_uniq4, it.err_q6, it.err_q8);
                items.push_back(it);
                item_names.push_back({ td.name });
            }
        }

        const int64_t budget_bytes = (int64_t) (uniq_budget_gb * 1024.0 * 1024.0 * 1024.0);
        const int64_t final_bytes  = uniq_api->solve_mckp_4rung(
            items.data(), (int32_t) items.size(), (int64_t) base_gpu_bytes, budget_bytes);
        int n_q4 = 0, n_u4 = 0, n_q6 = 0, n_q8 = 0;
        for (size_t gi = 0; gi < items.size(); ++gi) {
            TensorType tt = (items[gi].out_rung == 3) ? TensorType::Q8_0
                          : (items[gi].out_rung == 2) ? TensorType::Q6_0_ROCMFPX
                          : (items[gi].out_rung == 1) ? TensorType::Q4_16_UNIQ
                                                      : TensorType::Q4_0_ROCMI4;
            if (items[gi].out_rung == 3) ++n_q8;
            else if (items[gi].out_rung == 2) ++n_q6;
            else if (items[gi].out_rung == 1) ++n_u4;
            else ++n_q4;
            for (const auto & tn : item_names[gi]) uniq_assigned_type[tn] = tt;
        }
        std::fprintf(stderr, "[UNIQ-PLUGIN] 4-rung allocation: Q4_0=%d, Q4_16_UNIQ=%d, Q6_0=%d, Q8_0=%d | est GPU=%.2f GiB / budget=%.2f GiB\n",
                     n_q4, n_u4, n_q6, n_q8,
                     (double) final_bytes / (1024.0 * 1024.0 * 1024.0), uniq_budget_gb);
    }

    // Phase 0: 512K-Token Exact Per-Neuron Error Ranking & Optimal Budgeted Promotion to Q6_0_ROCMFPX (per-16 scale)!
    std::unordered_set<std::string> error_promoted_q6;
    if (error_budget_gb > 0.0 && !copy_mode) {
        std::fprintf(stderr, "\n[512K-ERROR-RANK] Computing exact per-neuron 512K-token error across all MoE groups (budget=%.2f GiB)...\n",
                     error_budget_gb);
        struct NeuronErrRec {
            int         layer;
            std::string tensor;
            int         expert;
            int         neuron;
            double      err_q4;
            double      err_q6;
        };
        struct GroupRank {
            int                      layer;
            bool                     is_down;
            std::vector<std::string> names;
            double                   err_q4      = 0.0;
            double                   err_q6      = 0.0;
            double                   delta_err   = 0.0;
            size_t                   delta_bytes = 0;
            double                   eff         = 0.0; // delta_err / delta_bytes
            bool                     promoted    = false;
        };

        // Precompute per-layer expert routing probabilities p_{l,e} from 512K-token counts (uniform if meta absent).
        std::vector<double> exp_prob;
        if (!im_dn_cnt.empty() && im_nl > 0 && im_ne > 0) {
            exp_prob.assign((size_t) im_nl * im_ne, 1.0 / (double) im_ne);
            for (uint32_t il = 0; il < im_nl; ++il) {
                double sum = 0.0;
                for (uint32_t e = 0; e < im_ne; ++e) sum += (double) im_dn_cnt[(size_t) il * im_ne + e];
                if (sum > 0.0) {
                    for (uint32_t e = 0; e < im_ne; ++e) {
                        exp_prob[(size_t) il * im_ne + e] = (double) im_dn_cnt[(size_t) il * im_ne + e] / sum;
                    }
                }
            }
        }

        // Compute baseline GPU weight bytes (excl. SSD PLE): Q8_0 core + Q6_0 ssm/hc/shexp + Q4_0_ROCMI4 MoE.
        size_t base_gpu_bytes = 0;
        std::unordered_map<int, const GgufTensorInfo *> gate_by_l, up_by_l, down_by_l;
        for (const auto & ti : src.tensors()) {
            if (ti.name.rfind("__rocmfpx__.", 0) == 0) continue;
            if (ti.name.find("per_layer_token_embd") != std::string::npos) continue;
            const int lid = parse_blk_layer_idx(ti.name);
            const bool is_float = (ti.type == TensorType::F32 || ti.type == TensorType::F16 || ti.type == TensorType::BF16);
            if (is_float && ti.n_dims == 3 && (ti.ne[0] % 32 == 0)) {
                if (ti.name.find("ffn_gate_exps.weight") != std::string::npos)      gate_by_l[lid] = &ti;
                else if (ti.name.find("ffn_up_exps.weight") != std::string::npos)   up_by_l[lid]   = &ti;
                else if (ti.name.find("ffn_down_exps.weight") != std::string::npos) down_by_l[lid] = &ti;
            }
            const bool is_moe_exp = (ti.n_dims == 3 &&
                                     (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                      ti.name.find("ffn_up_exps.weight")   != std::string::npos ||
                                      ti.name.find("ffn_down_exps.weight") != std::string::npos));
            TensorType bt = ti.type;
            if (is_float && !is_sensitive_tensor(ti.name) && (ti.n_dims == 2 || ti.n_dims == 3) && ti.ne[1] >= 16 && (ti.ne[0] % 32 == 0)) {
                if (is_moe_exp) bt = TensorType::Q4_0_ROCMI4;
                else if (ti.name == "token_embd.weight" || ti.name == "output.weight" ||
                         ti.name.find("attn_q") != std::string::npos || ti.name.find("attn_k") != std::string::npos ||
                         ti.name.find("attn_v") != std::string::npos || ti.name.find("attn_output") != std::string::npos ||
                         ti.name.find("nextn.") != std::string::npos) bt = TensorType::Q8_0;
                else bt = TensorType::Q6_0_ROCMFPX;
            }
            const int64_t np = ti.ne[2] * ti.ne[3];
            const int64_t rp = (should_preswizzle_tensor(ti.name, bt, ti.n_dims, ti.ne) && do_preswizzle)
                                   ? ((ti.ne[1] + 15) & ~15ll) : ti.ne[1];
            base_gpu_bytes += (size_t) np * (size_t) rp * row_nbytes(bt, ti.ne[0]);
        }

        // Helper: compute exact 512K-token per-neuron Q4 vs Q6 error for a 3D MoE tensor across all experts & neurons!
        std::vector<NeuronErrRec> global_top_neurons;
        std::mutex top_mtx;
        auto eval_moe_tensor = [&](const GgufTensorInfo & ti, int lid, double & sum_q4, double & sum_q6) {
            const int64_t K        = ti.ne[0];
            const int64_t M_plane  = ti.ne[1];
            const int64_t n_planes = ti.ne[2] * ti.ne[3];
            const int64_t n_rows   = M_plane * n_planes;
            const size_t  in_rb    = row_nbytes(ti.type, K);
            std::vector<uint8_t> raw_buf;
            const uint8_t * raw_in = (const uint8_t *) src.mapped_ptr(ti);
            if (!raw_in) {
                raw_buf.resize(ti.nbytes);
                if (!src.read_tensor_slice(ti, 0, raw_buf.data(), ti.nbytes)) return;
                raw_in = raw_buf.data();
            }
            const int thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_planes));
            std::vector<double> t_q4((size_t) thr, 0.0), t_q6((size_t) thr, 0.0);
            std::vector<std::vector<NeuronErrRec>> t_top((size_t) thr);
            std::vector<std::thread> ws;
            ws.reserve((size_t) thr);
            for (int tw = 0; tw < thr; ++tw) {
                const int64_t p0 = n_planes * tw / thr;
                const int64_t p1 = n_planes * (tw + 1) / thr;
                ws.emplace_back([&, tw, p0, p1]() {
                    std::vector<float> frow((size_t) K);
                    double lq4 = 0.0, lq6 = 0.0;
                    auto & ltop = t_top[(size_t) tw];
                    for (int64_t p = p0; p < p1; ++p) {
                        const float * hw = resolve_imatrix_h(ti.name, K, n_planes, p);
                        const double p_wt = (!exp_prob.empty() && lid >= 0 && (uint32_t) lid < im_nl && p < (int64_t) im_ne)
                                                ? exp_prob[(size_t) lid * im_ne + (size_t) p]
                                                : (1.0 / (double) std::max<int64_t>(1, n_planes));
                        // Compute per-expert amax for realistic UE4M3 dynamic range matching actual quantization!
                        float am = 0.0f;
                        for (int64_t m = 0; m < M_plane; ++m) {
                            const int64_t r = p * M_plane + m;
                            decode_row_to_f32(raw_in + (size_t) r * in_rb, ti.type, K, frow.data());
                            for (int64_t c = 0; c < K; ++c) am = std::max(am, std::abs(frow[(size_t) c]));
                        }
                        const float sc4 = (am > 0.0f) ? std::max(am / (7.5f * 128.0f), 1e-7f) : 1.0f;
                        const float inv4 = 1.0f / sc4;
                        const float sc6 = (am > 0.0f) ? std::max(am / (31.5f * 128.0f), 1e-7f) : 1.0f;
                        const float inv6 = 1.0f / sc6;
                        for (int64_t m = 0; m < M_plane; ++m) {
                            const int64_t r = p * M_plane + m;
                            decode_row_to_f32(raw_in + (size_t) r * in_rb, ti.type, K, frow.data());
                            for (int64_t c = 0; c < K; ++c) frow[(size_t) c] *= inv4;
                            double e4 = 0.0;
                            quantize_row_rocmi4_w(frow.data(), nullptr, K, hw, &e4);
                            e4 *= (double) sc4 * (double) sc4 * p_wt;
                            const float r46 = sc4 * inv6;
                            for (int64_t c = 0; c < K; ++c) frow[(size_t) c] *= r46;
                            double e6 = 0.0;
                            quantize_row_rocmfp6_w(frow.data(), nullptr, K, hw, &e6);
                            e6 *= (double) sc6 * (double) sc6 * p_wt;
                            lq4 += e4;
                            lq6 += e6;
                            if (ltop.size() < 8 || e4 > ltop.back().err_q4) {
                                ltop.push_back({ lid, ti.name, (int) p, (int) m, e4, e6 });
                                std::sort(ltop.begin(), ltop.end(), [](const NeuronErrRec & a, const NeuronErrRec & b) {
                                    return a.err_q4 > b.err_q4;
                                });
                                if (ltop.size() > 8) ltop.resize(8);
                            }
                        }
                    }
                    t_q4[(size_t) tw] = lq4;
                    t_q6[(size_t) tw] = lq6;
                });
            }
            for (auto & th : ws) th.join();
            for (int tw = 0; tw < thr; ++tw) {
                sum_q4 += t_q4[(size_t) tw];
                sum_q6 += t_q6[(size_t) tw];
                std::lock_guard<std::mutex> lk(top_mtx);
                for (const auto & rec : t_top[(size_t) tw]) global_top_neurons.push_back(rec);
            }
        };

        std::vector<GroupRank> groups;
        std::vector<int> layer_ids;
        for (const auto & kv : down_by_l) layer_ids.push_back(kv.first);
        std::sort(layer_ids.begin(), layer_ids.end());

        const double t_rk0 = (double) std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch()).count();
        for (int lid : layer_ids) {
            if (gate_by_l.count(lid) && up_by_l.count(lid)) {
                const GgufTensorInfo & tg = *gate_by_l[lid];
                const GgufTensorInfo & tu = *up_by_l[lid];
                double q4 = 0.0, q6 = 0.0;
                eval_moe_tensor(tg, lid, q4, q6);
                eval_moe_tensor(tu, lid, q4, q6);
                const int64_t np_g = tg.ne[2] * tg.ne[3], rp_g = (tg.ne[1] + 15) & ~15ll;
                const size_t db = 2u * (size_t) np_g * (size_t) rp_g *
                                  (row_nbytes(TensorType::Q6_0_ROCMFPX, tg.ne[0]) - row_nbytes(TensorType::Q4_0_ROCMI4, tg.ne[0]));
                GroupRank gr;
                gr.layer = lid; gr.is_down = false;
                gr.names = { tg.name, tu.name };
                gr.err_q4 = q4; gr.err_q6 = q6;
                gr.delta_err = std::max(0.0, q4 - q6);
                gr.delta_bytes = db;
                gr.eff = (db > 0) ? (gr.delta_err / (double) db) : 0.0;
                groups.push_back(std::move(gr));
            }
            if (down_by_l.count(lid)) {
                const GgufTensorInfo & td = *down_by_l[lid];
                double q4 = 0.0, q6 = 0.0;
                eval_moe_tensor(td, lid, q4, q6);
                const int64_t np_d = td.ne[2] * td.ne[3], rp_d = (td.ne[1] + 15) & ~15ll;
                const size_t db = (size_t) np_d * (size_t) rp_d *
                                  (row_nbytes(TensorType::Q6_0_ROCMFPX, td.ne[0]) - row_nbytes(TensorType::Q4_0_ROCMI4, td.ne[0]));
                GroupRank gr;
                gr.layer = lid; gr.is_down = true;
                gr.names = { td.name };
                gr.err_q4 = q4; gr.err_q6 = q6;
                gr.delta_err = std::max(0.0, q4 - q6);
                gr.delta_bytes = db;
                gr.eff = (db > 0) ? (gr.delta_err / (double) db) : 0.0;
                groups.push_back(std::move(gr));
            }
        }
        std::sort(groups.begin(), groups.end(), [](const GroupRank & a, const GroupRank & b) {
            return a.eff > b.eff;
        });
        std::sort(global_top_neurons.begin(), global_top_neurons.end(), [](const NeuronErrRec & a, const NeuronErrRec & b) {
            return a.err_q4 > b.err_q4;
        });
        if (global_top_neurons.size() > 100) global_top_neurons.resize(100);

        const size_t budget_bytes = (size_t) (error_budget_gb * 1024.0 * 1024.0 * 1024.0);
        size_t cur_bytes = base_gpu_bytes;
        double tot_err_q4 = 0.0, tot_err_after = 0.0;
        int n_prom_groups = 0;
        for (auto & gr : groups) {
            tot_err_q4 += gr.err_q4;
            if (cur_bytes + gr.delta_bytes <= budget_bytes) {
                gr.promoted = true;
                cur_bytes += gr.delta_bytes;
                tot_err_after += gr.err_q6;
                ++n_prom_groups;
                for (const auto & nm : gr.names) error_promoted_q6.insert(nm);
            } else {
                tot_err_after += gr.err_q4;
            }
        }
        const double rk_s = ((double) std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch()).count() - t_rk0) / 1000.0;
        std::fprintf(stderr,
                     "[512K-ERROR-RANK] Done in %.1fs | Baseline=%.2f GiB -> Promoted=%.2f GiB / %.2f GiB | "
                     "Groups promoted to Q6_0_ROCMFPX (per-16 scale): %d/%zu | Weighted Error Reduction: %.2f%%\n",
                     rk_s, (double) base_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                     (double) cur_bytes / (1024.0 * 1024.0 * 1024.0), error_budget_gb,
                     n_prom_groups, groups.size(),
                     (tot_err_q4 > 0.0) ? (100.0 * (tot_err_q4 - tot_err_after) / tot_err_q4) : 0.0);
        for (size_t gi = 0; gi < std::min<size_t>(12, groups.size()); ++gi) {
            const auto & g = groups[gi];
            std::fprintf(stderr, "  #%02zu L%02d %-7s | err_q4=%.4e -> err_q6=%.4e (-%.1f%%) | +%.3f GiB | %s\n",
                         gi + 1, g.layer, g.is_down ? "down" : "gate+up",
                         g.err_q4, g.err_q6, (g.err_q4 > 0.0 ? 100.0 * (g.err_q4 - g.err_q6) / g.err_q4 : 0.0),
                         (double) g.delta_bytes / (1024.0 * 1024.0 * 1024.0),
                         g.promoted ? "PROMOTED->Q6_0_ROCMFPX" : "Q4_0_ROCMI4");
        }
        if (!error_report_path.empty()) {
            if (FILE * fr = std::fopen(error_report_path.c_str(), "w")) {
                std::fprintf(fr, "{\n  \"calibration_tokens\": %llu,\n  \"budget_gib\": %.3f,\n  \"baseline_gib\": %.3f,\n  \"final_gib\": %.3f,\n  \"total_err_q4\": %.8e,\n  \"total_err_after\": %.8e,\n  \"error_reduction_pct\": %.4f,\n  \"promoted_groups\": %d,\n  \"total_groups\": %zu,\n  \"groups\": [\n",
                             (unsigned long long) im_total_tokens, error_budget_gb,
                             (double) base_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                             (double) cur_bytes / (1024.0 * 1024.0 * 1024.0),
                             tot_err_q4, tot_err_after,
                             (tot_err_q4 > 0.0) ? (100.0 * (tot_err_q4 - tot_err_after) / tot_err_q4) : 0.0,
                             n_prom_groups, groups.size());
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    const auto & g = groups[gi];
                    std::fprintf(fr, "    {\"rank\": %zu, \"layer\": %d, \"kind\": \"%s\", \"err_q4\": %.8e, \"err_q6\": %.8e, \"delta_gib\": %.4f, \"promoted_q6\": %s}%s\n",
                                 gi + 1, g.layer, g.is_down ? "down" : "gate_up", g.err_q4, g.err_q6,
                                 (double) g.delta_bytes / (1024.0 * 1024.0 * 1024.0),
                                 g.promoted ? "true" : "false", (gi + 1 < groups.size() ? "," : ""));
                }
                std::fprintf(fr, "  ],\n  \"top_neurons\": [\n");
                for (size_t ni = 0; ni < global_top_neurons.size(); ++ni) {
                    const auto & nr = global_top_neurons[ni];
                    std::fprintf(fr, "    {\"rank\": %zu, \"layer\": %d, \"tensor\": \"%s\", \"expert\": %d, \"neuron\": %d, \"err_q4\": %.8e, \"err_q6\": %.8e}%s\n",
                                 ni + 1, nr.layer, nr.tensor.c_str(), nr.expert, nr.neuron, nr.err_q4, nr.err_q6,
                                 (ni + 1 < global_top_neurons.size() ? "," : ""));
                }
                std::fprintf(fr, "  ]\n}\n");
                std::fclose(fr);
                std::fprintf(stderr, "[512K-ERROR-RANK] Wrote full neuron & group ranking report -> %s\n", error_report_path.c_str());
            }
        }
    }

    // Build deterministic output layout plan for every tensor + companion blobs.
    std::vector<OutputPlanItem> plan;
    plan.reserve(src.tensors().size() + 16);

    for (const auto & ti : src.tensors()) {
        // Skip old internal metadata blobs so we regenerate them cleanly below.
        if (ti.name.rfind("__rocmfpx__.", 0) == 0) continue;
        const bool is_ple_table = (ti.name.find("per_layer_token_embd") != std::string::npos);
        if (skip_ple && is_ple_table) continue;

        OutputPlanItem item;
        item.name   = ti.name;
        item.src_ti = &ti;
        item.n_dims = ti.n_dims;
        for (int d = 0; d < 4; ++d) item.ne[d] = ti.ne[d];

        const bool is_float_src = (ti.type == TensorType::F32 || ti.type == TensorType::F16 || ti.type == TensorType::BF16);
        const bool is_quantizable_src = out_cfg.is_nemochonk ? (ti.type == TensorType::MXFP4)
                                                             : (is_float_src || ti.type == TensorType::MXFP4 || ti.type == TensorType::Q8_0);
        const bool lm_q4_repack = (lm_head_q4 && ti.name == "output.weight" &&
                                   ti.type == TensorType::Q8_0 && !ti.is_preswizzled && ti.n_dims == 2 && ti.ne[1] >= 16);
        const bool can_quant_ple = (!copy_mode && is_float_src && is_ple_table && ti.n_dims == 2 && (ti.ne[0] % 32 == 0));
        const bool can_quant_2d3d = (((!copy_mode && is_quantizable_src) || lm_q4_repack) && !is_sensitive_tensor(ti.name) &&
                                     (ti.n_dims == 2 || ti.n_dims == 3) && ti.ne[1] >= 16);

        if (can_quant_ple) {
            // Compress disk-lazy BF16/F16 PLE table -> Q8_0 (~2x smaller NVMe footprint & I/O, 0 B GPU VRAM!)
            item.out_type      = TensorType::Q8_0;
            item.will_quantize = true;
        } else if (hybrid_mode == 3 && !copy_mode) {
            // Wave 11D FPX-1.8 Trellis (~1.725-1.85 bpw MoE + protected high-precision trunk):
            // - DeepSeek-V4.1 (K % 256 == 0 on all MoE): Q1_5/Q2_T MoE + Q6_0_ROCMFPX trunk + Q8_0 token_embd
            // - Qwen3.8-Flash-Next (qwen4exp, gate/up K=2560 % 256 == 0, down K=640 % 32 == 0):
            //   gate/up -> Q1_5_ROCMFPX (sensitive L -> Q2_T_ROCMFPX), down -> Q2_0_ROCME8 (sensitive L -> Q4_0_ROCMI4),
            //   lm_head & full-attn -> Q6_0_ROCMFPX, GDN/HC/shexp -> Q4_0_ROCMI4, token_embd/ssm_alpha/ssm_beta/inject -> Q8_0!
            TensorType tgt = ti.type;
            const bool is_qwen4exp = (out_cfg.architecture == "qwen4exp");
            const bool is_moe_exp = (ti.n_dims == 3 &&
                                     (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                      ti.name.find("ffn_up_exps.weight")   != std::string::npos ||
                                      ti.name.find("ffn_down_exps.weight") != std::string::npos));
            auto layer_in_env_list = [](const char * env_name, int L, bool & has_env) -> bool {
                const char * v = std::getenv(env_name);
                if (!v) { has_env = false; return false; }
                has_env = true;
                if (std::strcmp(v, "none") == 0 || std::strcmp(v, "NONE") == 0 || *v == '\0') return false;
                const char * p = v;
                while (*p) {
                    while (*p == ',' || *p == ' ') ++p;
                    if (!*p) break;
                    char * endp = nullptr;
                    long lv = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if ((int) lv == L) return true;
                    p = endp;
                }
                return false;
            };
            if (is_moe_exp && is_quantizable_src) {
                const int L = parse_blk_layer_idx(ti.name);
                const int n_lay = (int) std::max<uint32_t>(1u, out_cfg.n_layer);
                const bool is_down = (ti.name.find("ffn_down_exps.weight") != std::string::npos);
                if (is_qwen4exp && (ti.ne[0] % 256 != 0)) {
                    // Qwen3.8 down_exps (K=640, divisible by 32): Hessian-weighted 8D E8 lattice (Q2_0_ROCME8), optional Q4_0_ROCMI4 override!
                    bool has_q4_env = false;
                    const bool prom_q4 = layer_in_env_list("ROCMFPX_FPX18_Q4_DOWN_LAYERS", L, has_q4_env);
                    tgt = (has_q4_env && prom_q4) ? TensorType::Q4_0_ROCMI4 : TensorType::Q2_0_ROCME8;
                } else if (is_qwen4exp) {
                    // Qwen3.8 gate/up_exps (K=2560 = 10x256): 2D Vector Trellis Q1_5 + optional sensitive Q2_T layers!
                    bool has_q2t_env = false;
                    const bool env_q2t = layer_in_env_list("ROCMFPX_FPX18_Q2T_LAYERS", L, has_q2t_env);
                    const bool sens_moe = has_q2t_env ? env_q2t : (L == 0 || L == n_lay - 1);
                    tgt = sens_moe ? TensorType::Q2_T_ROCMFPX : TensorType::Q1_5_ROCMFPX;
                } else {
                    // DeepSeek-V4.1 sensitive MoE layers: first, last, high-sensitivity L30..34 gate/up/down, and L20..39 down_exps!
                    const bool sens_moe = (L == 0 || L == n_lay - 1 ||
                                           (n_lay >= 40 && L >= 30 && L <= 34) ||
                                           (is_down && L >= n_lay / 2));
                    tgt = sens_moe ? TensorType::Q2_T_ROCMFPX : TensorType::Q1_5_ROCMFPX;
                }
            } else if (ti.name == "token_embd.weight" && is_float_src) {
                tgt = TensorType::Q8_0;
            } else if (is_qwen4exp && is_quantizable_src && ti.type != TensorType::F32 && ti.n_dims == 2 && ti.ne[1] >= 16 &&
                       !is_sensitive_tensor(ti.name) &&
                       ti.name != "token_embd.weight" &&
                       ti.name.find("indexer.") == std::string::npos &&
                       ti.name.find("ssm_alpha") == std::string::npos &&
                       ti.name.find("ssm_beta.weight") == std::string::npos &&
                       ti.name.find("_inject.weight") == std::string::npos) {
                const bool q6_attn_on = (std::getenv("ROCMFPX_FPX18_Q6_ATTN") == nullptr ||
                                         std::strcmp(std::getenv("ROCMFPX_FPX18_Q6_ATTN"), "0") != 0);
                const bool is_full_attn = (ti.name.find("attn_q.weight")      != std::string::npos ||
                                           ti.name.find("attn_k.weight")      != std::string::npos ||
                                           ti.name.find("attn_v.weight")      != std::string::npos ||
                                           ti.name.find("attn_output.weight") != std::string::npos);
                if (ti.name == "output.weight") {
                    tgt = lm_head_q4 ? TensorType::Q4_0_ROCMI4 : TensorType::Q6_0_ROCMFPX;
                } else if (q6_attn_on && is_full_attn) {
                    tgt = TensorType::Q6_0_ROCMFPX;
                } else {
                    tgt = TensorType::Q4_0_ROCMI4;
                }
            } else if (is_float_src && ti.type != TensorType::F32 && ti.n_dims == 2 &&
                       (ti.name == "output.weight" ||
                        ti.name.find("attn_q_a.weight")       != std::string::npos ||
                        ti.name.find("attn_q_b.weight")       != std::string::npos ||
                        ti.name.find("attn_kv.weight")        != std::string::npos ||
                        ti.name.find("attn_output_a.weight")  != std::string::npos ||
                        ti.name.find("attn_output_b.weight")  != std::string::npos ||
                        ti.name.find("engram_kv.weight")      != std::string::npos ||
                        ti.name.find("ffn_gate_shexp.weight") != std::string::npos ||
                        ti.name.find("ffn_up_shexp.weight")   != std::string::npos ||
                        ti.name.find("ffn_down_shexp.weight") != std::string::npos)) {
                tgt = TensorType::Q6_0_ROCMFPX;
            }
            const auto tr = get_type_traits(tgt);
            if (tgt != ti.type && (ti.ne[0] % tr.block_elems == 0)) {
                item.out_type      = tgt;
                item.will_quantize = true;
            } else {
                item.out_type = ti.type;
            }
        } else if (can_quant_2d3d) {
            TensorType tgt = req_type;
            if (out_cfg.is_nemochonk && ti.type == TensorType::MXFP4) {
                const bool is_nc_w1 = (ti.name.find("moe_w1_exps.weight") != std::string::npos);
                const bool is_nc_w2 = (ti.name.find("moe_w2_exps.weight") != std::string::npos);
                const int  lid      = parse_blk_layer_idx(ti.name);
                if (hybrid_mode == 4) {
                    // NemoChonk FPX-2.75 (~28.3 GiB total -> 100% VRAM-resident on 1x 32GB R9700 with DFlash2 or MTP!):
                    // Top 10 sensitive MoE tensors -> 14-bit Trellis Q3_T_ROCMFPX (3.125 bpw, ~17.5 dB);
                    // remaining 46 trunk + 2 MTP MoE tensors -> 14-bit Trellis Q2_T_ROCMFPX (2.125 bpw, ~12.5 dB)!
                    const bool is_q3_sens = (is_nc_w2 && (lid == 3 || lid == 4 || lid == 10 || lid == 15 ||
                                                          lid == 25 || lid == 30 || lid == 36 || lid == 37)) ||
                                            (is_nc_w1 && (lid == 3 || lid == 37));
                    tgt = is_q3_sens ? TensorType::Q3_T_ROCMFPX : TensorType::Q2_T_ROCMFPX;
                } else if (hybrid_mode == 1) {
                    // NemoChonk FPX-3 (~3.25 bpw MoE): W1 -> Q2_0_ROCME8 (2.25 bpw), W2 -> lossless MXFP4 (4.25 bpw)!
                    tgt = is_nc_w1 ? TensorType::Q2_0_ROCME8 : TensorType::MXFP4;
                } else if (hybrid_mode == 2) {
                    // NemoChonk UniQ-2.6 / FPX-2 (~2.55 bpw overall, ~28.7 GiB -> 100% VRAM-resident on 1x 32GB R9700!):
                    // Protect first (blk.3) and last (blk.37) MoE layer W2 as 100% lossless MXFP4; all other MoE -> Q2_0_ROCME8!
                    const bool keep_lossless = (is_nc_w2 && (lid == 3 || lid == 37));
                    tgt = keep_lossless ? TensorType::MXFP4 : TensorType::Q2_0_ROCME8;
                } else if (req_type == TensorType::Q2_0_ROCME8 || req_type == TensorType::Q4_16_UNIQ ||
                           req_type == TensorType::Q2_T_ROCMFPX || req_type == TensorType::Q3_T_ROCMFPX) {
                    tgt = req_type;
                } else {
                    tgt = ti.type;
                }
            } else if (hybrid_mode == 1) {
                // Wave 7D HYBRID_I4_E8 (~3.0 bpw mixed precision):
                // - Routed MoE gate+up (or dense FFN gate+up) -> Q2_0_ROCME8 (2.25 bpw, native 8D E8 lattice!)
                // - MoE down_exps, shared experts, GDN, HC, dense down/attn -> Q4_0_ROCMI4 (4.25 bpw)
                // - Sensitive core (embeddings, MoE attn, dense L0, MTP eh_proj) -> Q8_0 (or Q4_0_ROCMI4 LM head with --lm-head-q4)
                const bool is_moe_gu = (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                        ti.name.find("ffn_up_exps.weight") != std::string::npos);
                const bool is_dense_gu = (out_cfg.n_expert == 0 &&
                                          (ti.name.find("ffn_gate.weight") != std::string::npos ||
                                           ti.name.find("ffn_up.weight") != std::string::npos));
                tgt = (is_moe_gu || is_dense_gu) ? TensorType::Q2_0_ROCME8 : TensorType::Q4_0_ROCMI4;
            } else if (hybrid_mode == 2) {
                // Wave 9C ROCME8_MOE (~2.5 bpw all-routed-MoE E8 lattice):
                // - ALL routed MoE experts (gate+up+down_exps) -> Q2_0_ROCME8 (2.25 bpw, native 8D E8 lattice!)
                // - Shared experts, GDN, HC, dense FFN -> Q4_0_ROCMI4 (4.25 bpw)
                // - Sensitive core (embeddings, MoE attn, dense L0, MTP eh_proj) -> Q8_0 (or Q4_0_ROCMI4 LM head with --lm-head-q4)
                const bool is_moe_all = (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                         ti.name.find("ffn_up_exps.weight") != std::string::npos ||
                                         ti.name.find("ffn_down_exps.weight") != std::string::npos);
                tgt = is_moe_all ? TensorType::Q2_0_ROCME8 : TensorType::Q4_0_ROCMI4;
            } else if (uniq_api && uniq_budget_gb > 0.0) {
                auto uit = uniq_assigned_type.find(ti.name);
                if (uit != uniq_assigned_type.end()) {
                    tgt = uit->second;
                } else {
                    const int32_t cls = uniq_api->classify_core_tier(ti.name.c_str(), out_cfg.n_expert > 0 ? 1 : 0, bf16_core ? 1 : 0);
                    if (cls == 0)      tgt = ti.type;
                    else if (cls == 1) tgt = TensorType::Q4_16_UNIQ;
                    else if (cls == 2) tgt = TensorType::Q6_0_ROCMFPX;
                    else if (cls == 3) tgt = TensorType::Q8_0;
                }
            } else if (error_budget_gb > 0.0) {
                if (error_promoted_q6.count(ti.name)) {
                    tgt = TensorType::Q6_0_ROCMFPX;
                } else if (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                           ti.name.find("ffn_up_exps.weight")   != std::string::npos ||
                           ti.name.find("ffn_down_exps.weight") != std::string::npos) {
                    tgt = TensorType::Q4_0_ROCMI4;
                } else {
                    // Promote all non-MoE core projections (GDN ssm_*, HC hc_*, shared experts) to finer per-16 Q6_0_ROCMFPX!
                    tgt = TensorType::Q6_0_ROCMFPX;
                }
            } else if (uniq_api && req_type == TensorType::Q4_16_UNIQ) {
                const int32_t cls = uniq_api->classify_core_tier(ti.name.c_str(), out_cfg.n_expert > 0 ? 1 : 0, bf16_core ? 1 : 0);
                if (cls == 0)      tgt = ti.type;
                else if (cls == 1) tgt = TensorType::Q4_16_UNIQ;
                else if (cls == 2) tgt = TensorType::Q6_0_ROCMFPX;
                else if (cls == 3) tgt = TensorType::Q8_0;
            }
            if (ti.name == "output.weight" && lm_head_q4) {
                tgt = (ti.ne[0] % 32 == 0) ? TensorType::Q4_0_ROCMI4 : ti.type;
            } else if (!(uniq_api && bf16_core) && (ti.name == "token_embd.weight" || ti.name == "output.weight" ||
                ti.name.find("attn_kv_b.weight") != std::string::npos ||
                ti.name.find("attn_q_a.weight") != std::string::npos ||
                ti.name.find("attn_q_b.weight") != std::string::npos ||
                ti.name.find("attn_kv_a_mqa.weight") != std::string::npos ||
                ti.name.find("attn_output.weight") != std::string::npos ||
                (out_cfg.n_expert > 0 && (ti.name.find("attn_q.weight") != std::string::npos ||
                                          ti.name.find("attn_k.weight") != std::string::npos ||
                                          ti.name.find("attn_v.weight") != std::string::npos)) ||
                ti.name.find("nextn.eh_proj.weight") != std::string::npos ||
                ti.name.find("nextn.embed_tokens.weight") != std::string::npos ||
                ti.name.find("nextn.shared_head.weight") != std::string::npos ||
                (out_cfg.n_expert > 0 && ti.name.rfind("blk.0.ffn_", 0) == 0 &&
                 ti.name.find("_exps.") == std::string::npos))) {
                // Keep embeddings, lm_head, attention projections on MoE models, MTP eh_proj, and MoE dense L0 at Q8_0!
                tgt = (ti.ne[0] % 32 == 0) ? TensorType::Q8_0 : ti.type;
            }
            const auto tr = get_type_traits(tgt);
            if (tgt != ti.type && (ti.ne[0] % tr.block_elems == 0)) {
                item.out_type      = tgt;
                item.will_quantize = true;
                if (hadamard_blk == 256 && (ti.ne[0] % 256 == 0) &&
                    ti.name != "token_embd.weight" && ti.name != "output.weight") {
                    item.will_hadamard = true;
                    out_cfg.hadamard_weights.insert(ti.name);
                    if (out_cfg.hadamard_signs.find((uint32_t) ti.ne[0]) == out_cfg.hadamard_signs.end()) {
                        out_cfg.hadamard_signs[(uint32_t) ti.ne[0]] = make_hadamard_signs((uint32_t) ti.ne[0]);
                    }
                }
            } else {
                item.out_type = ti.type;
            }
        } else {
            item.out_type = ti.type;
        }

        item.will_preswizzle = do_preswizzle && should_preswizzle_tensor(item.name, item.out_type, item.n_dims, item.ne);
        item.st_dtype        = st_dtype_for(item.out_type, item.will_preswizzle);

        size_t out_nbytes = 0;
        if (item.will_preswizzle) {
            const int64_t n_planes = item.ne[2] * item.ne[3];
            const int64_t rows_pad = (item.ne[1] + 15) & ~15ll;
            out_nbytes = (size_t) n_planes * (size_t) rows_pad * row_nbytes(item.out_type, item.ne[0]);
        } else if (item.will_quantize) {
            const int64_t n_rows = item.ne[1] * item.ne[2] * item.ne[3];
            out_nbytes = (size_t) n_rows * row_nbytes(item.out_type, item.ne[0]);
        } else if (ti.is_preswizzled && !do_preswizzle) {
            const int64_t n_rows = item.ne[1] * item.ne[2] * item.ne[3];
            out_nbytes = (size_t) n_rows * row_nbytes(item.out_type, item.ne[0]);
        } else {
            out_nbytes = ti.nbytes;
        }
        item.rel_end = out_nbytes; // temporary store size
        const bool need_scale = item.will_quantize &&
                                (item.out_type == TensorType::Q4_0_ROCMI4 ||
                                 item.out_type == TensorType::Q4_16_UNIQ  ||
                                 item.out_type == TensorType::Q6_0_ROCMFPX ||
                                 item.out_type == TensorType::Q2_0_ROCME8) &&
                                item.name.size() > 7 &&
                                item.name.compare(item.name.size() - 7, 7, ".weight") == 0;
        item.has_companion_scale = need_scale;
        plan.push_back(std::move(item));
        if (need_scale) {
            OutputPlanItem sitem;
            const auto & prev = plan.back();
            sitem.name              = prev.name.substr(0, prev.name.size() - 7) + ".scale";
            sitem.out_type          = TensorType::F32;
            sitem.st_dtype          = "F32";
            sitem.n_dims            = 1;
            const int64_t n_planes  = prev.ne[2] * prev.ne[3];
            sitem.ne[0]             = n_planes;
            sitem.is_scale_for_prev = true;
            sitem.inline_bytes.resize((size_t) n_planes * sizeof(float), 0);
            sitem.rel_end           = sitem.inline_bytes.size();
            plan.push_back(std::move(sitem));
        }
    }

    // Add Hadamard sign blobs
    for (const auto & kv : out_cfg.hadamard_signs) {
        OutputPlanItem item;
        item.name     = "__rocmfpx__.hadamard_signs." + std::to_string(kv.first);
        item.out_type = TensorType::UNKNOWN;
        item.st_dtype = "I8";
        item.n_dims   = 1;
        item.ne[0]    = (int64_t) kv.second.size();
        item.inline_bytes.resize(kv.second.size());
        std::memcpy(item.inline_bytes.data(), kv.second.data(), kv.second.size());
        item.rel_end  = item.inline_bytes.size();
        plan.push_back(std::move(item));
    }

    // Add self-contained tokenizer blobs (zero external tokenizer files required!)
    const auto & tok = src.tokenizer();
    if (!tok.id_to_token.empty()) {
        {
            OutputPlanItem item;
            item.name = "__rocmfpx__.vocab_tokens";
            item.st_dtype = "U8";
            item.inline_bytes = pack_string_list_blob(tok.id_to_token);
            item.ne[0] = (int64_t) item.inline_bytes.size();
            item.rel_end = item.inline_bytes.size();
            plan.push_back(std::move(item));
        }
        if (!tok.raw_merges.empty()) {
            OutputPlanItem item;
            item.name = "__rocmfpx__.vocab_merges";
            item.st_dtype = "U8";
            item.inline_bytes = pack_string_list_blob(tok.raw_merges);
            item.ne[0] = (int64_t) item.inline_bytes.size();
            item.rel_end = item.inline_bytes.size();
            plan.push_back(std::move(item));
        }
        if (!tok.token_is_special.empty()) {
            OutputPlanItem item;
            item.name = "__rocmfpx__.vocab_special";
            item.st_dtype = "U8";
            item.inline_bytes = tok.token_is_special;
            item.ne[0] = (int64_t) item.inline_bytes.size();
            item.rel_end = item.inline_bytes.size();
            plan.push_back(std::move(item));
        }
    }

    // Add DeepSeek-V4.1 Engram compressed vocabulary lookup table if present!
    if (!out_cfg.engram_token_map.empty()) {
        OutputPlanItem item;
        item.name     = "__rocmfpx__.engram_token_map";
        item.st_dtype = "U8";
        item.inline_bytes.resize(out_cfg.engram_token_map.size() * sizeof(int32_t));
        std::memcpy(item.inline_bytes.data(), out_cfg.engram_token_map.data(), item.inline_bytes.size());
        item.ne[0]   = (int64_t) item.inline_bytes.size();
        item.rel_end = item.inline_bytes.size();
        plan.push_back(std::move(item));
    }

    // Assign 64-byte aligned offsets and construct safetensors JSON header.
    uint64_t cur_off = 0;
    Json tm_obj = Json::make_obj();
    Json hdr    = Json::make_obj();
    // Place __metadata__ first in the safetensors JSON header for instant O(1) format sniffing!
    hdr.set("__metadata__", Json::make_obj());
    for (auto & item : plan) {
        const size_t sz = (size_t) item.rel_end;
        cur_off = (cur_off + 63ull) & ~63ull;
        item.rel_begin = cur_off;
        item.rel_end   = cur_off + sz;
        cur_off        = item.rel_end;

        Json entry = Json::make_obj();
        entry.set("dtype", Json::make_str(item.st_dtype));
        Json shp = Json::make_arr();
        if (std::strcmp(item.st_dtype, "U8") == 0 || std::strcmp(item.st_dtype, "I8") == 0) {
            shp.arr.push_back(Json::make_int((int64_t) sz));
        } else {
            for (int d = (int) item.n_dims - 1; d >= 0; --d) shp.arr.push_back(Json::make_int(item.ne[d]));
        }
        entry.set("shape", std::move(shp));
        Json offs = Json::make_arr();
        offs.arr.push_back(Json::make_int((int64_t) item.rel_begin));
        offs.arr.push_back(Json::make_int((int64_t) item.rel_end));
        entry.set("data_offsets", std::move(offs));
        hdr.set(item.name, std::move(entry));

        if (item.src_ti != nullptr || item.is_scale_for_prev) {
            Json tma = Json::make_arr();
            tma.arr.push_back(Json::make_int((int64_t) (uint32_t) item.out_type));
            tma.arr.push_back(Json::make_int((int64_t) item.n_dims));
            tma.arr.push_back(Json::make_int(item.ne[0]));
            tma.arr.push_back(Json::make_int(item.ne[1]));
            tma.arr.push_back(Json::make_int(item.ne[2]));
            tma.arr.push_back(Json::make_int(item.ne[3]));
            tma.arr.push_back(Json::make_int(item.will_preswizzle ? 1 : 0));
            tm_obj.set(item.name, std::move(tma));
        }
    }

    Json meta = Json::make_obj();
    meta.set("format", Json::make_str("rocmfpx_v1"));
    meta.set("rocmfpx.architecture", Json::make_str(out_cfg.architecture));
    meta.set("rocmfpx.name", Json::make_str(out_cfg.name));
    meta.set("rocmfpx.layout", Json::make_str(do_preswizzle ? "AMD_TILE16_SWIZ" : "GGUF_ROW_MAJOR"));
    meta.set("rocmfpx.config_json", Json::make_str(serialize_model_config_json(out_cfg, tok.is_byte_level, tok.is_tekken, tok.tekken_num_special)));
    meta.set("rocmfpx.tensor_meta", Json::make_str(json_dump(tm_obj)));
    if (uniq_api) {
        if (uniq_api->quantizer_name) meta.set("uniq.quantizer", Json::make_str(uniq_api->quantizer_name));
        if (uniq_api->version_str)    meta.set("uniq.version",   Json::make_str(uniq_api->version_str));
        if (uniq_api->format_str)     meta.set("uniq.format",    Json::make_str(uniq_api->format_str));
        if (uniq_api->license_str)    meta.set("uniq.license",   Json::make_str(uniq_api->license_str));
        meta.set("uniq.sinq_paired_perm", Json::make_str(uniq_opt ? "true" : "false"));
        meta.set("uniq.bf16_core",        Json::make_str(bf16_core ? "true" : "false"));
    }
    hdr.set("__metadata__", std::move(meta));

    std::string hdr_str = json_dump(hdr);
    // Pad JSON header with spaces so (8 + hdr_str.size()) is 64-byte aligned (for direct mmap cacheline alignment!).
    while (((8ull + hdr_str.size()) & 63ull) != 0) hdr_str.push_back(' ');
    const uint64_t hdr_len = (uint64_t) hdr_str.size();
    const uint64_t total_payload = cur_off;

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        std::fprintf(stderr, "rocmfpx-quantize: failed to create output '%s'\n", out_path.c_str());
        return 1;
    }
    if (std::fwrite(&hdr_len, 8, 1, fout) != 1 || std::fwrite(hdr_str.data(), 1, hdr_str.size(), fout) != hdr_str.size()) {
        std::fclose(fout);
        std::fprintf(stderr, "rocmfpx-quantize: failed writing header\n");
        return 1;
    }

    auto t_start = std::chrono::steady_clock::now();
    const char * mode_lbl = copy_mode ? "repack"
                          : (hybrid_mode == 1 ? "FPX-3 (HYBRID_I4_E8)"
                          : (hybrid_mode == 2 ? "FPX-2 (ROCME8_MOE)"
                          : (hybrid_mode == 3 ? "FPX-1.8 (DS41_TRELLIS)"
                          : (hybrid_mode == 4 ? "FPX-2.75 (NC_TRELLIS_275)"
                                              : get_type_traits(req_type).name))));
    if (json_progress) {
        std::printf("{\"event\":\"start\",\"total_tensors\":%zu,\"total_bytes\":%llu,\"mode\":\"%s\",\"preswizzle\":%s,\"hadamard\":%d,\"gpu\":%d}\n",
                    plan.size(), (unsigned long long) total_payload,
                    mode_lbl,
                    do_preswizzle ? "true" : "false", hadamard_blk, gpu_dev);
        std::fflush(stdout);
    } else {
        std::printf("rocmfpx-quantize: %s -> %s (%zu tensors, %.2f GiB payload, mode=%s, preswizzle=%s, hadamard=%d, gpu=%d, threads=%d)\n",
                    in_path.c_str(), out_path.c_str(), plan.size(),
                    (double) total_payload / (1024.0 * 1024.0 * 1024.0),
                    mode_lbl,
                    do_preswizzle ? "ON" : "OFF", hadamard_blk, gpu_dev, n_threads);
    }

    uint64_t written_payload = 0;
    uint8_t zero_pad[64] = {};

    for (size_t idx = 0; idx < plan.size(); ++idx) {
        const auto & item = plan[idx];
        // Write alignment padding before tensor
        if (item.rel_begin > written_payload) {
            const size_t pad = (size_t) (item.rel_begin - written_payload);
            if (std::fwrite(zero_pad, 1, pad, fout) != pad) { std::fclose(fout); return 1; }
            written_payload += pad;
        }

        const size_t out_sz = (size_t) (item.rel_end - item.rel_begin);
        if (!item.inline_bytes.empty()) {
            if (std::fwrite(item.inline_bytes.data(), 1, out_sz, fout) != out_sz) { std::fclose(fout); gpu_quantize_trellis_cleanup(); return 1; }
        } else {
            const auto & ti = *item.src_ti;
            const bool use_gpu_trellis = item.will_quantize && !item.will_hadamard && !item.has_companion_scale &&
                                         gpu_dev >= 0 &&
                                         (item.out_type == TensorType::Q1_5_ROCMFPX ||
                                          item.out_type == TensorType::Q2_T_ROCMFPX ||
                                          item.out_type == TensorType::Q3_T_ROCMFPX) &&
                                         (ti.type == TensorType::MXFP4 || ti.type == TensorType::Q8_0 || ti.type == TensorType::BF16 || ti.type == TensorType::F32) &&
                                         (!item.will_preswizzle || (item.ne[1] % 16 == 0));

            if (use_gpu_trellis) {
                // Streaming GPU Viterbi Trellis quantizer (< 200 MiB peak host RAM, < 320 MiB VRAM on dedicated GPU!)
                const int64_t K          = item.ne[0];
                const int64_t M_plane    = item.ne[1];
                const int64_t n_planes   = item.ne[2] * item.ne[3];
                const size_t  in_rb      = row_nbytes(ti.type, K);
                const size_t  out_rb     = row_nbytes(item.out_type, K);
                const size_t  plane_in_b = (size_t) M_plane * in_rb;
                const size_t  plane_out_b = (size_t) M_plane * out_rb;
                const int64_t batch_p    = std::max<int64_t>(1, std::min<int64_t>(n_planes, 16));
                std::vector<uint8_t> chunk_in((size_t) batch_p * plane_in_b);
                std::vector<uint8_t> chunk_unswiz;
                if (ti.is_preswizzled) chunk_unswiz.resize((size_t) batch_p * plane_in_b);
                std::vector<uint8_t> chunk_out((size_t) batch_p * plane_out_b);

                // Resolve optional calibration imatrix slice for this tensor (shared [D] for gate/up, per-expert [FF] for down!)
                const int layer_id = parse_blk_layer_idx(item.name);
                const bool is_gu_im = (!im_gu_data.empty() && layer_id >= 0 && (uint32_t) layer_id < im_nl &&
                                       (int64_t) im_D == K &&
                                       (item.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                        item.name.find("ffn_up_exps.weight")   != std::string::npos));
                const bool is_dn_im = (!im_dn_data.empty() && layer_id >= 0 && (uint32_t) layer_id < im_nl &&
                                       (int64_t) im_ff == K && (int64_t) im_ne == n_planes &&
                                       item.name.find("ffn_down_exps.weight") != std::string::npos);

                for (int64_t p0 = 0; p0 < n_planes; p0 += batch_p) {
                    const int64_t pc = std::min(batch_p, n_planes - p0);
                    const size_t  in_b  = (size_t) pc * plane_in_b;
                    const size_t  out_b = (size_t) pc * plane_out_b;
                    if (!src.read_tensor_slice(ti, (uint64_t) p0 * plane_in_b, chunk_in.data(), in_b)) {
                        std::fprintf(stderr, "\nrocmfpx-quantize: read failed on %s plane %lld\n", item.name.c_str(), (long long) p0);
                        std::fclose(fout);
                        gpu_quantize_trellis_cleanup();
                        return 1;
                    }
                    const uint8_t * gpu_in_ptr = chunk_in.data();
                    if (ti.is_preswizzled) {
                        const int uthr = (int) std::min<int64_t>(n_threads, pc);
                        std::vector<std::thread> uw;
                        uw.reserve((size_t) uthr);
                        for (int tw = 0; tw < uthr; ++tw) {
                            const int64_t i0 = pc * tw / uthr;
                            const int64_t i1 = pc * (tw + 1) / uthr;
                            uw.emplace_back([&, i0, i1]() {
                                for (int64_t i = i0; i < i1; ++i) {
                                    MemoryManager::unswizzle_tile16(
                                        chunk_in.data() + (size_t) i * plane_in_b,
                                        chunk_unswiz.data() + (size_t) i * plane_in_b,
                                        ti.type, M_plane, K);
                                }
                            });
                        }
                        for (auto & th : uw) th.join();
                        gpu_in_ptr = chunk_unswiz.data();
                    }
                    const float * imp_ptr = nullptr;
                    int64_t imp_prows = 0;
                    if (is_gu_im) {
                        imp_ptr   = im_gu_data.data() + (size_t) layer_id * im_D;
                        imp_prows = 0;
                    } else if (is_dn_im) {
                        imp_ptr   = im_dn_data.data() + ((size_t) layer_id * im_ne + (size_t) p0) * im_ff;
                        imp_prows = M_plane;
                    }
                    if (!gpu_quantize_trellis_rows(gpu_dev, gpu_in_ptr, ti.type, chunk_out.data(),
                                                   item.out_type, pc * M_plane, K, item.will_preswizzle,
                                                   imp_ptr, imp_prows)) {
                        std::fprintf(stderr, "\nrocmfpx-quantize: GPU Viterbi failed on %s\n", item.name.c_str());
                        std::fclose(fout);
                        gpu_quantize_trellis_cleanup();
                        return 1;
                    }
                    if (std::fwrite(chunk_out.data(), 1, out_b, fout) != out_b) {
                        std::fprintf(stderr, "\nrocmfpx-quantize: write failed on %s\n", item.name.c_str());
                        std::fclose(fout);
                        gpu_quantize_trellis_cleanup();
                        return 1;
                    }
                }
            } else {
                std::vector<uint8_t> raw_in_buf;
                const uint8_t * raw_in = (const uint8_t *) src.mapped_ptr(ti);
                if (!raw_in) {
                    raw_in_buf.resize(ti.nbytes);
                    if (!src.read_tensor_slice(ti, 0, raw_in_buf.data(), ti.nbytes)) { std::fclose(fout); gpu_quantize_trellis_cleanup(); return 1; }
                    raw_in = raw_in_buf.data();
                }

                std::vector<uint8_t> work_buf;
                const uint8_t * write_ptr = raw_in;

                if (item.will_quantize) {
                    const int64_t K        = item.ne[0];
                    const int64_t M_plane  = item.ne[1];
                    const int64_t n_planes = item.ne[2] * item.ne[3];
                    const int64_t n_rows   = M_plane * n_planes;
                    const size_t  in_rb    = row_nbytes(ti.type, K);
                    const size_t  out_rb   = row_nbytes(item.out_type, K);

                    // If source tensor is already AMD_TILE16_SWIZ on disk (e.g., re-quantizing preswizzled MXFP4),
                    // unswizzle all planes back to row-major in parallel before decoding FP32 rows!
                    std::vector<uint8_t> unswiz_in_buf;
                    if (ti.is_preswizzled) {
                        const int64_t rows_pad   = (M_plane + 15) & ~15ll;
                        const size_t  plane_sw_b = (size_t) rows_pad * in_rb;
                        const size_t  plane_rm_b = (size_t) M_plane  * in_rb;
                        unswiz_in_buf.resize((size_t) n_planes * plane_rm_b);
                        const int uthr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_planes));
                        std::vector<std::thread> uw;
                        uw.reserve((size_t) uthr);
                        for (int tw = 0; tw < uthr; ++tw) {
                            const int64_t p0 = n_planes * tw / uthr;
                            const int64_t p1 = n_planes * (tw + 1) / uthr;
                            uw.emplace_back([&, p0, p1]() {
                                for (int64_t p = p0; p < p1; ++p) {
                                    MemoryManager::unswizzle_tile16(
                                        raw_in + (size_t) p * plane_sw_b,
                                        unswiz_in_buf.data() + (size_t) p * plane_rm_b,
                                        ti.type, M_plane, K);
                                }
                            });
                        }
                        for (auto & th : uw) th.join();
                        raw_in = unswiz_in_buf.data();
                    }

                    std::vector<uint8_t> q_rowmajor;
                    const int8_t * signs = nullptr;
                    if (item.will_hadamard) {
                        auto sit = out_cfg.hadamard_signs.find((uint32_t) K);
                        if (sit != out_cfg.hadamard_signs.end()) signs = sit->second.data();
                    }

                    // Exact per-tensor / per-expert dynamic-range scaling for UE4M3 formats (Q4_0_ROCMI4 / Q6_0_ROCMFPX):
                    // Keeps 100% of block scales in full 7-bit normal UE4M3 range [1/128..128] with ZERO subnormal underflow!
                    std::vector<float> plane_scales((size_t) n_planes, 1.0f);
                    std::vector<float> plane_inv_scales((size_t) n_planes, 1.0f);
                    if (item.has_companion_scale) {
                        const float qmax = (item.out_type == TensorType::Q6_0_ROCMFPX) ? 31.5f
                                         : (item.out_type == TensorType::Q2_0_ROCME8)  ? 1.875f
                                                                                        : 7.5f;
                        std::vector<float> plane_amax((size_t) n_planes, 0.0f);
                        const int sthr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_rows / 16));
                        std::vector<std::vector<float>> local_amax((size_t) sthr, std::vector<float>((size_t) n_planes, 0.0f));
                        std::vector<std::thread> sworkers;
                        sworkers.reserve((size_t) sthr);
                        for (int tw = 0; tw < sthr; ++tw) {
                            const int64_t r0 = n_rows * tw / sthr;
                            const int64_t r1 = n_rows * (tw + 1) / sthr;
                            sworkers.emplace_back([&, tw, r0, r1]() {
                                std::vector<float> frow((size_t) K), tmp((size_t) K);
                                auto & lam = local_amax[(size_t) tw];
                                for (int64_t r = r0; r < r1; ++r) {
                                    const int64_t p_idx = r / M_plane;
                                    const int64_t m_idx = r % M_plane;
                                    decode_uniq_row(item.name, raw_in, ti.type, K, M_plane, in_rb, p_idx, m_idx, frow.data(), tmp);
                                    if (signs) fwht256_row_inplace(frow.data(), signs, K);
                                    float rmax = 0.0f;
                                    for (int64_t c = 0; c < K; ++c) rmax = std::max(rmax, std::abs(frow[(size_t) c]));
                                    const size_t p = (size_t) p_idx;
                                    if (rmax > lam[p]) lam[p] = rmax;
                                }
                            });
                        }
                        for (auto & th : sworkers) th.join();
                        for (int tw = 0; tw < sthr; ++tw) {
                            for (int64_t p = 0; p < n_planes; ++p) {
                                plane_amax[(size_t) p] = std::max(plane_amax[(size_t) p], local_amax[(size_t) tw][(size_t) p]);
                            }
                        }
                        for (int64_t p = 0; p < n_planes; ++p) {
                            const float am = plane_amax[(size_t) p];
                            const float sc = (am > 0.0f) ? std::max(am / (qmax * 128.0f), 1e-7f) : 1.0f;
                            plane_scales[(size_t) p]     = sc;
                            plane_inv_scales[(size_t) p] = 1.0f / sc;
                        }
                        // Continuous per-expert FP32 .scale grid refinement using 512K-token Hessian!
                        if (!im_gu_data.empty() &&
                            (item.out_type == TensorType::Q4_0_ROCMI4 ||
                             item.out_type == TensorType::Q4_16_UNIQ  ||
                             item.out_type == TensorType::Q2_0_ROCME8 ||
                             item.out_type == TensorType::Q6_0_ROCMFPX)) {
                            int32_t kp_lo = -3, kp_hi = 4;
                            float   pow_denom = 64.0f;
                            if (uniq_api) uniq_api->plane_scale_grid(&kp_lo, &kp_hi, &pow_denom);
                            const int pthr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_planes));
                            std::vector<std::thread> pworkers;
                            pworkers.reserve((size_t) pthr);
                            for (int tw = 0; tw < pthr; ++tw) {
                                const int64_t p0 = n_planes * tw / pthr;
                                const int64_t p1 = n_planes * (tw + 1) / pthr;
                                pworkers.emplace_back([&, p0, p1]() {
                                    std::vector<float> frow((size_t) K), tmp((size_t) K), scaled((size_t) K);
                                    for (int64_t p = p0; p < p1; ++p) {
                                        const float base_sc = plane_scales[(size_t) p];
                                        if (base_sc <= 0.0f) continue;
                                        const float * hw = resolve_eff_imatrix_h(item.name, K, n_planes, p);
                                        if (!hw) continue;
                                        const int64_t step_m = (item.out_type == TensorType::Q2_0_ROCME8)
                                                                   ? std::max<int64_t>(1, M_plane / 16)
                                                                   : std::max<int64_t>(1, M_plane / 64);
                                        float best_sc = base_sc;
                                        double best_e = 1e300;
                                        for (int32_t kp = kp_lo; kp <= kp_hi; ++kp) {
                                            const float mult = std::pow(2.0f, (float) kp / pow_denom);
                                            const float cand_sc = base_sc * mult;
                                            if (plane_amax[(size_t) p] / cand_sc > qmax * 126.0f) continue;
                                            const float cand_inv = 1.0f / cand_sc;
                                            double pe = 0.0;
                                            for (int64_t m = 0; m < M_plane; m += step_m) {
                                                decode_uniq_row(item.name, raw_in, ti.type, K, M_plane, in_rb, p, m, frow.data(), tmp);
                                                if (signs) fwht256_row_inplace(frow.data(), signs, K);
                                                for (int64_t c = 0; c < K; ++c) scaled[(size_t) c] = frow[(size_t) c] * cand_inv;
                                                double re = 0.0;
                                                if (item.out_type == TensorType::Q4_0_ROCMI4)
                                                    quantize_row_rocmi4_w(scaled.data(), nullptr, K, hw, &re);
                                                else if (item.out_type == TensorType::Q4_16_UNIQ && uniq_api)
                                                    uniq_api->quantize_row_uniq4_16(scaled.data(), nullptr, K, hw, &re);
                                                else if (item.out_type == TensorType::Q2_0_ROCME8)
                                                    quantize_row_rocme8_w(scaled.data(), nullptr, K, hw, &re);
                                                else
                                                    quantize_row_rocmfp6_w(scaled.data(), nullptr, K, hw, &re);
                                                pe += re * (double) cand_sc * (double) cand_sc;
                                            }
                                            if (pe < best_e) { best_e = pe; best_sc = cand_sc; }
                                        }
                                        plane_scales[(size_t) p]     = best_sc;
                                        plane_inv_scales[(size_t) p] = 1.0f / best_sc;
                                    }
                                });
                            }
                            for (auto & th : pworkers) th.join();
                        }
                        if (idx + 1 < plan.size() && plan[idx + 1].is_scale_for_prev) {
                            std::memcpy(plan[idx + 1].inline_bytes.data(), plane_scales.data(),
                                        (size_t) n_planes * sizeof(float));
                        }
                    }

                    const bool use_gpu_e8 = (gpu_dev >= 0 && item.out_type == TensorType::Q2_0_ROCME8 &&
                                             !item.will_hadamard &&
                                             (ti.type == TensorType::MXFP4 || ti.type == TensorType::Q8_0 ||
                                              ti.type == TensorType::BF16  || ti.type == TensorType::F32) &&
                                             (!item.will_preswizzle || (M_plane % 16 == 0)) &&
                                             (!uniq_api || !uniq_opt));
                    if (use_gpu_e8) {
                        work_buf.resize(out_sz);
                        const int layer_id = parse_blk_layer_idx(item.name);
                        const bool is_gu_im = (!im_gu_data.empty() && layer_id >= 0 && (uint32_t) layer_id < im_nl &&
                                               (int64_t) im_D == K &&
                                               (item.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                                item.name.find("ffn_up_exps.weight")   != std::string::npos));
                        const bool is_dn_im = (!im_dn_data.empty() && layer_id >= 0 && (uint32_t) layer_id < im_nl &&
                                               (int64_t) im_ff == K && (int64_t) im_ne == n_planes &&
                                               item.name.find("ffn_down_exps.weight") != std::string::npos);
                        const float * imp_ptr   = is_gu_im ? (im_gu_data.data() + (size_t) layer_id * im_D)
                                                : (is_dn_im ? (im_dn_data.data() + (size_t) layer_id * im_ne * im_ff) : nullptr);
                        const int64_t imp_prows = is_dn_im ? M_plane : 0;
                        const float * inv_ptr   = item.has_companion_scale ? plane_inv_scales.data() : nullptr;
                        if (!gpu_quantize_rocme8_rows(gpu_dev, raw_in, ti.type, work_buf.data(),
                                                      n_rows, K, item.will_preswizzle,
                                                      inv_ptr, M_plane, imp_ptr, imp_prows)) {
                            std::fprintf(stderr, "\nrocmfpx-quantize: GPU ROCME8 failed on %s\n", item.name.c_str());
                            std::fclose(fout);
                            gpu_quantize_trellis_cleanup();
                            return 1;
                        }
                        write_ptr = work_buf.data();
                    } else {
                    q_rowmajor.resize((size_t) n_rows * out_rb);
                    const int use_thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_rows / 16));
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) use_thr);
                    for (int tw = 0; tw < use_thr; ++tw) {
                        const int64_t r0 = n_rows * tw / use_thr;
                        const int64_t r1 = n_rows * (tw + 1) / use_thr;
                        workers.emplace_back([&, r0, r1]() {
                            std::vector<float> frow((size_t) K), tmp((size_t) K);
                            for (int64_t r = r0; r < r1; ++r) {
                                const int64_t p_idx = r / M_plane;
                                const int64_t m_idx = r % M_plane;
                                decode_uniq_row(item.name, raw_in, ti.type, K, M_plane, in_rb, p_idx, m_idx, frow.data(), tmp);
                                if (signs) fwht256_row_inplace(frow.data(), signs, K);
                                if (item.has_companion_scale) {
                                    const float inv_s = plane_inv_scales[(size_t) p_idx];
                                    for (int64_t c = 0; c < K; ++c) frow[(size_t) c] *= inv_s;
                                }
                                const float * hw = resolve_eff_imatrix_h(item.name, K, n_planes, p_idx);
                                uint8_t * dst_r = q_rowmajor.data() + (size_t) r * out_rb;
                                switch (item.out_type) {
                                    case TensorType::Q4_0_ROCMI4:  quantize_row_rocmi4_w(frow.data(), dst_r, K, hw); break;
                                    case TensorType::Q4_16_UNIQ:   if (uniq_api) uniq_api->quantize_row_uniq4_16(frow.data(), dst_r, K, hw, nullptr); break;
                                    case TensorType::Q2_0_ROCME8:  quantize_row_rocme8_w(frow.data(), dst_r, K, hw); break;
                                    case TensorType::Q6_0_ROCMFPX: quantize_row_rocmfp6_w(frow.data(), dst_r, K, hw); break;
                                    case TensorType::Q8_0:         quantize_row_q8_0(frow.data(), dst_r, K); break;
                                    case TensorType::Q1_5_ROCMFPX: quantize_row_trellis_q15(frow.data(), dst_r, K, trellis_beam); break;
                                    case TensorType::Q2_T_ROCMFPX: quantize_row_trellis<2u>(frow.data(), dst_r, K, trellis_beam); break;
                                    case TensorType::Q3_T_ROCMFPX: quantize_row_trellis<3u>(frow.data(), dst_r, K, trellis_beam); break;
                                    case TensorType::Q4_T_ROCMFPX: quantize_row_trellis<4u>(frow.data(), dst_r, K, trellis_beam); break;
                                    default: break;
                                }
                            }
                        });
                    }
                    for (auto & th : workers) th.join();

                    if (item.will_preswizzle) {
                        work_buf.resize(out_sz);
                        const int64_t n_planes   = item.ne[2] * item.ne[3];
                        const int64_t rows_pad   = (item.ne[1] + 15) & ~15ll;
                        const size_t  plane_in_b = (size_t) item.ne[1] * out_rb;
                        const size_t  plane_sw_b = (size_t) rows_pad * out_rb;
                        const int sthr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_planes));
                        std::vector<std::thread> sw_w;
                        for (int tw = 0; tw < sthr; ++tw) {
                            const int64_t p0 = n_planes * tw / sthr;
                            const int64_t p1 = n_planes * (tw + 1) / sthr;
                            sw_w.emplace_back([&, p0, p1]() {
                                for (int64_t p = p0; p < p1; ++p) {
                                    MemoryManager::preswizzle_tile16(
                                        q_rowmajor.data() + (size_t) p * plane_in_b,
                                        work_buf.data() + (size_t) p * plane_sw_b,
                                        item.out_type, item.ne[1], K);
                                }
                            });
                        }
                        for (auto & th : sw_w) th.join();
                        write_ptr = work_buf.data();
                    } else {
                        work_buf  = std::move(q_rowmajor);
                        write_ptr = work_buf.data();
                    }
                    }
                } else if (item.will_preswizzle && !ti.is_preswizzled) {
                    work_buf.resize(out_sz);
                    const int64_t K          = item.ne[0];
                    const int64_t n_planes   = item.ne[2] * item.ne[3];
                    const size_t  rb         = row_nbytes(item.out_type, K);
                    const int64_t rows_pad   = (item.ne[1] + 15) & ~15ll;
                    const size_t  plane_in_b = (size_t) item.ne[1] * rb;
                    const size_t  plane_sw_b = (size_t) rows_pad * rb;
                    if (n_planes >= 4) {
                        const int sthr = (int) std::min<int64_t>(n_threads, n_planes);
                        std::vector<std::thread> sw_w;
                        for (int tw = 0; tw < sthr; ++tw) {
                            const int64_t p0 = n_planes * tw / sthr;
                            const int64_t p1 = n_planes * (tw + 1) / sthr;
                            sw_w.emplace_back([&, p0, p1]() {
                                for (int64_t p = p0; p < p1; ++p) {
                                    MemoryManager::preswizzle_tile16(
                                        raw_in + (size_t) p * plane_in_b,
                                        work_buf.data() + (size_t) p * plane_sw_b,
                                        item.out_type, item.ne[1], K);
                                }
                            });
                        }
                        for (auto & th : sw_w) th.join();
                    } else if (n_planes == 1 && item.ne[1] >= 1024 && (item.ne[1] % 16 == 0)) {
                        const int64_t n_tiles = item.ne[1] / 16;
                        const int sthr = (int) std::min<int64_t>(n_threads, n_tiles);
                        std::vector<std::thread> sw_w;
                        for (int tw = 0; tw < sthr; ++tw) {
                            const int64_t r0 = (n_tiles * tw / sthr) * 16;
                            const int64_t r1 = (n_tiles * (tw + 1) / sthr) * 16;
                            sw_w.emplace_back([&, r0, r1]() {
                                if (r1 > r0) {
                                    MemoryManager::preswizzle_tile16(
                                        raw_in + (size_t) r0 * rb,
                                        work_buf.data() + (size_t) r0 * rb,
                                        item.out_type, r1 - r0, K);
                                }
                            });
                        }
                        for (auto & th : sw_w) th.join();
                    } else {
                        for (int64_t p = 0; p < n_planes; ++p) {
                            MemoryManager::preswizzle_tile16(
                                raw_in + (size_t) p * plane_in_b,
                                work_buf.data() + (size_t) p * plane_sw_b,
                                item.out_type, item.ne[1], K);
                        }
                    }
                    write_ptr = work_buf.data();
                } else if (!item.will_preswizzle && ti.is_preswizzled) {
                    work_buf.resize(out_sz);
                    const int64_t K          = item.ne[0];
                    const int64_t n_planes   = item.ne[2] * item.ne[3];
                    const size_t  rb         = row_nbytes(item.out_type, K);
                    const int64_t rows_pad   = (item.ne[1] + 15) & ~15ll;
                    const size_t  plane_sw_b = (size_t) rows_pad * rb;
                    const size_t  plane_rw_b = (size_t) item.ne[1] * rb;
                    for (int64_t p = 0; p < n_planes; ++p) {
                        MemoryManager::unswizzle_tile16(
                            raw_in + (size_t) p * plane_sw_b,
                            work_buf.data() + (size_t) p * plane_rw_b,
                            item.out_type, item.ne[1], K);
                    }
                    write_ptr = work_buf.data();
                }

                if (out_sz > 0 && std::fwrite(write_ptr, 1, out_sz, fout) != out_sz) {
                    std::fclose(fout);
                    gpu_quantize_trellis_cleanup();
                    std::fprintf(stderr, "rocmfpx-quantize: write failed on tensor '%s'\n", item.name.c_str());
                    return 1;
                }
            }
        }
        written_payload += out_sz;

        const double elapsed = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        const double pct     = total_payload > 0 ? (100.0 * (double) written_payload / (double) total_payload) : 100.0;
        const double mb_s    = ((double) written_payload / (1024.0 * 1024.0)) / elapsed;
        if (json_progress) {
            std::printf("{\"event\":\"progress\",\"done\":%zu,\"total\":%zu,\"pct\":%.2f,\"bytes_done\":%llu,\"bytes_total\":%llu,\"mb_s\":%.1f,\"tensor\":%s}\n",
                        idx + 1, plan.size(), pct,
                        (unsigned long long) written_payload, (unsigned long long) total_payload,
                        mb_s, json_escape(item.name).c_str());
            std::fflush(stdout);
        } else if (out_sz >= (64ull * 1024 * 1024) || (idx + 1) % 25 == 0 || idx + 1 == plan.size()) {
            const double rem_s = (mb_s > 0.1) ? (((double) (total_payload - written_payload) / (1024.0 * 1024.0)) / mb_s) : 0.0;
            std::printf("\r  [%4zu / %4zu] %5.1f%% | %.2f / %.2f GiB | %.0f MB/s | ETA %.0fs | %-34s",
                        idx + 1, plan.size(), pct,
                        (double) written_payload / (1024.0 * 1024.0 * 1024.0),
                        (double) total_payload / (1024.0 * 1024.0 * 1024.0),
                        mb_s, rem_s, item.name.substr(0, 34).c_str());
            std::fflush(stdout);
        }
    }

    std::fclose(fout);
    gpu_quantize_trellis_cleanup();
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (json_progress) {
        std::printf("{\"event\":\"done\",\"output\":%s,\"bytes_written\":%llu,\"elapsed_s\":%.2f,\"tensors\":%zu}\n",
                    json_escape(out_path).c_str(),
                    (unsigned long long) (8ull + hdr_len + written_payload),
                    total_s, plan.size());
        std::fflush(stdout);
    } else {
        std::printf("\nDone! Wrote %s (%.2f GiB) in %.2f s (%.0f MB/s)\n",
                    out_path.c_str(),
                    (double) (8ull + hdr_len + written_payload) / (1024.0 * 1024.0 * 1024.0),
                    total_s,
                    ((double) written_payload / (1024.0 * 1024.0)) / std::max(1e-6, total_s));
    }
    return 0;
}
