#include "rocmfpx/ggml_codebooks.hpp"
#include "rocmfpx/gguf.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/memory.hpp"
#include "rocmfpx/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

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

// Quantize a single FP32 row (length K % 32 == 0) -> Q4_0_ROCMI4 (17B per 32 weights).
void quantize_row_rocmi4(const float * x, uint8_t * dst, int64_t K) {
    const auto & lut = ue4m3_lut();
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(xb[i]));
        uint8_t sc_u8 = lut.encode(amax / 7.5f);
        float d = ue4m3_to_f32_host(sc_u8);
        // Quick 3-point MSE refinement around initial UE4M3 scale!
        if (amax > 0.0f) {
            uint8_t best_u = sc_u8;
            float best_err = 1e30f;
            for (int du = -1; du <= 1; ++du) {
                int cand = (int) sc_u8 + du;
                if (cand < 1 || cand > 126) continue;
                float cd = ue4m3_to_f32_host((uint8_t) cand);
                float inv = 1.0f / cd;
                float err = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = (int) std::lrintf(xb[i] * inv);
                    q = std::max(-8, std::min(7, q));
                    float diff = xb[i] - (float) q * cd;
                    err += diff * diff;
                }
                if (err < best_err) { best_err = err; best_u = (uint8_t) cand; }
            }
            sc_u8 = best_u;
            d = ue4m3_to_f32_host(sc_u8);
        }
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

// Quantize a single FP32 row (length K % 32 == 0) -> Q2_0_ROCME8 (9B per 32 weights, 2.25 bpw).
// Exact globally optimal 8D spherical/E8 lattice search across all 256 codebook vectors x 5-point UE4M3 refinement!
void quantize_row_rocme8(const float * x, uint8_t * dst, int64_t K) {
    const auto & u_lut = ue4m3_lut();
    const auto & e8    = rocme8_lut();
    const int64_t nb   = K / 32;
    float dots[4][256];
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        uint8_t * out    = dst + (size_t) b * 9;
        uint8_t signs[4] = {};
        uint8_t init_idx[4] = {};
        float   num = 0.0f, den = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const float * xg = xb + g * 8;
            float ax[8];
            uint8_t sb = 0;
            for (int i = 0; i < 8; ++i) {
                if (xg[i] < 0.0f) {
                    sb |= (uint8_t) (1u << i);
                    ax[i] = -xg[i];
                } else {
                    ax[i] = xg[i];
                }
            }
            signs[g] = sb;
            float best_cos = -1.0f;
            int   best_j   = 0;
            float * dg = dots[g];
            for (int j = 0; j < 256; ++j) {
                const float * m = e8.mag[j];
                const float d = ax[0] * m[0] + ax[1] * m[1] + ax[2] * m[2] + ax[3] * m[3] +
                                ax[4] * m[4] + ax[5] * m[5] + ax[6] * m[6] + ax[7] * m[7];
                dg[j] = d;
                const float cs = d * e8.inv_norm[j];
                if (cs > best_cos) {
                    best_cos = cs;
                    best_j   = j;
                }
            }
            init_idx[g] = (uint8_t) best_j;
            num += dg[best_j];
            den += e8.norm2[best_j];
        }
        const float d_opt = (den > 0.0f) ? (num / den) : 0.0f;
        if (d_opt <= 0.0f) {
            std::memset(out, 0, 9);
            continue;
        }
        const uint8_t u0 = u_lut.encode(d_opt / ROCME8_SCALE_SHIFT);
        uint8_t best_u = u0;
        uint8_t best_idx[4] = { init_idx[0], init_idx[1], init_idx[2], init_idx[3] };
        float   best_obj = 1e30f;
        for (int du = -2; du <= 2; ++du) {
            const int cand = (int) u0 + du;
            if (cand < 1 || cand > 126) continue;
            const float cd  = ue4m3_to_f32_host((uint8_t) cand) * ROCME8_SCALE_SHIFT;
            const float cd2 = cd * cd;
            const float two_cd = 2.0f * cd;
            float tot_obj = 0.0f;
            uint8_t cidx[4];
            for (int g = 0; g < 4; ++g) {
                const float * dg = dots[g];
                float g_best = 1e30f;
                int   g_j    = 0;
                for (int j = 0; j < 256; ++j) {
                    const float obj = cd2 * e8.norm2[j] - two_cd * dg[j];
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
        for (int g = 0; g < 4; ++g) {
            out[g]     = signs[g];
            out[4 + g] = best_idx[g];
        }
        out[8] = best_u;
    }
}

// Quantize a single FP32 row (length K % 32 == 0) -> Q6_0_ROCMFPX (26B per 32 weights, per-16 UE4M3 scales).
void quantize_row_rocmfp6(const float * x, uint8_t * dst, int64_t K) {
    const auto & lut = ue4m3_lut();
    const int64_t nb = K / 32;
    auto enc6 = [](int q) -> uint32_t {
        if (q >= 0) return (uint32_t) q;
        if (q <= -32) return 32u;
        return 32u | (uint32_t) (-q);
    };
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t * out = dst + (size_t) b * 26;
        for (int half = 0; half < 2; ++half) {
            const float * xh = x + b * 32 + half * 16;
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::abs(xh[i]));
            uint8_t sc_u8 = lut.encode(amax / 31.5f);
            float d = ue4m3_to_f32_host(sc_u8);
            if (amax > 0.0f) {
                uint8_t best_u = sc_u8;
                float best_err = 1e30f;
                for (int du = -1; du <= 1; ++du) {
                    int cand = (int) sc_u8 + du;
                    if (cand < 1 || cand > 126) continue;
                    float cd = ue4m3_to_f32_host((uint8_t) cand);
                    float inv = 1.0f / cd;
                    float err = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        int q = (int) std::lrintf(xh[i] * inv);
                        q = std::max(-32, std::min(31, q));
                        float diff = xh[i] - (float) q * cd;
                        err += diff * diff;
                    }
                    if (err < best_err) { best_err = err; best_u = (uint8_t) cand; }
                }
                sc_u8 = best_u;
                d = ue4m3_to_f32_host(sc_u8);
            }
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

// Quantize a single FP32 row (length K % 32 == 0) -> Q8_0 (34B per 32 weights).
void quantize_row_q8_0(const float * x, uint8_t * dst, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(xb[i]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_fp16_host(d);
        const float d_eff = fp16_to_f32_host(dh);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t * out = dst + (size_t) b * 34;
        std::memcpy(out, &dh, 2);
        int8_t * qs = (int8_t *) (out + 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(xb[i] * inv_d);
            qs[i] = (int8_t) std::max(-127, std::min(127, q));
        }
    }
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
        type != TensorType::Q4_0_ROCMFP4_FAST &&
        type != TensorType::Q2_0_ROCME8 && type != TensorType::Q2_0_ROCMFPX &&
        type != TensorType::Q6_0_ROCMFPX &&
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
        "  FPX-2                   ~2.50 bpw | Large MoEs (E8-lattice Q2_0_ROCME8 MoE + Q4_0_ROCMI4 trunk + Q8_0 core)\n"
        "  FPX-3                   ~3.05 bpw | High-throughput balanced (Q2_0_ROCME8 gate/up + Q4_0_ROCMI4 down/trunk)\n"
        "  FPX-4                   ~4.25 bpw | Everyday sweet spot: max speed native AMD INT4 (Q4_0_ROCMI4 + Q8_0 core)\n"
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
        "  --imatrix <path>        Optional FPXI0001 calibration importance matrix for Hessian-weighted GPU Viterbi\n"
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

} // namespace

int main(int argc, char ** argv) {
    std::string in_path;
    std::string out_path;
    std::string ple_path;
    std::string imatrix_path;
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

    const bool use_mmap = (ple_path.empty() && hybrid_mode != 3 && !verify_gpu);
    GgufFile src;
    if (!src.open(in_path, use_mmap, ple_path)) {
        std::fprintf(stderr, "rocmfpx-quantize: failed to open input '%s'\n", in_path.c_str());
        return 1;
    }

    // Load optional FPXI0001 calibration imatrix (per-layer gate/up + per-expert down channel importance!)
    uint32_t im_nl = 0, im_ne = 0, im_D = 0, im_ff = 0;
    std::vector<float> im_gu_data, im_dn_data;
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
        std::fprintf(stderr, "rocmfpx-quantize: loaded calibration imatrix %s (%ux%u D=%u FF=%u)\n",
                     imatrix_path.c_str(), im_nl, im_ne, im_D, im_ff);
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
        const bool is_quantizable_src = is_float_src || (ti.type == TensorType::MXFP4);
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
            // Wave 11D DS41_TRELLIS (ROCmFPX-T172, ~1.725 bpw MoE + Tile-16 Q6_0_ROCMFPX trunk):
            // - Keep F32, compressor, indexer, mHC, norms, router, sinks, engram_gate in exact upstream precision!
            // - token_embd.weight -> Q8_0 (row-major)
            // - output.weight, attn_q_a/b, attn_kv, attn_output_a/b, engram_kv, ffn_*_shexp -> Q6_0_ROCMFPX (preswizzled)
            // - Sensitive MoE (blk.0.*, blk.(N-1).*, blk.(N/2..N-1).ffn_down_exps) -> Q2_T_ROCMFPX (2.125 bpw, preswizzled)
            // - Remaining MoE -> Q1_5_ROCMFPX (1.625 bpw, 2D vector trellis, preswizzled)
            TensorType tgt = ti.type;
            const bool is_moe_exp = (ti.n_dims == 3 &&
                                     (ti.name.find("ffn_gate_exps.weight") != std::string::npos ||
                                      ti.name.find("ffn_up_exps.weight")   != std::string::npos ||
                                      ti.name.find("ffn_down_exps.weight") != std::string::npos));
            if (is_moe_exp && is_quantizable_src) {
                const int L = parse_blk_layer_idx(ti.name);
                const int n_lay = (int) std::max<uint32_t>(1u, out_cfg.n_layer);
                const bool is_down = (ti.name.find("ffn_down_exps.weight") != std::string::npos);
                // Match sensitive MoE layers: first, last, high-sensitivity L30..34 gate/up/down, and L20..39 down_exps!
                const bool sens_moe = (L == 0 || L == n_lay - 1 ||
                                       (n_lay >= 40 && L >= 30 && L <= 34) ||
                                       (is_down && L >= n_lay / 2));
                tgt = sens_moe ? TensorType::Q2_T_ROCMFPX : TensorType::Q1_5_ROCMFPX;
            } else if (ti.name == "token_embd.weight" && is_float_src) {
                tgt = TensorType::Q8_0;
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
            if (hybrid_mode == 1) {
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
            }
            if (ti.name == "output.weight" && lm_head_q4) {
                tgt = (ti.ne[0] % 32 == 0) ? TensorType::Q4_0_ROCMI4 : ti.type;
            } else if (ti.name == "token_embd.weight" || ti.name == "output.weight" ||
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
                 ti.name.find("_exps.") == std::string::npos)) {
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
    meta.set("rocmfpx.config_json", Json::make_str(serialize_model_config_json(out_cfg, tok.is_byte_level)));
    meta.set("rocmfpx.tensor_meta", Json::make_str(json_dump(tm_obj)));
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
                                              : get_type_traits(req_type).name)));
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
                                         (item.out_type == TensorType::Q1_5_ROCMFPX || item.out_type == TensorType::Q2_T_ROCMFPX) &&
                                         (ti.type == TensorType::MXFP4 || ti.type == TensorType::BF16 || ti.type == TensorType::F32) &&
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
                    const float * imp_ptr = nullptr;
                    int64_t imp_prows = 0;
                    if (is_gu_im) {
                        imp_ptr   = im_gu_data.data() + (size_t) layer_id * im_D;
                        imp_prows = 0;
                    } else if (is_dn_im) {
                        imp_ptr   = im_dn_data.data() + ((size_t) layer_id * im_ne + (size_t) p0) * im_ff;
                        imp_prows = M_plane;
                    }
                    if (!gpu_quantize_trellis_rows(gpu_dev, chunk_in.data(), ti.type, chunk_out.data(),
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
                    std::vector<uint8_t> q_rowmajor((size_t) n_rows * out_rb);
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
                                std::vector<float> frow((size_t) K);
                                auto & lam = local_amax[(size_t) tw];
                                for (int64_t r = r0; r < r1; ++r) {
                                    decode_row_to_f32(raw_in + (size_t) r * in_rb, ti.type, K, frow.data());
                                    if (signs) fwht256_row_inplace(frow.data(), signs, K);
                                    float rmax = 0.0f;
                                    for (int64_t c = 0; c < K; ++c) rmax = std::max(rmax, std::abs(frow[(size_t) c]));
                                    const size_t p = (size_t) (r / M_plane);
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
                        if (idx + 1 < plan.size() && plan[idx + 1].is_scale_for_prev) {
                            std::memcpy(plan[idx + 1].inline_bytes.data(), plane_scales.data(),
                                        (size_t) n_planes * sizeof(float));
                        }
                    }

                    const int use_thr = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n_rows / 16));
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) use_thr);
                    for (int tw = 0; tw < use_thr; ++tw) {
                        const int64_t r0 = n_rows * tw / use_thr;
                        const int64_t r1 = n_rows * (tw + 1) / use_thr;
                        workers.emplace_back([&, r0, r1]() {
                            std::vector<float> frow((size_t) K);
                            for (int64_t r = r0; r < r1; ++r) {
                                decode_row_to_f32(raw_in + (size_t) r * in_rb, ti.type, K, frow.data());
                                if (signs) fwht256_row_inplace(frow.data(), signs, K);
                                if (item.has_companion_scale) {
                                    const float inv_s = plane_inv_scales[(size_t) (r / M_plane)];
                                    for (int64_t c = 0; c < K; ++c) frow[(size_t) c] *= inv_s;
                                }
                                uint8_t * dst_r = q_rowmajor.data() + (size_t) r * out_rb;
                                switch (item.out_type) {
                                    case TensorType::Q4_0_ROCMI4:  quantize_row_rocmi4(frow.data(), dst_r, K); break;
                                    case TensorType::Q2_0_ROCME8:  quantize_row_rocme8(frow.data(), dst_r, K); break;
                                    case TensorType::Q6_0_ROCMFPX: quantize_row_rocmfp6(frow.data(), dst_r, K); break;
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
