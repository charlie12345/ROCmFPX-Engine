// Fast OpenMP C++20 Quantizer Helper for Ling-3.3-flash -> ROCmFPX (AMD_TILE16_SWIZ)
// Produces bit-exact GGML MXFP4 (17B/32, MSE-optimal E8M0) and Q8_0 (34B/32)
// pre-swizzled identically to MemoryManager::preswizzle_tile16() in src/memory.cpp.
//
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC scripts/ling33_quant_helper.cpp -o build/libling33_quant.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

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

} // extern "C"
