#include "win_compat.h"

#include "rocmfpx/engine.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/kernels.hpp"
#include "rocmfpx/kernels_ds41.hpp"
#include "rocmfpx/kernels_ggml.hpp"
#if defined(__linux__)
#include <fcntl.h>
#endif

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocmfpx {

namespace {

static double ds41_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static size_t ds41_read_meminfo_bytes(const char * target_key) {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t val_kb = 0;
    std::string unit;
    while (f >> key >> val_kb >> unit) {
        if (key == target_key) return val_kb * 1024ull;
    }
#endif
    (void) target_key;
    return 0;
}

static size_t ds41_read_mem_available_bytes() {
    return ds41_read_meminfo_bytes("MemAvailable:");
}

static size_t ds41_read_mem_total_bytes() {
    return ds41_read_meminfo_bytes("MemTotal:");
}

static size_t ds41_read_cma_total_bytes() {
    return ds41_read_meminfo_bytes("CmaTotal:");
}

static size_t ds41_read_cma_free_bytes() {
    return ds41_read_meminfo_bytes("CmaFree:");
}

// True Non-CMA available RAM: Linux includes CmaFree inside MemAvailable,
// but FOLL_LONGTERM pinned pages (hipHostRegister) & kernel GFP_NOFS/GFP_KERNEL
// allocations CANNOT live in CMA memory!
static size_t ds41_read_non_cma_available_bytes() {
    const size_t avail = ds41_read_mem_available_bytes();
    const size_t cmaf  = ds41_read_cma_free_bytes();
    return (avail > cmaf) ? (avail - cmaf) : 0;
}

static size_t ds41_read_ttm_limit_bytes() {
#if defined(__linux__)
    std::ifstream f("/sys/module/ttm/parameters/pages_limit");
    size_t pages = 0;
    if (f >> pages && pages > 0) return pages * 4096ull;
#endif
    const size_t mt = ds41_read_mem_total_bytes();
    return mt / 2ull;
}

// Query TRUE per-GPU free/total VRAM across BOTH KFD (HIP/ROCm) and DRM (KDE/Wayland/KWin/Vulkan)
// plus whether a physical display monitor is connected to this PCI device.
static void ds41_query_gpu_vram(int dev, size_t & free_b, size_t & total_b, bool & has_display) {
    free_b = 0;
    total_b = 0;
    has_display = false;
    (void) hipSetDevice(dev);
    (void) hipMemGetInfo(&free_b, &total_b);
#if defined(__linux__)
    char bus[64] = {};
    if (hipDeviceGetPCIBusId(bus, (int) sizeof(bus), dev) == hipSuccess && bus[0] != '\0') {
        std::string pci(bus);
        for (char & c : pci) c = (char) std::tolower((unsigned char) c);
        const std::string base = "/sys/bus/pci/devices/" + pci;
        size_t sys_tot = 0, sys_used = 0;
        {
            std::ifstream ft(base + "/mem_info_vram_total");
            std::ifstream fu(base + "/mem_info_vram_used");
            if ((ft >> sys_tot) && (fu >> sys_used) && sys_tot > 0) {
                const size_t sys_free = (sys_tot > sys_used) ? (sys_tot - sys_used) : 0;
                total_b = sys_tot;
                free_b  = (free_b > 0) ? std::min(free_b, sys_free) : sys_free;
            }
        }
        std::error_code ec;
        const std::filesystem::path drm_dir(base + "/drm");
        if (std::filesystem::exists(drm_dir, ec)) {
            for (const auto & card_ent : std::filesystem::directory_iterator(drm_dir, ec)) {
                if (!card_ent.is_directory(ec)) continue;
                for (const auto & conn_ent : std::filesystem::directory_iterator(card_ent.path(), ec)) {
                    if (!conn_ent.is_directory(ec)) continue;
                    std::ifstream fs(conn_ent.path() / "status");
                    std::string st_str;
                    if ((fs >> st_str) && st_str == "connected") {
                        has_display = true;
                        break;
                    }
                }
                if (has_display) break;
            }
        }
    }
#endif
}

static inline float ds41_fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            uint32_t em = 127 - 14;
            uint32_t mm = m;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --em; }
            mm &= 0x03FFu;
            out = s | (em << 23) | (mm << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t ds41_f32_to_fp16(float x) {
    _Float16 h = (_Float16) x;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float ds41_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static const float * ds41_fp8_e4m3fn_lut() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int u = 0; u < 256; ++u) {
            const int s = (u >> 7) & 1;
            const int e = (u >> 3) & 0xF;
            const int m = u & 7;
            float v = 0.0f;
            if (e == 0) {
                v = (float) m * (1.0f / 512.0f);
            } else if (e == 15 && m == 7) {
                v = 0.0f;
            } else {
                v = (1.0f + (float) m * 0.125f) * std::ldexp(1.0f, e - 7);
            }
            lut[u] = s ? -v : v;
        }
        init = true;
    }
    return lut;
}

static const float * ds41_e8m0_lut() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int e = 0; e < 256; ++e) {
            lut[e] = (e == 255) ? 0.0f : std::ldexp(1.0f, e - 127);
        }
        init = true;
    }
    return lut;
}

static void ds41_dequant_engram_row264(const uint8_t * src, float * dst) {
    const float * fp8 = ds41_fp8_e4m3fn_lut();
    const float * sc  = ds41_e8m0_lut();
    for (int g = 0; g < 8; ++g) {
        const float s = sc[src[256 + g]];
        const uint8_t * w = src + g * 32;
        float * out = dst + g * 32;
        for (int i = 0; i < 32; ++i) out[i] = fp8[w[i]] * s;
    }
}

static void ds41_quant_row_q8_0(const float * src, uint8_t * dst, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const uint16_t d16 = ds41_f32_to_fp16(d);
        const float d_eff = ds41_fp16_to_f32(d16);
        const float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t * blk = dst + b * 34;
        std::memcpy(blk, &d16, 2);
        int8_t * qs = (int8_t *) (blk + 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(x[i] * inv);
            qs[i] = (int8_t) std::max(-127, std::min(127, q));
        }
    }
}

// Fast GGML Q4_0 row quantizer (18B / 32 elems: fp16 scale + 16 packed bytes, low=0..15, high=16..31, bias +8).
// Used ONLY for Strix draft-only DSpark LM head (halves draft LM head DRAM read with 0% target accuracy loss!).
static void ds41_quant_row_q4_0(const float * src, uint8_t * dst, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        float v_max = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float ax = std::fabs(x[i]);
            if (ax > amax) { amax = ax; v_max = x[i]; }
        }
        const float d = v_max / -8.0f;
        const uint16_t d16 = ds41_f32_to_fp16(d);
        const float d_eff = ds41_fp16_to_f32(d16);
        const float inv = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t * blk = dst + b * 18;
        std::memcpy(blk, &d16, 2);
        uint8_t * qs = blk + 2;
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::max(0, std::min(15, (int) std::floor(x[i]      * inv + 8.5f)));
            const int q1 = std::max(0, std::min(15, (int) std::floor(x[i + 16] * inv + 8.5f)));
            qs[i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

// Repack HF MXFP4 (interleaved even/odd nibbles [M, K/2] + separate E8M0 [M, K/32]) -> GGML MXFP4 ([M, K/32] x 17B).
static void ds41_repack_hf_mxfp4_to_ggml(const uint8_t * w_i8, const uint8_t * s_e8m0,
                                         uint8_t * dst_ggml, int64_t M, int64_t K) {
    const int64_t nb = K / 32;
    const size_t src_row_b = (size_t) (K / 2);
    const size_t dst_row_b = (size_t) nb * 17u;
    for (int64_t r = 0; r < M; ++r) {
        const uint8_t * sr = w_i8 + (size_t) r * src_row_b;
        const uint8_t * sc = s_e8m0 + (size_t) r * (size_t) nb;
        uint8_t * dr = dst_ggml + (size_t) r * dst_row_b;
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * sb = sr + (size_t) bk * 16u;
            uint8_t * db = dr + (size_t) bk * 17u;
            db[0] = sc[bk];
            for (int p = 0; p < 8; ++p) {
                const uint8_t lo = sb[p];
                const uint8_t hi = sb[8 + p];
                db[1 + 2 * p + 0] = (uint8_t) ((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                db[1 + 2 * p + 1] = (uint8_t) ((lo >> 4)    | (hi & 0xF0u));
            }
        }
    }
}

// Exact CPU single-row dequantizer for Engram per_layer_token_embd.weight (dim=256: Q5_K, Q4_K, Q6_K, Q8_0, BF16, F16, F32).
static void ds41_dequant_engram_row(TensorType tt, const uint8_t * src, float * dst, int dim) {
    if (tt == TensorType::F32) {
        std::memcpy(dst, src, (size_t) dim * sizeof(float));
        return;
    }
    if (tt == TensorType::F16) {
        const uint16_t * p = (const uint16_t *) src;
        for (int i = 0; i < dim; ++i) dst[i] = ds41_fp16_to_f32(p[i]);
        return;
    }
    if (tt == TensorType::BF16) {
        const uint16_t * p = (const uint16_t *) src;
        for (int i = 0; i < dim; ++i) {
            uint32_t u = (uint32_t) p[i] << 16;
            std::memcpy(&dst[i], &u, 4);
        }
        return;
    }
    if (tt == TensorType::Q8_0) {
        const int nb = dim / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (size_t) b * 34;
            uint16_t d16; std::memcpy(&d16, blk, 2);
            const float d = ds41_fp16_to_f32(d16);
            const int8_t * qs = (const int8_t *) (blk + 2);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float) qs[i];
        }
        return;
    }
    if (tt == TensorType::Q5_K || tt == TensorType::Q4_K) {
        const bool is_q5 = (tt == TensorType::Q5_K);
        const size_t blk_b = is_q5 ? 176u : 144u;
        const int nb = dim / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (size_t) b * blk_b;
            uint16_t d16, dm16;
            std::memcpy(&d16,  blk,     2);
            std::memcpy(&dm16, blk + 2, 2);
            const float d    = ds41_fp16_to_f32(d16);
            const float dmin = ds41_fp16_to_f32(dm16);
            const uint8_t * s  = blk + 4;
            const uint8_t * qh = blk + 16;
            const uint8_t * qs = blk + (is_q5 ? 48 : 16);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t sc, mn;
                if (ib < 4) {
                    sc = s[ib] & 63u;
                    mn = s[ib + 4] & 63u;
                } else {
                    sc = (s[ib + 4] & 0x0Fu) | ((s[ib - 4] >> 6) << 4);
                    mn = (s[ib + 4] >> 4)    | ((s[ib] >> 6) << 4);
                }
                const float ds_v = d * (float) sc;
                const float dm_v = dmin * (float) mn;
                const int g  = ib >> 1;
                const int hi = (ib & 1) ? 4 : 0;
                const uint8_t * qb = qs + g * 32;
                float * out = dst + b * 256 + ib * 32;
                for (int l = 0; l < 32; ++l) {
                    uint32_t q = (qb[l] >> hi) & 0x0Fu;
                    if (is_q5) q |= (((uint32_t) qh[l] >> ib) & 1u) << 4;
                    out[l] = ds_v * (float) q - dm_v;
                }
            }
        }
        return;
    }
    if (tt == TensorType::Q6_K) {
        const int nb = dim / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (size_t) b * 210;
            const uint8_t * ql  = blk;
            const uint8_t * qh  = blk + 128;
            const int8_t *  sc  = (const int8_t *) (blk + 192);
            uint16_t d16; std::memcpy(&d16, blk + 208, 2);
            const float d = ds41_fp16_to_f32(d16);
            float * out = dst + b * 256;
            for (int n = 0; n < 2; ++n) {
                const uint8_t * qln = ql + n * 64;
                const uint8_t * qhn = qh + n * 32;
                const int8_t *  scn = sc + n * 8;
                float * yn = out + n * 128;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((qln[l +  0] & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = (int) ((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = (int) ((qln[l +  0] >> 4)    | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = (int) ((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                    yn[l +  0] = d * (float) scn[is + 0] * (float) q1;
                    yn[l + 32] = d * (float) scn[is + 2] * (float) q2;
                    yn[l + 64] = d * (float) scn[is + 4] * (float) q3;
                    yn[l + 96] = d * (float) scn[is + 6] * (float) q4;
                }
            }
        }
        return;
    }
    std::memset(dst, 0, (size_t) dim * sizeof(float));
}

// Compute exact DeepSeek-V4.1 RoPE cos/sin tables (matches precompute_freqs_cis in official reference).
static void ds41_build_rope_tables(int max_seq, int rope_dim, int orig_ctx, float base,
                                   float factor, float beta_fast, float beta_slow,
                                   std::vector<float> & out_cos, std::vector<float> & out_sin) {
    const int half = rope_dim / 2;
    std::vector<double> freqs((size_t) half);
    for (int i = 0; i < half; ++i) {
        freqs[(size_t) i] = 1.0 / std::pow((double) base, (2.0 * i) / (double) rope_dim);
    }
    if (orig_ctx > 0 && factor > 1.0f) {
        constexpr double kPi = 3.14159265358979323846;
        auto corr_dim = [&](double rot) -> double {
            return (double) rope_dim * std::log((double) orig_ctx / (rot * 2.0 * kPi)) / (2.0 * std::log((double) base));
        };
        const double low  = std::max(std::floor(corr_dim((double) beta_fast)), 0.0);
        const double high = std::min(std::ceil(corr_dim((double) beta_slow)), (double) (rope_dim - 1));
        const double span = std::max(high - low, 1e-3);
        for (int i = 0; i < half; ++i) {
            double ramp = ((double) i - low) / span;
            ramp = std::max(0.0, std::min(1.0, ramp));
            double smooth = 1.0 - ramp;
            freqs[(size_t) i] = (freqs[(size_t) i] / (double) factor) * (1.0 - smooth) + freqs[(size_t) i] * smooth;
        }
    }
    out_cos.resize((size_t) max_seq * (size_t) half);
    out_sin.resize((size_t) max_seq * (size_t) half);
    for (int p = 0; p < max_seq; ++p) {
        for (int i = 0; i < half; ++i) {
            const double th = (double) p * freqs[(size_t) i];
            out_cos[(size_t) p * half + i] = (float) std::cos(th);
            out_sin[(size_t) p * half + i] = (float) std::sin(th);
        }
    }
}

} // namespace

// =============================================================================
// Dedicated DeepSeek-V4.1 + DSpark Runtime State
// =============================================================================

struct Ds41Layer {
    int  layer_id       = 0;
    int  compress_ratio = 0;
    bool is_kv_source   = false;
    bool is_idx_source  = false;
    bool is_cand_source = false;
    bool uses_cands     = false;
    int  engram_idx     = -1; // 0 for layer 1, 1 for layer 14, else -1

    // Norms & mHC
    DeviceTensor attn_norm;
    DeviceTensor ffn_norm;
    DeviceTensor hc_attn_fn;
    DeviceTensor hc_attn_scale;
    DeviceTensor hc_attn_base;
    DeviceTensor hc_ffn_fn;
    DeviceTensor hc_ffn_scale;
    DeviceTensor hc_ffn_base;

    // Engram (layers 1 & 14)
    DeviceTensor engram_kv;   // [6144, 25600]
    DeviceTensor engram_gate; // [5120, 4] F32

    // Attention (CSA2 + SWA + Grouped O-LoRA)
    DeviceTensor w_q_a;
    DeviceTensor q_a_norm;
    DeviceTensor w_q_b;       // Column-TP sharded [1280, n_head_loc * 512]
    DeviceTensor w_kv;
    DeviceTensor kv_a_norm;
    DeviceTensor attn_sinks;  // Sharded [n_head_loc]
    // Grouped O-LoRA: 8 global groups -> n_local_groups slices of attn_output_a [4096, 1024] each!
    std::vector<DeviceTensor> w_o_a_groups;
    DeviceTensor w_o_b;       // Row-TP sharded [n_local_groups * 1024, 5120]

    // CSA2 Compressor (kv_source_layers = [2, 8, 14, 20])
    DeviceTensor comp_kv;
    DeviceTensor comp_gate;   // only for compress_ratio == 2
    DeviceTensor comp_norm;

    // Lightning Indexer (index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36])
    DeviceTensor idx_k;       // only on kv_source_layers ([512, 128])
    DeviceTensor idx_k_norm;
    DeviceTensor idx_q_b;     // Column-TP sharded [1280, idx_heads_loc * 128]
    DeviceTensor idx_proj;    // Column-TP sharded [5120, idx_heads_loc]

    // MoE Router & Shared Expert
    DeviceTensor w_router;
    DeviceTensor exp_probs_b;
    DeviceTensor w_gate_shexp; // Column-TP sharded
    DeviceTensor w_up_shexp;   // Column-TP sharded
    DeviceTensor w_down_shexp; // Row-TP sharded

    // Expert tensor metadata (actual weights live in 3-tier MoEExpertCache, or directly in VRAM for Strix MXFP4!)
    TensorType exp_gate_type = TensorType::UNKNOWN;
    TensorType exp_up_type   = TensorType::UNKNOWN;
    TensorType exp_down_type = TensorType::UNKNOWN;
    bool       exp_is_swiz   = false;
    DeviceTensor strix_w_gate_exps; // Direct-VRAM 3D [D, d_ff_exp_loc, n_exp] MXFP4 (Strix UMA mode only)
    DeviceTensor strix_w_up_exps;
    DeviceTensor strix_w_down_exps;

    // KV & Compressor caches (per GPU)
    uint16_t * window_ring_f16   = nullptr; // [window_size, 512] FP16
    uint16_t * compress_kv_f16   = nullptr; // [max_seq / ratio, 512] FP16 (only on kv_source_layers)
    uint16_t * index_k_f16       = nullptr; // [max_seq / ratio, 128] FP16 (only on kv_source_layers)
    float *    comp_kv_state     = nullptr; // [512] FP32 (only on ratio==2 kv_source_layers)
    float *    comp_score_state  = nullptr; // [512] FP32
    // Verify-mode staging for zero-replay rollback!
    float *    verify_kv_buf     = nullptr; // [max_verify_T, 512] FP32
    float *    verify_comp_kv_s  = nullptr; // [max_verify_T, 512] FP32 (ratio==2 kv_source_layers)
    float *    verify_comp_sc_s  = nullptr; // [max_verify_T, 512] FP32
    float *    snap_comp_kv      = nullptr; // [512] FP32 snapshot before verify
    float *    snap_comp_sc      = nullptr; // [512] FP32
};

struct Ds41Rank {
    int rank      = 0;
    int global_rank = 0;
    int device_id = 0;
    int n_head_loc      = 0;
    int n_groups_loc    = 0;
    int idx_head_loc    = 0;
    int shexp_ff_off    = 0;
    int shexp_ff_loc    = 0;
    int d_ff_exp_loc    = 0; // Per-rank MoE intermediate dim (2304 in EP mode; 1056 / 1248 in Strix TP mode)
    int exp_start       = 0; // Asymmetric EP=2 expert slice [exp_start, exp_end)
    int exp_end         = 0;
    int64_t vocab_off   = 0;
    int64_t vocab_loc   = 0;

    DeviceTensor tok_embd;
    DeviceTensor output_norm;
    DeviceTensor lm_head_shard; // [5120, vocab_loc] (TP shard for target LM head)
    DeviceTensor lm_head_full;  // Full [5120, vocab] on dspark_rank only (reused by DSpark!)

    std::vector<Ds41Layer>         layers;
    std::unique_ptr<MoEExpertCache> moe_cache;
    std::vector<int>               moe_direct_fds; // O_DIRECT shard FDs owned by this rank

    // RoPE tables on device
    float * d_cos_swa  = nullptr;
    float * d_sin_swa  = nullptr;
    float * d_cos_yarn = nullptr;
    float * d_sin_yarn = nullptr;

    // Activation scratch buffers (sized for max_batch_tokens)
    float * d_embd       = nullptr; // [T, 5120]
    float * d_h_hc       = nullptr; // [T, 4 * 5120]
    float * d_pre_mix    = nullptr; // [T, 4]
    float * d_pre_next   = nullptr; // [T, 4]
    float * d_post_mix   = nullptr; // [T, 4]
    float * d_comb_mix   = nullptr; // [T, 16]
    float * d_norm       = nullptr; // [T, 5120]
    float * d_qr         = nullptr; // [T, 1280]
    float * d_q          = nullptr; // [T, n_head_loc * 512]
    float * d_kv         = nullptr; // [T, 512]
    float * d_attn_o     = nullptr; // [T, n_head_loc * 512]
    float * d_o_a        = nullptr; // [T, n_groups_loc * 1024]
    float * d_sub_out    = nullptr; // [T, 5120]
    float * d_shexp_g    = nullptr; // [T, shexp_ff_loc]
    float * d_shexp_u    = nullptr; // [T, shexp_ff_loc]
    float * d_router_log = nullptr; // [T, 384]

    // Engram scratch
    uint8_t * d_eng_raw  = nullptr; // [eng_sub_T, 24 * 176] raw Q5_K rows for GPU dequant
    float * d_eng_in     = nullptr; // [T, 6144]
    float * d_eng_kv     = nullptr; // [T, 25600]

    // CSA2 Compressor & Indexer shared scratch
    float *   d_comp_kv    = nullptr; // [T, 512]
    float *   d_comp_gate  = nullptr; // [T, 512]
    float *   d_comp_lat   = nullptr; // [T, 512]
    float *   d_idx_k_tmp  = nullptr; // [T, 128]
    float *   d_idx_q      = nullptr; // [T, idx_head_loc * 128]
    float *   d_idx_w      = nullptr; // [T, idx_head_loc]
    float *   d_idx_scores = nullptr; // [T, max_seq]
    uint8_t * d_cand_mask  = nullptr; // [T, max_seq]
    int32_t * d_topk_idxs  = nullptr; // [T, 512]

    // Pointer-table MoE scratch (for T <= 16 decode/verify — dual buffers for overlapped L1 + L2 passes!)
    void **   d_exp_g_ptrs   = nullptr; // [32 * 6] Pass 1 (L1 hits or combined)
    void **   d_exp_u_ptrs   = nullptr;
    void **   d_exp_d_ptrs   = nullptr;
    void **   h_exp_g_ptrs   = nullptr; // Pinned host Pass 1
    void **   h_exp_u_ptrs   = nullptr;
    void **   h_exp_d_ptrs   = nullptr;
    void **   d_exp_g_ptrs2  = nullptr; // [32 * 6] Pass 2 (overlapped L2 misses)
    void **   d_exp_u_ptrs2  = nullptr;
    void **   d_exp_d_ptrs2  = nullptr;
    void **   h_exp_g_ptrs2  = nullptr; // Pinned host Pass 2
    void **   h_exp_u_ptrs2  = nullptr;
    void **   h_exp_d_ptrs2  = nullptr;
    int32_t * h_topk_ids     = nullptr; // Pinned [max_batch * 6]
    float *   h_topk_weights = nullptr; // Pinned [max_batch * 6]
    float *   d_pf_x         = nullptr; // [max_batch, 5120] gathered rows for prefill expert
    float *   d_pf_g         = nullptr; // [max_batch, 2304]
    float *   d_pf_u         = nullptr; // [max_batch, 2304]
    float *   d_pf_out       = nullptr; // [max_batch, 5120]
    int32_t * d_pf_tids      = nullptr; // [max_batch * 6] packed all-experts token IDs for zero-stall prefill
    float *   d_pf_wts       = nullptr; // [max_batch * 6] packed all-experts weights
    int32_t * h_pf_tids      = nullptr; // Pinned [max_batch * 6]
    float *   h_pf_wts       = nullptr; // Pinned [max_batch * 6]
    int32_t * d_pf_topk_ids  = nullptr; // [max_batch * 6] (prevents >max_V overflow during prefill!)
    float *   d_pf_topk_wts  = nullptr; // [max_batch * 6]
    Ds41MoeUniqDesc * d_uniq_descs[2] = { nullptr, nullptr }; // [96] Pass 1 (L1) & Pass 2 (L2) dedup Trellis MoE
    Ds41MoeUniqDesc * h_uniq_descs[2] = { nullptr, nullptr }; // Pinned [96]
    static constexpr int PF_RED_SLOTS = 8;
    int32_t *   d_pf_act_tok[PF_RED_SLOTS]  = {};             // Zero-atomic L3-resident prefill gather-reduce
    int32_t *   h_pf_act_tok[PF_RED_SLOTS]  = {};
    int32_t *   d_pf_act_rows[PF_RED_SLOTS] = {};
    int32_t *   h_pf_act_rows[PF_RED_SLOTS] = {};
    uint8_t *   d_pf_act_cnt[PF_RED_SLOTS]  = {};
    uint8_t *   h_pf_act_cnt[PF_RED_SLOTS]  = {};
    hipEvent_t  ev_pf_desc[PF_RED_SLOTS]    = {};
    bool        ev_pf_armed[PF_RED_SLOTS]   = {};
    std::vector<int32_t> pf_tok_slot;
    size_t      q_buf_bytes      = 0;
    size_t      attn_o_buf_bytes = 0;

    // Target LM head logits shard & argmax + persistent router sync event
    float *   d_logits_loc = nullptr; // [max_verify_T, vocab_loc]
    int32_t * d_am_id      = nullptr; // [max_verify_T]
    float *   d_am_val     = nullptr; // [max_verify_T]
    int32_t * h_am_id      = nullptr; // Pinned
    float *   h_am_val     = nullptr;
    hipEvent_t ev_router   = nullptr;
    float *   d_oa_tmp     = nullptr; // [max_batch * 8192] for 1-launch group transpose!
    float *   d_oa_out_tmp = nullptr; // [max_batch * 8192]
    float *   d_p2p_recv[2] = { nullptr, nullptr }; // Double-buffered PCIe P2P AllReduce recv [max_batch * D]
    uint32_t * d_p2p_sig   = nullptr;               // Uncached SCOPE_SYS P2P signal slots [128 * 16]
    const float ** d_verify_kv_ptrs = nullptr;      // [n_layers] device pointer table for 1-launch verify commit
    uint16_t **    d_win_ring_ptrs  = nullptr;      // [n_layers] device pointer table for 1-launch verify commit
};

struct Ds41DSparkLayer {
    DeviceTensor attn_norm;
    DeviceTensor ffn_norm;
    DeviceTensor hc_attn_fn, hc_attn_scale, hc_attn_base;
    DeviceTensor hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
    DeviceTensor w_q_a, q_a_norm, w_q_b;
    DeviceTensor w_kv, kv_a_norm, attn_sinks;
    std::vector<DeviceTensor> w_o_a_groups; // 8 groups
    DeviceTensor w_o_b;
    DeviceTensor w_router, exp_probs_b;
    DeviceTensor w_gate_exps, w_up_exps, w_down_exps; // 128 MXFP4 preswizzled VRAM-resident!
    DeviceTensor w_gate_shexp, w_up_shexp, w_down_shexp;
    uint16_t *   window_ring_f16 = nullptr; // [128, 512] FP16
};

struct Ds41DSparkState {
    bool enabled       = false;
    int  owner_rank    = 0; // Hosted on last GPU (GPU[1] on 2x R9700 -> zero AllReduce!)
    int  n_layers      = 3;
    int  block_size    = 5;
    int  noise_tok_id  = 128799;
    int  markov_rank   = 256;
    int  n_expert      = 128;
    int  n_expert_used = 3;
    int  window_size   = 128;
    int  ring_end_pos  = -1;
    std::vector<int> target_layers; // [37, 38, 39]
    float conf_threshold = 0.25f;   // Dynamic confidence truncation threshold

    DeviceTensor fc;           // [15360, 5120] Q8_0
    DeviceTensor enc_out_norm; // [5120] F32
    DeviceTensor out_norm;     // [5120] F32
    DeviceTensor markov_w1;    // [256, 129280] BF16
    DeviceTensor markov_w2;    // [256, 129280] BF16
    DeviceTensor conf_proj;    // [5376, 1] F32
    DeviceTensor lm_head_draft;// Optional Q4_0 draft-only LM head (Strix UMA only; 0 bytes on R9700!)
    std::vector<Ds41DSparkLayer> layers;

    // Scratch on owner_rank
    float *   d_feats       = nullptr; // [max_batch, 3 * 5120] captured target layer means
    float *   d_main_x      = nullptr; // [max_batch, 5120]
    float *   d_main_kv     = nullptr; // [max_batch, 512]
    int32_t * d_blk_ids     = nullptr; // [16]: [0..7]=blk_ids, [8..9]=d_dyn_pos {pos_anchor, ring_end_pos}
    int32_t * d_dyn_pos     = nullptr; // Alias d_blk_ids + 8
    int32_t * h_blk_ids     = nullptr; // Pinned [16]
    int32_t * h_dyn_pos     = nullptr; // Alias h_blk_ids + 8
    hipGraphExec_t graph_exec = nullptr; // Fixed-B=5 HIP Graph for ds41_dspark_run_layers!
    bool      graph_tried   = false;
    float *   d_embd        = nullptr; // [8, 5120]
    float *   d_h_hc        = nullptr; // [8, 4 * 5120]
    float *   d_pre_mix     = nullptr; // [8, 4]
    float *   d_pre_next    = nullptr; // [8, 4]
    float *   d_post_mix    = nullptr; // [8, 4]
    float *   d_comb_mix    = nullptr; // [8, 16]
    float *   d_norm        = nullptr; // [8, 5120]
    float *   d_qr          = nullptr; // [8, 1280]
    float *   d_q           = nullptr; // [8, 64 * 512]
    float *   d_kv          = nullptr; // [8, 512]
    float *   d_attn_o      = nullptr; // [8, 64 * 512]
    float *   d_o_a         = nullptr; // [8, 8 * 1024]
    float *   d_sub_out     = nullptr; // [8, 5120]
    float *   d_shexp_g     = nullptr; // [8, 2304]
    float *   d_shexp_u     = nullptr; // [8, 2304]
    float *   d_router_log  = nullptr; // [8, 128]
    float *   d_x_final     = nullptr; // [8, 5120] un-normed hc_pre (needed by conf_proj!)
    float *   d_logits      = nullptr; // [8, 129280]
    int32_t * d_am_id       = nullptr; // [8]: slot 0 = anchor_tok, slots 1..B = chained argmax tokens
    float *   d_am_val      = nullptr; // [1]
    float *   d_conf_scalar = nullptr; // [8]: confidence logits for slots 0..B-1
    int32_t * h_draft_ids   = nullptr; // Pinned [8]
    float *   h_draft_confs = nullptr; // Pinned [8]
};

struct Ds41PrefixCkpt {
    bool                                valid = false;
    bool                                has_kv = false;
    int                                 plen = 0;
    std::vector<std::vector<uint16_t>>  window_rings;     // [n_layers][win_size * head_dim]
    std::vector<std::vector<float>>     comp_kv_states;   // [n_layers][head_dim] (empty if !is_kv_source || ratio<=1)
    std::vector<std::vector<float>>     comp_sc_states;   // [n_layers][head_dim]
    std::vector<std::vector<uint16_t>>  compress_kvs;     // [n_layers][c_len * head_dim] (only when has_kv)
    std::vector<std::vector<uint16_t>>  index_ks;         // [n_layers][c_len * idx_dim]  (only when has_kv)
    std::vector<std::vector<uint16_t>>  dspark_rings;     // [ds.n_layers][ds.window_size * head_dim]
    int                                 dspark_ring_end_pos = -1;
    std::vector<int32_t>                engram_comp_hist;

    void clear() {
        valid = false;
        has_kv = false;
        plen = 0;
        window_rings.clear();
        comp_kv_states.clear();
        comp_sc_states.clear();
        compress_kvs.clear();
        index_ks.clear();
        dspark_rings.clear();
        dspark_ring_end_pos = -1;
        engram_comp_hist.clear();
    }
};

struct InferenceEngine::Ds41Runtime {
    std::vector<Ds41Rank> ranks;
    Ds41DSparkState       dspark;
    Ds41PrefixCkpt        ckpts[RankState::MAX_PREFIX_CKPTS];

    // Engram state (2 layers: [1, 14])
    bool                  has_engram = false;
    bool                  engram_gpu_q5k = false;
    bool                  strix_engram_sharded = false; // TP=2 sharded row264 Engram (12 heads/rank + USB4 AllGather)
    int                   strix_engram_head_start[2] = { 0, 0 };
    int                   strix_engram_n_heads[2]    = { 0, 0 };
    uint64_t              strix_engram_first_row[2]  = { 0, 0 };
    std::unique_ptr<SsdRowCache> strix_engram_cache[2];
    int                   strix_engram_fds[2]        = { -1, -1 };
    bool                  strix_direct_moe           = false; // True when all 384 MXFP4 experts live in VRAM (no MoEExpertCache)
    bool                  bounded_swa_prefill        = false; // Opt-in ROCMFPX_DS41_BOUNDED_SWA=1 (synced across TP ranks)
    int32_t               engram_pad_compressed = 0;
    std::vector<int32_t>  engram_comp_hist; // compressed token IDs [0..cur_pos]
    float *               h_engram_pinned[2]     = { nullptr, nullptr }; // Pinned [max_batch, 6144] (non-Q5_K fallback)
    uint8_t *             h_engram_raw_pinned[2] = { nullptr, nullptr }; // Pinned [max_batch, 24 * 176] raw Q5_K
    int                   max_batch_tokens = 512;
    int                   max_verify_T     = 32;
    bool                  verify_mode      = false;
    int                   verify_start_pos = 0;
    int                   verify_n_tokens  = 0;
    uint32_t              p2p_epoch        = 0;
    size_t                p2p_cap_elems    = 0;
    size_t                p2p_cap_bf16     = 0;
    bool                  use_p2p_ar       = false;
    bool                  use_p2p_bf16     = true;

    // Optional calibration imatrix collector (active ONLY when ROCMFPX_DS41_IMATRIX_OUT is set; 0 overhead otherwise!)
    std::string           imatrix_out_path;
    int                   im_n_layers = 0;
    int                   im_n_exp    = 0;
    int                   im_D        = 0;
    int                   im_d_ff     = 0;
    std::vector<double>   im_gu;      // [n_layers * D]
    std::vector<uint64_t> im_gu_cnt;  // [n_layers]
    std::vector<double>   im_dn;      // [n_layers * n_exp * d_ff]
    std::vector<uint64_t> im_dn_cnt;  // [n_layers * n_exp]

    // Profiling stats
    double prof_engram_ms   = 0.0;
    double prof_attn_ms     = 0.0;
    double prof_router_ms   = 0.0;
    double prof_fetch_ms    = 0.0;
    double prof_moe_gpu_ms  = 0.0;
    double prof_ar_ms       = 0.0;
    double prof_moe_ms      = 0.0;
    double prof_dspark_ms   = 0.0;
    uint64_t prof_steps     = 0;
    uint64_t last_rebalance_step = 0;
    uint64_t rebalance_count     = 0;
};

bool InferenceEngine::has_ds41_dspark() const {
    return ds41_ && ds41_->dspark.enabled;
}

bool InferenceEngine::is_ds41_strix_direct() const {
    return ds41_ && ds41_->strix_direct_moe;
}

size_t InferenceEngine::rebalance_ds41_hot_experts(int max_swaps_per_layer, uint64_t min_steps_interval) {
    if (!ds41_) return 0;
    const char * no_hot_l1 = std::getenv("ROCMFPX_NO_HOT_L1");
    if (no_hot_l1 && std::atoi(no_hot_l1) != 0) return 0;
    // Adaptive two-phase L1 hot-expert promotion when called with (0, 0):
    //   Warmup passes 0..1 rapidly promote top-36 hot experts/layer right after warmup/initial turns
    //   (+21% decode speed!), then steady-state swaps at most 4 experts/layer every 256 steps (zero p50 TTFT stall!).
    int eff_swaps = max_swaps_per_layer;
    uint64_t eff_interval = min_steps_interval;
    if (eff_swaps <= 0 && eff_interval == 0) {
        if (ds41_->rebalance_count == 0)      { eff_swaps = 16; eff_interval = 32; }
        else                                  { eff_swaps = 8;  eff_interval = 64; }
    }
    if (eff_swaps <= 0) return 0;
    if (ds41_->prof_steps < ds41_->last_rebalance_step + eff_interval) return 0;
    ds41_->last_rebalance_step = ds41_->prof_steps;
    ++ds41_->rebalance_count;
    const int L = (int) ds41_->ranks.size();
    std::vector<size_t> swapped((size_t) L, 0);
    auto fn = [&](int r) {
        auto & dr = ds41_->ranks[(size_t) r];
        if (dr.moe_cache && dr.moe_cache->is_exclusive()) {
            swapped[(size_t) r] = dr.moe_cache->rebalance_l1_hot(eff_swaps);
        }
    };
    if (L == 1) fn(0);
    else parallel_ranks(fn);
    size_t tot = 0;
    for (size_t s : swapped) tot += s;
    return tot;
}

void InferenceEngine::ds41_set_verify_mode(bool on) {
    if (ds41_) ds41_->verify_mode = on;
}

void InferenceEngine::unload_deepseek41() {
    if (!ds41_) return;
    if (!ds41_->imatrix_out_path.empty() && ds41_->im_n_layers > 0) {
        const int NL = ds41_->im_n_layers, NE = ds41_->im_n_exp, D = ds41_->im_D, FF = ds41_->im_d_ff;
        std::vector<float> gu_f((size_t) NL * D, 1.0f);
        std::vector<float> dn_f((size_t) NL * NE * FF, 1.0f);
        uint64_t covered_exps = 0;
        for (int il = 0; il < NL; ++il) {
            const uint64_t cg = ds41_->im_gu_cnt[(size_t) il];
            if (cg > 0) {
                for (int c = 0; c < D; ++c) gu_f[(size_t) il * D + c] = (float) (ds41_->im_gu[(size_t) il * D + c] / (double) cg);
            }
            std::vector<double> lay_avg((size_t) FF, 0.0);
            uint64_t lay_tot = 0;
            for (int e = 0; e < NE; ++e) {
                const uint64_t ce = ds41_->im_dn_cnt[(size_t) il * NE + e];
                if (ce > 0) {
                    ++covered_exps;
                    lay_tot += ce;
                    const double * src = ds41_->im_dn.data() + ((size_t) il * NE + e) * FF;
                    float * dst = dn_f.data() + ((size_t) il * NE + e) * FF;
                    for (int c = 0; c < FF; ++c) {
                        dst[c] = (float) (src[c] / (double) ce);
                        lay_avg[(size_t) c] += src[c];
                    }
                }
            }
            if (lay_tot > 0) {
                for (int e = 0; e < NE; ++e) {
                    if (ds41_->im_dn_cnt[(size_t) il * NE + e] == 0) {
                        float * dst = dn_f.data() + ((size_t) il * NE + e) * FF;
                        for (int c = 0; c < FF; ++c) dst[c] = (float) (lay_avg[(size_t) c] / (double) lay_tot);
                    }
                }
            }
        }
        FILE * f = std::fopen(ds41_->imatrix_out_path.c_str(), "wb");
        if (f) {
            const char magic[8] = { 'F','P','X','I','0','0','0','1' };
            const uint32_t hdr[4] = { (uint32_t) NL, (uint32_t) NE, (uint32_t) D, (uint32_t) FF };
            (void) std::fwrite(magic, 1, 8, f);
            (void) std::fwrite(hdr, 4, 4, f);
            (void) std::fwrite(gu_f.data(), sizeof(float), gu_f.size(), f);
            (void) std::fwrite(dn_f.data(), sizeof(float), dn_f.size(), f);
            std::fclose(f);
            std::fprintf(stderr, "rocmfpx[ds41]: Saved calibration imatrix -> %s (tokens/layer=%llu, covered_experts=%llu/%d)\n",
                         ds41_->imatrix_out_path.c_str(),
                         (unsigned long long) (ds41_->im_gu_cnt.empty() ? 0 : ds41_->im_gu_cnt[0]),
                         (unsigned long long) covered_exps, NL * NE);
        }
    }
    if (ds41_->dspark.graph_exec) {
        if ((size_t) ds41_->dspark.owner_rank < ds41_->ranks.size()) {
            (void) hipSetDevice(ds41_->ranks[(size_t) ds41_->dspark.owner_rank].device_id);
        }
        (void) hipGraphExecDestroy(ds41_->dspark.graph_exec);
        ds41_->dspark.graph_exec = nullptr;
    }
    for (auto & dr : ds41_->ranks) {
        if (dr.ev_router) { (void) hipSetDevice(dr.device_id); (void) hipEventDestroy(dr.ev_router); dr.ev_router = nullptr; }
        for (int si = 0; si < Ds41Rank::PF_RED_SLOTS; ++si) {
            if (dr.ev_pf_desc[si]) { (void) hipSetDevice(dr.device_id); (void) hipEventDestroy(dr.ev_pf_desc[si]); dr.ev_pf_desc[si] = nullptr; }
        }
        if (dr.d_p2p_sig) { (void) hipSetDevice(dr.device_id); (void) hipFree(dr.d_p2p_sig); dr.d_p2p_sig = nullptr; }
        if (dr.moe_cache) dr.moe_cache->destroy();
        for (int fd : dr.moe_direct_fds) {
            if (fd >= 0) fpx::close_file(fd);
        }
        dr.moe_direct_fds.clear();
    }
    for (int i = 0; i < 2; ++i) {
        ds41_->strix_engram_cache[i].reset();
        if (ds41_->strix_engram_fds[i] >= 0) {
            fpx::close_file(ds41_->strix_engram_fds[i]);
            ds41_->strix_engram_fds[i] = -1;
        }
    }
    delete ds41_;
    ds41_ = nullptr;
}

void InferenceEngine::reset_deepseek41_state() {
    if (!ds41_) return;
    const ModelConfig & cfg = gguf_.config();
    for (auto & dr : ds41_->ranks) {
        (void) hipSetDevice(dr.device_id);
        hipStream_t st = mem_.compute_stream(dr.rank);
        for (auto & dl : dr.layers) {
            if (dl.window_ring_f16) {
                (void) hipMemsetAsync(dl.window_ring_f16, 0, (size_t) cfg.sliding_window * 512 * sizeof(uint16_t), st);
            }
            if (dl.comp_kv_state) {
                (void) hipMemsetAsync(dl.comp_kv_state, 0, 512 * sizeof(float), st);
                (void) hipMemsetAsync(dl.comp_score_state, 0, 512 * sizeof(float), st);
            }
        }
        (void) hipStreamSynchronize(st);
    }
    if (ds41_->dspark.enabled) {
        auto & ds = ds41_->dspark;
        (void) hipSetDevice(ranks_[ds.owner_rank].device_id);
        hipStream_t st = mem_.compute_stream(ds.owner_rank);
        for (auto & l : ds.layers) {
            if (l.window_ring_f16) {
                (void) hipMemsetAsync(l.window_ring_f16, 0, (size_t) ds.window_size * 512 * sizeof(uint16_t), st);
            }
        }
        (void) hipStreamSynchronize(st);
        ds.ring_end_pos = -1;
    }
    ds41_->engram_comp_hist.clear();
    ds41_->verify_mode = false;
    ds41_->verify_n_tokens = 0;
}

void InferenceEngine::clear_ds41_prefix_checkpoints() {
    if (!ds41_) return;
    for (int sl = 0; sl < RankState::MAX_PREFIX_CKPTS; ++sl) {
        ds41_->ckpts[sl].clear();
    }
}

void InferenceEngine::save_ds41_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv) {
    if (!ds41_ || ds41_->ranks.empty() || slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS || prefix_tokens.empty()) return;
    const ModelConfig & cfg = gguf_.config();
    const int n_layers = (int) cfg.n_layer;
    const int hd       = (int) cfg.head_dim_k;
    const int idx_dim  = (int) (cfg.index_head_dim > 0 ? cfg.index_head_dim : 128);
    const int win_size = (int) (cfg.sliding_window > 0 ? cfg.sliding_window : 128);
    const int plen     = (int) prefix_tokens.size();
    // DS4.1 only has 4 KV-source layers (~3.2 KB/tok -> <=839 MB at 256K), so allow full-context Host-RAM KV snapshots!
    const bool do_kv   = save_kv && (plen <= 262144);

    auto & ck = ds41_->ckpts[slot];
    ck.clear();
    ck.valid  = true;
    ck.has_kv = do_kv;
    ck.plen   = plen;
    ck.window_rings.resize((size_t) n_layers);
    ck.comp_kv_states.resize((size_t) n_layers);
    ck.comp_sc_states.resize((size_t) n_layers);
    if (do_kv) {
        ck.compress_kvs.resize((size_t) n_layers);
        ck.index_ks.resize((size_t) n_layers);
    }

    auto & dr0 = ds41_->ranks[0];
    (void) hipSetDevice(dr0.device_id);
    hipStream_t st0 = mem_.compute_stream(dr0.rank);
    for (int il = 0; il < n_layers; ++il) {
        const auto & dl = dr0.layers[(size_t) il];
        if (dl.window_ring_f16) {
            ck.window_rings[(size_t) il].resize((size_t) win_size * hd);
            (void) hipMemcpyAsync(ck.window_rings[(size_t) il].data(), dl.window_ring_f16,
                                  ck.window_rings[(size_t) il].size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st0);
        }
        if (dl.comp_kv_state && dl.comp_score_state) {
            ck.comp_kv_states[(size_t) il].resize((size_t) hd);
            ck.comp_sc_states[(size_t) il].resize((size_t) hd);
            (void) hipMemcpyAsync(ck.comp_kv_states[(size_t) il].data(), dl.comp_kv_state,
                                  (size_t) hd * sizeof(float), hipMemcpyDeviceToHost, st0);
            (void) hipMemcpyAsync(ck.comp_sc_states[(size_t) il].data(), dl.comp_score_state,
                                  (size_t) hd * sizeof(float), hipMemcpyDeviceToHost, st0);
        }
        if (do_kv && dl.is_kv_source && dl.compress_kv_f16 && dl.index_k_f16) {
            const size_t c_len = (size_t) (plen / std::max(1, dl.compress_ratio));
            if (c_len > 0) {
                ck.compress_kvs[(size_t) il].resize(c_len * hd);
                ck.index_ks[(size_t) il].resize(c_len * idx_dim);
                (void) hipMemcpyAsync(ck.compress_kvs[(size_t) il].data(), dl.compress_kv_f16,
                                      ck.compress_kvs[(size_t) il].size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st0);
                (void) hipMemcpyAsync(ck.index_ks[(size_t) il].data(), dl.index_k_f16,
                                      ck.index_ks[(size_t) il].size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st0);
            }
        }
    }
    (void) hipStreamSynchronize(st0);

    if (ds41_->dspark.enabled) {
        auto & ds = ds41_->dspark;
        ck.dspark_ring_end_pos = ds.ring_end_pos;
        ck.dspark_rings.resize((size_t) ds.n_layers);
        (void) hipSetDevice(ranks_[ds.owner_rank].device_id);
        hipStream_t stds = mem_.compute_stream(ds.owner_rank);
        for (int l = 0; l < ds.n_layers; ++l) {
            if (ds.layers[(size_t) l].window_ring_f16) {
                ck.dspark_rings[(size_t) l].resize((size_t) ds.window_size * hd);
                (void) hipMemcpyAsync(ck.dspark_rings[(size_t) l].data(), ds.layers[(size_t) l].window_ring_f16,
                                      ck.dspark_rings[(size_t) l].size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stds);
            }
        }
        (void) hipStreamSynchronize(stds);
    }

    if (ds41_->has_engram) {
        const size_t n_e = std::min<size_t>((size_t) plen, ds41_->engram_comp_hist.size());
        ck.engram_comp_hist.assign(ds41_->engram_comp_hist.begin(), ds41_->engram_comp_hist.begin() + (ptrdiff_t) n_e);
    }

    ckpt_tokens_[slot]    = prefix_tokens;
    ckpt_has_kv_[slot]    = do_kv;
    ckpt_last_used_[slot] = ++ckpt_lru_clock_;
}

bool InferenceEngine::restore_ds41_prefix_checkpoint(int slot, bool need_kv_restore) {
    if (!ds41_ || ds41_->ranks.empty() || slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS) return false;
    const auto & ck = ds41_->ckpts[slot];
    if (!ck.valid || ck.plen != (int) ckpt_tokens_[slot].size()) return false;
    if (need_kv_restore && !ck.has_kv) return false;

    const ModelConfig & cfg = gguf_.config();
    const int n_layers = (int) cfg.n_layer;
    for (auto & dr : ds41_->ranks) {
        (void) hipSetDevice(dr.device_id);
        hipStream_t st = mem_.compute_stream(dr.rank);
        for (int il = 0; il < n_layers; ++il) {
            auto & dl = dr.layers[(size_t) il];
            if (dl.window_ring_f16 && il < (int) ck.window_rings.size() && !ck.window_rings[(size_t) il].empty()) {
                (void) hipMemcpyAsync(dl.window_ring_f16, ck.window_rings[(size_t) il].data(),
                                      ck.window_rings[(size_t) il].size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
            }
            if (dl.comp_kv_state && dl.comp_score_state &&
                il < (int) ck.comp_kv_states.size() && !ck.comp_kv_states[(size_t) il].empty()) {
                (void) hipMemcpyAsync(dl.comp_kv_state, ck.comp_kv_states[(size_t) il].data(),
                                      ck.comp_kv_states[(size_t) il].size() * sizeof(float), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(dl.comp_score_state, ck.comp_sc_states[(size_t) il].data(),
                                      ck.comp_sc_states[(size_t) il].size() * sizeof(float), hipMemcpyHostToDevice, st);
            }
            if (need_kv_restore && dl.is_kv_source && dl.compress_kv_f16 && dl.index_k_f16 &&
                il < (int) ck.compress_kvs.size() && !ck.compress_kvs[(size_t) il].empty()) {
                (void) hipMemcpyAsync(dl.compress_kv_f16, ck.compress_kvs[(size_t) il].data(),
                                      ck.compress_kvs[(size_t) il].size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(dl.index_k_f16, ck.index_ks[(size_t) il].data(),
                                      ck.index_ks[(size_t) il].size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
            }
        }
        (void) hipStreamSynchronize(st);
    }

    if (ds41_->dspark.enabled) {
        auto & ds = ds41_->dspark;
        ds.ring_end_pos = ck.dspark_ring_end_pos;
        (void) hipSetDevice(ranks_[ds.owner_rank].device_id);
        hipStream_t stds = mem_.compute_stream(ds.owner_rank);
        for (int l = 0; l < ds.n_layers && l < (int) ck.dspark_rings.size(); ++l) {
            if (ds.layers[(size_t) l].window_ring_f16 && !ck.dspark_rings[(size_t) l].empty()) {
                (void) hipMemcpyAsync(ds.layers[(size_t) l].window_ring_f16, ck.dspark_rings[(size_t) l].data(),
                                      ck.dspark_rings[(size_t) l].size() * sizeof(uint16_t), hipMemcpyHostToDevice, stds);
            }
        }
        (void) hipStreamSynchronize(stds);
    }

    if (ds41_->has_engram) {
        ds41_->engram_comp_hist = ck.engram_comp_hist;
    }
    ds41_->verify_mode = false;
    ds41_->verify_n_tokens = 0;

    cur_pos_       = ck.plen;
    cached_tokens_ = ckpt_tokens_[slot];
    if (need_kv_restore) {
        live_kv_tokens_ = ckpt_tokens_[slot];
    } else if ((int) live_kv_tokens_.size() > ck.plen) {
        live_kv_tokens_.resize((size_t) ck.plen);
    }
    return true;
}

// =============================================================================
// Direct Loader for Pre-Sharded Strix DeepSeek-V4.1 MXFP4/FP8 Safetensors
// (Zero extra disk space, 100% VRAM-resident MXFP4 TP=2 + Row264 Sharded Engram + DSpark)
// =============================================================================

bool InferenceEngine::load_deepseek41_strix() {
    const double t0 = ds41_now_ms();
    const ModelConfig & cfg = gguf_.config();
    const std::string base_dir = gguf_.path();
    const bool is_usb4 = comm_.is_usb4_distributed();

    if (opts_.max_seq_len <= 0) opts_.max_seq_len = 65536;
    if (opts_.max_batch_tokens <= 0) opts_.max_batch_tokens = 2048;
    if (opts_.max_batch_tokens > 8192) opts_.max_batch_tokens = 8192;
    const int max_T = opts_.max_batch_tokens;
    const int max_V = 32;

    if (!is_usb4) {
        if (!mem_.init(opts_.mem)) return false;
        if (!comm_.init(opts_.mem.device_ids)) return false;
    }

    const int W = comm_.world_size();
    const int L = comm_.local_size();
    if (L != 1 || (W != 1 && W != 2)) {
        std::fprintf(stderr, "rocmfpx[ds41-strix]: supports 1-node (W=1) or 2-node Dual-USB4 TP=2 (L=1, W=2); got L=%d W=%d\n", L, W);
        return false;
    }
    const int gr = comm_.global_rank(0);
    const int dev = opts_.mem.device_ids[0];

    // Read strix_shard.json to discover this rank's pre-sliced expert intermediate range [exp_row_beg, exp_row_end).
    int shard_rank = 0;
    int exp_row_beg = 0;
    int exp_row_end = (int) cfg.n_ff_exp;
    int exp_inter_full = (int) cfg.n_ff_exp;
    {
        std::ifstream sf(base_dir + "/strix_shard.json");
        if (!sf) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: missing %s/strix_shard.json\n", base_dir.c_str());
            return false;
        }
        std::string raw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        Json sj;
        JsonParser sjp(raw);
        if (!sjp.parse(sj) || !sj.is_obj()) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: failed to parse strix_shard.json\n");
            return false;
        }
        shard_rank     = (int) sj.int_or("rank", 0);
        exp_inter_full = (int) sj.int_or("inter", (int64_t) cfg.n_ff_exp);
        if (const Json * er = sj.get("expert_rows"); er && er->is_arr() && er->arr.size() == 2) {
            exp_row_beg = (int) er->arr[0].ival;
            exp_row_end = (int) er->arr[1].ival;
        }
    }
    const int d_ff_disk = exp_row_end - exp_row_beg;
    int d_ff_exp_loc    = d_ff_disk;
    if (W == 2 && shard_rank != gr) {
        std::fprintf(stderr, "rocmfpx[ds41-strix]: rank mismatch! global_rank=%d but strix_shard.json rank=%d (%s)\n",
                     gr, shard_rank, base_dir.c_str());
        return false;
    }

    // Parse model.safetensors.index.json and all safetensors shard headers (skipping vision/aligner).
    struct StMeta {
        int      shard_idx = -1;
        uint64_t abs_off   = 0;
        size_t   nbytes    = 0;
        int      dtype     = 0; // 1=F32, 2=BF16, 3=F16, 4=F8_E4M3, 5=F8_E8M0, 6=I8
        int64_t  s0        = 1;
        int64_t  s1        = 1;
        int      ndims     = 0;
    };
    std::vector<std::string> shard_paths;
    std::vector<int>         shard_fds;
    std::unordered_map<std::string, StMeta> tmap;
    tmap.reserve(100000);

    struct ShardFdGuard {
        std::vector<int> & fds;
        ~ShardFdGuard() {
            for (int fd : fds) {
                if (fd >= 0) {
#if defined(__linux__)
                    (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                    fpx::close_file(fd);
                }
            }
        }
    } fd_guard{ shard_fds };

    {
        std::ifstream idxf(base_dir + "/model.safetensors.index.json");
        if (!idxf) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: missing model.safetensors.index.json in %s\n", base_dir.c_str());
            return false;
        }
        std::string raw((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
        Json idxj;
        JsonParser jp(raw);
        if (!jp.parse(idxj) || !idxj.is_obj()) return false;
        const Json * wm = idxj.get("weight_map");
        if (!wm || !wm->is_obj()) return false;
        std::unordered_set<std::string> seen;
        for (const auto & v : wm->vals) {
            if (v.is_str() && seen.insert(v.sval).second) shard_paths.push_back(base_dir + "/" + v.sval);
        }
        std::sort(shard_paths.begin(), shard_paths.end());
    }
    shard_fds.assign(shard_paths.size(), -1);
    for (size_t si = 0; si < shard_paths.size(); ++si) {
        const int fd = fpx::open_read(shard_paths[si].c_str());
        if (fd < 0) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: failed to open shard %s\n", shard_paths[si].c_str());
            return false;
        }
        shard_fds[si] = fd;
        uint64_t hlen = 0;
        if (fpx::pread_some(fd, &hlen, 8, 0) != 8 || hlen < 2 || hlen > 256ull * 1024 * 1024) return false;
        std::string hstr((size_t) hlen, '\0');
        if (fpx::pread_some(fd, hstr.data(), (size_t) hlen, 8) != (ssize_t) hlen) return false;
        const uint64_t data_off = 8ull + hlen;
        Json hroot;
        JsonParser hjp(hstr);
        if (!hjp.parse(hroot) || !hroot.is_obj()) return false;
        for (size_t k = 0; k < hroot.keys.size(); ++k) {
            const std::string & name = hroot.keys[k];
            if (name == "__metadata__" || name.rfind("vision.", 0) == 0 || name.rfind("aligner.", 0) == 0) continue;
            const Json & ent = hroot.vals[k];
            if (!ent.is_obj()) continue;
            const Json * offs = ent.get("data_offsets");
            if (!offs || !offs->is_arr() || offs->arr.size() != 2) continue;
            StMeta m{};
            m.shard_idx = (int) si;
            m.abs_off   = data_off + (uint64_t) offs->arr[0].ival;
            m.nbytes    = (size_t) (offs->arr[1].ival - offs->arr[0].ival);
            const std::string dt = ent.str_or("dtype");
            if (dt == "F32")           m.dtype = 1;
            else if (dt == "BF16")     m.dtype = 2;
            else if (dt == "F16")      m.dtype = 3;
            else if (dt == "F8_E4M3")  m.dtype = 4;
            else if (dt == "F8_E8M0")  m.dtype = 5;
            else if (dt == "I8" || dt == "U8") m.dtype = 6;
            if (const Json * shp = ent.get("shape"); shp && shp->is_arr()) {
                m.ndims = (int) shp->arr.size();
                if (m.ndims >= 1) m.s0 = shp->arr[0].ival;
                if (m.ndims >= 2) m.s1 = shp->arr[1].ival;
            }
            tmap.emplace(name, m);
        }
    }

    const bool has_mtp_in_ckpt = (tmap.count("mtp.0.main_proj.weight") > 0 && tmap.count("mtp.2.norm.weight") > 0);
    bool want_dspark = has_mtp_in_ckpt &&
                       (opts_.spec.mode == SpecMode::DSPARK || opts_.spec.mode == SpecMode::HYBRID ||
                        !opts_.draft_model_path.empty());

    // Synchronize max_seq_len, want_dspark, bounded_swa_prefill, and 50/50 MoE rebalance from Rank 0 -> Rank 1!
    bool want_bounded_swa = (std::getenv("ROCMFPX_DS41_BOUNDED_SWA") && std::atoi(std::getenv("ROCMFPX_DS41_BOUNDED_SWA")) != 0);
    bool want_rebalance   = !(std::getenv("ROCMFPX_DS41_NO_REBALANCE") && std::atoi(std::getenv("ROCMFPX_DS41_NO_REBALANCE")) != 0);
    int  peer_d_ff_disk   = d_ff_disk;
    if (is_usb4) {
        const uint64_t fp = ((uint64_t) cfg.n_layer << 32) | (uint64_t) cfg.n_vocab;
        uint64_t peer_fp = 0;
        if (!comm_.ctrl().exchange_u64(fp, peer_fp) || peer_fp != fp) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: model architecture mismatch between rank 0 and rank 1!\n");
            return false;
        }
        const uint64_t pack = ((uint64_t) (uint32_t) opts_.max_seq_len << 8)
                            | (want_dspark ? 1ull : 0ull)
                            | (want_bounded_swa ? 2ull : 0ull)
                            | (want_rebalance ? 4ull : 0ull)
                            | ((uint64_t) (uint32_t) d_ff_disk << 40);
        uint64_t peer_pack = 0;
        if (!comm_.ctrl().exchange_u64(pack, peer_pack)) return false;
        peer_d_ff_disk = (int) ((peer_pack >> 40) & 0xFFFFFFull);
        if (gr == 1) {
            opts_.max_seq_len = (int) ((peer_pack >> 8) & 0xFFFFFFFFull);
            want_dspark       = ((peer_pack & 1ull) != 0) && has_mtp_in_ckpt;
            want_bounded_swa  = ((peer_pack & 2ull) != 0);
            want_rebalance    = ((peer_pack & 4ull) != 0);
        }
    }
    const int d_ff_bal = exp_inter_full / 2;
    const bool do_rebalance = is_usb4 && (W == 2) && want_rebalance &&
                              (exp_inter_full % 64 == 0) &&
                              (d_ff_disk + peer_d_ff_disk == exp_inter_full) &&
                              (d_ff_disk != d_ff_bal) &&
                              ((std::abs(d_ff_disk - d_ff_bal) % 32) == 0);
    const int rebal_sender = do_rebalance ? ((d_ff_disk > d_ff_bal) ? gr : (1 - gr)) : -1;
    const int rebal_xfer_rows = do_rebalance ? std::abs(d_ff_disk - d_ff_bal) : 0;
    if (do_rebalance) {
        d_ff_exp_loc = d_ff_bal;
    }
    const bool enable_dspark_local = want_dspark && (gr == 0);

    auto read_exact_st = [&](const StMeta & m, void * dst, size_t off_in_tensor, size_t len) -> bool {
        if (m.shard_idx < 0 || off_in_tensor + len > m.nbytes) return false;
        const int fd = shard_fds[(size_t) m.shard_idx];
        uint8_t * p = (uint8_t *) dst;
        size_t done = 0;
        while (done < len) {
            const ssize_t r = fpx::pread_some(fd, p + done, len - done, (int64_t) (m.abs_off + off_in_tensor + done));
            if (r <= 0) return false;
            done += (size_t) r;
        }
        return true;
    };

    auto find_st = [&](const std::string & name) -> const StMeta * {
        auto it = tmap.find(name);
        return (it == tmap.end()) ? nullptr : &it->second;
    };

    ranks_.resize(1);
    unload_deepseek41();
    ds41_ = new Ds41Runtime();
    ds41_->ranks.resize(1);
    ds41_->max_batch_tokens    = max_T;
    ds41_->max_verify_T        = max_V;
    ds41_->strix_direct_moe    = true;
    ds41_->bounded_swa_prefill = want_bounded_swa;

    const int D         = (int) cfg.n_embd;          // 5120
    const int hc        = (int) cfg.hc_count;        // 4
    const int n_layers  = (int) cfg.n_layer;         // 40 (or 4 on ds41-mini)
    const int n_head    = (int) cfg.n_head;          // 64
    const int head_dim  = (int) cfg.head_dim_k;      // 512
    const int rope_dim  = (int) cfg.rope_dim;        // 64
    const int q_lora    = (int) cfg.q_lora_rank;     // 1280
    const int o_groups  = (int) (cfg.o_groups > 0 ? cfg.o_groups : 8);
    const int o_rank    = (int) (cfg.o_lora_rank > 0 ? cfg.o_lora_rank : 1024);
    const int idx_heads = (int) (cfg.index_n_heads > 0 ? cfg.index_n_heads : 32);
    const int idx_dim   = (int) (cfg.index_head_dim > 0 ? cfg.index_head_dim : 128);
    const int n_exp     = (int) cfg.n_expert;        // 384
    const int top_k     = (int) cfg.n_expert_used;   // 6
    const int d_ff_sh   = (int) (cfg.n_ff_shexp > 0 ? cfg.n_ff_shexp : cfg.n_ff_exp);
    const int win_size  = (int) (cfg.sliding_window > 0 ? cfg.sliding_window : 128);
    const int64_t vocab = (int64_t) cfg.n_vocab;     // 129280
    const bool sw       = opts_.mem.preswizzle_amd;

    // Precompute exact CPU RoPE tables
    std::vector<float> h_cos_swa, h_sin_swa, h_cos_yarn, h_sin_yarn;
    ds41_build_rope_tables(opts_.max_seq_len + 64, rope_dim, 0, cfg.rope_freq_base, 1.0f, 32.0f, 1.0f, h_cos_swa, h_sin_swa);
    ds41_build_rope_tables(opts_.max_seq_len + 64, rope_dim, (int) cfg.rope_orig_ctx,
                           cfg.compress_rope_freq_base > 0.0f ? cfg.compress_rope_freq_base : 160000.0f,
                           cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, h_cos_yarn, h_sin_yarn);

    RankState & rs = ranks_[0];
    Ds41Rank  & dr = ds41_->ranks[0];
    rs.rank        = 0;
    rs.global_rank = gr;
    rs.device_id   = dev;
    rs.max_verify_T = max_V;
    dr.rank        = 0;
    dr.global_rank = gr;
    dr.device_id   = dev;
    dr.n_head_loc   = n_head / W;
    dr.n_groups_loc = o_groups / W;
    // Replicate all 32 Lightning Indexer heads on Strix Dual-USB4 TP=2 (+22 MiB VRAM total) to eliminate
    // ALL 8 per-step d_idx_scores USB4 AllReduces (10.4 MB/step at 132K, 20.8 MB/step at 256K, >1.4 GB prefill)!
    dr.idx_head_loc = idx_heads;
    dr.d_ff_exp_loc = d_ff_exp_loc;
    dr.exp_start    = 0;
    dr.exp_end      = n_exp;
    if (W == 1) {
        dr.shexp_ff_off = 0;
        dr.shexp_ff_loc = d_ff_sh;
    } else {
        const int blk256 = (d_ff_sh / 256);
        const int b0 = (blk256 + 1) / 2;
        if (gr == 0) {
            dr.shexp_ff_off = 0;
            dr.shexp_ff_loc = b0 * 256;
        } else {
            dr.shexp_ff_off = b0 * 256;
            dr.shexp_ff_loc = d_ff_sh - b0 * 256;
        }
    }
    dr.vocab_loc = (gr == W - 1) ? (vocab - (vocab / W) * (W - 1)) : (vocab / W);
    dr.vocab_off = (vocab / W) * gr;

    (void) hipSetDevice(dev);
    hipStream_t st = mem_.compute_stream(0);

    const size_t staging_w_elems = 36ull * 1024 * 1024;
    const size_t max_act_elems   = (size_t) max_T * (size_t) std::max({ D, dr.n_groups_loc * o_rank, 6144 });
    if (!rs.kctx.init(dev, staging_w_elems, max_act_elems, st, /*need_fwht=*/false)) return false;
    // Allocate MoE scratch for max(d_ff_exp_loc, exp_inter_full) so both main layers & DSpark fit!
    if (!rs.kctx.init_moe(max_V, n_exp, top_k, D, std::max(d_ff_exp_loc, exp_inter_full))) return false;

    rs.d_tok_ids    = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * sizeof(int32_t));
    rs.h_tok_ids    = (int32_t *) mem_.alloc_pinned((size_t) max_T * sizeof(int32_t));
    rs.d_argmax_id  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * sizeof(int32_t));
    rs.d_argmax_val = (float *)   mem_.alloc_vram(dev, (size_t) max_V * sizeof(float));
    rs.h_argmax_id  = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
    rs.h_argmax_val = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
    rs.lm_head_vocab_local  = dr.vocab_loc;
    rs.lm_head_vocab_offset = dr.vocab_off;
    rs.tp_lm_sharded        = (W > 1);
    rs.d_logits           = (float *)   mem_.alloc_vram(dev, (size_t) max_V * (size_t) dr.vocab_loc * sizeof(float));
    rs.d_sample_topk_ids  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * 32 * sizeof(int32_t));
    rs.d_sample_topk_vals = (float *)   mem_.alloc_vram(dev, (size_t) max_V * 32 * sizeof(float));
    rs.h_sample_topk_ids  = (int32_t *) mem_.alloc_pinned((size_t) max_V * 32 * sizeof(int32_t));
    rs.h_sample_topk_vals = (float *)   mem_.alloc_pinned((size_t) max_V * 32 * sizeof(float));
    rs.pen_cap            = 4096;
    rs.d_pen_ids          = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
    rs.d_pen_cnts         = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
    if (gr == 0) {
        rs.h_pen_ids  = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
        rs.h_pen_cnts = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
    }

    // Upload RoPE tables
    const size_t rbytes = h_cos_swa.size() * sizeof(float);
    dr.d_cos_swa  = (float *) mem_.alloc_vram(dev, rbytes);
    dr.d_sin_swa  = (float *) mem_.alloc_vram(dev, rbytes);
    dr.d_cos_yarn = (float *) mem_.alloc_vram(dev, rbytes);
    dr.d_sin_yarn = (float *) mem_.alloc_vram(dev, rbytes);
    (void) hipMemcpy(dr.d_cos_swa,  h_cos_swa.data(),  rbytes, hipMemcpyHostToDevice);
    (void) hipMemcpy(dr.d_sin_swa,  h_sin_swa.data(),  rbytes, hipMemcpyHostToDevice);
    (void) hipMemcpy(dr.d_cos_yarn, h_cos_yarn.data(), rbytes, hipMemcpyHostToDevice);
    (void) hipMemcpy(dr.d_sin_yarn, h_sin_yarn.data(), rbytes, hipMemcpyHostToDevice);

    // Helper: upload raw bytes to VRAM as DeviceTensor
    auto upload_vram_tensor = [&](const void * src, size_t nbytes, TensorType tt, WeightLayout lay,
                                  int64_t ne0, int64_t ne1, int64_t ne2, DeviceTensor & out) -> bool {
        void * ptr = mem_.alloc_vram(dev, nbytes);
        if (!ptr) return false;
        if (hipMemcpy(ptr, src, nbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        out.ptr       = ptr;
        out.type      = tt;
        out.layout    = lay;
        out.tier      = MemoryTier::VRAM;
        out.device_id = dev;
        out.nbytes    = nbytes;
        out.ne[0]     = ne0;
        out.ne[1]     = ne1;
        out.ne[2]     = ne2;
        out.ne[3]     = 1;
        return true;
    };

    // Helper: load F32 or BF16 1D/2D tensor -> F32 in VRAM (with optional row slice [r_off, r_off+r_cnt))
    auto load_f32 = [&](const std::string & name, DeviceTensor & out, int64_t r_off = 0, int64_t r_cnt = -1) -> bool {
        const StMeta * m = find_st(name);
        if (!m) { std::fprintf(stderr, "rocmfpx[ds41-strix]: missing %s\n", name.c_str()); return false; }
        const int64_t rows = m->s0;
        const int64_t cols = (m->ndims >= 2) ? m->s1 : 1;
        const int64_t rc   = (r_cnt > 0) ? r_cnt : (rows - r_off);
        const size_t  n_el = (size_t) rc * (size_t) cols;
        std::vector<float> fbuf(n_el);
        if (m->dtype == 1) {
            if (!read_exact_st(*m, fbuf.data(), (size_t) r_off * (size_t) cols * 4, n_el * 4)) return false;
        } else if (m->dtype == 2) {
            std::vector<uint16_t> bbuf(n_el);
            if (!read_exact_st(*m, bbuf.data(), (size_t) r_off * (size_t) cols * 2, n_el * 2)) return false;
            for (size_t i = 0; i < n_el; ++i) fbuf[i] = ds41_bf16_to_f32(bbuf[i]);
        } else {
            return false;
        }
        const int64_t ne0 = (m->ndims >= 2) ? cols : rc;
        const int64_t ne1 = (m->ndims >= 2) ? rc : 1;
        return upload_vram_tensor(fbuf.data(), n_el * 4, TensorType::F32, WeightLayout::GGUF_ROW_MAJOR, ne0, ne1, 1, out);
    };

    // Helper: load BF16 2D tensor directly as BF16 in VRAM (with optional row slice)
    auto load_bf16 = [&](const std::string & name, DeviceTensor & out, int64_t r_off = 0, int64_t r_cnt = -1) -> bool {
        const StMeta * m = find_st(name);
        if (!m || m->dtype != 2 || m->ndims != 2) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: missing/invalid BF16 %s\n", name.c_str());
            return false;
        }
        const int64_t rc = (r_cnt > 0) ? r_cnt : (m->s0 - r_off);
        const size_t nb = (size_t) rc * (size_t) m->s1 * 2;
        std::vector<uint8_t> buf(nb);
        if (!read_exact_st(*m, buf.data(), (size_t) r_off * (size_t) m->s1 * 2, nb)) return false;
        return upload_vram_tensor(buf.data(), nb, TensorType::BF16, WeightLayout::GGUF_ROW_MAJOR, m->s1, rc, 1, out);
    };

    // Helper: load BF16 2D tensor -> Q8_0 (preswizzled if allow_swiz)
    auto load_bf16_to_q8 = [&](const std::string & name, bool allow_swiz, DeviceTensor & out,
                               int64_t r_off = 0, int64_t r_cnt = -1) -> bool {
        const StMeta * m = find_st(name);
        if (!m || m->dtype != 2 || m->ndims != 2) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: missing/invalid BF16 %s\n", name.c_str());
            return false;
        }
        const int64_t K  = m->s1;
        const int64_t M  = (r_cnt > 0) ? r_cnt : (m->s0 - r_off);
        const size_t raw_b = (size_t) M * (size_t) K * 2;
        std::vector<uint16_t> bbuf((size_t) M * (size_t) K);
        if (!read_exact_st(*m, bbuf.data(), (size_t) r_off * (size_t) K * 2, raw_b)) return false;
        const size_t qrow_b = (size_t) (K / 32) * 34u;
        std::vector<uint8_t> qbuf((size_t) M * qrow_b);
        const int n_th = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency()));
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_th; ++ti) {
            const int64_t i0 = (M * ti) / n_th;
            const int64_t i1 = (M * (ti + 1)) / n_th;
            if (i0 >= i1) continue;
            ths.emplace_back([&, i0, i1]() {
                std::vector<float> rowf((size_t) K);
                for (int64_t r = i0; r < i1; ++r) {
                    const uint16_t * src = bbuf.data() + (size_t) r * (size_t) K;
                    for (int64_t c = 0; c < K; ++c) rowf[(size_t) c] = ds41_bf16_to_f32(src[c]);
                    ds41_quant_row_q8_0(rowf.data(), qbuf.data() + (size_t) r * qrow_b, K);
                }
            });
        }
        for (auto & t : ths) t.join();
        if (allow_swiz && (M % 16 == 0)) {
            std::vector<uint8_t> sbuf(qbuf.size());
            MemoryManager::preswizzle_tile16(qbuf.data(), sbuf.data(), TensorType::Q8_0, M, K);
            return upload_vram_tensor(sbuf.data(), sbuf.size(), TensorType::Q8_0, WeightLayout::AMD_TILE16_SWIZ, K, M, 1, out);
        }
        return upload_vram_tensor(qbuf.data(), qbuf.size(), TensorType::Q8_0, WeightLayout::GGUF_ROW_MAJOR, K, M, 1, out);
    };

    // Helper: load [32, 32] blockwise F8_E4M3 + F8_E8M0 2D trunk weight (with row/col TP slice) -> Q8_0 (optional Tile16 swiz)!
    auto load_fp8_to_q8 = [&](const std::string & base_name, bool allow_swiz, DeviceTensor & out,
                              int64_t r_off = 0, int64_t r_cnt = -1,
                              int64_t c_off = 0, int64_t c_cnt = -1) -> bool {
        const StMeta * mw = find_st(base_name + ".weight");
        const StMeta * ms = find_st(base_name + ".scale");
        if (!mw || !ms || mw->dtype != 4 || ms->dtype != 5 || mw->ndims != 2 || ms->ndims != 2) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: missing/invalid FP8 %s\n", base_name.c_str());
            return false;
        }
        const int64_t M_full = mw->s0, K_full = mw->s1;
        const int64_t M = (r_cnt > 0) ? r_cnt : (M_full - r_off);
        const int64_t K = (c_cnt > 0) ? c_cnt : (K_full - c_off);
        const int64_t sm_rows = ms->s0, sm_cols = ms->s1;
        const int64_t br = (M_full + sm_rows - 1) / sm_rows; // 32
        const int64_t bc = (K_full + sm_cols - 1) / sm_cols; // 32
        std::vector<uint8_t> wraw((size_t) M * (size_t) K_full);
        std::vector<uint8_t> sraw(ms->nbytes);
        if (!read_exact_st(*mw, wraw.data(), (size_t) r_off * (size_t) K_full, wraw.size())) return false;
        if (!read_exact_st(*ms, sraw.data(), 0, sraw.size())) return false;

        const float * fp8_lut = ds41_fp8_e4m3fn_lut();
        const float * e8_lut  = ds41_e8m0_lut();
        const size_t qrow_b = (size_t) (K / 32) * 34u;
        std::vector<uint8_t> qbuf((size_t) M * qrow_b);
        const int n_th = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency()));
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_th; ++ti) {
            const int64_t i0 = (M * ti) / n_th;
            const int64_t i1 = (M * (ti + 1)) / n_th;
            if (i0 >= i1) continue;
            ths.emplace_back([&, i0, i1]() {
                std::vector<float> rowf((size_t) K);
                for (int64_t r = i0; r < i1; ++r) {
                    const int64_t gr_row = r_off + r;
                    const int64_t sr_idx = gr_row / br;
                    const uint8_t * wr   = wraw.data() + (size_t) r * (size_t) K_full + (size_t) c_off;
                    const uint8_t * srow = sraw.data() + (size_t) sr_idx * (size_t) sm_cols;
                    for (int64_t c = 0; c < K; ++c) {
                        const float sc = e8_lut[srow[(c_off + c) / bc]];
                        rowf[(size_t) c] = fp8_lut[wr[c]] * sc;
                    }
                    ds41_quant_row_q8_0(rowf.data(), qbuf.data() + (size_t) r * qrow_b, K);
                }
            });
        }
        for (auto & t : ths) t.join();
        if (allow_swiz && (M % 16 == 0)) {
            std::vector<uint8_t> sbuf(qbuf.size());
            MemoryManager::preswizzle_tile16(qbuf.data(), sbuf.data(), TensorType::Q8_0, M, K);
            return upload_vram_tensor(sbuf.data(), sbuf.size(), TensorType::Q8_0, WeightLayout::AMD_TILE16_SWIZ, K, M, 1, out);
        }
        return upload_vram_tensor(qbuf.data(), qbuf.size(), TensorType::Q8_0, WeightLayout::GGUF_ROW_MAJOR, K, M, 1, out);
    };

    // 1. Load global trunk weights (embed.weight BF16, norm.weight F32, head.weight Q8_0 preswizzled!)
    if (!load_bf16("embed.weight", dr.tok_embd)) return false;
    if (!load_f32("norm.weight", dr.output_norm)) return false;
    if (enable_dspark_local) {
        // Load Q8_0 full LM head for exact target verification + Q4_0 draft-only LM head (halves DSpark draft bandwidth!).
        const StMeta * mh = find_st("head.weight");
        if (!mh || mh->dtype != 2 || mh->ndims != 2) return false;
        const int64_t hK = mh->s1, hM = mh->s0;
        std::vector<uint16_t> bbuf((size_t) hM * (size_t) hK);
        if (!read_exact_st(*mh, bbuf.data(), 0, bbuf.size() * 2)) return false;
        const size_t q8_rb = (size_t) (hK / 32) * 34u;
        const size_t q4_rb = (size_t) (hK / 32) * 18u;
        std::vector<uint8_t> q8buf((size_t) hM * q8_rb);
        std::vector<uint8_t> q4buf((size_t) hM * q4_rb);
        const int n_th_h = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency()));
        std::vector<std::thread> hths;
        for (int ti = 0; ti < n_th_h; ++ti) {
            const int64_t i0 = (hM * ti) / n_th_h;
            const int64_t i1 = (hM * (ti + 1)) / n_th_h;
            if (i0 >= i1) continue;
            hths.emplace_back([&, i0, i1]() {
                std::vector<float> rowf((size_t) hK);
                for (int64_t r = i0; r < i1; ++r) {
                    const uint16_t * src = bbuf.data() + (size_t) r * (size_t) hK;
                    for (int64_t c = 0; c < hK; ++c) rowf[(size_t) c] = ds41_bf16_to_f32(src[c]);
                    ds41_quant_row_q8_0(rowf.data(), q8buf.data() + (size_t) r * q8_rb, hK);
                    ds41_quant_row_q4_0(rowf.data(), q4buf.data() + (size_t) r * q4_rb, hK);
                }
            });
        }
        for (auto & t : hths) t.join();
        bbuf.clear(); bbuf.shrink_to_fit();
        if (sw && (hM % 16 == 0)) {
            std::vector<uint8_t> s8(q8buf.size());
            MemoryManager::preswizzle_tile16(q8buf.data(), s8.data(), TensorType::Q8_0, hM, hK);
            if (!upload_vram_tensor(s8.data(), s8.size(), TensorType::Q8_0, WeightLayout::AMD_TILE16_SWIZ, hK, hM, 1, dr.lm_head_full)) return false;
            std::vector<uint8_t> s4(q4buf.size());
            MemoryManager::preswizzle_tile16(q4buf.data(), s4.data(), TensorType::Q4_0, hM, hK);
            if (!upload_vram_tensor(s4.data(), s4.size(), TensorType::Q4_0, WeightLayout::AMD_TILE16_SWIZ, hK, hM, 1, ds41_->dspark.lm_head_draft)) return false;
        } else {
            if (!upload_vram_tensor(q8buf.data(), q8buf.size(), TensorType::Q8_0, WeightLayout::GGUF_ROW_MAJOR, hK, hM, 1, dr.lm_head_full)) return false;
            if (!upload_vram_tensor(q4buf.data(), q4buf.size(), TensorType::Q4_0, WeightLayout::GGUF_ROW_MAJOR, hK, hM, 1, ds41_->dspark.lm_head_draft)) return false;
        }
        dr.lm_head_shard = dr.lm_head_full;
        if (W > 1) {
            dr.lm_head_shard.ne[1] = dr.vocab_loc;
            const size_t row_b = row_nbytes(dr.lm_head_full.type, dr.lm_head_full.ne[0]);
            dr.lm_head_shard.ptr    = (uint8_t *) dr.lm_head_full.ptr + (size_t) dr.vocab_off * row_b;
            dr.lm_head_shard.nbytes = (size_t) dr.vocab_loc * row_b;
        }
    } else {
        if (!load_bf16_to_q8("head.weight", sw, dr.lm_head_shard, dr.vocab_off, dr.vocab_loc)) return false;
    }

    auto in_vec_u32 = [](const std::vector<uint32_t> & v, int x) {
        return std::find(v.begin(), v.end(), (uint32_t) x) != v.end();
    };

    // 2. Load all layers' trunk + 100% VRAM-resident preswizzled MXFP4 MoE experts!
    //    If Dual-USB4 TP=2 disk shards are uneven (e.g. 1056/1248), rebalance to exact 50/50 (1152/1152) in-memory over USB4!
    dr.layers.resize((size_t) n_layers);
    const size_t gu_exp_bytes = (size_t) d_ff_exp_loc * (size_t) (D / 32) * 17u;
    const size_t dn_exp_bytes = (size_t) D * (size_t) (d_ff_exp_loc / 32) * 17u;
    std::fprintf(stderr, "rocmfpx[ds41-strix]: rank %d/%d loading %d layers (MXFP4 d_ff_loc=%d/%d%s, %.2f GiB experts)...\n",
                 gr, W, n_layers, d_ff_exp_loc, exp_inter_full,
                 do_rebalance ? " [50/50 rebalanced]" : "",
                 (double) n_layers * (double) n_exp * (double) (2 * gu_exp_bytes + dn_exp_bytes) / (1024.0 * 1024.0 * 1024.0));

    const int n_th_exp = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency()));
    const size_t xfer_gu_eb  = (size_t) rebal_xfer_rows * (size_t) (D / 32) * 17u;
    const size_t xfer_dn_eb  = (size_t) D * (size_t) (rebal_xfer_rows / 32) * 17u;
    const size_t xfer_tot_b  = (size_t) n_exp * std::max(xfer_gu_eb, xfer_dn_eb);
    void * d_rebal_buf = nullptr;
    if (do_rebalance && xfer_tot_b > 0) {
        if (hipMalloc(&d_rebal_buf, xfer_tot_b) != hipSuccess) return false;
    }
    struct RebalBufGuard { void *& p; ~RebalBufGuard() { if (p) { (void) hipFree(p); p = nullptr; } } } rebal_guard{ d_rebal_buf };

    for (int il = 0; il < n_layers; ++il) {
        Ds41Layer & dl = dr.layers[(size_t) il];
        dl.layer_id       = il;
        dl.compress_ratio = ((size_t) il < cfg.compress_ratios.size()) ? (int) cfg.compress_ratios[(size_t) il] : 0;
        dl.is_kv_source   = in_vec_u32(cfg.kv_source_layers, il);
        dl.is_idx_source  = in_vec_u32(cfg.index_source_layers, il);
        dl.is_cand_source = (il == cfg.candidate_source_layer);
        dl.uses_cands     = (cfg.candidate_source_layer >= 0 && il > cfg.candidate_source_layer);
        for (size_t ei = 0; ei < cfg.ple_layers.size(); ++ei) {
            if (cfg.ple_layers[ei] == il) dl.engram_idx = (int) ei;
        }

        const std::string lp = "layers." + std::to_string(il) + ".";

        if (!load_f32(lp + "attn_norm.weight", dl.attn_norm)) return false;
        if (!load_f32(lp + "ffn_norm.weight",  dl.ffn_norm))  return false;
        if (!load_f32(lp + "hc_attn_fn",       dl.hc_attn_fn))    return false;
        if (!load_f32(lp + "hc_attn_scale",    dl.hc_attn_scale)) return false;
        if (!load_f32(lp + "hc_attn_base",     dl.hc_attn_base))  return false;
        if (!load_f32(lp + "hc_ffn_fn",        dl.hc_ffn_fn))     return false;
        if (!load_f32(lp + "hc_ffn_scale",     dl.hc_ffn_scale))  return false;
        if (!load_f32(lp + "hc_ffn_base",      dl.hc_ffn_base))   return false;

        if (dl.engram_idx >= 0) {
            if (!load_fp8_to_q8(lp + "engram.wkv", sw, dl.engram_kv)) return false;
            // Fuse engram_gate = q_weight * k_weight [4, 5120] F32!
            const StMeta * mq = find_st(lp + "engram.q_weight");
            const StMeta * mk = find_st(lp + "engram.k_weight");
            if (!mq || !mk || mq->nbytes != mk->nbytes) return false;
            const size_t nel = (size_t) hc * (size_t) D;
            std::vector<uint16_t> bq(nel), bk(nel);
            if (!read_exact_st(*mq, bq.data(), 0, nel * 2) || !read_exact_st(*mk, bk.data(), 0, nel * 2)) return false;
            std::vector<float> fg(nel);
            for (size_t i = 0; i < nel; ++i) fg[i] = ds41_bf16_to_f32(bq[i]) * ds41_bf16_to_f32(bk[i]);
            if (!upload_vram_tensor(fg.data(), nel * 4, TensorType::F32, WeightLayout::GGUF_ROW_MAJOR, D, hc, 1, dl.engram_gate)) return false;
        }

        if (!load_fp8_to_q8(lp + "attn.wq_a", sw, dl.w_q_a)) return false;
        if (!load_f32(lp + "attn.q_norm.weight", dl.q_a_norm)) return false;
        if (!load_fp8_to_q8(lp + "attn.wq_b", sw, dl.w_q_b, (int64_t) gr * dr.n_head_loc * head_dim, (int64_t) dr.n_head_loc * head_dim)) return false;
        if (!load_fp8_to_q8(lp + "attn.wkv", sw, dl.w_kv)) return false;
        if (!load_f32(lp + "attn.kv_norm.weight", dl.kv_a_norm)) return false;
        if (!load_f32(lp + "attn.attn_sink", dl.attn_sinks, (int64_t) gr * dr.n_head_loc, (int64_t) dr.n_head_loc)) return false;

        dl.w_o_a_groups.resize((size_t) dr.n_groups_loc);
        const int g_base = gr * dr.n_groups_loc;
        for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
            if (!load_fp8_to_q8(lp + "attn.wo_a", sw, dl.w_o_a_groups[(size_t) gl],
                                (int64_t) (g_base + gl) * o_rank, o_rank)) return false;
        }
        if (!load_fp8_to_q8(lp + "attn.wo_b", sw, dl.w_o_b, 0, -1,
                            (int64_t) g_base * o_rank, (int64_t) dr.n_groups_loc * o_rank)) return false;

        if (dl.is_kv_source) {
            if (!load_bf16(lp + "attn.compressor.wkv.weight", dl.comp_kv)) return false;
            if (dl.compress_ratio > 1) {
                if (!load_bf16(lp + "attn.compressor.wgate.weight", dl.comp_gate)) return false;
            }
            if (!load_f32(lp + "attn.compressor.norm.weight", dl.comp_norm)) return false;
            if (!load_bf16(lp + "attn.indexer.wk.weight", dl.idx_k)) return false;
            if (!load_f32(lp + "attn.indexer.k_norm.weight", dl.idx_k_norm)) return false;
        }
        if (dl.is_idx_source) {
            const int64_t idx_head_off = (dr.idx_head_loc >= idx_heads) ? 0 : (int64_t) gr * dr.idx_head_loc;
            if (!load_fp8_to_q8(lp + "attn.indexer.wq_b", sw, dl.idx_q_b,
                                idx_head_off * idx_dim, (int64_t) dr.idx_head_loc * idx_dim)) return false;
            if (!load_bf16(lp + "attn.indexer.weights_proj.weight", dl.idx_proj,
                           idx_head_off, (int64_t) dr.idx_head_loc)) return false;
        }

        if (!load_bf16(lp + "ffn.gate.weight", dl.w_router)) return false;
        if (!load_f32(lp + "ffn.gate.bias", dl.exp_probs_b)) return false;
        if (!load_fp8_to_q8(lp + "ffn.shared_experts.w1", sw, dl.w_gate_shexp, dr.shexp_ff_off, dr.shexp_ff_loc)) return false;
        if (!load_fp8_to_q8(lp + "ffn.shared_experts.w3", sw, dl.w_up_shexp,   dr.shexp_ff_off, dr.shexp_ff_loc)) return false;
        if (!load_fp8_to_q8(lp + "ffn.shared_experts.w2", sw, dl.w_down_shexp, 0, -1, dr.shexp_ff_off, dr.shexp_ff_loc)) return false;

        // Allocate contiguous 3D MXFP4 expert arrays in VRAM and repack all 384 experts in parallel!
        const WeightLayout elay = sw ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
        dl.exp_gate_type = TensorType::MXFP4;
        dl.exp_up_type   = TensorType::MXFP4;
        dl.exp_down_type = TensorType::MXFP4;
        dl.exp_is_swiz   = sw;
        uint8_t * d_ge = (uint8_t *) mem_.alloc_vram(dev, (size_t) n_exp * gu_exp_bytes);
        uint8_t * d_ue = (uint8_t *) mem_.alloc_vram(dev, (size_t) n_exp * gu_exp_bytes);
        uint8_t * d_de = (uint8_t *) mem_.alloc_vram(dev, (size_t) n_exp * dn_exp_bytes);
        if (!d_ge || !d_ue || !d_de) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: VRAM alloc failed for layer %d MXFP4 experts\n", il);
            return false;
        }
        auto init_exp_dt = [&](DeviceTensor & dt, void * p, size_t nb, int64_t ne0, int64_t ne1) {
            dt.ptr = p; dt.type = TensorType::MXFP4; dt.layout = elay; dt.tier = MemoryTier::VRAM;
            dt.device_id = dev; dt.ne[0] = ne0; dt.ne[1] = ne1; dt.ne[2] = n_exp; dt.ne[3] = 1;
            dt.nbytes = nb; dt.tensor_scale = 1.0f;
        };
        init_exp_dt(dl.strix_w_gate_exps, d_ge, (size_t) n_exp * gu_exp_bytes, D, d_ff_exp_loc);
        init_exp_dt(dl.strix_w_up_exps,   d_ue, (size_t) n_exp * gu_exp_bytes, D, d_ff_exp_loc);
        init_exp_dt(dl.strix_w_down_exps, d_de, (size_t) n_exp * dn_exp_bytes, d_ff_exp_loc, D);

        // Repack into host staging buffers for this layer (~3 GiB) in parallel across 16 threads,
        // rebalancing uneven TP=2 disk shards (e.g. 1056/1248 -> 1152/1152) over Dual-USB4 with zero disk writes!
        std::vector<uint8_t> h_ge((size_t) n_exp * gu_exp_bytes);
        std::vector<uint8_t> h_ue((size_t) n_exp * gu_exp_bytes);
        std::vector<uint8_t> h_de((size_t) n_exp * dn_exp_bytes);
        std::atomic<bool> exp_ok{ true };

        if (!do_rebalance) {
            std::vector<std::thread> eths;
            for (int ti = 0; ti < n_th_exp; ++ti) {
                const int e0 = (n_exp * ti) / n_th_exp;
                const int e1 = (n_exp * (ti + 1)) / n_th_exp;
                if (e0 >= e1) continue;
                eths.emplace_back([&, e0, e1]() {
                    std::vector<uint8_t> raw_w(std::max((size_t) d_ff_exp_loc * (size_t) (D / 2), (size_t) D * (size_t) (d_ff_exp_loc / 2)));
                    std::vector<uint8_t> raw_s(std::max((size_t) d_ff_exp_loc * (size_t) (D / 32), (size_t) D * (size_t) (d_ff_exp_loc / 32)));
                    std::vector<uint8_t> tmp_ggml(std::max(gu_exp_bytes, dn_exp_bytes));
                    for (int e = e0; e < e1 && exp_ok.load(std::memory_order_relaxed); ++e) {
                        const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
                        auto load_one = [&](const std::string & wn, int64_t M, int64_t K, uint8_t * dst_slot) -> bool {
                            const StMeta * mw = find_st(ep + wn + ".weight");
                            const StMeta * ms = find_st(ep + wn + ".scale");
                            if (!mw || !ms || mw->s0 != M || mw->s1 != K / 2) return false;
                            if (!read_exact_st(*mw, raw_w.data(), 0, mw->nbytes)) return false;
                            if (!read_exact_st(*ms, raw_s.data(), 0, ms->nbytes)) return false;
                            if (sw) {
                                ds41_repack_hf_mxfp4_to_ggml(raw_w.data(), raw_s.data(), tmp_ggml.data(), M, K);
                                MemoryManager::preswizzle_tile16(tmp_ggml.data(), dst_slot, TensorType::MXFP4, M, K);
                            } else {
                                ds41_repack_hf_mxfp4_to_ggml(raw_w.data(), raw_s.data(), dst_slot, M, K);
                            }
                            return true;
                        };
                        if (!load_one("w1", d_ff_exp_loc, D, h_ge.data() + (size_t) e * gu_exp_bytes) ||
                            !load_one("w3", d_ff_exp_loc, D, h_ue.data() + (size_t) e * gu_exp_bytes) ||
                            !load_one("w2", D, d_ff_exp_loc, h_de.data() + (size_t) e * dn_exp_bytes)) {
                            exp_ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
            }
            for (auto & t : eths) t.join();
        } else if (gr == rebal_sender) {
            // Sender rank (d_ff_disk = 1248 -> keeps 0..1151, streams tail 96 rows/cols to peer!)
            const size_t disk_gu_eb = (size_t) d_ff_disk * (size_t) (D / 32) * 17u;
            const size_t disk_dn_eb = (size_t) D * (size_t) (d_ff_disk / 32) * 17u;
            const size_t keep_dn_rb = (size_t) (d_ff_exp_loc / 32) * 17u;
            const size_t xfer_dn_rb = (size_t) (rebal_xfer_rows / 32) * 17u;
            const size_t disk_dn_rb = (size_t) (d_ff_disk / 32) * 17u;
            std::vector<uint8_t> h_x_w1((size_t) n_exp * xfer_gu_eb);
            std::vector<uint8_t> h_x_w3((size_t) n_exp * xfer_gu_eb);
            std::vector<uint8_t> h_x_w2((size_t) n_exp * xfer_dn_eb);
            std::vector<std::thread> eths;
            for (int ti = 0; ti < n_th_exp; ++ti) {
                const int e0 = (n_exp * ti) / n_th_exp;
                const int e1 = (n_exp * (ti + 1)) / n_th_exp;
                if (e0 >= e1) continue;
                eths.emplace_back([&, e0, e1]() {
                    std::vector<uint8_t> raw_w(std::max((size_t) d_ff_disk * (size_t) (D / 2), (size_t) D * (size_t) (d_ff_disk / 2)));
                    std::vector<uint8_t> raw_s(std::max((size_t) d_ff_disk * (size_t) (D / 32), (size_t) D * (size_t) (d_ff_disk / 32)));
                    std::vector<uint8_t> gg_full(std::max(disk_gu_eb, disk_dn_eb));
                    std::vector<uint8_t> gg_keep(dn_exp_bytes);
                    for (int e = e0; e < e1 && exp_ok.load(std::memory_order_relaxed); ++e) {
                        const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
                        auto do_gu = [&](const std::string & wn, uint8_t * dst_keep, uint8_t * dst_tx) -> bool {
                            const StMeta * mw = find_st(ep + wn + ".weight");
                            const StMeta * ms = find_st(ep + wn + ".scale");
                            if (!mw || !ms || mw->s0 != d_ff_disk || mw->s1 != D / 2) return false;
                            if (!read_exact_st(*mw, raw_w.data(), 0, mw->nbytes) || !read_exact_st(*ms, raw_s.data(), 0, ms->nbytes)) return false;
                            ds41_repack_hf_mxfp4_to_ggml(raw_w.data(), raw_s.data(), gg_full.data(), d_ff_disk, D);
                            if (sw) MemoryManager::preswizzle_tile16(gg_full.data(), dst_keep, TensorType::MXFP4, d_ff_exp_loc, D);
                            else    std::memcpy(dst_keep, gg_full.data(), gu_exp_bytes);
                            std::memcpy(dst_tx, gg_full.data() + gu_exp_bytes, xfer_gu_eb);
                            return true;
                        };
                        auto do_dn = [&](uint8_t * dst_keep, uint8_t * dst_tx) -> bool {
                            const StMeta * mw = find_st(ep + "w2.weight");
                            const StMeta * ms = find_st(ep + "w2.scale");
                            if (!mw || !ms || mw->s0 != D || mw->s1 != d_ff_disk / 2) return false;
                            if (!read_exact_st(*mw, raw_w.data(), 0, mw->nbytes) || !read_exact_st(*ms, raw_s.data(), 0, ms->nbytes)) return false;
                            ds41_repack_hf_mxfp4_to_ggml(raw_w.data(), raw_s.data(), gg_full.data(), D, d_ff_disk);
                            for (int r = 0; r < D; ++r) {
                                const uint8_t * sr = gg_full.data() + (size_t) r * disk_dn_rb;
                                std::memcpy(gg_keep.data() + (size_t) r * keep_dn_rb, sr, keep_dn_rb);
                                std::memcpy(dst_tx         + (size_t) r * xfer_dn_rb, sr + keep_dn_rb, xfer_dn_rb);
                            }
                            if (sw) MemoryManager::preswizzle_tile16(gg_keep.data(), dst_keep, TensorType::MXFP4, D, d_ff_exp_loc);
                            else    std::memcpy(dst_keep, gg_keep.data(), dn_exp_bytes);
                            return true;
                        };
                        if (!do_gu("w1", h_ge.data() + (size_t) e * gu_exp_bytes, h_x_w1.data() + (size_t) e * xfer_gu_eb) ||
                            !do_gu("w3", h_ue.data() + (size_t) e * gu_exp_bytes, h_x_w3.data() + (size_t) e * xfer_gu_eb) ||
                            !do_dn(      h_de.data() + (size_t) e * dn_exp_bytes, h_x_w2.data() + (size_t) e * xfer_dn_eb)) {
                            exp_ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
            }
            for (auto & t : eths) t.join();
            if (!exp_ok.load()) return false;
            auto tx_buf = [&](const std::vector<uint8_t> & hb) -> bool {
                if (hipMemcpy(d_rebal_buf, hb.data(), hb.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
                if (!comm_.send_p2p(rebal_sender, d_rebal_buf, 1 - rebal_sender, nullptr, hb.size(), st)) return false;
                (void) hipStreamSynchronize(st);
                return true;
            };
            if (!tx_buf(h_x_w1) || !tx_buf(h_x_w3) || !tx_buf(h_x_w2)) return false;
        } else {
            // Receiver rank (d_ff_disk = 1056 -> reads local 1056 rows in parallel, receives 96 rows from peer -> 1152!)
            const size_t disk_gu_eb = (size_t) d_ff_disk * (size_t) (D / 32) * 17u;
            const size_t disk_dn_eb = (size_t) D * (size_t) (d_ff_disk / 32) * 17u;
            const size_t disk_dn_rb = (size_t) (d_ff_disk / 32) * 17u;
            const size_t xfer_dn_rb = (size_t) (rebal_xfer_rows / 32) * 17u;
            const size_t full_dn_rb = (size_t) (d_ff_exp_loc / 32) * 17u;
            std::vector<uint8_t> h_loc_w1((size_t) n_exp * disk_gu_eb);
            std::vector<uint8_t> h_loc_w3((size_t) n_exp * disk_gu_eb);
            std::vector<uint8_t> h_loc_w2((size_t) n_exp * disk_dn_eb);
            {
                std::vector<std::thread> eths;
                for (int ti = 0; ti < n_th_exp; ++ti) {
                    const int e0 = (n_exp * ti) / n_th_exp;
                    const int e1 = (n_exp * (ti + 1)) / n_th_exp;
                    if (e0 >= e1) continue;
                    eths.emplace_back([&, e0, e1]() {
                        std::vector<uint8_t> raw_w(std::max((size_t) d_ff_disk * (size_t) (D / 2), (size_t) D * (size_t) (d_ff_disk / 2)));
                        std::vector<uint8_t> raw_s(std::max((size_t) d_ff_disk * (size_t) (D / 32), (size_t) D * (size_t) (d_ff_disk / 32)));
                        for (int e = e0; e < e1 && exp_ok.load(std::memory_order_relaxed); ++e) {
                            const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
                            auto rd = [&](const std::string & wn, int64_t M, int64_t K, uint8_t * dst) -> bool {
                                const StMeta * mw = find_st(ep + wn + ".weight");
                                const StMeta * ms = find_st(ep + wn + ".scale");
                                if (!mw || !ms || mw->s0 != M || mw->s1 != K / 2) return false;
                                if (!read_exact_st(*mw, raw_w.data(), 0, mw->nbytes) || !read_exact_st(*ms, raw_s.data(), 0, ms->nbytes)) return false;
                                ds41_repack_hf_mxfp4_to_ggml(raw_w.data(), raw_s.data(), dst, M, K);
                                return true;
                            };
                            if (!rd("w1", d_ff_disk, D, h_loc_w1.data() + (size_t) e * disk_gu_eb) ||
                                !rd("w3", d_ff_disk, D, h_loc_w3.data() + (size_t) e * disk_gu_eb) ||
                                !rd("w2", D, d_ff_disk, h_loc_w2.data() + (size_t) e * disk_dn_eb)) {
                                exp_ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                        }
                    });
                }
                for (auto & t : eths) t.join();
            }
            if (!exp_ok.load()) return false;
            std::vector<uint8_t> h_x_w1((size_t) n_exp * xfer_gu_eb);
            std::vector<uint8_t> h_x_w3((size_t) n_exp * xfer_gu_eb);
            std::vector<uint8_t> h_x_w2((size_t) n_exp * xfer_dn_eb);
            auto rx_buf = [&](std::vector<uint8_t> & hb) -> bool {
                if (!comm_.send_p2p(rebal_sender, nullptr, gr, d_rebal_buf, hb.size(), st)) return false;
                (void) hipStreamSynchronize(st);
                if (hipMemcpy(hb.data(), d_rebal_buf, hb.size(), hipMemcpyDeviceToHost) != hipSuccess) return false;
                return true;
            };
            if (!rx_buf(h_x_w1) || !rx_buf(h_x_w3) || !rx_buf(h_x_w2)) return false;
            std::vector<std::thread> sths;
            for (int ti = 0; ti < n_th_exp; ++ti) {
                const int e0 = (n_exp * ti) / n_th_exp;
                const int e1 = (n_exp * (ti + 1)) / n_th_exp;
                if (e0 >= e1) continue;
                sths.emplace_back([&, e0, e1]() {
                    std::vector<uint8_t> gg_m(std::max(gu_exp_bytes, dn_exp_bytes));
                    for (int e = e0; e < e1; ++e) {
                        std::memcpy(gg_m.data(), h_loc_w1.data() + (size_t) e * disk_gu_eb, disk_gu_eb);
                        std::memcpy(gg_m.data() + disk_gu_eb, h_x_w1.data() + (size_t) e * xfer_gu_eb, xfer_gu_eb);
                        if (sw) MemoryManager::preswizzle_tile16(gg_m.data(), h_ge.data() + (size_t) e * gu_exp_bytes, TensorType::MXFP4, d_ff_exp_loc, D);
                        else    std::memcpy(h_ge.data() + (size_t) e * gu_exp_bytes, gg_m.data(), gu_exp_bytes);

                        std::memcpy(gg_m.data(), h_loc_w3.data() + (size_t) e * disk_gu_eb, disk_gu_eb);
                        std::memcpy(gg_m.data() + disk_gu_eb, h_x_w3.data() + (size_t) e * xfer_gu_eb, xfer_gu_eb);
                        if (sw) MemoryManager::preswizzle_tile16(gg_m.data(), h_ue.data() + (size_t) e * gu_exp_bytes, TensorType::MXFP4, d_ff_exp_loc, D);
                        else    std::memcpy(h_ue.data() + (size_t) e * gu_exp_bytes, gg_m.data(), gu_exp_bytes);

                        const uint8_t * ld = h_loc_w2.data() + (size_t) e * disk_dn_eb;
                        const uint8_t * xd = h_x_w2.data()   + (size_t) e * xfer_dn_eb;
                        for (int r = 0; r < D; ++r) {
                            uint8_t * dr_p = gg_m.data() + (size_t) r * full_dn_rb;
                            std::memcpy(dr_p,              ld + (size_t) r * disk_dn_rb, disk_dn_rb);
                            std::memcpy(dr_p + disk_dn_rb, xd + (size_t) r * xfer_dn_rb, xfer_dn_rb);
                        }
                        if (sw) MemoryManager::preswizzle_tile16(gg_m.data(), h_de.data() + (size_t) e * dn_exp_bytes, TensorType::MXFP4, D, d_ff_exp_loc);
                        else    std::memcpy(h_de.data() + (size_t) e * dn_exp_bytes, gg_m.data(), dn_exp_bytes);
                    }
                });
            }
            for (auto & t : sths) t.join();
        }
        if (!exp_ok.load()) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: failed repacking MXFP4 experts on layer %d\n", il);
            return false;
        }
        if (hipMemcpy(d_ge, h_ge.data(), h_ge.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_ue, h_ue.data(), h_ue.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_de, h_de.data(), h_de.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }

        // Release OS page cache after each layer so UMA never double-caches 140+ GiB!
#if defined(__linux__)
        for (int fd : shard_fds) {
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif

        // Allocate KV caches & verify rollback buffers
        dl.window_ring_f16 = (uint16_t *) mem_.alloc_vram(dev, (size_t) win_size * head_dim * sizeof(uint16_t));
        (void) hipMemset(dl.window_ring_f16, 0, (size_t) win_size * head_dim * sizeof(uint16_t));
        dl.verify_kv_buf   = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
        if (dl.is_kv_source) {
            const size_t ccap = (size_t) ((opts_.max_seq_len + 64) / std::max(1, dl.compress_ratio) + 4);
            dl.compress_kv_f16 = (uint16_t *) mem_.alloc_vram(dev, ccap * head_dim * sizeof(uint16_t));
            dl.index_k_f16     = (uint16_t *) mem_.alloc_vram(dev, ccap * idx_dim  * sizeof(uint16_t));
            if (dl.compress_ratio > 1) {
                dl.comp_kv_state    = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                dl.comp_score_state = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                dl.snap_comp_kv     = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                dl.snap_comp_sc     = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                dl.verify_comp_kv_s = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
                dl.verify_comp_sc_s = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
                (void) hipMemset(dl.comp_kv_state, 0, head_dim * sizeof(float));
                (void) hipMemset(dl.comp_score_state, 0, head_dim * sizeof(float));
            }
        }
        if ((il + 1) % 8 == 0 || il + 1 == n_layers) {
            std::fprintf(stderr, "rocmfpx[ds41-strix]: rank %d loaded %d/%d layers (%.1f s)\n",
                         gr, il + 1, n_layers, (ds41_now_ms() - t0) / 1000.0);
        }
    }

    // Upload per-layer verify KV & window ring pointers
    {
        std::vector<const float *> h_vkv((size_t) n_layers);
        std::vector<uint16_t *>    h_wrg((size_t) n_layers);
        for (int il = 0; il < n_layers; ++il) {
            h_vkv[(size_t) il] = dr.layers[(size_t) il].verify_kv_buf;
            h_wrg[(size_t) il] = dr.layers[(size_t) il].window_ring_f16;
        }
        dr.d_verify_kv_ptrs = (const float **) mem_.alloc_vram(dev, (size_t) n_layers * sizeof(const float *));
        dr.d_win_ring_ptrs  = (uint16_t **)    mem_.alloc_vram(dev, (size_t) n_layers * sizeof(uint16_t *));
        (void) hipMemcpy(dr.d_verify_kv_ptrs, h_vkv.data(), (size_t) n_layers * sizeof(const float *), hipMemcpyHostToDevice);
        (void) hipMemcpy(dr.d_win_ring_ptrs,  h_wrg.data(), (size_t) n_layers * sizeof(uint16_t *),    hipMemcpyHostToDevice);
    }

    // Allocate activation scratch buffers (exact same aliasing layout as load_deepseek41)
    const size_t q_row_elems      = std::max<size_t>((size_t) dr.n_head_loc * head_dim, (size_t) (2 * D + 2 * exp_inter_full));
    const size_t attn_o_row_elems = std::max<size_t>((size_t) dr.n_head_loc * head_dim, (size_t) (2 * dr.shexp_ff_loc));
    const int    eng_sub_T        = (max_T >= 2048) ? 1024 : std::min(max_T, 256);
    const int    idx_sub_T        = std::min(max_T, 256);
    const int    cand_blk         = std::max(1, (int) cfg.candidate_block_size);
    const size_t max_cand_blocks  = (size_t) ((opts_.max_seq_len + 64 + cand_blk - 1) / cand_blk);

    dr.d_h_hc       = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * D * sizeof(float));
    dr.d_pre_mix    = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
    dr.d_pre_next   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
    dr.d_post_mix   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
    dr.d_comb_mix   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * hc * sizeof(float));
    dr.d_norm       = (float *) mem_.alloc_vram(dev, (size_t) max_T * D * sizeof(float));
    dr.d_embd       = dr.d_norm;
    dr.d_qr         = (float *) mem_.alloc_vram(dev, (size_t) max_T * q_lora * sizeof(float));
    dr.q_buf_bytes      = (size_t) max_T * q_row_elems * sizeof(float);
    dr.attn_o_buf_bytes = (size_t) max_T * attn_o_row_elems * sizeof(float);
    dr.d_q          = (float *) mem_.alloc_vram(dev, dr.q_buf_bytes);
    dr.d_kv         = (float *) mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
    dr.d_attn_o     = (float *) mem_.alloc_vram(dev, dr.attn_o_buf_bytes);
    dr.d_oa_tmp     = dr.d_q;
    dr.d_oa_out_tmp = dr.d_attn_o;
    dr.d_o_a        = dr.d_q;
    dr.d_sub_out    = (float *) mem_.alloc_vram(dev, (size_t) max_T * D * sizeof(float));
    dr.d_shexp_g    = dr.d_attn_o;
    dr.d_shexp_u    = dr.d_attn_o + (size_t) max_T * dr.shexp_ff_loc;
    dr.d_router_log = (float *) mem_.alloc_vram(dev, (size_t) max_T * n_exp * sizeof(float));
    dr.d_eng_raw    = (uint8_t *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 24u * 176u);
    if (max_T >= 2048) {
        dr.d_eng_in = dr.d_q;
        dr.d_eng_kv = dr.d_attn_o;
    } else {
        dr.d_eng_in = (float *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 6144 * sizeof(float));
        dr.d_eng_kv = (float *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 25600 * sizeof(float));
    }
    dr.d_comp_kv    = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
    dr.d_comp_gate  = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
    dr.d_comp_lat   = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
    dr.d_idx_k_tmp  = (float *)   mem_.alloc_vram(dev, (size_t) max_T * idx_dim  * sizeof(float));
    dr.d_idx_q      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * dr.idx_head_loc * idx_dim * sizeof(float));
    dr.d_idx_w      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * dr.idx_head_loc * sizeof(float));
    dr.d_idx_scores = (float *)   mem_.alloc_vram(dev, (size_t) idx_sub_T * (size_t) (opts_.max_seq_len + 64) * sizeof(float));
    dr.d_cand_mask  = (uint8_t *) mem_.alloc_vram(dev, (size_t) max_T * max_cand_blocks);
    dr.d_topk_idxs  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * 512 * sizeof(int32_t));
    dr.h_topk_ids     = (int32_t *) mem_.alloc_pinned((size_t) max_T * top_k * sizeof(int32_t));
    dr.h_topk_weights = (float *)   mem_.alloc_pinned((size_t) max_T * top_k * sizeof(float));
    dr.d_pf_x        = dr.d_q;
    dr.d_pf_g        = dr.d_pf_x + (size_t) max_T * D;
    dr.d_pf_u        = dr.d_pf_g + (size_t) max_T * exp_inter_full;
    dr.d_pf_out      = dr.d_pf_u + (size_t) max_T * exp_inter_full;
    dr.d_pf_tids     = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(int32_t));
    dr.d_pf_wts      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(float));
    dr.h_pf_tids     = (int32_t *) mem_.alloc_pinned((size_t) max_T * top_k * sizeof(int32_t));
    dr.h_pf_wts      = (float *)   mem_.alloc_pinned((size_t) max_T * top_k * sizeof(float));
    dr.d_pf_topk_ids = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(int32_t));
    dr.d_pf_topk_wts = (float *)   mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(float));
    dr.d_logits_loc  = rs.d_logits;
    dr.d_am_id       = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * sizeof(int32_t));
    dr.d_am_val      = (float *)   mem_.alloc_vram(dev, (size_t) max_V * sizeof(float));
    dr.h_am_id       = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
    dr.h_am_val      = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
    (void) hipEventCreateWithFlags(&dr.ev_router, hipEventDisableTiming);

    // 3. Setup Sharded Row264 SSD-Backed Engram (engram-L1.bin + engram-L14.bin, 12 heads/rank + USB4 AllGather!)
    if (!cfg.ple_layers.empty() && !cfg.engram_token_map.empty() && !cfg.ple_multipliers.empty()) {
        std::ifstream emf(base_dir + "/engram_manifest.json");
        if (emf) {
            std::string raw((std::istreambuf_iterator<char>(emf)), std::istreambuf_iterator<char>());
            Json emj;
            JsonParser ejp(raw);
            if (ejp.parse(emj) && emj.is_obj() && emj.str_or("encoding") == "e4m3_e8m0_32_row264") {
                const Json * lobj = emj.get("layers");
                bool all_ok = (lobj && lobj->is_obj());
                int n_opened = 0;
                const size_t cache_mb = std::min<size_t>(opts_.mem.ssd_cache_mb > 0 ? opts_.mem.ssd_cache_mb : 2048, 4096);
                for (size_t li = 0; all_ok && li < cfg.ple_layers.size() && li < 2; ++li) {
                    if (cfg.ple_layers[li] >= n_layers) continue;
                    const Json * le = lobj->get(std::to_string(cfg.ple_layers[li]));
                    const Json * heads = le ? le->get("heads") : nullptr;
                    if (!heads || !heads->is_arr() || heads->arr.empty()) { all_ok = false; break; }
                    const std::string ep = heads->arr[0].str_or("path");
                    const uint64_t base_off  = (uint64_t) heads->arr[0].int_or("offset", 0);
                    const uint64_t first_row = (uint64_t) heads->arr[0].int_or("first_row", 0);
                    const int h_start        = (int) heads->arr[0].int_or("head", 0);
                    const int h_cnt          = (int) heads->arr.size();
                    const int efd = fpx::open_read(ep.c_str());
                    if (efd < 0) {
                        std::fprintf(stderr, "rocmfpx[ds41-strix]: Engram file not found (%s) — running without Engram\n", ep.c_str());
                        all_ok = false;
                        break;
                    }
                    ds41_->strix_engram_fds[li]        = efd;
                    ds41_->strix_engram_head_start[li] = h_start;
                    ds41_->strix_engram_n_heads[li]    = h_cnt;
                    ds41_->strix_engram_first_row[li]  = first_row;
                    ds41_->strix_engram_cache[li] = std::make_unique<SsdRowCache>();
                    if (!ds41_->strix_engram_cache[li]->init(efd, base_off, 264u, (cache_mb / 2) * 1024ull * 1024ull)) {
                        all_ok = false;
                        break;
                    }
                    ++n_opened;
                }
                if (all_ok && n_opened > 0) {
                    ds41_->has_engram           = true;
                    ds41_->strix_engram_sharded = (W > 1);
                    ds41_->engram_pad_compressed =
                        (cfg.engram_pad_token_id >= 0 && (size_t) cfg.engram_pad_token_id < cfg.engram_token_map.size())
                            ? cfg.engram_token_map[(size_t) cfg.engram_pad_token_id]
                            : 0;
                    const size_t local_cols = (size_t) ds41_->strix_engram_n_heads[0] * 256u;
                    ds41_->h_engram_pinned[0] = (float *) mem_.alloc_pinned((size_t) max_T * local_cols * sizeof(float));
                    ds41_->h_engram_pinned[1] = (float *) mem_.alloc_pinned((size_t) max_T * local_cols * sizeof(float));
                    std::fprintf(stderr, "rocmfpx[ds41-strix]: Engram row264 SSD cache ready (rank %d, heads=%d..%d, %zu MiB)\n",
                                 gr, ds41_->strix_engram_head_start[0],
                                 ds41_->strix_engram_head_start[0] + ds41_->strix_engram_n_heads[0] - 1, cache_mb);
                } else {
                    for (int i = 0; i < 2; ++i) {
                        ds41_->strix_engram_cache[i].reset();
                        if (ds41_->strix_engram_fds[i] >= 0) { fpx::close_file(ds41_->strix_engram_fds[i]); ds41_->strix_engram_fds[i] = -1; }
                    }
                }
            }
        }
    }

    // 4. Optional Built-In DSpark (mtp.0..2) on Rank 0: gathers Rank 1's disk MXFP4 halves over Dual-USB4 (~0.7s)!
    if (want_dspark) {
        const int ds_n_layers = 3;
        const int ds_n_exp    = 128;
        const int r0_rows     = (W == 2) ? ((gr == 0) ? d_ff_disk : (exp_inter_full - d_ff_disk)) : d_ff_disk;
        const int r1_rows     = exp_inter_full - r0_rows;
        const size_t r1_gu_b  = (size_t) ds_n_exp * (size_t) r1_rows * (size_t) (D / 32) * 17u;
        const size_t r1_dn_b  = (size_t) ds_n_exp * (size_t) D * (size_t) (r1_rows / 32) * 17u;

        if (gr == 1 && W == 2) {
            // Rank 1 repacks its [1248]-row DSpark MXFP4 halves and streams them to Rank 0 over Dual-USB4!
            std::vector<uint8_t> h_tx(std::max(r1_gu_b, r1_dn_b));
            void * d_tx = nullptr;
            if (hipMalloc(&d_tx, h_tx.size()) != hipSuccess) return false;
            for (int l = 0; l < ds_n_layers; ++l) {
                const std::string mp = "mtp." + std::to_string(l) + ".ffn.experts.";
                auto send_kind = [&](const std::string & wn, int64_t M, int64_t K, size_t tot_b) -> bool {
                    const size_t eb = (size_t) M * (size_t) (K / 32) * 17u;
                    std::atomic<bool> ok{ true };
                    std::vector<std::thread> ths;
                    for (int ti = 0; ti < n_th_exp; ++ti) {
                        const int e0 = (ds_n_exp * ti) / n_th_exp;
                        const int e1 = (ds_n_exp * (ti + 1)) / n_th_exp;
                        if (e0 >= e1) continue;
                        ths.emplace_back([&, e0, e1]() {
                            std::vector<uint8_t> rw((size_t) M * (size_t) (K / 2)), rs_b((size_t) M * (size_t) (K / 32));
                            for (int e = e0; e < e1 && ok.load(); ++e) {
                                const StMeta * mw = find_st(mp + std::to_string(e) + "." + wn + ".weight");
                                const StMeta * ms = find_st(mp + std::to_string(e) + "." + wn + ".scale");
                                if (!mw || !ms || !read_exact_st(*mw, rw.data(), 0, mw->nbytes) ||
                                    !read_exact_st(*ms, rs_b.data(), 0, ms->nbytes)) { ok.store(false); break; }
                                ds41_repack_hf_mxfp4_to_ggml(rw.data(), rs_b.data(), h_tx.data() + (size_t) e * eb, M, K);
                            }
                        });
                    }
                    for (auto & t : ths) t.join();
                    if (!ok.load()) return false;
                    if (hipMemcpy(d_tx, h_tx.data(), tot_b, hipMemcpyHostToDevice) != hipSuccess) return false;
                    if (!comm_.send_p2p(1, d_tx, 0, nullptr, tot_b, st)) return false;
                    (void) hipStreamSynchronize(st);
                    return true;
                };
                if (!send_kind("w1", r1_rows, D, r1_gu_b) ||
                    !send_kind("w3", r1_rows, D, r1_gu_b) ||
                    !send_kind("w2", D, r1_rows, r1_dn_b)) {
                    (void) hipFree(d_tx);
                    return false;
                }
            }
            (void) hipFree(d_tx);
        } else if (enable_dspark_local) {
            auto & ds = ds41_->dspark;
            ds.enabled       = true;
            ds.owner_rank    = 0;
            ds.n_layers      = ds_n_layers;
            ds.block_size    = (int) (cfg.dspark_block_size > 0 ? cfg.dspark_block_size : 5);
            ds.noise_tok_id  = (cfg.dspark_noise_token_id >= 0) ? cfg.dspark_noise_token_id : 128799;
            ds.n_expert      = ds_n_exp;
            ds.n_expert_used = 3;
            ds.window_size   = win_size;
            ds.target_layers = !cfg.dspark_target_layers.empty() ? cfg.dspark_target_layers : std::vector<int>{ 37, 38, 39 };
            // Strix UMA has 100% VRAM-resident MoE (0 L2/SSD misses on T=6 verify), so lower conf threshold (0.08)
            // avoids costly short-verify T=2..3 stalls while keeping R9700's 0.25 default completely untouched!
            ds.conf_threshold = 0.08f;
            if (const char * ec = std::getenv("ROCMFPX_DSPARK_CONF")) ds.conf_threshold = (float) std::atof(ec);

            if (!load_fp8_to_q8("mtp.0.main_proj", sw, ds.fc)) return false;
            if (!load_f32("mtp.0.main_norm.weight", ds.enc_out_norm)) return false;
            if (!load_f32("mtp.2.norm.weight", ds.out_norm)) return false;
            if (!load_bf16("mtp.2.markov_head.embed.weight", ds.markov_w1)) return false;
            if (!load_bf16("mtp.2.markov_head.head.weight",  ds.markov_w2)) return false;
            if (!load_f32("mtp.2.confidence_head.proj.weight", ds.conf_proj)) return false;

            const WeightLayout elay = sw ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
            const size_t full_gu_eb = (size_t) exp_inter_full * (size_t) (D / 32) * 17u;
            const size_t full_dn_eb = (size_t) D * (size_t) (exp_inter_full / 32) * 17u;
            std::vector<uint8_t> h_rx(W == 2 ? std::max(r1_gu_b, r1_dn_b) : 1u);
            void * d_rx = nullptr;
            if (W == 2 && hipMalloc(&d_rx, h_rx.size()) != hipSuccess) return false;

            ds.layers.resize((size_t) ds_n_layers);
            for (int l = 0; l < ds_n_layers; ++l) {
                auto & dl = ds.layers[(size_t) l];
                const std::string mp = "mtp." + std::to_string(l) + ".";
                if (!load_f32(mp + "attn_norm.weight", dl.attn_norm)) return false;
                if (!load_f32(mp + "ffn_norm.weight",  dl.ffn_norm))  return false;
                if (!load_f32(mp + "hc_attn_fn",       dl.hc_attn_fn))    return false;
                if (!load_f32(mp + "hc_attn_scale",    dl.hc_attn_scale)) return false;
                if (!load_f32(mp + "hc_attn_base",     dl.hc_attn_base))  return false;
                if (!load_f32(mp + "hc_ffn_fn",        dl.hc_ffn_fn))     return false;
                if (!load_f32(mp + "hc_ffn_scale",     dl.hc_ffn_scale))  return false;
                if (!load_f32(mp + "hc_ffn_base",      dl.hc_ffn_base))   return false;
                if (!load_fp8_to_q8(mp + "attn.wq_a", sw, dl.w_q_a)) return false;
                if (!load_f32(mp + "attn.q_norm.weight", dl.q_a_norm)) return false;
                if (!load_fp8_to_q8(mp + "attn.wq_b", sw, dl.w_q_b)) return false;
                if (!load_fp8_to_q8(mp + "attn.wkv", sw, dl.w_kv)) return false;
                if (!load_f32(mp + "attn.kv_norm.weight", dl.kv_a_norm)) return false;
                if (!load_f32(mp + "attn.attn_sink", dl.attn_sinks)) return false;
                dl.w_o_a_groups.resize((size_t) o_groups);
                for (int g = 0; g < o_groups; ++g) {
                    if (!load_fp8_to_q8(mp + "attn.wo_a", sw, dl.w_o_a_groups[(size_t) g], (int64_t) g * o_rank, o_rank)) return false;
                }
                if (!load_fp8_to_q8(mp + "attn.wo_b", sw, dl.w_o_b)) return false;
                if (!load_bf16(mp + "ffn.gate.weight", dl.w_router)) return false;
                if (!load_f32(mp + "ffn.gate.bias", dl.exp_probs_b)) return false;
                if (!load_fp8_to_q8(mp + "ffn.shared_experts.w1", sw, dl.w_gate_shexp)) return false;
                if (!load_fp8_to_q8(mp + "ffn.shared_experts.w3", sw, dl.w_up_shexp)) return false;
                if (!load_fp8_to_q8(mp + "ffn.shared_experts.w2", sw, dl.w_down_shexp)) return false;

                auto gather_dspark_exps = [&](const std::string & wn, bool is_down, DeviceTensor & out_t) -> bool {
                    const size_t full_eb = is_down ? full_dn_eb : full_gu_eb;
                    const size_t r1_b    = is_down ? r1_dn_b : r1_gu_b;
                    if (W == 2) {
                        if (!comm_.send_p2p(1, nullptr, 0, d_rx, r1_b, st)) return false;
                        (void) hipMemcpyAsync(h_rx.data(), d_rx, r1_b, hipMemcpyDeviceToHost, st);
                        (void) hipStreamSynchronize(st);
                    }
                    std::vector<uint8_t> h_full((size_t) ds_n_exp * full_eb);
                    std::atomic<bool> ok{ true };
                    std::vector<std::thread> ths;
                    for (int ti = 0; ti < n_th_exp; ++ti) {
                        const int e0 = (ds_n_exp * ti) / n_th_exp;
                        const int e1 = (ds_n_exp * (ti + 1)) / n_th_exp;
                        if (e0 >= e1) continue;
                        ths.emplace_back([&, e0, e1]() {
                            const int64_t M0 = is_down ? D : r0_rows;
                            const int64_t K0 = is_down ? r0_rows : D;
                            const size_t  eb0 = (size_t) M0 * (size_t) (K0 / 32) * 17u;
                            const size_t  eb1 = is_down ? ((size_t) D * (size_t) (r1_rows / 32) * 17u)
                                                        : ((size_t) r1_rows * (size_t) (D / 32) * 17u);
                            std::vector<uint8_t> rw((size_t) M0 * (size_t) (K0 / 2)), rs_b((size_t) M0 * (size_t) (K0 / 32));
                            std::vector<uint8_t> gg0(eb0), gg_full(full_eb);
                            for (int e = e0; e < e1 && ok.load(); ++e) {
                                const StMeta * mw = find_st(mp + "ffn.experts." + std::to_string(e) + "." + wn + ".weight");
                                const StMeta * ms = find_st(mp + "ffn.experts." + std::to_string(e) + "." + wn + ".scale");
                                if (!mw || !ms || !read_exact_st(*mw, rw.data(), 0, mw->nbytes) ||
                                    !read_exact_st(*ms, rs_b.data(), 0, ms->nbytes)) { ok.store(false); break; }
                                ds41_repack_hf_mxfp4_to_ggml(rw.data(), rs_b.data(), gg0.data(), M0, K0);
                                if (W == 1) {
                                    std::memcpy(gg_full.data(), gg0.data(), eb0);
                                } else if (!is_down) {
                                    // Row-concat [r0_rows, D] + [r1_rows, D] -> [2304, D]
                                    std::memcpy(gg_full.data(),       gg0.data(), eb0);
                                    std::memcpy(gg_full.data() + eb0, h_rx.data() + (size_t) e * eb1, eb1);
                                } else {
                                    // Col-concat per row: [33 blks] + [39 blks] -> [72 blks] x 17B
                                    const size_t rb0 = (size_t) (r0_rows / 32) * 17u;
                                    const size_t rb1 = (size_t) (r1_rows / 32) * 17u;
                                    const size_t rbf = rb0 + rb1;
                                    const uint8_t * s1 = h_rx.data() + (size_t) e * eb1;
                                    for (int r = 0; r < D; ++r) {
                                        std::memcpy(gg_full.data() + (size_t) r * rbf,       gg0.data() + (size_t) r * rb0, rb0);
                                        std::memcpy(gg_full.data() + (size_t) r * rbf + rb0, s1         + (size_t) r * rb1, rb1);
                                    }
                                }
                                uint8_t * dst_slot = h_full.data() + (size_t) e * full_eb;
                                const int64_t Mf = is_down ? D : exp_inter_full;
                                const int64_t Kf = is_down ? exp_inter_full : D;
                                if (sw) MemoryManager::preswizzle_tile16(gg_full.data(), dst_slot, TensorType::MXFP4, Mf, Kf);
                                else    std::memcpy(dst_slot, gg_full.data(), full_eb);
                            }
                        });
                    }
                    for (auto & t : ths) t.join();
                    if (!ok.load()) return false;
                    const int64_t ne0 = is_down ? exp_inter_full : D;
                    const int64_t ne1 = is_down ? D : exp_inter_full;
                    return upload_vram_tensor(h_full.data(), h_full.size(), TensorType::MXFP4, elay, ne0, ne1, ds_n_exp, out_t);
                };

                if (!gather_dspark_exps("w1", false, dl.w_gate_exps) ||
                    !gather_dspark_exps("w3", false, dl.w_up_exps) ||
                    !gather_dspark_exps("w2", true,  dl.w_down_exps)) {
                    if (d_rx) (void) hipFree(d_rx);
                    return false;
                }
                dl.window_ring_f16 = (uint16_t *) mem_.alloc_vram(dev, (size_t) ds.window_size * head_dim * sizeof(uint16_t));
                (void) hipMemset(dl.window_ring_f16, 0, (size_t) ds.window_size * head_dim * sizeof(uint16_t));
            }
            if (d_rx) (void) hipFree(d_rx);

            const int Bmax = 8;
            const int ds_cap = std::min(max_T, std::max(ds.window_size, max_V));
            ds.d_feats       = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * ds.target_layers.size() * D * sizeof(float));
            ds.d_main_x      = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * D * sizeof(float));
            ds.d_main_kv     = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * head_dim * sizeof(float));
            ds.d_blk_ids     = (int32_t *) mem_.alloc_vram(dev, 16 * sizeof(int32_t));
            ds.d_dyn_pos     = ds.d_blk_ids + 8;
            ds.h_blk_ids     = (int32_t *) mem_.alloc_pinned(16 * sizeof(int32_t));
            ds.h_dyn_pos     = ds.h_blk_ids + 8;
            ds.d_embd        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
            ds.d_h_hc        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * D * sizeof(float));
            ds.d_pre_mix     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
            ds.d_pre_next    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
            ds.d_post_mix    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
            ds.d_comb_mix    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * hc * sizeof(float));
            ds.d_norm        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
            ds.d_qr          = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * q_lora * sizeof(float));
            ds.d_q           = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * n_head * head_dim * sizeof(float));
            ds.d_kv          = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * head_dim * sizeof(float));
            ds.d_attn_o      = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * n_head * head_dim * sizeof(float));
            ds.d_o_a         = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * o_groups * o_rank * sizeof(float));
            ds.d_sub_out     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
            ds.d_shexp_g     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * exp_inter_full * sizeof(float));
            ds.d_shexp_u     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * exp_inter_full * sizeof(float));
            ds.d_router_log  = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * ds.n_expert * sizeof(float));
            ds.d_x_final     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
            ds.d_logits      = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * (size_t) vocab * sizeof(float));
            ds.d_am_id       = (int32_t *) mem_.alloc_vram(dev, 8 * sizeof(int32_t));
            ds.d_am_val      = (float *)   mem_.alloc_vram(dev, sizeof(float));
            ds.d_conf_scalar = (float *)   mem_.alloc_vram(dev, 8 * sizeof(float));
            ds.h_draft_ids   = (int32_t *) mem_.alloc_pinned(8 * sizeof(int32_t));
            ds.h_draft_confs = (float *)   mem_.alloc_pinned(8 * sizeof(float));
            std::fprintf(stderr, "rocmfpx[ds41-strix]: DSpark 3-layer MXFP4 drafter ready on rank 0 (128E, B=%d, conf=%.2f)\n",
                         ds.block_size, ds.conf_threshold);
        }
    }

    load_time_ms_ = ds41_now_ms() - t0;
    std::fprintf(stderr, "rocmfpx[ds41-strix]: Loaded DeepSeek-V4.1 MXFP4 rank %d/%d (%s, layers=%d, d_ff_loc=%d, ctx=%d, DSpark=%s, Engram=%s) in %.1f s\n",
                 gr, W, comm_.transport_desc().c_str(), n_layers, d_ff_exp_loc, opts_.max_seq_len,
                 ds41_->dspark.enabled ? "ON" : "OFF", ds41_->has_engram ? "ON" : "OFF", load_time_ms_ / 1000.0);
    return true;
}

// =============================================================================
// Load DeepSeek-V4.1-Flash-1214 + Optional External Engram + Optional DSpark
// =============================================================================

bool InferenceEngine::load_deepseek41() {
    if (gguf_.container_format() == "ds41_strix_safetensors") {
        return load_deepseek41_strix();
    }
    const double t0 = ds41_now_ms();
    const ModelConfig & cfg = gguf_.config();
    const bool is_usb4 = comm_.is_usb4_distributed();

    if (opts_.max_seq_len <= 0) opts_.max_seq_len = 65536;
    if (opts_.max_batch_tokens <= 0) opts_.max_batch_tokens = 2048;
    if (opts_.max_batch_tokens > 8192) opts_.max_batch_tokens = 8192;
    const int max_T = opts_.max_batch_tokens;
    const int max_V = 32;

    bool want_bounded_swa_std = (std::getenv("ROCMFPX_DS41_BOUNDED_SWA") && std::atoi(std::getenv("ROCMFPX_DS41_BOUNDED_SWA")) != 0);
    if (!is_usb4) {
        if (!mem_.init(opts_.mem)) return false;
        if (!comm_.init(opts_.mem.device_ids)) return false;
    } else {
        const uint64_t pack = ((uint64_t) (uint32_t) opts_.max_seq_len << 8) | (want_bounded_swa_std ? 2ull : 0ull);
        uint64_t peer_pack = 0;
        if (!comm_.ctrl().exchange_u64(pack, peer_pack)) return false;
        if (comm_.global_rank(0) == 1) {
            opts_.max_seq_len    = (int) (peer_pack >> 8);
            want_bounded_swa_std = ((peer_pack & 2ull) != 0);
        }
    }

    const int W = comm_.world_size();
    const int L = comm_.local_size();
    if (W != 1 && W != 2) {
        std::fprintf(stderr, "rocmfpx[ds41]: currently supports 1 or 2 GPUs (got %d)\n", W);
        return false;
    }

    ranks_.resize((size_t) L);
    unload_deepseek41();
    ds41_ = new Ds41Runtime();
    ds41_->ranks.resize((size_t) L);
    ds41_->max_batch_tokens    = max_T;
    ds41_->max_verify_T        = max_V;
    ds41_->bounded_swa_prefill = want_bounded_swa_std;
    if (const char * imo = std::getenv("ROCMFPX_DS41_IMATRIX_OUT"); imo && imo[0] != '\0') {
        ds41_->imatrix_out_path = imo;
        ds41_->im_n_layers = (int) cfg.n_layer;
        ds41_->im_n_exp    = (int) cfg.n_expert;
        ds41_->im_D        = (int) cfg.n_embd;
        ds41_->im_d_ff     = (int) cfg.n_ff_exp;
        ds41_->im_gu.assign((size_t) cfg.n_layer * cfg.n_embd, 0.0);
        ds41_->im_gu_cnt.assign((size_t) cfg.n_layer, 0ull);
        ds41_->im_dn.assign((size_t) cfg.n_layer * cfg.n_expert * cfg.n_ff_exp, 0.0);
        ds41_->im_dn_cnt.assign((size_t) cfg.n_layer * cfg.n_expert, 0ull);
    }

    const int D         = (int) cfg.n_embd;          // 5120
    const int hc        = (int) cfg.hc_count;        // 4
    const int n_layers  = (int) cfg.n_layer;         // 40
    const int n_head    = (int) cfg.n_head;          // 64
    const int head_dim  = (int) cfg.head_dim_k;      // 512
    const int rope_dim  = (int) cfg.rope_dim;        // 64
    const int q_lora    = (int) cfg.q_lora_rank;     // 1280
    const int o_groups  = (int) (cfg.o_groups > 0 ? cfg.o_groups : 8);
    const int o_rank    = (int) (cfg.o_lora_rank > 0 ? cfg.o_lora_rank : 1024);
    const int idx_heads = (int) (cfg.index_n_heads > 0 ? cfg.index_n_heads : 32);
    const int idx_dim   = (int) (cfg.index_head_dim > 0 ? cfg.index_head_dim : 128);
    const int n_exp     = (int) cfg.n_expert;        // 384
    const int top_k     = (int) cfg.n_expert_used;   // 6
    const int d_ff_exp  = (int) cfg.n_ff_exp;        // 2304
    const int d_ff_sh   = (int) (cfg.n_ff_shexp > 0 ? cfg.n_ff_shexp : cfg.n_ff_exp);
    const int win_size  = (int) (cfg.sliding_window > 0 ? cfg.sliding_window : 128);
    const int64_t vocab = (int64_t) cfg.n_vocab;     // 129280

    // Precompute exact CPU RoPE tables (base 10000 for SWA/DSpark, YaRN 160000 for compressed layers!)
    std::vector<float> h_cos_swa, h_sin_swa, h_cos_yarn, h_sin_yarn;
    ds41_build_rope_tables(opts_.max_seq_len + 64, rope_dim, 0, cfg.rope_freq_base, 1.0f, 32.0f, 1.0f, h_cos_swa, h_sin_swa);
    ds41_build_rope_tables(opts_.max_seq_len + 64, rope_dim, (int) cfg.rope_orig_ctx,
                           cfg.compress_rope_freq_base > 0.0f ? cfg.compress_rope_freq_base : 160000.0f,
                           cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, h_cos_yarn, h_sin_yarn);

    // Dynamically detect TRUE DRM+KFD free VRAM and physical monitor attachment per GPU BEFORE loading trunk/DSpark:
    // - Place DSpark (7.8 GiB) on the FREEST non-display GPU (adapts cleanly to any PCIe/HIP enumeration order!).
    // - Identify the actual desktop/monitor GPU for the desktop VRAM reserve!
    std::vector<size_t> init_free_vram((size_t) L, 0), init_used_vram((size_t) L, 0);
    std::vector<bool>   has_display_rank((size_t) L, false);
    for (int r = 0; r < L; ++r) {
        size_t fb = 0, tb = 0;
        bool disp = false;
        ds41_query_gpu_vram(opts_.mem.device_ids[r], fb, tb, disp);
        init_free_vram[(size_t) r]   = fb;
        init_used_vram[(size_t) r]   = (tb > fb) ? (tb - fb) : 0;
        has_display_rank[(size_t) r] = disp;
    }
    int desktop_rank = 0;
    int freest_rank  = (L > 1) ? (L - 1) : 0;
    bool any_display = false;
    for (int r = 0; r < L; ++r) if (has_display_rank[(size_t) r]) any_display = true;
    if (any_display) {
        desktop_rank = -1;
        freest_rank  = -1;
        for (int r = 0; r < L; ++r) {
            if (has_display_rank[(size_t) r]) {
                if (desktop_rank < 0 || init_free_vram[(size_t) r] < init_free_vram[(size_t) desktop_rank]) desktop_rank = r;
            } else {
                if (freest_rank < 0 || init_free_vram[(size_t) r] > init_free_vram[(size_t) freest_rank]) freest_rank = r;
            }
        }
        if (desktop_rank < 0) desktop_rank = 0;
        if (freest_rank < 0) {
            freest_rank = 0;
            for (int r = 1; r < L; ++r) if (init_free_vram[(size_t) r] > init_free_vram[(size_t) freest_rank]) freest_rank = r;
        }
    } else {
        desktop_rank = 0;
        freest_rank  = 0;
        for (int r = 1; r < L; ++r) {
            if (init_free_vram[(size_t) r] < init_free_vram[(size_t) desktop_rank]) desktop_rank = r;
            if (init_free_vram[(size_t) r] > init_free_vram[(size_t) freest_rank])  freest_rank  = r;
        }
    }
    if (L >= 2) {
        std::fprintf(stderr,
                     "rocmfpx[ds41]: GPU placement: DSpark->GPU[%d] (free=%.2f GiB, disp=%d) | Desktop->GPU[%d] (free=%.2f GiB, disp=%d)\n",
                     freest_rank, (double) init_free_vram[(size_t) freest_rank] / (1024.0 * 1024.0 * 1024.0),
                     (int) has_display_rank[(size_t) freest_rank],
                     desktop_rank, (double) init_free_vram[(size_t) desktop_rank] / (1024.0 * 1024.0 * 1024.0),
                     (int) has_display_rank[(size_t) desktop_rank]);
    }

    // Check DSpark availability
    const bool has_dspark = has_draft_gguf_ && (draft_gguf_.config().architecture == "dflash");
    const int dspark_owner = freest_rank; // Always place DSpark on the dedicated/freer GPU!

    // Helper: set membership check
    auto in_vec_u32 = [](const std::vector<uint32_t> & v, int x) {
        return std::find(v.begin(), v.end(), (uint32_t) x) != v.end();
    };

    // 1. Initialize per-GPU KernelContexts, Trunk Weights, KV Caches, and Scratch Buffers
    for (int r = 0; r < L; ++r) {
        const int dev = opts_.mem.device_ids[r];
        RankState & rs = ranks_[r];
        Ds41Rank  & dr = ds41_->ranks[r];
        const int gr   = comm_.global_rank(r);
        rs.rank        = r;
        rs.global_rank = gr;
        rs.device_id   = dev;
        rs.max_verify_T = max_V;
        dr.rank        = r;
        dr.global_rank = gr;
        dr.device_id   = dev;
        dr.n_head_loc   = n_head / W;
        dr.n_groups_loc = o_groups / W;
        dr.idx_head_loc = idx_heads / W;
        dr.d_ff_exp_loc = d_ff_exp;
        if (W == 1) {
            dr.shexp_ff_off = 0;
            dr.shexp_ff_loc = d_ff_sh;
        } else {
            // Align K-split of shared expert to 256 elements (required for Q6_K/Q5_K/Q4_K super-blocks: 2304 -> 1280 + 1024!)
            const int blk256 = (d_ff_sh / 256);
            const int b0 = (blk256 + 1) / 2;
            if (gr == 0) {
                dr.shexp_ff_off = 0;
                dr.shexp_ff_loc = b0 * 256;
            } else {
                dr.shexp_ff_off = b0 * 256;
                dr.shexp_ff_loc = d_ff_sh - b0 * 256;
            }
        }
        dr.vocab_loc    = (gr == W - 1) ? (vocab - (vocab / W) * (W - 1)) : (vocab / W);
        dr.vocab_off    = (vocab / W) * gr;

        (void) hipSetDevice(dev);
        hipStream_t st = mem_.compute_stream(r);

        // Max single-matrix weight elems for rocBLAS BF16 prefill staging:
        // output.weight shard = 64640 * 5120 (~331M elems -> 662 MB? No! Only T<=32 for output.weight -> direct Q6_K GEMM!
        // Largest prefill matrix is engram_kv [25600, 6144] = 157M elems (314 MB) or attn_q_b shard [16384, 1280] = 21M elems (42 MB)!
        // Wait: engram_kv runs only on 2 layers; chunking or 48M elems (96 MB) fits all attn/shexp/MoE effortlessly!)
        const size_t max_w_elems   = (size_t) std::max<int64_t>(25600ll * 6144ll, (int64_t) (n_head / W) * head_dim * q_lora);
        // Wait: 25600*6144 BF16 = 314 MiB! Keep staging compact: use 42M elems (84 MiB) for attn/shexp/MoE,
        // and split engram_kv [6144, 25600] into 5 slices of 5120 rows (31M elems = 62 MiB) if T > 16!
        (void) max_w_elems;
        const size_t staging_w_elems = 36ull * 1024 * 1024; // 72 MiB BF16 staging -> fits all attn/shexp/MoE/engram-slice!
        const size_t max_act_elems   = (size_t) max_T * (size_t) std::max({ D, dr.n_groups_loc * o_rank, 6144 });
        if (!rs.kctx.init(dev, staging_w_elems, max_act_elems, st, /*need_fwht=*/false)) return false;
        if (!rs.kctx.init_moe(max_V, n_exp, top_k, D, d_ff_exp)) return false;

        // Allocate common RankState buffers used by copy_logits_row / copy_last_logits / fetch_gpu_topk_rows
        rs.d_tok_ids    = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * sizeof(int32_t));
        rs.h_tok_ids    = (int32_t *) mem_.alloc_pinned((size_t) max_T * sizeof(int32_t));
        rs.d_argmax_id  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * sizeof(int32_t));
        rs.d_argmax_val = (float *)   mem_.alloc_vram(dev, (size_t) max_V * sizeof(float));
        rs.h_argmax_id  = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
        rs.h_argmax_val = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
        // Wave 11L: True TP-sharded d_logits on all ranks (eliminates P2P logits copy + sync every verify round,
        // saves 8 MiB VRAM on GPU0, and runs GPU top-k sampling 2x faster in parallel across both GPUs!).
        rs.lm_head_vocab_local  = dr.vocab_loc;
        rs.lm_head_vocab_offset = dr.vocab_off;
        rs.tp_lm_sharded        = (W > 1);
        rs.d_logits           = (float *)   mem_.alloc_vram(dev, (size_t) max_V * (size_t) dr.vocab_loc * sizeof(float));
        rs.d_sample_topk_ids  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * 32 * sizeof(int32_t));
        rs.d_sample_topk_vals = (float *)   mem_.alloc_vram(dev, (size_t) max_V * 32 * sizeof(float));
        rs.h_sample_topk_ids  = (int32_t *) mem_.alloc_pinned((size_t) max_V * 32 * sizeof(int32_t));
        rs.h_sample_topk_vals = (float *)   mem_.alloc_pinned((size_t) max_V * 32 * sizeof(float));
        rs.pen_cap            = 4096;
        rs.d_pen_ids          = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.d_pen_cnts         = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
        if (r == 0) {
            rs.h_pen_ids  = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
            rs.h_pen_cnts = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
        }

        // Upload RoPE tables
        const size_t rbytes = h_cos_swa.size() * sizeof(float);
        dr.d_cos_swa  = (float *) mem_.alloc_vram(dev, rbytes);
        dr.d_sin_swa  = (float *) mem_.alloc_vram(dev, rbytes);
        dr.d_cos_yarn = (float *) mem_.alloc_vram(dev, rbytes);
        dr.d_sin_yarn = (float *) mem_.alloc_vram(dev, rbytes);
        (void) hipMemcpy(dr.d_cos_swa,  h_cos_swa.data(),  rbytes, hipMemcpyHostToDevice);
        (void) hipMemcpy(dr.d_sin_swa,  h_sin_swa.data(),  rbytes, hipMemcpyHostToDevice);
        (void) hipMemcpy(dr.d_cos_yarn, h_cos_yarn.data(), rbytes, hipMemcpyHostToDevice);
        (void) hipMemcpy(dr.d_sin_yarn, h_sin_yarn.data(), rbytes, hipMemcpyHostToDevice);

        // Load global trunk weights (token_embd, output_norm, output.weight)
        auto load_req = [&](const std::string & name, int sdim, bool swiz, DeviceTensor & out,
                            int64_t coff = -1, int64_t clen = -1) -> bool {
            const auto * ti = gguf_.find_tensor(name);
            if (!ti) {
                std::fprintf(stderr, "rocmfpx[ds41]: missing required tensor %s\n", name.c_str());
                return false;
            }
            return mem_.load_tensor(gguf_, *ti, sdim, gr, W, swiz, /*force_host=*/false, out, coff, clen);
        };
        if (!load_req("token_embd.weight", -1, false, dr.tok_embd)) return false;
        if (!load_req("output_norm.weight", -1, false, dr.output_norm)) return false;
        if (has_dspark && r == dspark_owner) {
            // Load full output.weight on dspark_owner and slice our TP shard view directly inside it (0 extra VRAM for shard!)
            if (!load_req("output.weight", -1, opts_.mem.preswizzle_amd, dr.lm_head_full)) return false;
            if (W == 1) {
                dr.lm_head_shard = dr.lm_head_full;
            } else {
                // Note: for preswizzled tile-16, vocab_off = 64640 is a multiple of 16 (64640 = 4040 * 16)!
                dr.lm_head_shard = dr.lm_head_full;
                dr.lm_head_shard.ne[1] = dr.vocab_loc;
                const size_t row_b = row_nbytes(dr.lm_head_full.type, dr.lm_head_full.ne[0]);
                dr.lm_head_shard.ptr    = (uint8_t *) dr.lm_head_full.ptr + (size_t) dr.vocab_off * row_b;
                dr.lm_head_shard.nbytes = (size_t) dr.vocab_loc * row_b;
            }
        } else {
            if (!load_req("output.weight", (W > 1) ? 1 : -1, opts_.mem.preswizzle_amd, dr.lm_head_shard,
                          (W > 1) ? dr.vocab_off : -1, (W > 1) ? dr.vocab_loc : -1)) return false;
        }

        // Load all 40 layers' trunk weights (attention, compressor, indexer, mHC, engram, router, shared expert)
        dr.layers.resize((size_t) n_layers);
        for (int il = 0; il < n_layers; ++il) {
            Ds41Layer & dl = dr.layers[(size_t) il];
            dl.layer_id       = il;
            dl.compress_ratio = ((size_t) il < cfg.compress_ratios.size()) ? (int) cfg.compress_ratios[(size_t) il] : 0;
            dl.is_kv_source   = in_vec_u32(cfg.kv_source_layers, il);
            dl.is_idx_source  = in_vec_u32(cfg.index_source_layers, il);
            dl.is_cand_source = (il == cfg.candidate_source_layer);
            dl.uses_cands     = (cfg.candidate_source_layer >= 0 && il > cfg.candidate_source_layer);
            for (size_t ei = 0; ei < cfg.ple_layers.size(); ++ei) {
                if (cfg.ple_layers[ei] == il) dl.engram_idx = (int) ei;
            }

            const std::string lp = "blk." + std::to_string(il) + ".";
            const bool sw = opts_.mem.preswizzle_amd;

            if (!load_req(lp + "attn_norm.weight",     -1, false, dl.attn_norm)) return false;
            if (!load_req(lp + "ffn_norm.weight",      -1, false, dl.ffn_norm)) return false;
            if (!load_req(lp + "hc_attn_fn.weight",    -1, false, dl.hc_attn_fn)) return false;
            if (!load_req(lp + "hc_attn_scale.weight", -1, false, dl.hc_attn_scale)) return false;
            if (!load_req(lp + "hc_attn_base.weight",  -1, false, dl.hc_attn_base)) return false;
            if (!load_req(lp + "hc_ffn_fn.weight",     -1, false, dl.hc_ffn_fn)) return false;
            if (!load_req(lp + "hc_ffn_scale.weight",  -1, false, dl.hc_ffn_scale)) return false;
            if (!load_req(lp + "hc_ffn_base.weight",   -1, false, dl.hc_ffn_base)) return false;

            if (dl.engram_idx >= 0) {
                if (!load_req(lp + "engram_kv.weight",   -1, sw,    dl.engram_kv)) return false;
                if (!load_req(lp + "engram_gate.weight", -1, false, dl.engram_gate)) return false;
            }

            if (!load_req(lp + "attn_q_a.weight",      -1, sw,    dl.w_q_a)) return false;
            if (!load_req(lp + "attn_q_a_norm.weight", -1, false, dl.q_a_norm)) return false;
            if (!load_req(lp + "attn_q_b.weight",      (W > 1) ? 1 : -1, sw, dl.w_q_b)) return false;
            if (!load_req(lp + "attn_kv.weight",       -1, sw,    dl.w_kv)) return false;
            if (!load_req(lp + "attn_kv_a_norm.weight",-1, false, dl.kv_a_norm)) return false;
            if (!load_req(lp + "attn_sinks.weight",    (W > 1) ? 0 : -1, false, dl.attn_sinks)) return false;

            // Grouped O-LoRA: load each local group's [4096, 1024] slice directly from attn_output_a [4096, 8192]!
            const auto * ti_oa = gguf_.find_tensor(lp + "attn_output_a.weight");
            if (!ti_oa) return false;
            dl.w_o_a_groups.resize((size_t) dr.n_groups_loc);
            const int g_base = gr * dr.n_groups_loc;
            for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                const int64_t row_off = (int64_t) (g_base + gl) * (int64_t) o_rank;
                if (!mem_.load_tensor(gguf_, *ti_oa, 1, gr, W, sw, false, dl.w_o_a_groups[(size_t) gl], row_off, o_rank)) {
                    return false;
                }
            }
            if (!load_req(lp + "attn_output_b.weight", (W > 1) ? 0 : -1, sw, dl.w_o_b)) return false;

            if (dl.is_kv_source) {
                if (!load_req(lp + "attn_compressor_kv.weight",   -1, false, dl.comp_kv)) return false;
                if (dl.compress_ratio > 1) {
                    if (!load_req(lp + "attn_compressor_gate.weight", -1, false, dl.comp_gate)) return false;
                }
                if (!load_req(lp + "attn_compressor_norm.weight", -1, false, dl.comp_norm)) return false;
                if (!load_req(lp + "indexer.attn_k.weight",       -1, false, dl.idx_k)) return false;
                if (!load_req(lp + "indexer.k_norm.weight",       -1, false, dl.idx_k_norm)) return false;
            }
            if (dl.is_idx_source) {
                if (!load_req(lp + "indexer.attn_q_b.weight", (W > 1) ? 1 : -1, false, dl.idx_q_b)) return false;
                if (!load_req(lp + "indexer.proj.weight",     (W > 1) ? 1 : -1, false, dl.idx_proj)) return false;
            }

            if (!load_req(lp + "ffn_gate_inp.weight",    -1, false, dl.w_router)) return false;
            if (!load_req(lp + "exp_probs_b.bias",       -1, false, dl.exp_probs_b)) return false;
            if (!load_req(lp + "ffn_gate_shexp.weight",  (W > 1) ? 1 : -1, sw, dl.w_gate_shexp,
                          (W > 1) ? dr.shexp_ff_off : -1, (W > 1) ? dr.shexp_ff_loc : -1)) return false;
            if (!load_req(lp + "ffn_up_shexp.weight",    (W > 1) ? 1 : -1, sw, dl.w_up_shexp,
                          (W > 1) ? dr.shexp_ff_off : -1, (W > 1) ? dr.shexp_ff_loc : -1)) return false;
            if (!load_req(lp + "ffn_down_shexp.weight",  (W > 1) ? 0 : -1, sw, dl.w_down_shexp,
                          (W > 1) ? dr.shexp_ff_off : -1, (W > 1) ? dr.shexp_ff_loc : -1)) return false;

            // Record MoE expert types (experts themselves will be managed by 3-tier MoEExpertCache!)
            const auto * tg = gguf_.find_tensor(lp + "ffn_gate_exps.weight");
            const auto * tu = gguf_.find_tensor(lp + "ffn_up_exps.weight");
            const auto * td = gguf_.find_tensor(lp + "ffn_down_exps.weight");
            if (!tg || !tu || !td) {
                std::fprintf(stderr, "rocmfpx[ds41]: missing MoE expert tensors on layer %d\n", il);
                return false;
            }
            dl.exp_gate_type = tg->type;
            dl.exp_up_type   = tu->type;
            dl.exp_down_type = td->type;
            dl.exp_is_swiz   = tg->is_preswizzled;

            // Allocate KV caches & verify rollback buffers
            dl.window_ring_f16 = (uint16_t *) mem_.alloc_vram(dev, (size_t) win_size * head_dim * sizeof(uint16_t));
            (void) hipMemset(dl.window_ring_f16, 0, (size_t) win_size * head_dim * sizeof(uint16_t));
            dl.verify_kv_buf   = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
            if (dl.is_kv_source) {
                const size_t ccap = (size_t) ((opts_.max_seq_len + 64) / std::max(1, dl.compress_ratio) + 4);
                dl.compress_kv_f16 = (uint16_t *) mem_.alloc_vram(dev, ccap * head_dim * sizeof(uint16_t));
                dl.index_k_f16     = (uint16_t *) mem_.alloc_vram(dev, ccap * idx_dim  * sizeof(uint16_t));
                if (dl.compress_ratio > 1) {
                    dl.comp_kv_state    = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                    dl.comp_score_state = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                    dl.snap_comp_kv     = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                    dl.snap_comp_sc     = (float *) mem_.alloc_vram(dev, head_dim * sizeof(float));
                    dl.verify_comp_kv_s = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
                    dl.verify_comp_sc_s = (float *) mem_.alloc_vram(dev, (size_t) max_V * head_dim * sizeof(float));
                    (void) hipMemset(dl.comp_kv_state, 0, head_dim * sizeof(float));
                    (void) hipMemset(dl.comp_score_state, 0, head_dim * sizeof(float));
                }
            }
        }

        // Upload per-layer verify KV & window ring pointers once for 1-launch batched ds41_commit_verify!
        {
            std::vector<const float *> h_vkv((size_t) n_layers);
            std::vector<uint16_t *>    h_wrg((size_t) n_layers);
            for (int il = 0; il < n_layers; ++il) {
                h_vkv[(size_t) il] = dr.layers[(size_t) il].verify_kv_buf;
                h_wrg[(size_t) il] = dr.layers[(size_t) il].window_ring_f16;
            }
            dr.d_verify_kv_ptrs = (const float **) mem_.alloc_vram(dev, (size_t) n_layers * sizeof(const float *));
            dr.d_win_ring_ptrs  = (uint16_t **)    mem_.alloc_vram(dev, (size_t) n_layers * sizeof(uint16_t *));
            (void) hipMemcpy(dr.d_verify_kv_ptrs, h_vkv.data(), (size_t) n_layers * sizeof(const float *), hipMemcpyHostToDevice);
            (void) hipMemcpy(dr.d_win_ring_ptrs,  h_wrg.data(), (size_t) n_layers * sizeof(uint16_t *),    hipMemcpyHostToDevice);
        }

        // Allocate per-rank activation scratch buffers (with lifetime-disjoint aliasing + sub-tiling so max_T=2048/4096 stays desktop-safe!)
        const size_t q_row_elems      = std::max<size_t>((size_t) dr.n_head_loc * head_dim, (size_t) (2 * D + 2 * d_ff_exp));
        const size_t attn_o_row_elems = std::max<size_t>((size_t) dr.n_head_loc * head_dim, (size_t) (2 * dr.shexp_ff_loc));
        const int    eng_sub_T        = (max_T >= 2048) ? 1024 : std::min(max_T, 256);
        const int    idx_sub_T        = std::min(max_T, 256);
        const int    cand_blk         = std::max(1, (int) cfg.candidate_block_size);
        const size_t max_cand_blocks  = (size_t) ((opts_.max_seq_len + 64 + cand_blk - 1) / cand_blk);

        dr.d_h_hc       = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * D * sizeof(float));
        dr.d_pre_mix    = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
        dr.d_pre_next   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
        dr.d_post_mix   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * sizeof(float));
        dr.d_comb_mix   = (float *) mem_.alloc_vram(dev, (size_t) max_T * hc * hc * sizeof(float));
        dr.d_norm       = (float *) mem_.alloc_vram(dev, (size_t) max_T * D * sizeof(float));
        dr.d_embd       = dr.d_norm; // Disjoint: embed lookup finishes before layer 0 hc_pre_rmsnorm!
        dr.d_qr         = (float *) mem_.alloc_vram(dev, (size_t) max_T * q_lora * sizeof(float));
        dr.q_buf_bytes      = (size_t) max_T * q_row_elems * sizeof(float);
        dr.attn_o_buf_bytes = (size_t) max_T * attn_o_row_elems * sizeof(float);
        dr.d_q          = (float *) mem_.alloc_vram(dev, dr.q_buf_bytes);
        dr.d_kv         = (float *) mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
        dr.d_attn_o     = (float *) mem_.alloc_vram(dev, dr.attn_o_buf_bytes);
        // Ping-pong alias between dead d_q & d_attn_o (disjoint for both T==1 and T>1 AND DSpark draft!):
        //   T==1: d_attn_o -> d_o_a (d_q) -> d_sub_out
        //   T>1 : d_attn_o -> d_oa_tmp (d_q) -> d_oa_out_tmp (d_attn_o) -> d_o_a (d_q) -> d_sub_out
        dr.d_oa_tmp     = dr.d_q;
        dr.d_oa_out_tmp = dr.d_attn_o;
        dr.d_o_a        = dr.d_q;
        dr.d_sub_out    = (float *) mem_.alloc_vram(dev, (size_t) max_T * D * sizeof(float));
        // FFN/MoE scratch aliased into dead d_attn_o & d_q (strictly disjoint after w_o_b!):
        dr.d_shexp_g    = dr.d_attn_o;
        dr.d_shexp_u    = dr.d_attn_o + (size_t) max_T * dr.shexp_ff_loc;
        dr.d_router_log = (float *) mem_.alloc_vram(dev, (size_t) max_T * n_exp * sizeof(float));

        dr.d_eng_raw    = (uint8_t *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 24u * 176u);
        if (max_T >= 2048) {
            // Alias Engram scratch into dead pre-attention d_q & d_attn_o -> 4x larger eng_sub_T=1024 & saves 31 MiB VRAM!
            dr.d_eng_in = dr.d_q;
            dr.d_eng_kv = dr.d_attn_o;
        } else {
            dr.d_eng_in = (float *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 6144 * sizeof(float));
            dr.d_eng_kv = (float *) mem_.alloc_vram(dev, (size_t) eng_sub_T * 25600 * sizeof(float));
        }

        dr.d_comp_kv    = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
        dr.d_comp_gate  = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
        dr.d_comp_lat   = (float *)   mem_.alloc_vram(dev, (size_t) max_T * head_dim * sizeof(float));
        dr.d_idx_k_tmp  = (float *)   mem_.alloc_vram(dev, (size_t) max_T * idx_dim  * sizeof(float));
        dr.d_idx_q      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * dr.idx_head_loc * idx_dim * sizeof(float));
        dr.d_idx_w      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * dr.idx_head_loc * sizeof(float));
        dr.d_idx_scores = (float *)   mem_.alloc_vram(dev, (size_t) idx_sub_T * (size_t) (opts_.max_seq_len + 64) * sizeof(float));
        dr.d_cand_mask  = (uint8_t *) mem_.alloc_vram(dev, (size_t) max_T * max_cand_blocks);
        dr.d_topk_idxs  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * 512 * sizeof(int32_t));

        dr.d_exp_g_ptrs   = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.d_exp_u_ptrs   = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.d_exp_d_ptrs   = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_g_ptrs   = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_u_ptrs   = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_d_ptrs   = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.d_exp_g_ptrs2  = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.d_exp_u_ptrs2  = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.d_exp_d_ptrs2  = (void **)   mem_.alloc_vram(dev, (size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_g_ptrs2  = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_u_ptrs2  = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.h_exp_d_ptrs2  = (void **)   mem_.alloc_pinned((size_t) max_V * top_k * sizeof(void *));
        dr.h_topk_ids     = (int32_t *) mem_.alloc_pinned((size_t) max_T * top_k * sizeof(int32_t));
        dr.h_topk_weights = (float *)   mem_.alloc_pinned((size_t) max_T * top_k * sizeof(float));

        dr.d_pf_x        = dr.d_q;
        dr.d_pf_g        = dr.d_pf_x + (size_t) max_T * D;
        dr.d_pf_u        = dr.d_pf_g + (size_t) max_T * d_ff_exp;
        dr.d_pf_out      = dr.d_pf_u + (size_t) max_T * d_ff_exp;
        dr.d_pf_tids     = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(int32_t));
        dr.d_pf_wts      = (float *)   mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(float));
        dr.h_pf_tids     = (int32_t *) mem_.alloc_pinned((size_t) max_T * top_k * sizeof(int32_t));
        dr.h_pf_wts      = (float *)   mem_.alloc_pinned((size_t) max_T * top_k * sizeof(float));
        dr.d_pf_topk_ids = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(int32_t));
        dr.d_pf_topk_wts = (float *)   mem_.alloc_vram(dev, (size_t) max_T * top_k * sizeof(float));
        for (int pi = 0; pi < 2; ++pi) {
            dr.d_uniq_descs[pi] = (Ds41MoeUniqDesc *) mem_.alloc_vram(dev, 96 * sizeof(Ds41MoeUniqDesc));
            dr.h_uniq_descs[pi] = (Ds41MoeUniqDesc *) mem_.alloc_pinned(96 * sizeof(Ds41MoeUniqDesc));
        }
        dr.pf_tok_slot.assign((size_t) max_T, -1);
        for (int si = 0; si < Ds41Rank::PF_RED_SLOTS; ++si) {
            dr.d_pf_act_tok[si]  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * sizeof(int32_t));
            dr.h_pf_act_tok[si]  = (int32_t *) mem_.alloc_pinned((size_t) max_T * sizeof(int32_t));
            dr.d_pf_act_rows[si] = (int32_t *) mem_.alloc_vram(dev, (size_t) max_T * 6u * sizeof(int32_t));
            dr.h_pf_act_rows[si] = (int32_t *) mem_.alloc_pinned((size_t) max_T * 6u * sizeof(int32_t));
            dr.d_pf_act_cnt[si]  = (uint8_t *) mem_.alloc_vram(dev, (size_t) max_T * sizeof(uint8_t));
            dr.h_pf_act_cnt[si]  = (uint8_t *) mem_.alloc_pinned((size_t) max_T * sizeof(uint8_t));
            (void) hipEventCreateWithFlags(&dr.ev_pf_desc[si], hipEventDisableTiming);
            dr.ev_pf_armed[si] = false;
        }

        dr.d_logits_loc = rs.d_logits;
        dr.d_am_id  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * sizeof(int32_t));
        dr.d_am_val = (float *)   mem_.alloc_vram(dev, (size_t) max_V * sizeof(float));
        dr.h_am_id  = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
        dr.h_am_val = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
        (void) hipEventCreateWithFlags(&dr.ev_router, hipEventDisableTiming);
        if (W == 2 && L == 2 && comm_.p2p_enabled()) {
            // 1024 * D F32 = 2048 * D BF16 (20 MiB per buffer): supports zero-RCCL chunked P2P BF16 AllReduce up to T=8192+!
            const size_t p2p_elems = (size_t) std::min(max_T, 1024) * (size_t) D;
            dr.d_p2p_recv[0] = (float *) mem_.alloc_vram(dev, p2p_elems * sizeof(float));
            dr.d_p2p_recv[1] = (float *) mem_.alloc_vram(dev, p2p_elems * sizeof(float));
            if (hipExtMallocWithFlags((void **) &dr.d_p2p_sig, 1024 * 16 * sizeof(uint32_t),
                                      hipDeviceMallocUncached) == hipSuccess && dr.d_p2p_sig) {
                (void) hipMemset(dr.d_p2p_sig, 0, 1024 * 16 * sizeof(uint32_t));
            } else {
                dr.d_p2p_sig = nullptr;
            }
        }
    }
    if (W == 2 && L == 2 && comm_.p2p_enabled() &&
        ds41_->ranks[0].d_p2p_sig && ds41_->ranks[1].d_p2p_sig &&
        ds41_->ranks[0].d_p2p_recv[0] && ds41_->ranks[1].d_p2p_recv[0] &&
        ds41_->ranks[0].d_p2p_recv[1] && ds41_->ranks[1].d_p2p_recv[1]) {
        const char * no_p2p  = std::getenv("ROCMFPX_NO_P2P_AR");
        const char * f32_ar  = std::getenv("ROCMFPX_DS41_AR_F32");
        ds41_->use_p2p_ar    = (!no_p2p || std::atoi(no_p2p) == 0);
        ds41_->use_p2p_bf16  = !(f32_ar && std::atoi(f32_ar) != 0);
        ds41_->p2p_cap_elems = (size_t) std::min(max_T, 1024) * (size_t) D;
        ds41_->p2p_cap_bf16  = ds41_->p2p_cap_elems * 2ull;
    }

    // 2. Load DSpark 3-Layer Drafter on dspark_owner (GPU[1] on 2x R9700 -> ZERO AllReduce!)
    if (has_dspark) {
        auto & ds = ds41_->dspark;
        const auto & dcfg = draft_gguf_.config();
        ds.enabled       = true;
        ds.owner_rank    = dspark_owner;
        ds.n_layers      = (int) dcfg.n_layer;
        ds.block_size    = (int) (dcfg.dspark_block_size > 0 ? dcfg.dspark_block_size : 5);
        ds.noise_tok_id  = (cfg.dspark_noise_token_id >= 0) ? cfg.dspark_noise_token_id : 128799;
        ds.n_expert      = (int) (dcfg.n_expert > 0 ? dcfg.n_expert : 128);
        ds.n_expert_used = (int) (dcfg.n_expert_used > 0 ? dcfg.n_expert_used : 3);
        ds.window_size   = (int) (dcfg.sliding_window > 0 ? dcfg.sliding_window : 128);
        ds.target_layers = !dcfg.dspark_target_layers.empty() ? dcfg.dspark_target_layers : cfg.dspark_target_layers;
        if (ds.target_layers.empty()) ds.target_layers = { 37, 38, 39 };
        if (const char * ec = std::getenv("ROCMFPX_DSPARK_CONF")) {
            ds.conf_threshold = (float) std::atof(ec);
        }

        const int dev = opts_.mem.device_ids[dspark_owner];
        (void) hipSetDevice(dev);
        const bool sw = opts_.mem.preswizzle_amd;
        auto load_ds = [&](const std::string & name, bool allow_swiz, DeviceTensor & out) -> bool {
            const auto * ti = draft_gguf_.find_tensor(name);
            if (!ti) {
                std::fprintf(stderr, "rocmfpx[dspark]: missing tensor %s\n", name.c_str());
                return false;
            }
            return mem_.load_tensor(draft_gguf_, *ti, -1, dspark_owner, 1, allow_swiz, false, out);
        };
        if (!load_ds("fc.weight",              sw,    ds.fc)) return false;
        if (!load_ds("enc.output_norm.weight", false, ds.enc_out_norm)) return false;
        if (!load_ds("output_norm.weight",     false, ds.out_norm)) return false;
        if (!load_ds("markov_w1.weight",       false, ds.markov_w1)) return false;
        if (!load_ds("markov_w2.weight",       false, ds.markov_w2)) return false;
        if (!load_ds("conf_proj.weight",       false, ds.conf_proj)) return false;

        ds.layers.resize((size_t) ds.n_layers);
        for (int l = 0; l < ds.n_layers; ++l) {
            auto & dl = ds.layers[(size_t) l];
            const std::string lp = "blk." + std::to_string(l) + ".";
            if (!load_ds(lp + "attn_norm.weight",      false, dl.attn_norm)) return false;
            if (!load_ds(lp + "ffn_norm.weight",       false, dl.ffn_norm)) return false;
            if (!load_ds(lp + "hc_attn_fn.weight",     false, dl.hc_attn_fn)) return false;
            if (!load_ds(lp + "hc_attn_scale.weight",  false, dl.hc_attn_scale)) return false;
            if (!load_ds(lp + "hc_attn_base.weight",   false, dl.hc_attn_base)) return false;
            if (!load_ds(lp + "hc_ffn_fn.weight",      false, dl.hc_ffn_fn)) return false;
            if (!load_ds(lp + "hc_ffn_scale.weight",   false, dl.hc_ffn_scale)) return false;
            if (!load_ds(lp + "hc_ffn_base.weight",    false, dl.hc_ffn_base)) return false;
            if (!load_ds(lp + "attn_q_a.weight",       sw,    dl.w_q_a)) return false;
            if (!load_ds(lp + "attn_q_a_norm.weight",  false, dl.q_a_norm)) return false;
            if (!load_ds(lp + "attn_q_b.weight",       sw,    dl.w_q_b)) return false;
            if (!load_ds(lp + "attn_kv.weight",        sw,    dl.w_kv)) return false;
            if (!load_ds(lp + "attn_kv_a_norm.weight", false, dl.kv_a_norm)) return false;
            if (!load_ds(lp + "attn_sinks.weight",     false, dl.attn_sinks)) return false;
            const auto * ti_oa = draft_gguf_.find_tensor(lp + "attn_output_a.weight");
            if (!ti_oa) return false;
            dl.w_o_a_groups.resize((size_t) o_groups);
            for (int g = 0; g < o_groups; ++g) {
                if (!mem_.load_tensor(draft_gguf_, *ti_oa, 1, dspark_owner, 1, sw, false,
                                      dl.w_o_a_groups[(size_t) g], (int64_t) g * o_rank, o_rank)) {
                    return false;
                }
            }
            if (!load_ds(lp + "attn_output_b.weight",  sw,    dl.w_o_b)) return false;
            if (!load_ds(lp + "ffn_gate_inp.weight",   false, dl.w_router)) return false;
            if (!load_ds(lp + "exp_probs_b.bias",      false, dl.exp_probs_b)) return false;
            if (!load_ds(lp + "ffn_gate_exps.weight",  sw,    dl.w_gate_exps)) return false;
            if (!load_ds(lp + "ffn_up_exps.weight",    sw,    dl.w_up_exps)) return false;
            if (!load_ds(lp + "ffn_down_exps.weight",  sw,    dl.w_down_exps)) return false;
            if (!load_ds(lp + "ffn_gate_shexp.weight", sw,    dl.w_gate_shexp)) return false;
            if (!load_ds(lp + "ffn_up_shexp.weight",   sw,    dl.w_up_shexp)) return false;
            if (!load_ds(lp + "ffn_down_shexp.weight", sw,    dl.w_down_shexp)) return false;
            dl.window_ring_f16 = (uint16_t *) mem_.alloc_vram(dev, (size_t) ds.window_size * head_dim * sizeof(uint16_t));
            (void) hipMemset(dl.window_ring_f16, 0, (size_t) ds.window_size * head_dim * sizeof(uint16_t));
        }

        const int Bmax = 8;
        const int ds_cap = std::min(max_T, std::max(ds.window_size, max_V)); // 128 (full DSpark SWA ring!)
        ds.d_feats       = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * ds.target_layers.size() * D * sizeof(float));
        ds.d_main_x      = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * D * sizeof(float));
        ds.d_main_kv     = (float *)   mem_.alloc_vram(dev, (size_t) ds_cap * head_dim * sizeof(float));
        ds.d_blk_ids     = (int32_t *) mem_.alloc_vram(dev, 16 * sizeof(int32_t));
        ds.d_dyn_pos     = ds.d_blk_ids + 8;
        ds.h_blk_ids     = (int32_t *) mem_.alloc_pinned(16 * sizeof(int32_t));
        ds.h_dyn_pos     = ds.h_blk_ids + 8;
        ds.d_embd        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
        ds.d_h_hc        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * D * sizeof(float));
        ds.d_pre_mix     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
        ds.d_pre_next    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
        ds.d_post_mix    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * sizeof(float));
        ds.d_comb_mix    = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * hc * hc * sizeof(float));
        ds.d_norm        = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
        ds.d_qr          = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * q_lora * sizeof(float));
        ds.d_q           = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * n_head * head_dim * sizeof(float));
        ds.d_kv          = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * head_dim * sizeof(float));
        ds.d_attn_o      = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * n_head * head_dim * sizeof(float));
        ds.d_o_a         = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * o_groups * o_rank * sizeof(float));
        ds.d_sub_out     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
        ds.d_shexp_g     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * d_ff_exp * sizeof(float));
        ds.d_shexp_u     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * d_ff_exp * sizeof(float));
        ds.d_router_log  = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * ds.n_expert * sizeof(float));
        ds.d_x_final     = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * D * sizeof(float));
        ds.d_logits      = (float *)   mem_.alloc_vram(dev, (size_t) Bmax * (size_t) vocab * sizeof(float));
        ds.d_am_id       = (int32_t *) mem_.alloc_vram(dev, 8 * sizeof(int32_t));
        ds.d_am_val      = (float *)   mem_.alloc_vram(dev, sizeof(float));
        ds.d_conf_scalar = (float *)   mem_.alloc_vram(dev, 8 * sizeof(float));
        ds.h_draft_ids   = (int32_t *) mem_.alloc_pinned(8 * sizeof(int32_t));
        ds.h_draft_confs = (float *)   mem_.alloc_pinned(8 * sizeof(float));
    }

    // 3. Setup SSD-backed Engram (per_layer_token_embd.weight, 125.89 GiB Q5_K -> SsdRowCache!)
    if (const auto * ti_ple = gguf_.find_tensor("per_layer_token_embd.weight")) {
        if (!cfg.engram_token_map.empty() && !cfg.ple_layers.empty()) {
            const int sfd = fpx::open_read(gguf_.shard_path(ti_ple->shard_idx).c_str());
            if (sfd >= 0) {
                ple_table_type_ = ti_ple->type;
                ple_row_bytes_  = row_nbytes(ti_ple->type, ti_ple->ne[0]);
                ple_n_rows_     = (size_t) ti_ple->ne[1];
                const size_t ssd_mb = std::min<size_t>(opts_.mem.ssd_cache_mb > 0 ? opts_.mem.ssd_cache_mb : 256, 512);
                if (ple_ssd_cache_.init(sfd, ti_ple->abs_offset, ple_row_bytes_, ssd_mb * 1024ull * 1024ull)) {
                    has_ple_cache_ = true;
                    ds41_->has_engram = true;
                    ds41_->engram_pad_compressed =
                        (cfg.engram_pad_token_id >= 0 && (size_t) cfg.engram_pad_token_id < cfg.engram_token_map.size())
                            ? cfg.engram_token_map[(size_t) cfg.engram_pad_token_id]
                            : 0;
                    const int eng_cols_pl = (int) ((cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram);
                    ds41_->engram_gpu_q5k = (ple_table_type_ == TensorType::Q5_K &&
                                             cfg.ple_head_dim == 256 &&
                                             ple_row_bytes_ == 176 &&
                                             eng_cols_pl == 24);
                    if (ds41_->engram_gpu_q5k) {
                        ds41_->h_engram_raw_pinned[0] = (uint8_t *) mem_.alloc_pinned((size_t) max_T * 24u * 176u);
                        ds41_->h_engram_raw_pinned[1] = (uint8_t *) mem_.alloc_pinned((size_t) max_T * 24u * 176u);
                    } else {
                        ds41_->h_engram_pinned[0] = (float *) mem_.alloc_pinned((size_t) max_T * 6144 * sizeof(float));
                        ds41_->h_engram_pinned[1] = (float *) mem_.alloc_pinned((size_t) max_T * 6144 * sizeof(float));
                    }
                    std::fprintf(stderr, "rocmfpx[ds41]: Engram SSD LRU cache ready (%zu MiB, %zu rows, type=%s%s)\n",
                                 ssd_mb, ple_n_rows_, get_type_traits(ple_table_type_).name,
                                 ds41_->engram_gpu_q5k ? ", GPU-dequant" : "");
                }
            }
        }
    } else if (!cfg.ple_layers.empty()) {
        std::fprintf(stderr, "rocmfpx[ds41]: WARNING — per_layer_token_embd.weight not found (pass --ple <engram.gguf>)\n");
    }

    // 4. Desktop-Safe Sizing & Initialization of 3-Tier MoEExpertCache (Asymmetric EP=2!)
    //    Measure EXACT free VRAM on each GPU AFTER trunk + DSpark + KV + scratch!
    std::vector<size_t> l1_bytes_per_rank((size_t) L, 0);
    size_t total_moe_bytes = 0;
    for (int il = 0; il < n_layers; ++il) {
        const std::string lp = "blk." + std::to_string(il) + ".";
        const auto * tg = gguf_.find_tensor(lp + "ffn_gate_exps.weight");
        const auto * tu = gguf_.find_tensor(lp + "ffn_up_exps.weight");
        const auto * td = gguf_.find_tensor(lp + "ffn_down_exps.weight");
        const size_t eg = (size_t) tg->ne[1] * row_nbytes(tg->type, tg->ne[0]);
        const size_t eu = (size_t) tu->ne[1] * row_nbytes(tu->type, tu->ne[0]);
        const size_t ed = (size_t) td->ne[1] * row_nbytes(td->type, td->ne[0]);
        const size_t sb = ((eg + 63ULL) & ~63ULL) + ((eu + 63ULL) & ~63ULL) + ((ed + 63ULL) & ~63ULL);
        total_moe_bytes += sb * (size_t) n_exp;
    }

    size_t desktop_reserve_mb = 5120; // 5.0 GiB FREE on top of KDE/Wayland (~6.7 GiB total headroom)
    if (const char * e = std::getenv("ROCMFPX_DS41_DESKTOP_RESERVE_MB")) {
        const int v = std::atoi(e);
        if (v >= 2048 && v <= 12288) desktop_reserve_mb = (size_t) v;
    }
    for (int r = 0; r < L; ++r) {
        const int dev = opts_.mem.device_ids[r];
        size_t free_b = 0, total_b = 0;
        bool disp = false;
        ds41_query_gpu_vram(dev, free_b, total_b, disp);
        // Desktop safety guard: preserve >= 5.0 GiB TRUE free VRAM on monitor/desktop GPU, >= 1.5 GiB on dedicated GPU!
        const bool is_desktop_gpu = (L >= 2) && (has_display_rank[(size_t) r] || r == desktop_rank ||
                                                 init_used_vram[(size_t) r] >= 1024ull * 1024 * 1024);
        const size_t reserve_b = is_desktop_gpu ? (desktop_reserve_mb * 1024ull * 1024ull) : (1536ull * 1024 * 1024);
        size_t avail_l1 = (free_b > reserve_b) ? (free_b - reserve_b) : (2048ull * 1024 * 1024);
        if (opts_.mem.moe_vram_cache_mb > 0) {
            avail_l1 = std::min<size_t>(avail_l1, (size_t) opts_.mem.moe_vram_cache_mb * 1024ull * 1024ull);
        }
        l1_bytes_per_rank[(size_t) r] = avail_l1;
    }

    // Asymmetric EP=2 expert partition balanced for EXACT 50/50 dual-PCIe Gen5 L2 miss rate!
    const size_t ring_slots_cfg = 24;
    const size_t avg_slot_bytes = std::max<size_t>(1, total_moe_bytes / ((size_t) n_layers * (size_t) n_exp));
    const size_t ring_reserve_b = 2ull * ring_slots_cfg * (avg_slot_bytes + 512ull * 1024ull);
    std::vector<size_t> est_l1_per_layer((size_t) L, 0);
    for (int r = 0; r < L; ++r) {
        const size_t pin_b = (l1_bytes_per_rank[(size_t) r] > ring_reserve_b)
                                 ? (l1_bytes_per_rank[(size_t) r] - ring_reserve_b)
                                 : 0ull;
        est_l1_per_layer[(size_t) r] = pin_b / (avg_slot_bytes * (size_t) n_layers);
    }

    if (W == 1) {
        ds41_->ranks[0].exp_start = 0;
        ds41_->ranks[0].exp_end   = n_exp;
    } else if (is_usb4) {
        const int half_e = n_exp / 2;
        ds41_->ranks[0].exp_start = (comm_.global_rank(0) == 0) ? 0 : half_e;
        ds41_->ranks[0].exp_end   = (comm_.global_rank(0) == 0) ? half_e : n_exp;
    } else {
        // Equalize (owned_r - L1_r) EXACTLY across GPU[0] and GPU[1] so BOTH PCIe Gen5 x16 links carry 50/50 miss traffic!
        int split_e = (int) std::round(((double) n_exp + (double) est_l1_per_layer[0] - (double) est_l1_per_layer[1]) * 0.5);
        split_e = std::max(64, std::min(n_exp - 64, split_e));
        ds41_->ranks[0].exp_start = 0;
        ds41_->ranks[0].exp_end   = split_e;
        ds41_->ranks[1].exp_start = split_e;
        ds41_->ranks[1].exp_end   = n_exp;
    }

    // Desktop-safe bounded L2 Host RAM budget (NEVER mlocked, preserves >= 14 GiB MemAvailable for OS/KDE/apps!)
    const size_t mem_avail = ds41_read_mem_available_bytes();
    size_t os_reserve_gb = 14;
    if (const char * e = std::getenv("ROCMFPX_DS41_OS_RESERVE_GB")) {
        const int v = std::atoi(e);
        if (v >= 6 && v <= 64) os_reserve_gb = (size_t) v;
    }
    const size_t os_reserve = os_reserve_gb * 1024ull * 1024ull * 1024ull;
    size_t total_l2_budget = (mem_avail > os_reserve) ? (mem_avail - os_reserve) : (32ull * 1024 * 1024 * 1024);
    if (opts_.mem.moe_ram_cache_mb > 0) {
        const size_t req_l2 = opts_.mem.moe_ram_cache_mb * 1024ull * 1024ull;
        const size_t hard_cap = (mem_avail > os_reserve) ? (mem_avail - os_reserve) : req_l2;
        total_l2_budget = std::min(req_l2, hard_cap);
    }
    const size_t total_l1_sum = std::accumulate(l1_bytes_per_rank.begin(), l1_bytes_per_rank.end(), (size_t) 0);
    // In Zero-Duplication Exclusive mode, L2 ONLY holds non-L1 experts!
    // Compute exact post-L1 remaining bytes from pinned L1 expert count (excluding VRAM streaming rings + per-layer rounding)
    // so L2 is never clipped ~2 GiB short of 100.0% residency!
    size_t est_l1_exp_bytes = 0;
    for (int r = 0; r < L; ++r) {
        est_l1_exp_bytes += est_l1_per_layer[(size_t) r] * (size_t) n_layers * avg_slot_bytes;
    }
    const bool use_exclusive = (total_l1_sum + total_l2_budget >= (size_t) ((double) total_moe_bytes * 0.80));
    const size_t rounding_pad = (size_t) L * (size_t) n_layers * avg_slot_bytes + 512ull * 1024 * 1024;
    const size_t needed_l2   = (total_moe_bytes > est_l1_exp_bytes) ? (total_moe_bytes - est_l1_exp_bytes + rounding_pad) : (512ull * 1024 * 1024);
    if (use_exclusive) {
        total_l2_budget = std::min<size_t>(total_l2_budget, needed_l2);
    } else {
        total_l2_budget = std::min<size_t>(total_l2_budget, total_moe_bytes + (size_t) (512ull * 1024 * 1024));
    }

    // Split L2 RAM budget proportionally to EACH rank's post-L1 remaining experts so BOTH GPUs hit equal residency!
    std::vector<double> l2_weight((size_t) L, 1.0);
    double l2_weight_sum = 0.0;
    for (int r = 0; r < L; ++r) {
        const size_t n_own = (size_t) (ds41_->ranks[(size_t) r].exp_end - ds41_->ranks[(size_t) r].exp_start);
        const size_t rem = (use_exclusive && n_own > est_l1_per_layer[(size_t) r])
                               ? (n_own - est_l1_per_layer[(size_t) r])
                               : n_own;
        l2_weight[(size_t) r] = (double) std::max<size_t>(1, rem);
        l2_weight_sum += l2_weight[(size_t) r];
    }

    for (int r = 0; r < L; ++r) {
        Ds41Rank & dr = ds41_->ranks[r];
        dr.moe_cache = std::make_unique<MoEExpertCache>();
        const size_t rank_l2 = (size_t) ((double) total_l2_budget * (l2_weight[(size_t) r] / std::max(1.0, l2_weight_sum)));

        // Open O_DIRECT FDs for each GGUF shard needed by this rank
        dr.moe_direct_fds.assign(gguf_.num_shards(), -1);
        std::vector<bool> shard_dio(gguf_.num_shards(), false);
        for (size_t si = 0; si < gguf_.num_shards(); ++si) {
            bool dio = false;
            dr.moe_direct_fds[si] = fpx::open_read_direct(gguf_.shard_path((int) si).c_str(), dio);
            shard_dio[si] = dio;
        }
        std::vector<MoEExpertBacking> backing((size_t) n_layers);
        for (int il = 0; il < n_layers; ++il) {
            const std::string lp = "blk." + std::to_string(il) + ".";
            const GgufTensorInfo * tis[3] = {
                gguf_.find_tensor(lp + "ffn_gate_exps.weight"),
                gguf_.find_tensor(lp + "ffn_up_exps.weight"),
                gguf_.find_tensor(lp + "ffn_down_exps.weight"),
            };
            for (int p = 0; p < 3; ++p) {
                backing[(size_t) il].fd[p]        = dr.moe_direct_fds[(size_t) tis[p]->shard_idx];
                backing[(size_t) il].base_off[p]  = tis[p]->abs_offset;
                backing[(size_t) il].exp_bytes[p] = (size_t) tis[p]->ne[1] * row_nbytes(tis[p]->type, tis[p]->ne[0]);
                backing[(size_t) il].direct_io[p] = shard_dio[(size_t) tis[p]->shard_idx];
            }
        }
        const int n_io = (L > 1) ? 16 : 24;
        const bool ok_init = use_exclusive
            ? dr.moe_cache->init_exclusive(dr.device_id, backing, n_exp, dr.exp_start, dr.exp_end,
                                           l1_bytes_per_rank[(size_t) r], rank_l2, ring_slots_cfg, n_io)
            : dr.moe_cache->init(dr.device_id, backing, l1_bytes_per_rank[(size_t) r], rank_l2, 16, n_io);
        if (!ok_init) {
            std::fprintf(stderr, "rocmfpx[ds41]: MoEExpertCache init failed on GPU %d\n", dr.device_id);
            return false;
        }
        const auto st_c = dr.moe_cache->stats();
        const size_t total_owned_slots = (size_t) (dr.exp_end - dr.exp_start) * (size_t) n_layers;
        const size_t res_slots = use_exclusive ? (st_c.l1_capacity_slots + st_c.l2_capacity_slots) : st_c.l2_capacity_slots;
        std::fprintf(stderr,
                     "rocmfpx[ds41]: GPU[%d] EP=[%d..%d) (%s) | L1=%.2f GiB (%zu) | L2=%.2f GiB (%zu) | Resident=%.1f%%\n",
                     dr.device_id, dr.exp_start, dr.exp_end, use_exclusive ? "EXCLUSIVE" : "3-TIER",
                     (double) l1_bytes_per_rank[(size_t) r] / (1024.0 * 1024.0 * 1024.0), st_c.l1_capacity_slots,
                     (double) rank_l2 / (1024.0 * 1024.0 * 1024.0), st_c.l2_capacity_slots,
                     100.0 * std::min<double>(1.0, (double) res_slots / (double) total_owned_slots));
    }

    if (L > 1) start_rank_pool(L);

    // 5. Startup Parallel Sequential Preload into Exclusive L1 VRAM + L2 DDR5 RAM (0 NVMe misses during inference!)
    const char * skip_pre = std::getenv("ROCMFPX_DS41_NO_PRELOAD");
    if (!skip_pre || std::atoi(skip_pre) == 0) {
        const double tp0 = ds41_now_ms();
        std::fprintf(stderr, "rocmfpx[ds41]: Pre-warming MoE experts (%s) into L1 VRAM + L2 DDR5 RAM...\n",
                     use_exclusive ? "Zero-Dup Exclusive" : "3-Tier");
        auto load_rank_fn = [&](int r) {
            auto & dr = ds41_->ranks[r];
            (void) hipSetDevice(dr.device_id);
            std::vector<float> h_bias((size_t) n_exp, 0.0f);
            std::vector<int32_t> prio_eids;
            prio_eids.reserve((size_t) (dr.exp_end - dr.exp_start));
            for (int il = 0; il < n_layers; ++il) {
                if (use_exclusive) {
                    // Wave 11J: Preload highest router-bias experts into permanent L1 VRAM from Token 1!
                    prio_eids.clear();
                    for (int32_t e = dr.exp_start; e < dr.exp_end; ++e) prio_eids.push_back(e);
                    if (dr.layers[(size_t) il].exp_probs_b.ptr &&
                        hipMemcpy(h_bias.data(), dr.layers[(size_t) il].exp_probs_b.ptr,
                                  (size_t) n_exp * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess) {
                        std::stable_sort(prio_eids.begin(), prio_eids.end(),
                                         [&](int32_t a, int32_t b) { return h_bias[(size_t) a] > h_bias[(size_t) b]; });
                    }
                    (void) dr.moe_cache->preload_layer_exclusive(il, dr.exp_start, dr.exp_end, &prio_eids);
                } else {
                    const size_t l2_cap = dr.moe_cache->l2_capacity_for_layer(il);
                    const size_t l1_cap = dr.moe_cache->l1_capacity_for_layer(il);
                    const int32_t load_end = std::min<int32_t>(dr.exp_end, dr.exp_start + (int32_t) std::max(l2_cap, l1_cap));
                    if (load_end > dr.exp_start) {
                        (void) dr.moe_cache->preload_layer_range(il, dr.exp_start, load_end, l1_cap);
                    }
                }
            }
            dr.moe_cache->reset_stats();
        };
        if (L == 1) load_rank_fn(0);
        else parallel_ranks(load_rank_fn);

        // Wave 11J Freeze-Proof PCIe Gen5 L2 Zero-Copy Pinning:
        // Linux amdgpu/TTM caps pinned system pages at ttm.pages_limit (~50% RAM), AND
        // FOLL_LONGTERM pinned pages (hipHostRegisterMapped) + kernel GFP_NOFS/GFP_KERNEL
        // CANNOT reside inside CMA (`cma=34G`). Linux includes CmaFree inside MemAvailable,
        // so we MUST check TRUE non-CMA available RAM (`MemAvailable - CmaFree`)!
        // Register SERIALLY and INTERLEAVED across ranks ONLY when >= 16 GiB of TRUE
        // non-CMA RAM remains free AFTER all L2 allocation, capped at <= 65% of TTM & <= 35% of non-CMA RAM!
        const bool no_l2_pin = (std::getenv("ROCMFPX_NO_L2_PIN") && std::atoi(std::getenv("ROCMFPX_NO_L2_PIN")) != 0);
        if (use_exclusive && !no_l2_pin) {
            const double tr0 = ds41_now_ms();
            const size_t mem_tot   = ds41_read_mem_total_bytes();
            const size_t cma_tot   = ds41_read_cma_total_bytes();
            const size_t non_cma_tot = (mem_tot > cma_tot) ? (mem_tot - cma_tot) : 0;
            const size_t ttm_lim   = ds41_read_ttm_limit_bytes();
            const size_t cap_ttm   = (size_t) ((double) ttm_lim * 0.85);
            const size_t cap_ram   = (size_t) ((double) non_cma_tot * 0.68);
            size_t max_pin_global  = std::min(cap_ttm, cap_ram);
            if (const char * e = std::getenv("ROCMFPX_MAX_L2_PIN_GB")) {
                const double gb = std::atof(e);
                if (gb <= 0.0) max_pin_global = 0;
                else max_pin_global = std::min(max_pin_global, (size_t) (gb * 1024.0 * 1024.0 * 1024.0));
            }
            size_t min_non_cma_pin = 16ull * 1024 * 1024 * 1024;
            if (const char * e = std::getenv("ROCMFPX_L2_PIN_HEADROOM_GB")) {
                const int gb = std::atoi(e);
                if (gb >= 8 && gb <= 64) min_non_cma_pin = (size_t) gb * 1024ull * 1024ull * 1024ull;
            }
            const size_t pre_non_cma = ds41_read_non_cma_available_bytes();
            if (pre_non_cma < min_non_cma_pin || max_pin_global == 0) {
                std::fprintf(stderr,
                             "rocmfpx[ds41]: Skipping L2 Zero-Copy pin for desktop safety (NonCMA_Avail=%.2f GiB < %.0f GiB, CmaTotal=%.1f GiB; keeping L2 100%% movable!)\n",
                             (double) pre_non_cma / (1024.0 * 1024.0 * 1024.0),
                             (double) min_non_cma_pin / (1024.0 * 1024.0 * 1024.0),
                             (double) cma_tot / (1024.0 * 1024.0 * 1024.0));
            } else {
                size_t pinned_tot = 0;
                std::vector<int> pinned_layers((size_t) L, 0);
                std::vector<size_t> pinned_rank_b((size_t) L, 0);
                bool stopped = false;
                for (int il = 0; il < n_layers && !stopped; ++il) {
                    for (int r = 0; r < L && !stopped; ++r) {
                        auto & dr = ds41_->ranks[(size_t) r];
                        const size_t need_b = dr.moe_cache->layer_l2_bytes(il);
                        if (need_b == 0) continue;
                        const size_t cur_non_cma = ds41_read_non_cma_available_bytes();
                        if (pinned_tot + need_b > max_pin_global || cur_non_cma < min_non_cma_pin) {
                            stopped = true;
                            break;
                        }
                        const size_t got = dr.moe_cache->register_l2_layer_exclusive(il);
                        if (got == 0) {
                            stopped = true;
                            break;
                        }
                        pinned_tot += got;
                        pinned_rank_b[(size_t) r] += got;
                        pinned_layers[(size_t) r] += 1;
                    }
                }
                const size_t post_non_cma = ds41_read_non_cma_available_bytes();
                std::fprintf(stderr,
                             "rocmfpx[ds41]: Safe PCIe Gen5 L2 Zero-Copy pin: %.2f / %.2f GiB cap (TTM=%.2f GiB, NonCMA_Avail=%.1f GiB, %.1f s)",
                             (double) pinned_tot / (1024.0 * 1024.0 * 1024.0),
                             (double) max_pin_global / (1024.0 * 1024.0 * 1024.0),
                             (double) ttm_lim / (1024.0 * 1024.0 * 1024.0),
                             (double) post_non_cma / (1024.0 * 1024.0 * 1024.0),
                             (ds41_now_ms() - tr0) / 1000.0);
                for (int r = 0; r < L; ++r) {
                    std::fprintf(stderr, " | G%d=%d/%d (%.2f GiB)",
                                 ds41_->ranks[(size_t) r].device_id, pinned_layers[(size_t) r], n_layers,
                                 (double) pinned_rank_b[(size_t) r] / (1024.0 * 1024.0 * 1024.0));
                }
                std::fprintf(stderr, "\n");
            }
        }
        std::fprintf(stderr, "rocmfpx[ds41]: MoE pre-warm complete in %.1f s\n", (ds41_now_ms() - tp0) / 1000.0);
    }

    load_time_ms_ = ds41_now_ms() - t0;
    std::fprintf(stderr, "rocmfpx[ds41]: Loaded DeepSeek-V4.1-Flash-1214 (%d GPUs, ctx=%d, batch=%d, DSpark=%s, Engram=%s) in %.1f s\n",
                 W, opts_.max_seq_len, max_T, has_dspark ? "ON" : "OFF",
                 ds41_->has_engram ? "ON" : "OFF", load_time_ms_ / 1000.0);
    return true;
}

// =============================================================================
// Helper: DSpark Context Injection (main_hidden[0..n-1] -> 3-layer window ring)
// =============================================================================

void InferenceEngine::ds41_dspark_inject(int pos_start, int n_tokens, int feats_row_off) {
    if (!ds41_) return;
    auto & ds = ds41_->dspark;
    if (!ds.enabled || n_tokens <= 0) return;
    const ModelConfig & cfg = gguf_.config();
    const int r   = ds.owner_rank;
    const int D   = (int) cfg.n_embd;
    const int hd  = (int) cfg.head_dim_k; // 512
    const int rd  = (int) cfg.rope_dim;   // 64
    const int fcK = (int) ds.target_layers.size() * D;
    auto & rs     = ranks_[(size_t) r];
    auto & dr     = ds41_->ranks[(size_t) r];
    hipStream_t st = mem_.compute_stream(r);
    (void) hipSetDevice(dr.device_id);

    // main_x = enc_out_norm(fc(d_feats[feats_row_off .. feats_row_off + n_tokens]))
    const float * feats_ptr = ds.d_feats + (int64_t) feats_row_off * fcK;
    launch_linear(rs.kctx, ds.fc, feats_ptr, ds.d_main_x, n_tokens, nullptr, st, false, false, false);
    launch_ds41_rmsnorm(ds.d_main_x, (const float *) ds.enc_out_norm.ptr, ds.d_main_x, n_tokens, D, cfg.rms_eps, st);

    for (int l = 0; l < ds.n_layers; ++l) {
        auto & dl = ds.layers[(size_t) l];
        launch_linear(rs.kctx, dl.w_kv, ds.d_main_x, ds.d_main_kv, n_tokens, nullptr, st, false, false, false);
        launch_ds41_rmsnorm(ds.d_main_kv, (const float *) dl.kv_a_norm.ptr, ds.d_main_kv, n_tokens, hd, cfg.rms_eps, st);
        launch_ds41_rope_interleaved(ds.d_main_kv, dr.d_cos_swa, dr.d_sin_swa, n_tokens, 1, hd, rd, pos_start, 1, false, st);
        launch_ds41_kv_ring_store(ds.d_main_kv, dl.window_ring_f16, n_tokens, hd, pos_start, ds.window_size, st);
    }
    ds.ring_end_pos = pos_start + n_tokens - 1;
}

// =============================================================================
// Forward Pass: DeepSeek-V4.1-Flash-1214 (1-GPU & 2-GPU TP + Asymmetric EP=2!)
// =============================================================================

bool InferenceEngine::forward_chunk_deepseek41(const int32_t * token_ids, int n_tokens, int pos,
                                               std::vector<int32_t> & out_argmax,
                                               bool compute_all_logits, bool skip_argmax_sync) {
    if (!ds41_ || n_tokens <= 0) return false;
    const ModelConfig & cfg = gguf_.config();
    const int W        = comm_.world_size();
    const int L        = (int) ds41_->ranks.size();
    const bool is_usb4 = comm_.is_usb4_distributed();

    // Dual-USB4 TP=2 Coordinator: dispatch FORWARD command + tokens to Rank 1 worker before starting compute!
    if (is_usb4 && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd   = (uint32_t) DistCmdType::FORWARD;
        hdr.arg0  = pos;
        hdr.arg1  = n_tokens;
        hdr.flags = (compute_all_logits ? 1u : 0u) | (ds41_->verify_mode ? 4u : 0u);
        if (!comm_.ctrl().send_cmd(hdr, token_ids, (size_t) n_tokens * sizeof(int32_t))) {
            std::fprintf(stderr, "rocmfpx[ds41]: failed sending FORWARD command to USB4 worker\n");
            return false;
        }
    }
    const int D        = (int) cfg.n_embd;         // 5120
    const int hc       = (int) cfg.hc_count;       // 4
    const int n_layers = (int) cfg.n_layer;        // 40
    const int hd       = (int) cfg.head_dim_k;     // 512
    const int rd       = (int) cfg.rope_dim;       // 64
    const int q_lora   = (int) cfg.q_lora_rank;    // 1280
    const int o_rank   = (int) (cfg.o_lora_rank > 0 ? cfg.o_lora_rank : 1024);
    const int idx_dim  = (int) (cfg.index_head_dim > 0 ? cfg.index_head_dim : 128);
    const int idx_h_g  = (int) (cfg.index_n_heads > 0 ? cfg.index_n_heads : 32);
    const int idx_topk = (int) (cfg.index_topk > 0 ? cfg.index_topk : 512);
    const int n_exp    = (int) cfg.n_expert;       // 384
    const int top_k    = (int) cfg.n_expert_used;  // 6
    const int d_ff_exp = (int) cfg.n_ff_exp;       // 2304
    const int win_size = (int) (cfg.sliding_window > 0 ? cfg.sliding_window : 128);
    const float attn_scale = 1.0f / std::sqrt((float) hd);
    const int cand_blk     = std::max(1, (int) cfg.candidate_block_size);
    const int eng_sub_T    = (ds41_->max_batch_tokens >= 2048) ? 1024 : std::min(ds41_->max_batch_tokens, 256);
    const int idx_sub_T    = std::min(ds41_->max_batch_tokens, 256);
    const int ds_cap_run   = ds41_->dspark.enabled
                               ? std::min(ds41_->max_batch_tokens, std::max(ds41_->dspark.window_size, ds41_->max_verify_T))
                               : 0;
    const int ds_n         = ds41_->dspark.enabled ? std::min(n_tokens, ds_cap_run) : 0;
    const int ds_beg       = n_tokens - ds_n;
    const bool in_verify   = ds41_->verify_mode && (n_tokens <= ds41_->max_verify_T);
    const bool do_commit   = !in_verify;

    if (in_verify) {
        ds41_->verify_start_pos = pos;
        ds41_->verify_n_tokens  = n_tokens;
    }

    // 0. Wave 11E Async Overlapped Engram (layers [1, 14] on CPU background thread!):
    //    Layer 1 embeddings compute in parallel with Embed + Layer 0,
    //    and Layer 14 embeddings compute in parallel with Layers 1..13 (~0 ms exposed latency!).
    std::atomic<bool> engram_ready[2] = { false, false };
    std::thread engram_thr;
    struct EngramJoinGuard {
        std::thread & t;
        ~EngramJoinGuard() { if (t.joinable()) t.join(); }
    } engram_guard{ engram_thr };

    if (ds41_->has_engram) {
        if (ds41_->engram_comp_hist.size() < (size_t) (pos + n_tokens)) {
            ds41_->engram_comp_hist.resize((size_t) (pos + n_tokens), ds41_->engram_pad_compressed);
        }
        for (int t = 0; t < n_tokens; ++t) {
            const int32_t tid = token_ids[t];
            ds41_->engram_comp_hist[(size_t) (pos + t)] =
                (tid >= 0 && (size_t) tid < cfg.engram_token_map.size())
                    ? cfg.engram_token_map[(size_t) tid]
                    : ds41_->engram_pad_compressed;
        }
        engram_thr = std::thread([&]() {
            const double te0 = ds41_now_ms();
            const int n_ng    = (int) cfg.ple_ngram_size;      // 4
            const int n_h_ng  = (int) cfg.ple_heads_per_ngram; // 8
            const int cols_pl = (n_ng - 1) * n_h_ng;           // 24
            const int hdim    = (int) cfg.ple_head_dim;        // 256
            std::vector<uint64_t> row_ids((size_t) n_tokens * (size_t) cols_pl);
            std::vector<const void *> row_ptrs((size_t) n_tokens * (size_t) cols_pl, nullptr);

            for (size_t li = 0; li < cfg.ple_layers.size() && li < 2; ++li) {
                if (ds41_->strix_engram_sharded) {
                    const int h_beg = ds41_->strix_engram_head_start[li];
                    const int h_cnt = ds41_->strix_engram_n_heads[li];
                    const uint64_t fr_base = ds41_->strix_engram_first_row[li];
                    if (h_cnt <= 0 || ds41_->strix_engram_fds[li] < 0) {
                        engram_ready[li].store(true, std::memory_order_release);
                        continue;
                    }
                    std::vector<uint64_t> loc_ids((size_t) n_tokens * (size_t) h_cnt);
                    std::vector<const void *> loc_ptrs((size_t) n_tokens * (size_t) h_cnt, nullptr);
                    for (int t = 0; t < n_tokens; ++t) {
                        const int p = pos + t;
                        int64_t toks[8];
                        for (int sh = 0; sh < n_ng; ++sh) {
                            toks[sh] = (p >= sh) ? (int64_t) ds41_->engram_comp_hist[(size_t) (p - sh)]
                                                 : (int64_t) ds41_->engram_pad_compressed;
                        }
                        uint64_t rolling = (uint64_t) toks[0] * cfg.ple_multipliers[li * (size_t) n_ng + 0];
                        for (int i = 1; i < n_ng; ++i) {
                            rolling ^= (uint64_t) toks[i] * cfg.ple_multipliers[li * (size_t) n_ng + (size_t) i];
                            for (int h = 0; h < n_h_ng; ++h) {
                                const int col = (i - 1) * n_h_ng + h;
                                if (col < h_beg || col >= h_beg + h_cnt) continue;
                                const int gcol = (int) li * cols_pl + col;
                                const uint64_t pr  = cfg.ple_head_vocab_sizes[(size_t) gcol];
                                const uint64_t off = cfg.ple_head_offsets[(size_t) gcol];
                                loc_ids[(size_t) t * (size_t) h_cnt + (size_t) (col - h_beg)] = ((rolling % pr) + off) - fr_base;
                            }
                        }
                    }
                    ds41_->strix_engram_cache[li]->get_rows_batch(loc_ids.data(), loc_ids.size(), loc_ptrs.data());
                    float * dst_base = ds41_->h_engram_pinned[li];
                    const size_t n_rows = loc_ids.size();
                    if (n_rows >= 512) {
                        const int n_th = std::min<int>(16, std::max<int>(2, (int) std::thread::hardware_concurrency() / 4));
                        std::vector<std::thread> dth;
                        const size_t chunk_r = (n_rows + (size_t) n_th - 1) / (size_t) n_th;
                        for (int ti = 0; ti < n_th; ++ti) {
                            const size_t r0 = (size_t) ti * chunk_r;
                            const size_t r1 = std::min(n_rows, r0 + chunk_r);
                            if (r0 >= r1) break;
                            dth.emplace_back([&, r0, r1]() {
                                for (size_t k = r0; k < r1; ++k) {
                                    float * out_r = dst_base + k * 256u;
                                    if (loc_ptrs[k]) ds41_dequant_engram_row264((const uint8_t *) loc_ptrs[k], out_r);
                                    else             std::memset(out_r, 0, 256u * sizeof(float));
                                }
                            });
                        }
                        for (auto & th : dth) th.join();
                    } else {
                        float tmp_row[256];
                        for (size_t k = 0; k < n_rows; ++k) {
                            if (loc_ptrs[k]) {
                                ds41_dequant_engram_row264((const uint8_t *) loc_ptrs[k], tmp_row);
                                std::memcpy(dst_base + k * 256u, tmp_row, 256u * sizeof(float));
                            } else {
                                std::memset(dst_base + k * 256u, 0, 256u * sizeof(float));
                            }
                        }
                    }
                    engram_ready[li].store(true, std::memory_order_release);
                    continue;
                }
                for (int t = 0; t < n_tokens; ++t) {
                    const int p = pos + t;
                    int64_t toks[8];
                    for (int sh = 0; sh < n_ng; ++sh) {
                        toks[sh] = (p >= sh) ? (int64_t) ds41_->engram_comp_hist[(size_t) (p - sh)]
                                             : (int64_t) ds41_->engram_pad_compressed;
                    }
                    uint64_t rolling = (uint64_t) toks[0] * cfg.ple_multipliers[li * (size_t) n_ng + 0];
                    for (int i = 1; i < n_ng; ++i) {
                        rolling ^= (uint64_t) toks[i] * cfg.ple_multipliers[li * (size_t) n_ng + (size_t) i];
                        for (int h = 0; h < n_h_ng; ++h) {
                            const int col  = (i - 1) * n_h_ng + h;
                            const int gcol = (int) li * cols_pl + col;
                            const uint64_t pr  = cfg.ple_head_vocab_sizes[(size_t) gcol];
                            const uint64_t off = cfg.ple_head_offsets[(size_t) gcol];
                            row_ids[(size_t) t * cols_pl + col] = (rolling % pr) + off;
                        }
                    }
                }
                ple_ssd_cache_.get_rows_batch(row_ids.data(), row_ids.size(), row_ptrs.data());
                const size_t n_rows = row_ids.size();
                if (ds41_->engram_gpu_q5k) {
                    // Wave 11L Zero-Fault GPU-Dequant Engram: pack raw 176B Q5_K rows directly (5.8x smaller, 0 CPU dequant!)
                    uint8_t * raw_dst = ds41_->h_engram_raw_pinned[li];
                    if (n_rows >= 1024) {
                        const int n_th = std::min<int>(16, std::max<int>(2, (int) std::thread::hardware_concurrency() / 4));
                        std::vector<std::thread> dth;
                        dth.reserve((size_t) n_th);
                        const size_t chunk_r = (n_rows + (size_t) n_th - 1) / (size_t) n_th;
                        for (int ti = 0; ti < n_th; ++ti) {
                            const size_t r0 = (size_t) ti * chunk_r;
                            const size_t r1 = std::min(n_rows, r0 + chunk_r);
                            if (r0 >= r1) break;
                            dth.emplace_back([&, r0, r1]() {
                                for (size_t k = r0; k < r1; ++k) {
                                    uint8_t * dst_r = raw_dst + k * 176u;
                                    if (row_ptrs[k]) std::memcpy(dst_r, row_ptrs[k], 176u);
                                    else             std::memset(dst_r, 0, 176u);
                                }
                            });
                        }
                        for (auto & th : dth) th.join();
                    } else {
                        for (size_t k = 0; k < n_rows; ++k) {
                            uint8_t * dst_r = raw_dst + k * 176u;
                            if (row_ptrs[k]) std::memcpy(dst_r, row_ptrs[k], 176u);
                            else             std::memset(dst_r, 0, 176u);
                        }
                    }
                } else {
                    float * dst_base = ds41_->h_engram_pinned[li];
                    if (n_rows >= 512) {
                        // Wave 11J: Parallel CPU dequant into cached RAM -> streaming memcpy into WC pinned!
                        std::vector<float> cached_buf(n_rows * (size_t) hdim);
                        const int n_th = std::min<int>(16, std::max<int>(2, (int) std::thread::hardware_concurrency() / 4));
                        std::vector<std::thread> dth;
                        dth.reserve((size_t) n_th);
                        const size_t chunk_r = (n_rows + (size_t) n_th - 1) / (size_t) n_th;
                        for (int ti = 0; ti < n_th; ++ti) {
                            const size_t r0 = (size_t) ti * chunk_r;
                            const size_t r1 = std::min(n_rows, r0 + chunk_r);
                            if (r0 >= r1) break;
                            dth.emplace_back([&, r0, r1]() {
                                for (size_t k = r0; k < r1; ++k) {
                                    float * out_r = cached_buf.data() + k * (size_t) hdim;
                                    if (row_ptrs[k]) {
                                        ds41_dequant_engram_row(ple_table_type_, (const uint8_t *) row_ptrs[k], out_r, hdim);
                                    } else {
                                        std::memset(out_r, 0, (size_t) hdim * sizeof(float));
                                    }
                                }
                                std::memcpy(dst_base + r0 * (size_t) hdim,
                                            cached_buf.data() + r0 * (size_t) hdim,
                                            (r1 - r0) * (size_t) hdim * sizeof(float));
                            });
                        }
                        for (auto & th : dth) th.join();
                    } else {
                        float tmp_row[512];
                        for (size_t k = 0; k < n_rows; ++k) {
                            if (row_ptrs[k]) {
                                if (hdim <= 512) {
                                    ds41_dequant_engram_row(ple_table_type_, (const uint8_t *) row_ptrs[k], tmp_row, hdim);
                                    std::memcpy(dst_base + k * (size_t) hdim, tmp_row, (size_t) hdim * sizeof(float));
                                } else {
                                    ds41_dequant_engram_row(ple_table_type_, (const uint8_t *) row_ptrs[k],
                                                            dst_base + k * (size_t) hdim, hdim);
                                }
                            } else {
                                std::memset(dst_base + k * (size_t) hdim, 0, (size_t) hdim * sizeof(float));
                            }
                        }
                    }
                }
                engram_ready[li].store(true, std::memory_order_release);
            }
            ds41_->prof_engram_ms += (ds41_now_ms() - te0);
        });
    } else {
        engram_ready[0].store(true, std::memory_order_release);
        engram_ready[1].store(true, std::memory_order_release);
    }

    // 1. Upload tokens, embed lookup, and expand to 4 mHC copies on all ranks
    std::vector<hipStream_t> streams((size_t) L);
    for (int r = 0; r < L; ++r) streams[(size_t) r] = mem_.compute_stream(r);

    auto run_all_ranks = [&](const std::function<void(int)> & fn) {
        if (L == 1) fn(0);
        else parallel_ranks(fn);
    };

    const bool do_prof = (std::getenv("ROCMFPX_PROFILE") != nullptr);
    const int n_logit_rows = compute_all_logits ? n_tokens : 1;
    const int row_off      = compute_all_logits ? 0 : (n_tokens - 1);

    // Monotonic P2P AllReduce epoch + sequential slot counter (guarantees strict double-buffer parity!)
    const uint32_t ar_epoch = ++ds41_->p2p_epoch;
    const bool use_single_loop =
        !do_prof && !is_usb4 && !ds41_->strix_direct_moe && (n_tokens <= 16) &&
        ((W == 1) ||
         (W == 2 && L == 2 && ds41_->use_p2p_ar &&
          (size_t) n_tokens * (size_t) std::max(D, pos + n_tokens) <= ds41_->p2p_cap_elems));

    // Shared helper for Split L1-Hit Compute + Overlapped L2 H2D MoE (T <= 16 decode/verify hot path!)
    auto run_moe_decode_rank = [&](int r, int il, double * out_fetch_ms, double * out_moegpu_ms) {
        auto & rs = ranks_[(size_t) r];
        auto & dr = ds41_->ranks[(size_t) r];
        auto & dl = dr.layers[(size_t) il];
        hipStream_t st = streams[(size_t) r];

        const int n_entries = n_tokens * top_k;
        int32_t local_eids[96];
        int     local_entry_idx[96];
        int     n_loc = 0;
        for (int e = 0; e < n_entries; ++e) {
            const int32_t eid = dr.h_topk_ids[e];
            if (eid >= dr.exp_start && eid < dr.exp_end) {
                local_eids[n_loc]      = eid;
                local_entry_idx[n_loc] = e;
                ++n_loc;
            }
        }
        if (n_loc == 0) return;

        if (dr.moe_cache->is_exclusive()) {
            const bool is_trellis_swiz = dl.exp_is_swiz &&
                (dl.exp_gate_type == TensorType::Q1_5_ROCMFPX || dl.exp_gate_type == TensorType::Q2_T_ROCMFPX) &&
                (dl.exp_down_type == TensorType::Q1_5_ROCMFPX || dl.exp_down_type == TensorType::Q2_T_ROCMFPX);
            const bool is_ggml_dedup = !is_trellis_swiz && !dl.exp_is_swiz &&
                (dl.exp_gate_type == dl.exp_up_type) &&
                is_ggml_moe_quant(dl.exp_gate_type) && is_ggml_moe_quant(dl.exp_down_type) &&
                (n_tokens <= 16);

            // Wave 11J/11L Pinned PCIe Gen5 L2 Decode Mode:
            //   ROCMFPX_DS41_ZC_L2=1 (default): Registered L2 experts with cnt <= 4 go 4-token dedup shader Zero-Copy;
            //                         cnt > 4 or unpinned L2 layers use overlapped 94.2 GB/s hardware SDMA H2D!
            //   ROCMFPX_DS41_ZC_L2=0 : Overlapped L1 compute + hardware SDMA hipMemcpyAsync -> GDDR6 ring for all L2
            //   ROCMFPX_DS41_ZC_L2=2 : ALL registered L2 experts read directly via shader Zero-Copy over PCIe Gen5
            static const int zc_mode = []() {
                if (const char * e = std::getenv("ROCMFPX_DS41_ZC_L2")) return std::atoi(e);
                return 1;
            }();
            static const int zc_max_cnt = []() {
                if (const char * e = std::getenv("ROCMFPX_DS41_ZC_MAX_CNT")) return std::atoi(e);
                return 4; // Matches 4-token (c0 += 4) dedup pass -> 1x PCIe read for cnt <= 4!
            }();

            auto dispatch_dedup = [&](int pass_idx, const int32_t * eids, const int * ent_idxs,
                                      const MoEExpertPtrs * ptrs, int n_items, bool reuse_q8_flag) {
                Ds41MoeUniqDesc * h_u = dr.h_uniq_descs[pass_idx];
                int32_t uniq_eid[96];
                int n_uniq = 0;
                for (int k = 0; k < n_items; ++k) {
                    const int32_t eid = eids[k];
                    const int ent     = ent_idxs[k];
                    const int tok     = ent / top_k;
                    int ui = -1;
                    for (int u = 0; u < n_uniq; ++u) {
                        if (uniq_eid[u] == eid && h_u[u].cnt < 16) { ui = u; break; }
                    }
                    if (ui < 0) {
                        ui = n_uniq++;
                        uniq_eid[ui] = eid;
                        h_u[ui].gate = ptrs[k].gate;
                        h_u[ui].up   = ptrs[k].up;
                        h_u[ui].down = ptrs[k].down;
                        h_u[ui].cnt  = 0;
                        h_u[ui]._pad = 0;
                    }
                    const int c = h_u[ui].cnt++;
                    h_u[ui].entries[c] = ent;
                    h_u[ui].toks[c]    = tok;
                }
                if (n_uniq <= 0) return;
                (void) hipMemcpyAsync(dr.d_uniq_descs[pass_idx], h_u, (size_t) n_uniq * sizeof(Ds41MoeUniqDesc),
                                      hipMemcpyHostToDevice, st);
                if (is_trellis_swiz) {
                    (void) launch_ds41_trellis_moe_dedup_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                             dr.d_uniq_descs[pass_idx], n_uniq,
                                                             dr.d_norm, dr.d_sub_out,
                                                             n_tokens, D, d_ff_exp, top_k, st,
                                                             reuse_q8_flag, /*accumulate_y=*/true, cfg.swiglu_limit);
                } else {
                    (void) launch_ggml_moe_dedup_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                     dr.d_uniq_descs[pass_idx], n_uniq,
                                                     dr.d_norm, dr.d_sub_out,
                                                     n_tokens, D, d_ff_exp, top_k, st,
                                                     reuse_q8_flag, /*accumulate_y=*/true,
                                                     /*use_geglu=*/false, cfg.swiglu_limit);
                }
            };

            // Use unified deduplicated + overlapped L1/L2 path for ALL Trellis swizzled AND GGML/Unsloth layers!
            // Registered layers get 94.2 GB/s hardware SDMA H2D overlapped with L1 compute (or optional shader ZC)!
            if (is_trellis_swiz || is_ggml_dedup) {
                MoEExpertPtrs tier_ptrs[96];
                uint8_t       tiers[96];
                dr.moe_cache->lookup_l1_or_zc_exclusive(il, local_eids, (size_t) n_loc, tier_ptrs, tiers);

                // Count per-expert multiplicity for hybrid ZC_L2=1 mode
                int eid_cnt[96];
                if (zc_mode == 1) {
                    for (int k = 0; k < n_loc; ++k) {
                        int c = 0;
                        for (int j = 0; j < n_loc; ++j) if (local_eids[j] == local_eids[k]) ++c;
                        eid_cnt[k] = c;
                    }
                }

                int32_t fast_eids[96], miss_eids[96];
                int     fast_ent[96],  miss_ent[96];
                MoEExpertPtrs fast_ptrs[96];
                int n_fast = 0, n_miss = 0;
                for (int k = 0; k < n_loc; ++k) {
                    const bool go_fast = (tiers[k] == 1) || (zc_mode > 0 && tiers[k] == 2 && (zc_mode >= 2 || eid_cnt[k] <= zc_max_cnt));
                    if (go_fast) {
                        fast_eids[n_fast] = local_eids[k];
                        fast_ent[n_fast]  = local_entry_idx[k];
                        fast_ptrs[n_fast] = tier_ptrs[k];
                        ++n_fast;
                    } else {
                        miss_eids[n_miss] = local_eids[k];
                        miss_ent[n_miss]  = local_entry_idx[k];
                        ++n_miss;
                    }
                }
                bool q8_done = false;
                // Deduplicate miss_eids so repeated experts across speculative tokens transfer ONCE over PCIe!
                int32_t uniq_miss_eids[96];
                int     miss_to_uniq[96];
                int     n_uniq_miss = 0;
                for (int k = 0; k < n_miss; ++k) {
                    const int32_t eid = miss_eids[k];
                    int ui = -1;
                    for (int u = 0; u < n_uniq_miss; ++u) {
                        if (uniq_miss_eids[u] == eid) { ui = u; break; }
                    }
                    if (ui < 0) {
                        ui = n_uniq_miss++;
                        uniq_miss_eids[ui] = eid;
                    }
                    miss_to_uniq[k] = ui;
                }
                // Overlap L1 compute with L2 H2D optimally for BOTH registered (non-blocking async DMA)
                // and unpinned pageable L2 (blocking CPU staging copy -> launch L1 GPU compute FIRST so GPU works while CPU copies!):
                const bool l2_async = dr.moe_cache->is_layer_l2_registered(il);
                MoEExpertPtrs uniq_ptrs0[24];
                int bank0 = -1;
                const int cnt0 = std::min(24, n_uniq_miss);
                if (l2_async && cnt0 > 0) {
                    const double tf0 = out_fetch_ms ? ds41_now_ms() : 0.0;
                    bank0 = dr.moe_cache->prefetch_experts_exclusive(il, uniq_miss_eids, (size_t) cnt0, uniq_ptrs0);
                    if (out_fetch_ms) *out_fetch_ms += ds41_now_ms() - tf0;
                }
                if (n_fast > 0) {
                    const double tg0 = out_moegpu_ms ? ds41_now_ms() : 0.0;
                    dispatch_dedup(0, fast_eids, fast_ent, fast_ptrs, n_fast, false);
                    q8_done = true;
                    if (out_moegpu_ms) { (void) hipStreamSynchronize(st); *out_moegpu_ms += ds41_now_ms() - tg0; }
                }
                if (!l2_async && cnt0 > 0) {
                    const double tf0 = out_fetch_ms ? ds41_now_ms() : 0.0;
                    bank0 = dr.moe_cache->prefetch_experts_exclusive(il, uniq_miss_eids, (size_t) cnt0, uniq_ptrs0);
                    if (out_fetch_ms) *out_fetch_ms += ds41_now_ms() - tf0;
                }
                if (n_uniq_miss > 0) {
                    for (int uoff = 0; uoff < n_uniq_miss; uoff += 24) {
                        const int ucnt = std::min(24, n_uniq_miss - uoff);
                        MoEExpertPtrs slice_uniq_ptrs[24];
                        int bank = -1;
                        if (uoff == 0) {
                            bank = bank0;
                            for (int i = 0; i < ucnt; ++i) slice_uniq_ptrs[i] = uniq_ptrs0[i];
                        } else {
                            // Ensure prior pass's descriptor upload finished before reusing h_uniq_descs[1]
                            (void) hipStreamSynchronize(st);
                            const double tf0 = out_fetch_ms ? ds41_now_ms() : 0.0;
                            bank = dr.moe_cache->prefetch_experts_exclusive(il, uniq_miss_eids + uoff, (size_t) ucnt, slice_uniq_ptrs);
                            if (out_fetch_ms) *out_fetch_ms += ds41_now_ms() - tf0;
                        }
                        if (bank < 0) continue;
                        dr.moe_cache->wait_prefetched_exclusive(bank, st);
                        int32_t s_eids[96];
                        int     s_ents[96];
                        MoEExpertPtrs s_ptrs[96];
                        int ns = 0;
                        for (int k = 0; k < n_miss; ++k) {
                            const int ui = miss_to_uniq[k];
                            if (ui >= uoff && ui < uoff + ucnt) {
                                s_eids[ns] = miss_eids[k];
                                s_ents[ns] = miss_ent[k];
                                s_ptrs[ns] = slice_uniq_ptrs[ui - uoff];
                                ++ns;
                            }
                        }
                        if (ns > 0) {
                            const double tg0 = out_moegpu_ms ? ds41_now_ms() : 0.0;
                            dispatch_dedup(1, s_eids, s_ents, s_ptrs, ns, q8_done);
                            q8_done = true;
                            if (out_moegpu_ms) { (void) hipStreamSynchronize(st); *out_moegpu_ms += ds41_now_ms() - tg0; }
                        }
                        dr.moe_cache->release_prefetched_exclusive(bank, st);
                    }
                }
                return;
            }

            // Classic Split L1/L2 Registered-H2D Path (94.2 GB/s dual PCIe Gen5 H2D when registered!):
            MoEExpertPtrs l1_ptrs[96];
            uint8_t       is_hit[96];
            dr.moe_cache->lookup_l1_exclusive(il, local_eids, (size_t) n_loc, l1_ptrs, is_hit);

            int n_l1 = 0, n_miss = 0;
            int32_t miss_eids[96];
            int     miss_entry_idx[96];
            for (int e = 0; e < n_entries; ++e) {
                dr.h_exp_g_ptrs[e]  = nullptr;
                dr.h_exp_u_ptrs[e]  = nullptr;
                dr.h_exp_d_ptrs[e]  = nullptr;
                dr.h_exp_g_ptrs2[e] = nullptr;
                dr.h_exp_u_ptrs2[e] = nullptr;
                dr.h_exp_d_ptrs2[e] = nullptr;
            }
            for (int k = 0; k < n_loc; ++k) {
                const int e = local_entry_idx[k];
                if (is_hit[k]) {
                    dr.h_exp_g_ptrs[e] = l1_ptrs[k].gate;
                    dr.h_exp_u_ptrs[e] = l1_ptrs[k].up;
                    dr.h_exp_d_ptrs[e] = l1_ptrs[k].down;
                    ++n_l1;
                } else {
                    miss_eids[n_miss]      = local_eids[k];
                    miss_entry_idx[n_miss] = e;
                    ++n_miss;
                }
            }

            int32_t l1_eids[96];
            int     l1_ent[96];
            MoEExpertPtrs l1_hit_ptrs[96];
            int n_l1_d = 0;
            if (is_trellis_swiz) {
                for (int k = 0; k < n_loc; ++k) {
                    if (is_hit[k]) {
                        l1_eids[n_l1_d]     = local_eids[k];
                        l1_ent[n_l1_d]      = local_entry_idx[k];
                        l1_hit_ptrs[n_l1_d] = l1_ptrs[k];
                        ++n_l1_d;
                    }
                }
            }

            // Start L2 H2D DMA FIRST (or overlapped with L1 compute!) when both L1 and misses exist!
            bool q8_done = false;
            if (n_l1 > 0) {
                const double tg0 = out_moegpu_ms ? ds41_now_ms() : 0.0;
                if (is_trellis_swiz) {
                    dispatch_dedup(0, l1_eids, l1_ent, l1_hit_ptrs, n_l1_d, false);
                } else {
                    (void) hipMemcpyAsync(dr.d_exp_g_ptrs, dr.h_exp_g_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                    (void) hipMemcpyAsync(dr.d_exp_u_ptrs, dr.h_exp_u_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                    (void) hipMemcpyAsync(dr.d_exp_d_ptrs, dr.h_exp_d_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                    (void) launch_ggml_moe_experts_ptrs_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                            dr.d_exp_g_ptrs, dr.d_exp_u_ptrs, dr.d_exp_d_ptrs,
                                                            dr.d_norm, dr.d_sub_out, n_tokens, D, d_ff_exp, top_k, st,
                                                            /*reuse_q8=*/false, /*accumulate_y=*/true,
                                                            /*use_geglu=*/false, cfg.swiglu_limit);
                }
                q8_done = true;
                if (out_moegpu_ms) { (void) hipStreamSynchronize(st); *out_moegpu_ms += ds41_now_ms() - tg0; }
            }
            if (n_miss > 0) {
                // Deduplicate miss_eids so repeated L2 experts transfer ONCE over PCIe and every slice <= 24 ring slots!
                int32_t uniq_miss_eids[96];
                int     miss_to_uniq[96];
                int     n_uniq_miss = 0;
                for (int k = 0; k < n_miss; ++k) {
                    const int32_t eid = miss_eids[k];
                    int ui = -1;
                    for (int u = 0; u < n_uniq_miss; ++u) {
                        if (uniq_miss_eids[u] == eid) { ui = u; break; }
                    }
                    if (ui < 0) {
                        ui = n_uniq_miss++;
                        uniq_miss_eids[ui] = eid;
                    }
                    miss_to_uniq[k] = ui;
                }
                for (int uoff = 0; uoff < n_uniq_miss; uoff += 24) {
                    if (uoff > 0) {
                        // Ensure prior slice's H2D pointer-table upload & kernel finish before reusing h_exp_*_ptrs2!
                        (void) hipStreamSynchronize(st);
                    }
                    const int ucnt = std::min(24, n_uniq_miss - uoff);
                    MoEExpertPtrs uniq_ptrs[24];
                    const double tf0 = out_fetch_ms ? ds41_now_ms() : 0.0;
                    const bool ok_f = dr.moe_cache->fetch_experts(il, uniq_miss_eids + uoff, (size_t) ucnt, st, uniq_ptrs, /*skip_freq_inc=*/true);
                    if (out_fetch_ms) *out_fetch_ms += ds41_now_ms() - tf0;
                    if (ok_f) {
                        const double tg0 = out_moegpu_ms ? ds41_now_ms() : 0.0;
                        if (is_trellis_swiz) {
                            int32_t s_eids[96];
                            int     s_ents[96];
                            MoEExpertPtrs s_ptrs[96];
                            int ns = 0;
                            for (int k = 0; k < n_miss; ++k) {
                                const int ui = miss_to_uniq[k];
                                if (ui >= uoff && ui < uoff + ucnt) {
                                    s_eids[ns] = miss_eids[k];
                                    s_ents[ns] = miss_entry_idx[k];
                                    s_ptrs[ns] = uniq_ptrs[ui - uoff];
                                    ++ns;
                                }
                            }
                            if (ns > 0) dispatch_dedup(1, s_eids, s_ents, s_ptrs, ns, q8_done);
                        } else {
                            for (int e = 0; e < n_entries; ++e) {
                                dr.h_exp_g_ptrs2[e] = nullptr;
                                dr.h_exp_u_ptrs2[e] = nullptr;
                                dr.h_exp_d_ptrs2[e] = nullptr;
                            }
                            for (int k = 0; k < n_miss; ++k) {
                                const int ui = miss_to_uniq[k];
                                if (ui >= uoff && ui < uoff + ucnt) {
                                    const int e = miss_entry_idx[k];
                                    dr.h_exp_g_ptrs2[e] = uniq_ptrs[ui - uoff].gate;
                                    dr.h_exp_u_ptrs2[e] = uniq_ptrs[ui - uoff].up;
                                    dr.h_exp_d_ptrs2[e] = uniq_ptrs[ui - uoff].down;
                                }
                            }
                            (void) hipMemcpyAsync(dr.d_exp_g_ptrs2, dr.h_exp_g_ptrs2, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                            (void) hipMemcpyAsync(dr.d_exp_u_ptrs2, dr.h_exp_u_ptrs2, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                            (void) hipMemcpyAsync(dr.d_exp_d_ptrs2, dr.h_exp_d_ptrs2, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
                            (void) launch_ggml_moe_experts_ptrs_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                                    dr.d_exp_g_ptrs2, dr.d_exp_u_ptrs2, dr.d_exp_d_ptrs2,
                                                                    dr.d_norm, dr.d_sub_out, n_tokens, D, d_ff_exp, top_k, st,
                                                                    q8_done, /*accumulate_y=*/true,
                                                                    /*use_geglu=*/false, cfg.swiglu_limit);
                        }
                        q8_done = true;
                        if (out_moegpu_ms) { (void) hipStreamSynchronize(st); *out_moegpu_ms += ds41_now_ms() - tg0; }
                    }
                }
            }
            return;
        }

        // Non-exclusive 3-tier fallback: deduplicate & chunk strictly within l1_capacity_for_layer(il)
        // so DSpark/verify batches (T=2..16) NEVER exceed L1 slot capacity or drop routed experts!
        int32_t uniq_eids[96];
        int     loc_to_uniq[96];
        int     n_uniq = 0;
        for (int k = 0; k < n_loc; ++k) {
            const int32_t eid = local_eids[k];
            int ui = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (uniq_eids[u] == eid) { ui = u; break; }
            }
            if (ui < 0) {
                ui = n_uniq++;
                uniq_eids[ui] = eid;
            }
            loc_to_uniq[k] = ui;
        }
        const int max_slice = std::max<int>(1, (int) std::min<size_t>(96, dr.moe_cache->l1_capacity_for_layer(il)));
        bool q8_done_3t = false;
        for (int uoff = 0; uoff < n_uniq; uoff += max_slice) {
            if (uoff > 0) {
                // Ensure prior slice's H2D pointer-table upload & MoE kernel finish before reusing h_exp_*_ptrs / evicting L1!
                (void) hipStreamSynchronize(st);
            }
            const int ucnt = std::min(max_slice, n_uniq - uoff);
            MoEExpertPtrs ptrs[96];
            const double tf0 = out_fetch_ms ? ds41_now_ms() : 0.0;
            const bool ok_f = dr.moe_cache->fetch_experts(il, uniq_eids + uoff, (size_t) ucnt, st, ptrs);
            if (out_fetch_ms) *out_fetch_ms += ds41_now_ms() - tf0;
            if (!ok_f) {
                std::fprintf(stderr, "rocmfpx[ds41]: WARNING 3-tier fetch_experts failed (layer=%d ucnt=%d l1_cap=%zu)\n",
                             il, ucnt, dr.moe_cache->l1_capacity_for_layer(il));
                continue;
            }
            for (int e = 0; e < n_entries; ++e) {
                dr.h_exp_g_ptrs[e] = nullptr;
                dr.h_exp_u_ptrs[e] = nullptr;
                dr.h_exp_d_ptrs[e] = nullptr;
            }
            for (int k = 0; k < n_loc; ++k) {
                const int ui = loc_to_uniq[k];
                if (ui >= uoff && ui < uoff + ucnt) {
                    const int e = local_entry_idx[k];
                    dr.h_exp_g_ptrs[e] = ptrs[ui - uoff].gate;
                    dr.h_exp_u_ptrs[e] = ptrs[ui - uoff].up;
                    dr.h_exp_d_ptrs[e] = ptrs[ui - uoff].down;
                }
            }
            const double tg0 = out_moegpu_ms ? ds41_now_ms() : 0.0;
            (void) hipMemcpyAsync(dr.d_exp_g_ptrs, dr.h_exp_g_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(dr.d_exp_u_ptrs, dr.h_exp_u_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(dr.d_exp_d_ptrs, dr.h_exp_d_ptrs, (size_t) n_entries * sizeof(void *), hipMemcpyHostToDevice, st);
            if (dl.exp_is_swiz &&
                (dl.exp_gate_type == TensorType::Q1_5_ROCMFPX || dl.exp_gate_type == TensorType::Q2_T_ROCMFPX) &&
                (dl.exp_down_type == TensorType::Q1_5_ROCMFPX || dl.exp_down_type == TensorType::Q2_T_ROCMFPX)) {
                (void) launch_ds41_trellis_moe_ptrs_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                        dr.d_exp_g_ptrs, dr.d_exp_u_ptrs, dr.d_exp_d_ptrs,
                                                        dr.d_norm, dr.d_sub_out, n_tokens, D, d_ff_exp, top_k,
                                                        st, /*reuse_q8=*/q8_done_3t, /*accumulate_y=*/true, cfg.swiglu_limit);
            } else {
                (void) launch_ggml_moe_experts_ptrs_gpu(rs.kctx, dl.exp_gate_type, dl.exp_down_type,
                                                        dr.d_exp_g_ptrs, dr.d_exp_u_ptrs, dr.d_exp_d_ptrs,
                                                        dr.d_norm, dr.d_sub_out, n_tokens, D, d_ff_exp, top_k,
                                                        st, /*reuse_q8=*/q8_done_3t, /*accumulate_y=*/true,
                                                        /*use_geglu=*/false, cfg.swiglu_limit);
            }
            q8_done_3t = true;
            if (out_moegpu_ms) { (void) hipStreamSynchronize(st); *out_moegpu_ms += ds41_now_ms() - tg0; }
        }
    };

    if (use_single_loop) {
        // Wave 11C Zero-Barrier Single-Loop Persistent Fast Path:
        // Runs Embed + ALL 40 Transformer Layers + Direct PCIe P2P AllReduce + LM Head inside ONE run_all_ranks!
        // Eliminates 159 mutex/condvar thread-pool wakeups per round!
        run_all_ranks([&](int r) {
            auto & rs = ranks_[(size_t) r];
            auto & dr = ds41_->ranks[(size_t) r];
            hipStream_t st = streams[(size_t) r];
            (void) hipSetDevice(dr.device_id);

            std::memcpy(rs.h_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t));
            (void) hipMemcpyAsync(rs.d_tok_ids, rs.h_tok_ids, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, st);
            launch_embed_lookup(dr.tok_embd, rs.d_tok_ids, dr.d_embd, n_tokens, st);
            launch_ds41_hc_expand(dr.d_embd, dr.d_h_hc, dr.d_pre_mix, n_tokens, D, hc, st);

            uint16_t * cur_comp_kv_r = nullptr;
            uint16_t * cur_idx_k_r   = nullptr;
            int cur_topk_r = 0;
            int p2p_slot_r = 0;

            auto p2p_ar_self = [&](float * local_buf, size_t count, bool allow_bf16 = true) {
                if (W <= 1 || count == 0) return;
                const int sl = p2p_slot_r++;
                const int bi = sl & 1;
                auto & peer  = ds41_->ranks[(size_t) (1 - r)];
                if (allow_bf16 && ds41_->use_p2p_bf16) {
                    launch_ds41_p2p_allreduce_bf16(local_buf, (uint16_t *) peer.d_p2p_recv[bi],
                                                   (const uint16_t *) dr.d_p2p_recv[bi],
                                                   peer.d_p2p_sig, dr.d_p2p_sig,
                                                   (int) count, sl, ar_epoch, st);
                } else {
                    launch_ds41_p2p_allreduce_f32(local_buf, peer.d_p2p_recv[bi], dr.d_p2p_recv[bi],
                                                  peer.d_p2p_sig, dr.d_p2p_sig,
                                                  (int) count, sl, ar_epoch, st);
                }
            };

            for (int il = 0; il < n_layers; ++il) {
                auto & dl = dr.layers[(size_t) il];
                const int ratio      = dl.compress_ratio;
                const int comp_len   = (ratio > 0) ? ((pos + n_tokens) / ratio) : 0;
                const int n_comp_out = (ratio > 0) ? ((pos + n_tokens) / ratio - pos / ratio) : 0;

                if (dl.engram_idx >= 0 && ds41_->has_engram) {
                    while (!engram_ready[dl.engram_idx].load(std::memory_order_acquire)) { std::this_thread::yield(); }
                    if (ds41_->engram_gpu_q5k) {
                        (void) hipMemcpyAsync(dr.d_eng_raw, ds41_->h_engram_raw_pinned[dl.engram_idx],
                                              (size_t) n_tokens * 24u * 176u, hipMemcpyHostToDevice, st);
                        launch_ds41_dequant_q5k_rows_f32(dr.d_eng_raw, dr.d_eng_in, n_tokens * 24, st);
                    } else {
                        (void) hipMemcpyAsync(dr.d_eng_in, ds41_->h_engram_pinned[dl.engram_idx],
                                              (size_t) n_tokens * 6144 * sizeof(float), hipMemcpyHostToDevice, st);
                    }
                    launch_linear(rs.kctx, dl.engram_kv, dr.d_eng_in, dr.d_eng_kv, n_tokens, nullptr, st, false, false, false);
                    launch_ds41_engram_gate_add(dr.d_h_hc, dr.d_eng_kv, (const float *) dl.engram_gate.ptr,
                                                n_tokens, D, hc, cfg.rms_eps, st);
                }

                if (ds41_->dspark.enabled && r == ds41_->dspark.owner_rank) {
                    const auto & tls = ds41_->dspark.target_layers;
                    for (size_t si = 0; si < tls.size(); ++si) {
                        if (tls[si] == il) {
                            launch_ds41_hc_mean_capture(dr.d_h_hc, ds41_->dspark.d_feats, n_tokens, D, hc,
                                                        (int) tls.size(), (int) si, st);
                        }
                    }
                }

                launch_ds41_hc_mixes_sinkhorn(dr.d_h_hc, (const float *) dl.hc_attn_fn.ptr,
                                              (const float *) dl.hc_attn_scale.ptr, (const float *) dl.hc_attn_base.ptr,
                                              dr.d_pre_next, dr.d_post_mix, dr.d_comb_mix,
                                              n_tokens, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_ds41_hc_pre_rmsnorm(dr.d_h_hc, dr.d_pre_mix, (const float *) dl.attn_norm.ptr,
                                           dr.d_norm, n_tokens, D, hc, cfg.rms_eps, st);

                const float * cos_t = (ratio > 0) ? dr.d_cos_yarn : dr.d_cos_swa;
                const float * sin_t = (ratio > 0) ? dr.d_sin_yarn : dr.d_sin_swa;

                // w_q_a + w_kv back-to-back so w_kv reuses Q8 quantization of dr.d_norm!
                launch_linear(rs.kctx, dl.w_q_a, dr.d_norm, dr.d_qr, n_tokens, nullptr, st, false, false, false);
                launch_linear(rs.kctx, dl.w_kv,  dr.d_norm, dr.d_kv, n_tokens, nullptr, st, false, true,  false);

                launch_ds41_rmsnorm(dr.d_qr, (const float *) dl.q_a_norm.ptr, dr.d_qr, n_tokens, q_lora, cfg.rms_eps, st);
                launch_linear(rs.kctx, dl.w_q_b, dr.d_qr, dr.d_q, n_tokens, nullptr, st, false, false, false);
                launch_ds41_rope_interleaved(dr.d_q, cos_t, sin_t, n_tokens, dr.n_head_loc, hd, rd, pos, 1, false, st);

                launch_ds41_rmsnorm(dr.d_kv, (const float *) dl.kv_a_norm.ptr, dr.d_kv, n_tokens, hd, cfg.rms_eps, st);
                launch_ds41_rope_interleaved(dr.d_kv, cos_t, sin_t, n_tokens, 1, hd, rd, pos, 1, false, st);
                if (in_verify) {
                    (void) hipMemcpyAsync(dl.verify_kv_buf, dr.d_kv, (size_t) n_tokens * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                }

                if (dl.is_kv_source) {
                    cur_comp_kv_r = dl.compress_kv_f16;
                    cur_idx_k_r   = dl.index_k_f16;
                    if (ratio == 1) {
                        launch_linear(rs.kctx, dl.comp_kv, dr.d_norm, dr.d_comp_lat, n_tokens, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_comp_lat, (const float *) dl.comp_norm.ptr, dr.d_comp_lat, n_tokens, hd, cfg.rms_eps, st);
                    } else {
                        if (in_verify) {
                            (void) hipMemcpyAsync(dl.snap_comp_kv, dl.comp_kv_state, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                            (void) hipMemcpyAsync(dl.snap_comp_sc, dl.comp_score_state, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                        }
                        launch_linear(rs.kctx, dl.comp_kv,   dr.d_norm, dr.d_comp_kv,   n_tokens, nullptr, st, false, false, false);
                        launch_linear(rs.kctx, dl.comp_gate, dr.d_norm, dr.d_comp_gate, n_tokens, nullptr, st, false, false, false);
                        if (in_verify) {
                            (void) hipMemcpyAsync(dl.verify_comp_kv_s, dr.d_comp_kv,   (size_t) n_tokens * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                            (void) hipMemcpyAsync(dl.verify_comp_sc_s, dr.d_comp_gate, (size_t) n_tokens * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                        }
                        launch_ds41_compressor_pool2(dr.d_comp_kv, dr.d_comp_gate, dl.comp_kv_state, dl.comp_score_state,
                                                     (const float *) dl.comp_norm.ptr, dr.d_comp_lat,
                                                     n_tokens, hd, pos, cfg.rms_eps, do_commit, st);
                    }
                    if (n_comp_out > 0) {
                        const int first_grp     = pos / ratio;
                        const int first_grp_pos = first_grp * ratio;
                        launch_linear(rs.kctx, dl.idx_k, dr.d_comp_lat, dr.d_idx_k_tmp, n_comp_out, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_idx_k_tmp, (const float *) dl.idx_k_norm.ptr, dr.d_idx_k_tmp, n_comp_out, idx_dim, cfg.rms_eps, st);
                        launch_ds41_rope_interleaved(dr.d_idx_k_tmp, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, idx_dim, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_idx_k_tmp, dl.index_k_f16, n_comp_out, idx_dim, first_grp, st);
                        launch_ds41_rope_interleaved(dr.d_comp_lat, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, hd, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_comp_lat, dl.compress_kv_f16, n_comp_out, hd, first_grp, st);
                    }
                }

                if (dl.is_idx_source && comp_len > 0) {
                    cur_topk_r = std::min(idx_topk, comp_len);
                    launch_linear(rs.kctx, dl.idx_q_b,  dr.d_qr,   dr.d_idx_q, n_tokens, nullptr, st, false, false, false);
                    launch_ds41_rope_interleaved(dr.d_idx_q, dr.d_cos_yarn, dr.d_sin_yarn, n_tokens, dr.idx_head_loc, idx_dim, rd, pos, 1, false, st);
                    launch_linear(rs.kctx, dl.idx_proj, dr.d_norm, dr.d_idx_w, n_tokens, nullptr, st, false, false, false);
                    const uint8_t * cm_sc = dl.uses_cands ? dr.d_cand_mask : nullptr;
                    launch_ds41_indexer_scores(dr.d_idx_q, cur_idx_k_r, dr.d_idx_w, dr.d_idx_scores,
                                               n_tokens, comp_len, dr.idx_head_loc, idx_h_g, idx_dim, st,
                                               cm_sc, pos, ratio, cand_blk);
                    if (dr.idx_head_loc < idx_h_g) {
                        p2p_ar_self(dr.d_idx_scores, (size_t) n_tokens * (size_t) comp_len, /*allow_bf16=*/false);
                    }
                    if (dl.is_cand_source) {
                        launch_ds41_indexer_candidates(dr.d_idx_scores, dr.d_cand_mask, n_tokens, comp_len, pos, ratio,
                                                       cand_blk, (int) cfg.candidate_topk_blocks, st);
                    }
                    const uint8_t * cm = dl.uses_cands ? dr.d_cand_mask : nullptr;
                    launch_ds41_indexer_topk(dr.d_idx_scores, cm, dr.d_topk_idxs, n_tokens, comp_len, pos, ratio, cur_topk_r, st, cand_blk);
                } else if (dl.is_idx_source) {
                    cur_topk_r = 0;
                }

                const int n_tk = (ratio > 0) ? cur_topk_r : 0;
                const int g_heads = (n_tokens > 1 && dr.n_groups_loc > 1) ? (dr.n_head_loc / dr.n_groups_loc) : 0;
                launch_ds41_sparse_swa_attn(dr.d_q, dr.d_kv, dl.window_ring_f16,
                                            (ratio > 0) ? cur_comp_kv_r : nullptr,
                                            (n_tk > 0) ? dr.d_topk_idxs : nullptr,
                                            (const float *) dl.attn_sinks.ptr,
                                            cos_t, sin_t, dr.d_attn_o,
                                            n_tokens, dr.n_head_loc, hd, rd, pos, win_size, n_tk,
                                            attn_scale, false, 0, st, nullptr, g_heads,
                                            (float *) rs.kctx.bf16_weight_buf,
                                            rs.kctx.bf16_weight_elems * sizeof(uint16_t));
                if (do_commit) {
                    launch_ds41_kv_ring_store(dr.d_kv, dl.window_ring_f16, n_tokens, hd, pos, win_size, st);
                }

                const int g_in = (dr.n_head_loc / dr.n_groups_loc) * hd;
                if (n_tokens == 1) {
                    if (launch_linear_grouped_t16(rs.kctx, dl.w_o_a_groups.data(), dr.n_groups_loc,
                                                  dr.d_attn_o, dr.d_o_a, 1, st)) {
                        launch_linear(rs.kctx, dl.w_o_b, dr.d_o_a, dr.d_sub_out, 1, nullptr, st, false, false, false);
                    } else {
                        for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                            launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) gl],
                                          dr.d_attn_o + (int64_t) gl * g_in,
                                          dr.d_o_a    + (int64_t) gl * o_rank,
                                          1, nullptr, st, false, false, false);
                        }
                        launch_linear(rs.kctx, dl.w_o_b, dr.d_o_a, dr.d_sub_out, 1, nullptr, st, false, false, false);
                    }
                } else {
                    // d_attn_o is ALREADY group-major [G, T, g_in] -> 1-launch batched grouped w_o_a straight into token-major d_q!
                    if (launch_linear_grouped_t16(rs.kctx, dl.w_o_a_groups.data(), dr.n_groups_loc,
                                                  dr.d_attn_o, dr.d_q, n_tokens, st)) {
                        launch_linear(rs.kctx, dl.w_o_b, dr.d_q, dr.d_sub_out, n_tokens, nullptr, st, false, false, false);
                    } else {
                        for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                            launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) gl],
                                          dr.d_attn_o + (int64_t) gl * n_tokens * g_in,
                                          dr.d_q      + (int64_t) gl * n_tokens * o_rank,
                                          n_tokens, nullptr, st, false, false, false);
                        }
                        launch_ds41_transpose_groups(dr.d_q, dr.d_attn_o, n_tokens, dr.n_groups_loc, o_rank, false, st);
                        launch_linear(rs.kctx, dl.w_o_b, dr.d_attn_o, dr.d_sub_out, n_tokens, nullptr, st, false, false, false);
                    }
                }
                p2p_ar_self(dr.d_sub_out, (size_t) n_tokens * (size_t) D);

                // FFN mHC + Router + Shared Expert + Overlapped Split L1/L2 MoE!
                launch_ds41_hc_post(dr.d_sub_out, dr.d_h_hc, dr.d_post_mix, dr.d_comb_mix, dr.d_h_hc, n_tokens, D, hc, st);
                launch_ds41_hc_mixes_sinkhorn(dr.d_h_hc, (const float *) dl.hc_ffn_fn.ptr,
                                              (const float *) dl.hc_ffn_scale.ptr, (const float *) dl.hc_ffn_base.ptr,
                                              dr.d_pre_mix, dr.d_post_mix, dr.d_comb_mix,
                                              n_tokens, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_ds41_hc_pre_rmsnorm(dr.d_h_hc, dr.d_pre_next, (const float *) dl.ffn_norm.ptr,
                                           dr.d_norm, n_tokens, D, hc, cfg.rms_eps, st);

                launch_linear(rs.kctx, dl.w_router, dr.d_norm, dr.d_router_log, n_tokens, nullptr, st, false, false, false);
                launch_ds41_router_sqrtsoftplus(dr.d_router_log, (const float *) dl.exp_probs_b.ptr,
                                                rs.kctx.moe_topk_ids, rs.kctx.moe_topk_weights,
                                                n_tokens, n_exp, top_k, cfg.moe_routed_scale, st);
                (void) hipMemcpyAsync(dr.h_topk_ids, rs.kctx.moe_topk_ids,
                                      (size_t) n_tokens * top_k * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                (void) hipEventRecord(dr.ev_router, st);

                launch_linear(rs.kctx, dl.w_gate_shexp, dr.d_norm, dr.d_shexp_g, n_tokens, nullptr, st, false, false, false);
                launch_linear(rs.kctx, dl.w_up_shexp,   dr.d_norm, dr.d_shexp_u, n_tokens, nullptr, st, false, true,  false);
                launch_ds41_clamped_swiglu(dr.d_shexp_g, dr.d_shexp_u, dr.d_shexp_g,
                                           (int64_t) n_tokens * dr.shexp_ff_loc, cfg.swiglu_limit, st);
                launch_linear(rs.kctx, dl.w_down_shexp, dr.d_shexp_g, dr.d_sub_out, n_tokens, nullptr, st, false, false, false);

                (void) hipEventSynchronize(dr.ev_router);
                run_moe_decode_rank(r, il, nullptr, nullptr);

                p2p_ar_self(dr.d_sub_out, (size_t) n_tokens * (size_t) D);
                launch_ds41_hc_post(dr.d_sub_out, dr.d_h_hc, dr.d_post_mix, dr.d_comb_mix, dr.d_h_hc, n_tokens, D, hc, st);
            }

            // Final hc_pre + output_norm + Sharded LM Head + Argmax inside same thread!
            launch_ds41_hc_pre_rmsnorm(dr.d_h_hc + (int64_t) row_off * hc * D,
                                       dr.d_pre_mix + (int64_t) row_off * hc,
                                       (const float *) dr.output_norm.ptr,
                                       dr.d_norm, n_logit_rows, D, hc, cfg.rms_eps, st);
            for (int off = 0; off < n_logit_rows; off += 16) {
                const int tc = std::min(16, n_logit_rows - off);
                launch_linear(rs.kctx, dr.lm_head_shard, dr.d_norm + (int64_t) off * D,
                              dr.d_logits_loc + (int64_t) off * dr.vocab_loc, tc, nullptr, st, false, false, false);
            }
            if (!skip_argmax_sync) {
                launch_argmax_f32(dr.d_logits_loc, dr.d_am_id, dr.d_am_val, n_logit_rows, dr.vocab_loc, st);
                (void) hipMemcpyAsync(dr.h_am_id,  dr.d_am_id,  (size_t) n_logit_rows * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                (void) hipMemcpyAsync(dr.h_am_val, dr.d_am_val, (size_t) n_logit_rows * sizeof(float),   hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);
            }
        });
    } else {
    run_all_ranks([&](int r) {
        auto & rs = ranks_[(size_t) r];
        auto & dr = ds41_->ranks[(size_t) r];
        hipStream_t st = streams[(size_t) r];
        (void) hipSetDevice(dr.device_id);
        std::memcpy(rs.h_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t));
        (void) hipMemcpyAsync(rs.d_tok_ids, rs.h_tok_ids, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, st);
        launch_embed_lookup(dr.tok_embd, rs.d_tok_ids, dr.d_embd, n_tokens, st);
        launch_ds41_hc_expand(dr.d_embd, dr.d_h_hc, dr.d_pre_mix, n_tokens, D, hc, st);
    });

    // Shared attention cache pointers carried down the 40-layer stack (matches SharedAttentionRuntime!)
    std::vector<uint16_t *> cur_comp_kv((size_t) L, nullptr);
    std::vector<uint16_t *> cur_idx_k((size_t) L, nullptr);
    int cur_topk_count = 0;

    int p2p_slot = 0;
    auto do_all_reduce_f32 = [&](float * b0, float * b1, size_t count, bool allow_bf16 = true) -> bool {
        if (W <= 1 || count == 0) return true;
        if (is_usb4) {
            std::vector<void *> bufs = { (void *) b0 };
            return comm_.all_reduce_sum(bufs, count, CommDtype::F32, streams);
        }
        if (ds41_->use_p2p_ar) {
            const bool use_bf16 = allow_bf16 && ds41_->use_p2p_bf16;
            const size_t cap    = use_bf16 ? ds41_->p2p_cap_bf16 : ds41_->p2p_cap_elems;
            const size_t chunks = (cap > 0) ? ((count + cap - 1) / cap) : 999999;
            if (cap > 0 && p2p_slot + (int) chunks <= 1024) {
                auto & dr0 = ds41_->ranks[0];
                auto & dr1 = ds41_->ranks[1];
                for (size_t off = 0; off < count; off += cap) {
                    const size_t cn   = std::min(cap, count - off);
                    const int slot    = p2p_slot++;
                    const int bi      = slot & 1;
                    if (use_bf16) {
                        (void) hipSetDevice(dr0.device_id);
                        launch_ds41_p2p_allreduce_bf16(b0 + off, (uint16_t *) dr1.d_p2p_recv[bi],
                                                       (const uint16_t *) dr0.d_p2p_recv[bi],
                                                       dr1.d_p2p_sig, dr0.d_p2p_sig,
                                                       (int) cn, slot, ar_epoch, streams[0]);
                        (void) hipSetDevice(dr1.device_id);
                        launch_ds41_p2p_allreduce_bf16(b1 + off, (uint16_t *) dr0.d_p2p_recv[bi],
                                                       (const uint16_t *) dr1.d_p2p_recv[bi],
                                                       dr0.d_p2p_sig, dr1.d_p2p_sig,
                                                       (int) cn, slot, ar_epoch, streams[1]);
                    } else {
                        (void) hipSetDevice(dr0.device_id);
                        launch_ds41_p2p_allreduce_f32(b0 + off, dr1.d_p2p_recv[bi], dr0.d_p2p_recv[bi],
                                                      dr1.d_p2p_sig, dr0.d_p2p_sig,
                                                      (int) cn, slot, ar_epoch, streams[0]);
                        (void) hipSetDevice(dr1.device_id);
                        launch_ds41_p2p_allreduce_f32(b1 + off, dr0.d_p2p_recv[bi], dr1.d_p2p_recv[bi],
                                                      dr0.d_p2p_sig, dr1.d_p2p_sig,
                                                      (int) cn, slot, ar_epoch, streams[1]);
                    }
                }
                return true;
            }
        }
        std::vector<void *> bufs = { (void *) b0, (void *) b1 };
        return comm_.all_reduce_sum(bufs, count, CommDtype::F32, streams);
    };

    // 2. Execute all 40 DeepSeek-V4.1 Transformer Blocks!
    static const bool do_detail = (std::getenv("ROCMFPX_PROFILE_DETAIL") && std::atoi(std::getenv("ROCMFPX_PROFILE_DETAIL")) != 0);
    double det_qkv = 0, det_idx = 0, det_swa = 0, det_oproj = 0, det_ar1 = 0, det_moe = 0, det_ar2 = 0;
    auto sync_all_streams = [&]() {
        for (int r = 0; r < L; ++r) {
            (void) hipSetDevice(ds41_->ranks[(size_t) r].device_id);
            (void) hipStreamSynchronize(streams[(size_t) r]);
        }
    };
    int last_kv_src_layer = -1;
    for (int l = 0; l < n_layers; ++l) {
        if (ds41_->ranks[0].layers[(size_t) l].is_kv_source) last_kv_src_layer = l;
    }
    // Opt-in Bounded SWA Decoder Replay (ROCMFPX_DS41_BOUNDED_SWA=1, OFF by default!):
    // After the final kv_source_layer (L20, ratio=1) writes compressed KV & window KV for ALL tokens,
    // slice remaining L20 attention/MoE and pure-decoder layers L21..L39 down to the last win_size (128) tokens!
    const bool can_bound_swa = ds41_->bounded_swa_prefill && !compute_all_logits && !in_verify &&
                               (n_tokens > win_size) && (last_kv_src_layer >= 0) &&
                               (last_kv_src_layer + 1 < n_layers) &&
                               (ds41_->ranks[0].layers[(size_t) last_kv_src_layer].compress_ratio == 1) &&
                               (n_tokens >= 2 * win_size || ds41_->ranks[0].q_buf_bytes >= (size_t) win_size * (size_t) hc * (size_t) D * sizeof(float));
    int cur_T      = n_tokens;
    int cur_pos    = pos;
    int cur_ds_beg = ds_beg;
    bool swa_bounded_active = false;

    bool deferred_ffn_hc_post = false;
    bool dbo_qkv_h0_done      = false;
    int  dbo_prev_T0          = 0;
    static const bool no_usb4_dbo = (std::getenv("ROCMFPX_NO_USB4_DBO") && std::atoi(std::getenv("ROCMFPX_NO_USB4_DBO")) != 0);
    for (int il = 0; il < n_layers; ++il) {
        const auto & dl0 = ds41_->ranks[0].layers[(size_t) il];
        const int ratio  = dl0.compress_ratio;
        const int comp_len = (ratio > 0) ? ((pos + n_tokens) / ratio) : 0;
        const int n_comp_out = (ratio > 0) ? ((pos + n_tokens) / ratio - pos / ratio) : 0;
        const bool do_bound_here = can_bound_swa && (il == last_kv_src_layer);
        const int tail_beg = do_bound_here ? (cur_T - win_size) : 0;
        const int post_T   = do_bound_here ? win_size : cur_T;
        const int post_pos = do_bound_here ? (cur_pos + tail_beg) : cur_pos;

        // 2a. Engram injection BEFORE layer (layers 1 & 14) + DSpark target layer capture (layers 37,38,39)
        //     + mHC attn_mixes + hc_pre_rmsnorm + Q/KV projections + Compressor + Indexer scores!
        const double ta0 = ds41_now_ms();
        double dt0 = do_detail ? ds41_now_ms() : 0.0;
        const bool fuse_prev_ffn_post = deferred_ffn_hc_post;
        deferred_ffn_hc_post = false;
        const bool qkv_h0_precomputed = dbo_qkv_h0_done;
        const int  qkv_h0_T0          = dbo_prev_T0;
        dbo_qkv_h0_done = false;
        run_all_ranks([&](int r) {
            auto & rs = ranks_[(size_t) r];
            auto & dr = ds41_->ranks[(size_t) r];
            auto & dl = dr.layers[(size_t) il];
            hipStream_t st = streams[(size_t) r];
            (void) hipSetDevice(dr.device_id);

            if (dl.engram_idx >= 0 && ds41_->has_engram) {
                while (!engram_ready[dl.engram_idx].load(std::memory_order_acquire)) { std::this_thread::yield(); }
                for (int toff = 0; toff < cur_T; toff += eng_sub_T) {
                    const int tc = std::min(eng_sub_T, cur_T - toff);
                    if (ds41_->strix_engram_sharded) {
                        const int h_cnt = ds41_->strix_engram_n_heads[dl.engram_idx];
                        const int loc_d = h_cnt * 256; // 3072
                        const float * h_eng = ds41_->h_engram_pinned[dl.engram_idx];
                        // Stage local [tc, 3072] into unused d_eng_kv, AllGather over Dual-USB4 -> [tc, 6144] in d_eng_in!
                        float * d_loc = dr.d_eng_kv;
                        (void) hipMemcpyAsync(d_loc, h_eng + (int64_t) toff * loc_d,
                                              (size_t) tc * (size_t) loc_d * sizeof(float), hipMemcpyHostToDevice, st);
                        if (tc == 1) {
                            (void) comm_.all_gather({ d_loc }, { dr.d_eng_in }, (size_t) loc_d, CommDtype::F32, streams);
                        } else {
                            float * d_gath = dr.d_eng_kv + (size_t) tc * (size_t) loc_d;
                            (void) comm_.all_gather({ d_loc }, { d_gath }, (size_t) tc * (size_t) loc_d, CommDtype::F32, streams);
                            (void) hipMemcpy2DAsync(dr.d_eng_in, (size_t) (2 * loc_d) * sizeof(float),
                                                    d_gath, (size_t) loc_d * sizeof(float),
                                                    (size_t) loc_d * sizeof(float), (size_t) tc, hipMemcpyDeviceToDevice, st);
                            (void) hipMemcpy2DAsync(dr.d_eng_in + loc_d, (size_t) (2 * loc_d) * sizeof(float),
                                                    d_gath + (size_t) tc * (size_t) loc_d, (size_t) loc_d * sizeof(float),
                                                    (size_t) loc_d * sizeof(float), (size_t) tc, hipMemcpyDeviceToDevice, st);
                        }
                    } else if (ds41_->engram_gpu_q5k) {
                        const uint8_t * h_raw = ds41_->h_engram_raw_pinned[dl.engram_idx];
                        (void) hipMemcpyAsync(dr.d_eng_raw, h_raw + (size_t) toff * 24u * 176u,
                                              (size_t) tc * 24u * 176u, hipMemcpyHostToDevice, st);
                        launch_ds41_dequant_q5k_rows_f32(dr.d_eng_raw, dr.d_eng_in, tc * 24, st);
                    } else {
                        const float * h_eng = ds41_->h_engram_pinned[dl.engram_idx];
                        (void) hipMemcpyAsync(dr.d_eng_in, h_eng + (int64_t) toff * 6144,
                                              (size_t) tc * 6144 * sizeof(float), hipMemcpyHostToDevice, st);
                    }
                    bool eng_slice_major = false;
                    if (tc >= 64 && dl.engram_kv.ne[1] == (int64_t) (hc + 1) * D && (D % 16 == 0) &&
                        (size_t) D * (size_t) dl.engram_kv.ne[0] + 4096ull <= rs.kctx.bf16_weight_elems * sizeof(uint16_t)) {
                        // Wave 11L: Slice engram_kv [6144, 25600] into (hc+1)=5 slices of 5120 rows (30 MiB <= 72 MiB!)
                        // so ALL 5 slices hit 235-TOPS k_wmma_i8_gemm_perrow_18kb with 1x X quantize (7x faster!)
                        const size_t sl_row_b = row_nbytes(dl.engram_kv.type, dl.engram_kv.ne[0]);
                        for (int s = 0; s < hc + 1; ++s) {
                            DeviceTensor w_sl = dl.engram_kv;
                            w_sl.ne[1]  = D;
                            w_sl.ptr    = (uint8_t *) dl.engram_kv.ptr + (size_t) s * (size_t) D * sl_row_b;
                            w_sl.nbytes = (size_t) D * sl_row_b;
                            launch_linear(rs.kctx, w_sl, dr.d_eng_in, dr.d_eng_kv + (int64_t) s * tc * D,
                                          tc, nullptr, st, false, /*reuse_q8=*/(s > 0), false);
                        }
                        eng_slice_major = true;
                    } else if (tc <= 16 || dl.engram_kv.type == TensorType::Q6_0_ROCMFPX) {
                        launch_linear(rs.kctx, dl.engram_kv, dr.d_eng_in, dr.d_eng_kv, tc, nullptr, st, false, false, false);
                    } else {
                        for (int sub = 0; sub < tc; sub += 16) {
                            const int sc = std::min(16, tc - sub);
                            launch_linear(rs.kctx, dl.engram_kv, dr.d_eng_in + (int64_t) sub * 6144,
                                          dr.d_eng_kv + (int64_t) sub * 25600, sc, nullptr, st, false, false, false);
                        }
                    }
                    launch_ds41_engram_gate_add(dr.d_h_hc + (int64_t) toff * hc * D, dr.d_eng_kv,
                                                (const float *) dl.engram_gate.ptr,
                                                tc, D, hc, cfg.rms_eps, st, eng_slice_major);
                }
            }

            // Capture DSpark target layer input h.mean(dim=hc) BEFORE attention (layers 37, 38, 39; last <= 128 window tokens)!
            if (ds41_->dspark.enabled && r == ds41_->dspark.owner_rank && ds_n > 0) {
                const auto & tls = ds41_->dspark.target_layers;
                for (size_t si = 0; si < tls.size(); ++si) {
                    if (tls[si] == il) {
                        launch_ds41_hc_mean_capture(dr.d_h_hc + (int64_t) cur_ds_beg * hc * D,
                                                    ds41_->dspark.d_feats, ds_n, D, hc,
                                                    (int) tls.size(), (int) si, st);
                    }
                }
            }

            const float * cos_t = (ratio > 0) ? dr.d_cos_yarn : dr.d_cos_swa;
            const float * sin_t = (ratio > 0) ? dr.d_sin_yarn : dr.d_sin_swa;

            if (qkv_h0_precomputed) {
                // Single-Stream Dual-USB4 DBO: H0 [0..qkv_h0_T0) already computed while previous layer's ar2(H1) was in flight!
                // Finish H1 [qkv_h0_T0..cur_T) now so full-T d_h_hc, d_norm, d_qr, d_q, d_kv are bit-identical before RoPE/CSA2/SWA!
                const int t0 = qkv_h0_T0;
                const int t1 = cur_T - t0;
                launch_ds41_hc_post_mix_pre_rmsnorm(dr.d_sub_out  + (int64_t) t0 * D,
                                                    dr.d_h_hc     + (int64_t) t0 * hc * D,
                                                    dr.d_post_mix + (int64_t) t0 * hc,
                                                    dr.d_comb_mix + (int64_t) t0 * hc * hc,
                                                    dr.d_pre_mix  + (int64_t) t0 * hc,
                                                    (const float *) dl.hc_attn_fn.ptr,
                                                    (const float *) dl.hc_attn_scale.ptr,
                                                    (const float *) dl.hc_attn_base.ptr,
                                                    (const float *) dl.attn_norm.ptr,
                                                    dr.d_pre_next + (int64_t) t0 * hc,
                                                    dr.d_post_mix + (int64_t) t0 * hc,
                                                    dr.d_comb_mix + (int64_t) t0 * hc * hc,
                                                    dr.d_norm     + (int64_t) t0 * D,
                                                    t1, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_linear(rs.kctx, dl.w_q_a, dr.d_norm + (int64_t) t0 * D, dr.d_qr + (int64_t) t0 * q_lora, t1, nullptr, st, false, false, false);
                const bool share_qkv_q8 = (dl.w_q_a.type == dl.w_kv.type && dl.w_q_a.layout == dl.w_kv.layout &&
                                           dl.w_q_a.has_hadamard == dl.w_kv.has_hadamard &&
                                           linear_uses_fwht_perrow(rs.kctx, dl.w_q_a, t1) == linear_uses_fwht_perrow(rs.kctx, dl.w_kv, t1) &&
                                           linear_uses_q8(rs.kctx, dl.w_q_a, t1) == linear_uses_q8(rs.kctx, dl.w_kv, t1));
                launch_linear(rs.kctx, dl.w_kv, dr.d_norm + (int64_t) t0 * D, dr.d_kv + (int64_t) t0 * hd, t1, nullptr, st, false, share_qkv_q8, false);
                launch_ds41_rmsnorm(dr.d_qr + (int64_t) t0 * q_lora, (const float *) dl.q_a_norm.ptr, dr.d_qr + (int64_t) t0 * q_lora, t1, q_lora, cfg.rms_eps, st);
                launch_linear(rs.kctx, dl.w_q_b, dr.d_qr + (int64_t) t0 * q_lora, dr.d_q + (int64_t) t0 * dr.n_head_loc * hd, t1, nullptr, st, false, false, false);
                launch_ds41_rmsnorm(dr.d_kv + (int64_t) t0 * hd, (const float *) dl.kv_a_norm.ptr, dr.d_kv + (int64_t) t0 * hd, t1, hd, cfg.rms_eps, st);

                // Full-T RoPE + CSA2 Compressor + Indexer Q/W (completely unchanged!)
                launch_ds41_rope_interleaved(dr.d_q, cos_t, sin_t, cur_T, dr.n_head_loc, hd, rd, cur_pos, 1, false, st);
                launch_ds41_rope_interleaved(dr.d_kv, cos_t, sin_t, cur_T, 1, hd, rd, cur_pos, 1, false, st);
                if (dl.is_kv_source) {
                    cur_comp_kv[(size_t) r] = dl.compress_kv_f16;
                    cur_idx_k[(size_t) r]   = dl.index_k_f16;
                    if (ratio == 1) {
                        launch_linear(rs.kctx, dl.comp_kv, dr.d_norm, dr.d_comp_lat, cur_T, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_comp_lat, (const float *) dl.comp_norm.ptr, dr.d_comp_lat, cur_T, hd, cfg.rms_eps, st);
                    } else {
                        launch_linear(rs.kctx, dl.comp_kv,   dr.d_norm, dr.d_comp_kv,   cur_T, nullptr, st, false, false, false);
                        launch_linear(rs.kctx, dl.comp_gate, dr.d_norm, dr.d_comp_gate, cur_T, nullptr, st, false, false, false);
                        launch_ds41_compressor_pool2(dr.d_comp_kv, dr.d_comp_gate, dl.comp_kv_state, dl.comp_score_state,
                                                     (const float *) dl.comp_norm.ptr, dr.d_comp_lat,
                                                     cur_T, hd, cur_pos, cfg.rms_eps, do_commit, st);
                    }
                    if (n_comp_out > 0) {
                        const int first_grp     = pos / ratio;
                        const int first_grp_pos = first_grp * ratio;
                        launch_linear(rs.kctx, dl.idx_k, dr.d_comp_lat, dr.d_idx_k_tmp, n_comp_out, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_idx_k_tmp, (const float *) dl.idx_k_norm.ptr, dr.d_idx_k_tmp, n_comp_out, idx_dim, cfg.rms_eps, st);
                        launch_ds41_rope_interleaved(dr.d_idx_k_tmp, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, idx_dim, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_idx_k_tmp, dl.index_k_f16, n_comp_out, idx_dim, first_grp, st);
                        launch_ds41_rope_interleaved(dr.d_comp_lat, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, hd, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_comp_lat, dl.compress_kv_f16, n_comp_out, hd, first_grp, st);
                    }
                }
                if (dl.is_idx_source && comp_len > 0) {
                    launch_linear(rs.kctx, dl.idx_q_b,  dr.d_qr,   dr.d_idx_q, cur_T, nullptr, st, false, false, false);
                    launch_ds41_rope_interleaved(dr.d_idx_q, dr.d_cos_yarn, dr.d_sin_yarn, cur_T, dr.idx_head_loc, idx_dim, rd, cur_pos, 1, false, st);
                    launch_linear(rs.kctx, dl.idx_proj, dr.d_norm, dr.d_idx_w, cur_T, nullptr, st, false, false, false);
                }
                return;
            }

            // Attention mHC mixes (produces attn_pre -> d_pre_next, attn_post, attn_comb) + hc_pre_rmsnorm(d_pre_mix)
            if (fuse_prev_ffn_post) {
                if (rs.kctx.is_uma && cur_T >= 32) {
                    // On bandwidth-bound UMA (Strix Halo 215 GB/s), 3-in-1 reads d_h_hc ONCE instead of 2x!
                    launch_ds41_hc_post_mix_pre_rmsnorm(dr.d_sub_out, dr.d_h_hc,
                                                        dr.d_post_mix, dr.d_comb_mix, dr.d_pre_mix,
                                                        (const float *) dl.hc_attn_fn.ptr,
                                                        (const float *) dl.hc_attn_scale.ptr,
                                                        (const float *) dl.hc_attn_base.ptr,
                                                        (const float *) dl.attn_norm.ptr,
                                                        dr.d_pre_next, dr.d_post_mix, dr.d_comb_mix, dr.d_norm,
                                                        cur_T, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                } else {
                    // Wave 11L: Lightweight 2-in-1 Fused prev-FFN hc_post + attn hc_pre_rmsnorm (~50 VGPRs, 0 B spills!),
                    // followed by 4-token register-tiled attn hc_mixes_sinkhorn!
                    launch_ds41_hc_post_pre_rmsnorm(dr.d_sub_out, dr.d_h_hc,
                                                    dr.d_post_mix, dr.d_comb_mix, dr.d_pre_mix,
                                                    (const float *) dl.attn_norm.ptr, dr.d_norm,
                                                    cur_T, D, hc, cfg.rms_eps, st);
                    launch_ds41_hc_mixes_sinkhorn(dr.d_h_hc, (const float *) dl.hc_attn_fn.ptr,
                                                  (const float *) dl.hc_attn_scale.ptr, (const float *) dl.hc_attn_base.ptr,
                                                  dr.d_pre_next, dr.d_post_mix, dr.d_comb_mix,
                                                  cur_T, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                }
            } else {
                launch_ds41_hc_mixes_sinkhorn(dr.d_h_hc, (const float *) dl.hc_attn_fn.ptr,
                                              (const float *) dl.hc_attn_scale.ptr, (const float *) dl.hc_attn_base.ptr,
                                              dr.d_pre_next, dr.d_post_mix, dr.d_comb_mix,
                                              cur_T, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_ds41_hc_pre_rmsnorm(dr.d_h_hc, dr.d_pre_mix, (const float *) dl.attn_norm.ptr,
                                           dr.d_norm, cur_T, D, hc, cfg.rms_eps, st);
            }

            if (do_bound_here) {
                // Bounded SWA Replay on final kv_source_layer (L20, ratio=1):
                // 1) Compute & store full-prompt window KV prefix + full-prompt compressed KV & Indexer K!
                launch_linear(rs.kctx, dl.w_kv, dr.d_norm, dr.d_kv, cur_T, nullptr, st, false, false, false);
                launch_ds41_rmsnorm(dr.d_kv, (const float *) dl.kv_a_norm.ptr, dr.d_kv, cur_T, hd, cfg.rms_eps, st);
                launch_ds41_rope_interleaved(dr.d_kv, cos_t, sin_t, cur_T, 1, hd, rd, cur_pos, 1, false, st);
                launch_ds41_kv_ring_store(dr.d_kv, dl.window_ring_f16, tail_beg, hd, cur_pos, win_size, st);

                cur_comp_kv[(size_t) r] = dl.compress_kv_f16;
                cur_idx_k[(size_t) r]   = dl.index_k_f16;
                launch_linear(rs.kctx, dl.comp_kv, dr.d_norm, dr.d_comp_lat, cur_T, nullptr, st, false, false, false);
                launch_ds41_rmsnorm(dr.d_comp_lat, (const float *) dl.comp_norm.ptr, dr.d_comp_lat, cur_T, hd, cfg.rms_eps, st);
                if (n_comp_out > 0) {
                    const int first_grp     = pos / ratio;
                    const int first_grp_pos = first_grp * ratio;
                    launch_linear(rs.kctx, dl.idx_k, dr.d_comp_lat, dr.d_idx_k_tmp, n_comp_out, nullptr, st, false, false, false);
                    launch_ds41_rmsnorm(dr.d_idx_k_tmp, (const float *) dl.idx_k_norm.ptr, dr.d_idx_k_tmp, n_comp_out, idx_dim, cfg.rms_eps, st);
                    launch_ds41_rope_interleaved(dr.d_idx_k_tmp, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, idx_dim, rd, first_grp_pos, ratio, false, st);
                    launch_ds41_f32_to_f16_store(dr.d_idx_k_tmp, dl.index_k_f16, n_comp_out, idx_dim, first_grp, st);
                    launch_ds41_rope_interleaved(dr.d_comp_lat, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, hd, rd, first_grp_pos, ratio, false, st);
                    launch_ds41_f32_to_f16_store(dr.d_comp_lat, dl.compress_kv_f16, n_comp_out, hd, first_grp, st);
                }

                // 2) Compact the tail win_size (128) tokens safely (stage via d_q if regions overlap)!
                auto compact_tail = [&](float * buf, size_t row_elems) {
                    const size_t bytes = (size_t) win_size * row_elems * sizeof(float);
                    const float * src = buf + (int64_t) tail_beg * (int64_t) row_elems;
                    if (tail_beg >= win_size) {
                        (void) hipMemcpyAsync(buf, src, bytes, hipMemcpyDeviceToDevice, st);
                    } else {
                        (void) hipMemcpyAsync(dr.d_q, src, bytes, hipMemcpyDeviceToDevice, st);
                        (void) hipMemcpyAsync(buf, dr.d_q, bytes, hipMemcpyDeviceToDevice, st);
                    }
                };
                compact_tail(dr.d_h_hc,     (size_t) hc * D);
                compact_tail(dr.d_norm,     (size_t) D);
                compact_tail(dr.d_pre_next, (size_t) hc);
                compact_tail(dr.d_post_mix, (size_t) hc);
                compact_tail(dr.d_comb_mix, (size_t) hc * hc);
                compact_tail(dr.d_kv,       (size_t) hd);

                // 3) Compute Q & Indexer Q/weights on ONLY the compacted tail win_size (128) tokens!
                launch_linear(rs.kctx, dl.w_q_a, dr.d_norm, dr.d_qr, post_T, nullptr, st, false, false, false);
                launch_ds41_rmsnorm(dr.d_qr, (const float *) dl.q_a_norm.ptr, dr.d_qr, post_T, q_lora, cfg.rms_eps, st);
                launch_linear(rs.kctx, dl.w_q_b, dr.d_qr, dr.d_q, post_T, nullptr, st, false, false, false);
                launch_ds41_rope_interleaved(dr.d_q, cos_t, sin_t, post_T, dr.n_head_loc, hd, rd, post_pos, 1, false, st);
                if (dl.is_idx_source && comp_len > 0) {
                    launch_linear(rs.kctx, dl.idx_q_b,  dr.d_qr,   dr.d_idx_q, post_T, nullptr, st, false, false, false);
                    launch_ds41_rope_interleaved(dr.d_idx_q, dr.d_cos_yarn, dr.d_sin_yarn, post_T, dr.idx_head_loc, idx_dim, rd, post_pos, 1, false, st);
                    launch_linear(rs.kctx, dl.idx_proj, dr.d_norm, dr.d_idx_w, post_T, nullptr, st, false, false, false);
                }
            } else {
                // Q = w_q_b(q_a_norm(w_q_a(x))) + tail interleaved RoPE
                // Sliding-window KV = kv_norm(w_kv(x)) + tail interleaved RoPE (shares Q8/FWHT quantization with w_q_a!)
                launch_linear(rs.kctx, dl.w_q_a, dr.d_norm, dr.d_qr, cur_T, nullptr, st, false, false, false);
                const bool share_qkv_q8 = (dl.w_q_a.type == dl.w_kv.type && dl.w_q_a.layout == dl.w_kv.layout &&
                                           dl.w_q_a.has_hadamard == dl.w_kv.has_hadamard &&
                                           linear_uses_fwht_perrow(rs.kctx, dl.w_q_a, cur_T) == linear_uses_fwht_perrow(rs.kctx, dl.w_kv, cur_T) &&
                                           linear_uses_q8(rs.kctx, dl.w_q_a, cur_T) == linear_uses_q8(rs.kctx, dl.w_kv, cur_T));
                launch_linear(rs.kctx, dl.w_kv, dr.d_norm, dr.d_kv, cur_T, nullptr, st, false, share_qkv_q8, false);
                launch_ds41_rmsnorm(dr.d_qr, (const float *) dl.q_a_norm.ptr, dr.d_qr, cur_T, q_lora, cfg.rms_eps, st);
                launch_linear(rs.kctx, dl.w_q_b, dr.d_qr, dr.d_q, cur_T, nullptr, st, false, false, false);
                launch_ds41_rope_interleaved(dr.d_q, cos_t, sin_t, cur_T, dr.n_head_loc, hd, rd, cur_pos, 1, false, st);

                launch_ds41_rmsnorm(dr.d_kv, (const float *) dl.kv_a_norm.ptr, dr.d_kv, cur_T, hd, cfg.rms_eps, st);
                launch_ds41_rope_interleaved(dr.d_kv, cos_t, sin_t, cur_T, 1, hd, rd, cur_pos, 1, false, st);
                if (in_verify) {
                    (void) hipMemcpyAsync(dl.verify_kv_buf, dr.d_kv, (size_t) cur_T * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                }

                // CSA2 Compressor (only on kv_source_layers = [2, 8, 14, 20])
                if (dl.is_kv_source) {
                    cur_comp_kv[(size_t) r] = dl.compress_kv_f16;
                    cur_idx_k[(size_t) r]   = dl.index_k_f16;
                    if (ratio == 1) {
                        launch_linear(rs.kctx, dl.comp_kv, dr.d_norm, dr.d_comp_lat, cur_T, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_comp_lat, (const float *) dl.comp_norm.ptr, dr.d_comp_lat, cur_T, hd, cfg.rms_eps, st);
                    } else {
                        if (in_verify) {
                            (void) hipMemcpyAsync(dl.snap_comp_kv, dl.comp_kv_state, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                            (void) hipMemcpyAsync(dl.snap_comp_sc, dl.comp_score_state, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                        }
                        launch_linear(rs.kctx, dl.comp_kv,   dr.d_norm, dr.d_comp_kv,   cur_T, nullptr, st, false, false, false);
                        launch_linear(rs.kctx, dl.comp_gate, dr.d_norm, dr.d_comp_gate, cur_T, nullptr, st, false, false, false);
                        if (in_verify) {
                            (void) hipMemcpyAsync(dl.verify_comp_kv_s, dr.d_comp_kv,   (size_t) cur_T * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                            (void) hipMemcpyAsync(dl.verify_comp_sc_s, dr.d_comp_gate, (size_t) cur_T * hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                        }
                        launch_ds41_compressor_pool2(dr.d_comp_kv, dr.d_comp_gate, dl.comp_kv_state, dl.comp_score_state,
                                                     (const float *) dl.comp_norm.ptr, dr.d_comp_lat,
                                                     cur_T, hd, cur_pos, cfg.rms_eps, do_commit, st);
                    }
                    if (n_comp_out > 0) {
                        const int first_grp     = pos / ratio;
                        const int first_grp_pos = first_grp * ratio;
                        // Indexer K uses UNROTATED latent first, then rotates!
                        launch_linear(rs.kctx, dl.idx_k, dr.d_comp_lat, dr.d_idx_k_tmp, n_comp_out, nullptr, st, false, false, false);
                        launch_ds41_rmsnorm(dr.d_idx_k_tmp, (const float *) dl.idx_k_norm.ptr, dr.d_idx_k_tmp, n_comp_out, idx_dim, cfg.rms_eps, st);
                        launch_ds41_rope_interleaved(dr.d_idx_k_tmp, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, idx_dim, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_idx_k_tmp, dl.index_k_f16, n_comp_out, idx_dim, first_grp, st);
                        // Now rotate compressed KV latent and store into compress_kv_f16!
                        launch_ds41_rope_interleaved(dr.d_comp_lat, dr.d_cos_yarn, dr.d_sin_yarn, n_comp_out, 1, hd, rd, first_grp_pos, ratio, false, st);
                        launch_ds41_f32_to_f16_store(dr.d_comp_lat, dl.compress_kv_f16, n_comp_out, hd, first_grp, st);
                    }
                }

                // Lightning Indexer Q + Weights projections (only on index_source_layers when comp_len > 0)
                if (dl.is_idx_source && comp_len > 0) {
                    launch_linear(rs.kctx, dl.idx_q_b,  dr.d_qr,   dr.d_idx_q, cur_T, nullptr, st, false, false, false);
                    launch_ds41_rope_interleaved(dr.d_idx_q, dr.d_cos_yarn, dr.d_sin_yarn, cur_T, dr.idx_head_loc, idx_dim, rd, cur_pos, 1, false, st);
                    launch_linear(rs.kctx, dl.idx_proj, dr.d_norm, dr.d_idx_w, cur_T, nullptr, st, false, false, false);
                }
            }
        });
        if (do_bound_here) {
            cur_pos    = post_pos;
            cur_T      = post_T;
            cur_ds_beg = 0;
            swa_bounded_active = true;
        }
        if (do_detail) { sync_all_streams(); det_qkv += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }

        // Sub-tiled Lightning Indexer Scores -> AllReduce -> Block-Packed Candidates -> Top-K (idx_sub_T <= 256 -> 256 MiB max VRAM!)
        if (dl0.is_idx_source && comp_len > 0) {
            cur_topk_count = std::min(idx_topk, comp_len);
            const int cand_stride = (comp_len + cand_blk - 1) / cand_blk;
            for (int t0 = 0; t0 < cur_T; t0 += idx_sub_T) {
                const int tc = std::min(idx_sub_T, cur_T - t0);
                run_all_ranks([&](int r) {
                    auto & dr = ds41_->ranks[(size_t) r];
                    auto & dl = dr.layers[(size_t) il];
                    hipStream_t st = streams[(size_t) r];
                    (void) hipSetDevice(dr.device_id);
                    const uint8_t * cm_sc = dl.uses_cands
                        ? (dr.d_cand_mask + (int64_t) t0 * cand_stride)
                        : nullptr;
                    launch_ds41_indexer_scores(dr.d_idx_q + (int64_t) t0 * dr.idx_head_loc * idx_dim,
                                               cur_idx_k[(size_t) r],
                                               dr.d_idx_w + (int64_t) t0 * dr.idx_head_loc,
                                               dr.d_idx_scores,
                                               tc, comp_len, dr.idx_head_loc, idx_h_g, idx_dim, st,
                                               cm_sc, cur_pos + t0, ratio, cand_blk);
                });
                if (W > 1 && ds41_->ranks[0].idx_head_loc < idx_h_g) {
                    if (!do_all_reduce_f32(ds41_->ranks[0].d_idx_scores, (L > 1) ? ds41_->ranks[1].d_idx_scores : nullptr,
                                           (size_t) tc * (size_t) comp_len, /*allow_bf16=*/false)) return false;
                }
                run_all_ranks([&](int r) {
                    auto & dr = ds41_->ranks[(size_t) r];
                    auto & dl = dr.layers[(size_t) il];
                    hipStream_t st = streams[(size_t) r];
                    (void) hipSetDevice(dr.device_id);
                    if (dl.is_cand_source) {
                        launch_ds41_indexer_candidates(dr.d_idx_scores,
                                                       dr.d_cand_mask + (int64_t) t0 * cand_stride,
                                                       tc, comp_len, cur_pos + t0, ratio,
                                                       cand_blk, (int) cfg.candidate_topk_blocks, st);
                    }
                    const uint8_t * cm = dl.uses_cands
                        ? (dr.d_cand_mask + (int64_t) t0 * cand_stride)
                        : nullptr;
                    launch_ds41_indexer_topk(dr.d_idx_scores, cm,
                                             dr.d_topk_idxs + (int64_t) t0 * cur_topk_count,
                                             tc, comp_len, cur_pos + t0, ratio, cur_topk_count, st, cand_blk);
                });
            }
        } else if (dl0.is_idx_source) {
            cur_topk_count = 0;
        }
        if (do_detail) { sync_all_streams(); det_idx += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }

        // 2b. Sparse+SWA Latent Attention (with FUSED inverse RoPE!) + Grouped O-LoRA + wo_b
        run_all_ranks([&](int r) {
            auto & rs = ranks_[(size_t) r];
            auto & dr = ds41_->ranks[(size_t) r];
            auto & dl = dr.layers[(size_t) il];
            hipStream_t st = streams[(size_t) r];
            (void) hipSetDevice(dr.device_id);

            const float * cos_t = (ratio > 0) ? dr.d_cos_yarn : dr.d_cos_swa;
            const float * sin_t = (ratio > 0) ? dr.d_sin_yarn : dr.d_sin_swa;
            const int n_tk = (ratio > 0) ? cur_topk_count : 0;
            const uint16_t * cur_kv_f16_ptr = nullptr;
            if (cur_T >= 16 && (size_t) cur_T * (size_t) hd <= rs.kctx.bf16_act_elems) {
                uint16_t * tmp_f16 = (uint16_t *) rs.kctx.bf16_act_buf;
                launch_ds41_f32_to_f16_store(dr.d_kv, tmp_f16, cur_T, hd, 0, st);
                cur_kv_f16_ptr = tmp_f16;
            }
            const int g_heads = (cur_T > 1 && dr.n_groups_loc > 1) ? (dr.n_head_loc / dr.n_groups_loc) : 0;
            launch_ds41_sparse_swa_attn(dr.d_q, dr.d_kv, dl.window_ring_f16,
                                        (ratio > 0) ? cur_comp_kv[(size_t) r] : nullptr,
                                        (n_tk > 0) ? dr.d_topk_idxs : nullptr,
                                        (const float *) dl.attn_sinks.ptr,
                                        cos_t, sin_t, dr.d_attn_o,
                                        cur_T, dr.n_head_loc, hd, rd, cur_pos, win_size, n_tk,
                                        attn_scale, false, 0, st, cur_kv_f16_ptr, g_heads,
                                        (cur_T <= 16) ? (float *) rs.kctx.bf16_weight_buf : nullptr,
                                        (cur_T <= 16) ? rs.kctx.bf16_weight_elems * sizeof(uint16_t) : 0ull);

            // Commit sliding-window KV ring ONLY when not in speculative verify (deferred to ds41_commit_verify!)
            if (do_commit) {
                launch_ds41_kv_ring_store(dr.d_kv, dl.window_ring_f16, cur_T, hd, cur_pos, win_size, st);
            }
            if (do_detail) (void) hipStreamSynchronize(st);
        });
        if (do_detail) { det_swa += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }

        // Single-Stream Dual-USB4 Dual-Batch Overlap (DBO) for prefill (cur_T >= 512 on Strix UMA):
        // Overlaps ar1(H0) behind oproj(H1), ar1(H1) behind FFN_pre(H0)+shexp(H0), runs FULL-T Routed MoE (1.00x reads!),
        // overlaps ar2(H0) behind shexp(H1), and overlaps ar2(H1) behind next layer's qkv(H0) -> hides ~90% of Dual-USB4 wait!
        const int dbo_T0 = (cur_T / 2) & ~15;
        const int dbo_T1 = cur_T - dbo_T0;
        const bool use_usb4_dbo = is_usb4 && (W == 2) && (L == 1) && !no_usb4_dbo &&
                                  ranks_[0].kctx.is_uma && !ranks_[0].kctx.batch_invariant &&
                                  (cur_T >= 512) && (dbo_T0 >= 128) && (dbo_T1 >= 128) &&
                                  (dl0.strix_w_gate_exps.ptr != nullptr) &&
                                  ds41_->imatrix_out_path.empty() &&
                                  ((size_t) std::max(dbo_T0, dbo_T1) * (size_t) D * (comm_.bf16_wire() ? 2ull : 4ull) <= comm_.usb4().slot_capacity());
        if (use_usb4_dbo) {
            auto & rs = ranks_[0];
            auto & dr = ds41_->ranks[0];
            auto & dl = dr.layers[(size_t) il];
            hipStream_t st = streams[0];
            (void) hipSetDevice(dr.device_id);

            const int g_in = (dr.n_head_loc / dr.n_groups_loc) * hd; // 4096
            float * oa_grp = dr.d_q;
            float * oa_tok = dr.d_q + (size_t) cur_T * (size_t) dr.n_groups_loc * (size_t) o_rank;
            int32_t * rtr_ids = dr.d_pf_topk_ids;
            float *   rtr_wts = dr.d_pf_topk_wts;

            auto run_oproj_slice = [&](int toff, int tlen) {
                for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                    launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) gl],
                                  dr.d_attn_o + ((int64_t) gl * cur_T + toff) * g_in,
                                  oa_grp      + (int64_t) gl * tlen * o_rank,
                                  tlen, nullptr, st, false, false, false);
                }
                launch_ds41_transpose_groups(oa_grp, oa_tok, tlen, dr.n_groups_loc, o_rank, false, st);
                launch_linear(rs.kctx, dl.w_o_b, oa_tok, dr.d_sub_out + (int64_t) toff * D, tlen, nullptr, st, false, false, false);
            };
            auto run_ffn_pre_slice = [&](int toff, int tlen) {
                launch_ds41_hc_post_mix_pre_rmsnorm(dr.d_sub_out  + (int64_t) toff * D,
                                                    dr.d_h_hc     + (int64_t) toff * hc * D,
                                                    dr.d_post_mix + (int64_t) toff * hc,
                                                    dr.d_comb_mix + (int64_t) toff * hc * hc,
                                                    dr.d_pre_next + (int64_t) toff * hc,
                                                    (const float *) dl.hc_ffn_fn.ptr,
                                                    (const float *) dl.hc_ffn_scale.ptr,
                                                    (const float *) dl.hc_ffn_base.ptr,
                                                    (const float *) dl.ffn_norm.ptr,
                                                    dr.d_pre_mix  + (int64_t) toff * hc,
                                                    dr.d_post_mix + (int64_t) toff * hc,
                                                    dr.d_comb_mix + (int64_t) toff * hc * hc,
                                                    dr.d_norm     + (int64_t) toff * D,
                                                    tlen, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_linear(rs.kctx, dl.w_router, dr.d_norm + (int64_t) toff * D,
                              dr.d_router_log + (int64_t) toff * n_exp, tlen, nullptr, st, false, false, false);
                launch_ds41_router_sqrtsoftplus(dr.d_router_log + (int64_t) toff * n_exp,
                                                (const float *) dl.exp_probs_b.ptr,
                                                rtr_ids + (int64_t) toff * top_k,
                                                rtr_wts + (int64_t) toff * top_k,
                                                tlen, n_exp, top_k, cfg.moe_routed_scale, st);
            };
            auto run_shexp_slice = [&](int toff, int tlen, bool accum) {
                launch_linear(rs.kctx, dl.w_gate_shexp, dr.d_norm + (int64_t) toff * D, dr.d_shexp_g, tlen, nullptr, st, false, false, false);
                launch_linear(rs.kctx, dl.w_up_shexp,   dr.d_norm + (int64_t) toff * D, dr.d_shexp_u, tlen, nullptr, st, false, true,  false);
                launch_ds41_clamped_swiglu(dr.d_shexp_g, dr.d_shexp_u, dr.d_shexp_g, (int64_t) tlen * dr.shexp_ff_loc, cfg.swiglu_limit, st);
                launch_linear(rs.kctx, dl.w_down_shexp, dr.d_shexp_g, dr.d_sub_out + (int64_t) toff * D, tlen, nullptr, st, accum, false, false);
            };

            // 1) oproj(H0) -> ar1_begin(H0) -> oproj(H1) [overlaps ar1(H0)!] -> ar1_finish(H0)
            run_oproj_slice(0, dbo_T0);
            if (!comm_.all_reduce_sum_begin(dr.d_sub_out, (size_t) dbo_T0 * D, CommDtype::F32, st)) return false;
            run_oproj_slice(dbo_T0, dbo_T1);
            if (!comm_.all_reduce_sum_finish(dr.d_sub_out, (size_t) dbo_T0 * D, CommDtype::F32, st)) return false;
            if (do_detail) { sync_all_streams(); det_oproj += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }
            ds41_->prof_attn_ms += (ds41_now_ms() - ta0);

            const double tm0 = ds41_now_ms();
            // 2) ar1_begin(H1) -> FFN_pre(H0)+shexp(H0) [overlaps ar1(H1)!] -> ar1_finish(H1) -> FFN_pre(H1)
            if (!comm_.all_reduce_sum_begin(dr.d_sub_out + (int64_t) dbo_T0 * D, (size_t) dbo_T1 * D, CommDtype::F32, st)) return false;
            run_ffn_pre_slice(0, dbo_T0);
            run_shexp_slice(0, dbo_T0, /*accum=*/false);
            if (!comm_.all_reduce_sum_finish(dr.d_sub_out + (int64_t) dbo_T0 * D, (size_t) dbo_T1 * D, CommDtype::F32, st)) return false;
            run_ffn_pre_slice(dbo_T0, dbo_T1);
            (void) hipMemsetAsync(dr.d_sub_out + (int64_t) dbo_T0 * D, 0, (size_t) dbo_T1 * D * sizeof(float), st);

            // 3) Full-T Routed MXFP4 MoE (1.00x expert weight reads!) -> H0 now has shexp(H0)+routed(H0) complete!
            if (!launch_strix_mxfp4_moe_grouped(rs.kctx, dl.strix_w_gate_exps, dl.strix_w_up_exps, dl.strix_w_down_exps,
                                                dr.d_norm, dr.d_sub_out, rtr_ids, rtr_wts,
                                                dr.d_q, dr.q_buf_bytes, cur_T, top_k, cfg.swiglu_limit, st)) {
                return false;
            }

            // 4) ar2_begin(H0) -> shexp(H1) [overlaps ar2(H0)!] -> ar2_finish(H0)
            if (!comm_.all_reduce_sum_begin(dr.d_sub_out, (size_t) dbo_T0 * D, CommDtype::F32, st)) return false;
            run_shexp_slice(dbo_T0, dbo_T1, /*accum=*/true);
            if (!comm_.all_reduce_sum_finish(dr.d_sub_out, (size_t) dbo_T0 * D, CommDtype::F32, st)) return false;

            // 5) ar2_begin(H1) -> Next Layer qkv(H0) [overlaps ar2(H1)!] -> ar2_finish(H1)
            bool can_defer_post = (cur_T >= 32 && hc == 4 && ((D & 3) == 0) && D <= 5120 && il + 1 < n_layers);
            if (can_defer_post) {
                const auto & dl_next0 = dr.layers[(size_t) (il + 1)];
                if (dl_next0.engram_idx >= 0 && ds41_->has_engram) can_defer_post = false;
                if (can_defer_post && ds41_->dspark.enabled && ds_n > 0) {
                    for (int tl : ds41_->dspark.target_layers) {
                        if (tl == il + 1) { can_defer_post = false; break; }
                    }
                }
            }
            const bool can_overlap_next_qkv = can_defer_post && !(can_bound_swa && (il + 1 == last_kv_src_layer));

            if (!comm_.all_reduce_sum_begin(dr.d_sub_out + (int64_t) dbo_T0 * D, (size_t) dbo_T1 * D, CommDtype::F32, st)) return false;
            if (can_overlap_next_qkv) {
                auto & dl_n = dr.layers[(size_t) (il + 1)];
                launch_ds41_hc_post_mix_pre_rmsnorm(dr.d_sub_out, dr.d_h_hc,
                                                    dr.d_post_mix, dr.d_comb_mix, dr.d_pre_mix,
                                                    (const float *) dl_n.hc_attn_fn.ptr,
                                                    (const float *) dl_n.hc_attn_scale.ptr,
                                                    (const float *) dl_n.hc_attn_base.ptr,
                                                    (const float *) dl_n.attn_norm.ptr,
                                                    dr.d_pre_next, dr.d_post_mix, dr.d_comb_mix, dr.d_norm,
                                                    dbo_T0, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
                launch_linear(rs.kctx, dl_n.w_q_a, dr.d_norm, dr.d_qr, dbo_T0, nullptr, st, false, false, false);
                const bool share_n_q8 = (dl_n.w_q_a.type == dl_n.w_kv.type && dl_n.w_q_a.layout == dl_n.w_kv.layout &&
                                         dl_n.w_q_a.has_hadamard == dl_n.w_kv.has_hadamard &&
                                         linear_uses_fwht_perrow(rs.kctx, dl_n.w_q_a, dbo_T0) == linear_uses_fwht_perrow(rs.kctx, dl_n.w_kv, dbo_T0) &&
                                         linear_uses_q8(rs.kctx, dl_n.w_q_a, dbo_T0) == linear_uses_q8(rs.kctx, dl_n.w_kv, dbo_T0));
                launch_linear(rs.kctx, dl_n.w_kv, dr.d_norm, dr.d_kv, dbo_T0, nullptr, st, false, share_n_q8, false);
                launch_ds41_rmsnorm(dr.d_qr, (const float *) dl_n.q_a_norm.ptr, dr.d_qr, dbo_T0, q_lora, cfg.rms_eps, st);
                launch_linear(rs.kctx, dl_n.w_q_b, dr.d_qr, dr.d_q, dbo_T0, nullptr, st, false, false, false);
                launch_ds41_rmsnorm(dr.d_kv, (const float *) dl_n.kv_a_norm.ptr, dr.d_kv, dbo_T0, hd, cfg.rms_eps, st);
                deferred_ffn_hc_post = true;
                dbo_qkv_h0_done      = true;
                dbo_prev_T0          = dbo_T0;
            } else if (!can_defer_post) {
                launch_ds41_hc_post(dr.d_sub_out, dr.d_h_hc, dr.d_post_mix, dr.d_comb_mix, dr.d_h_hc, dbo_T0, D, hc, st);
            } else {
                deferred_ffn_hc_post = true;
            }
            if (!comm_.all_reduce_sum_finish(dr.d_sub_out + (int64_t) dbo_T0 * D, (size_t) dbo_T1 * D, CommDtype::F32, st)) return false;
            if (!can_defer_post) {
                launch_ds41_hc_post(dr.d_sub_out  + (int64_t) dbo_T0 * D,
                                    dr.d_h_hc     + (int64_t) dbo_T0 * hc * D,
                                    dr.d_post_mix + (int64_t) dbo_T0 * hc,
                                    dr.d_comb_mix + (int64_t) dbo_T0 * hc * hc,
                                    dr.d_h_hc     + (int64_t) dbo_T0 * hc * D,
                                    dbo_T1, D, hc, st);
            }
            if (do_detail) { sync_all_streams(); det_moe += (ds41_now_ms() - dt0); }
            ds41_->prof_moe_ms += (ds41_now_ms() - tm0);
            continue;
        }

        run_all_ranks([&](int r) {
            auto & rs = ranks_[(size_t) r];
            auto & dr = ds41_->ranks[(size_t) r];
            auto & dl = dr.layers[(size_t) il];
            hipStream_t st = streams[(size_t) r];
            (void) hipSetDevice(dr.device_id);

            // Grouped low-rank O projection: d_attn_o is ALREADY group-major [G, T, g_in] for T > 1!
            const int g_in = (dr.n_head_loc / dr.n_groups_loc) * hd; // 4096
            if (cur_T == 1) {
                if (launch_linear_grouped_t16(rs.kctx, dl.w_o_a_groups.data(), dr.n_groups_loc,
                                              dr.d_attn_o, dr.d_o_a, 1, st)) {
                    launch_linear(rs.kctx, dl.w_o_b, dr.d_o_a, dr.d_sub_out, 1, nullptr, st, false, false, false);
                } else {
                    for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                        launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) gl],
                                      dr.d_attn_o + (int64_t) gl * g_in,
                                      dr.d_o_a    + (int64_t) gl * o_rank,
                                      1, nullptr, st, false, false, false);
                    }
                    launch_linear(rs.kctx, dl.w_o_b, dr.d_o_a, dr.d_sub_out, 1, nullptr, st, false, false, false);
                }
            } else if (cur_T <= 16 &&
                       launch_linear_grouped_t16(rs.kctx, dl.w_o_a_groups.data(), dr.n_groups_loc,
                                                 dr.d_attn_o, dr.d_q, cur_T, st)) {
                launch_linear(rs.kctx, dl.w_o_b, dr.d_q, dr.d_sub_out, cur_T, nullptr, st, false, false, false);
            } else {
                for (int gl = 0; gl < dr.n_groups_loc; ++gl) {
                    launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) gl],
                                  dr.d_attn_o + (int64_t) gl * cur_T * g_in,
                                  dr.d_q      + (int64_t) gl * cur_T * o_rank,
                                  cur_T, nullptr, st, false, false, false);
                }
                launch_ds41_transpose_groups(dr.d_q, dr.d_attn_o, cur_T, dr.n_groups_loc, o_rank, false, st);
                launch_linear(rs.kctx, dl.w_o_b, dr.d_attn_o, dr.d_sub_out, cur_T, nullptr, st, false, false, false);
            }
        });
        if (do_detail) { sync_all_streams(); det_oproj += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }

        // AllReduce attention output across TP=2 (1 Direct PCIe P2P AllReduce!)
        if (W > 1) {
            const double tar0 = do_prof ? ds41_now_ms() : 0.0;
            if (!do_all_reduce_f32(ds41_->ranks[0].d_sub_out, (L > 1) ? ds41_->ranks[1].d_sub_out : nullptr,
                                   (size_t) cur_T * (size_t) D)) return false;
            if (do_prof || do_detail) {
                sync_all_streams();
                if (do_prof) ds41_->prof_ar_ms += (ds41_now_ms() - tar0);
                if (do_detail) { det_ar1 += (ds41_now_ms() - dt0); dt0 = ds41_now_ms(); }
            }
        }
        ds41_->prof_attn_ms += (ds41_now_ms() - ta0);

        // 2c. Attention hc_post + FFN mHC mixes + hc_pre_rmsnorm(attn_pre) + Router Top-6 + Shared Expert (overlapped with MoE DMA!)
        const double tm0 = ds41_now_ms();
        double max_router_ms = 0.0, max_fetch_ms = 0.0, max_moegpu_ms = 0.0;
        double rank_router_ms[2] = { 0.0, 0.0 }, rank_fetch_ms[2] = { 0.0, 0.0 }, rank_moegpu_ms[2] = { 0.0, 0.0 };
        run_all_ranks([&](int r) {
            auto & rs = ranks_[(size_t) r];
            auto & dr = ds41_->ranks[(size_t) r];
            auto & dl = dr.layers[(size_t) il];
            hipStream_t st = streams[(size_t) r];
            (void) hipSetDevice(dr.device_id);

            if (rs.kctx.is_uma && cur_T >= 32) {
                launch_ds41_hc_post_mix_pre_rmsnorm(dr.d_sub_out, dr.d_h_hc,
                                                    dr.d_post_mix, dr.d_comb_mix, dr.d_pre_next,
                                                    (const float *) dl.hc_ffn_fn.ptr,
                                                    (const float *) dl.hc_ffn_scale.ptr,
                                                    (const float *) dl.hc_ffn_base.ptr,
                                                    (const float *) dl.ffn_norm.ptr,
                                                    dr.d_pre_mix, dr.d_post_mix, dr.d_comb_mix, dr.d_norm,
                                                    cur_T, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
            } else {
                // Wave 11L: Lightweight 2-in-1 Fused Attention hc_post + FFN hc_pre_rmsnorm (eliminates 640 MiB d_h_hc read!),
                // followed by 4-token register-tiled FFN hc_mixes_sinkhorn!
                launch_ds41_hc_post_pre_rmsnorm(dr.d_sub_out, dr.d_h_hc,
                                                dr.d_post_mix, dr.d_comb_mix, dr.d_pre_next,
                                                (const float *) dl.ffn_norm.ptr, dr.d_norm,
                                                cur_T, D, hc, cfg.rms_eps, st);
                launch_ds41_hc_mixes_sinkhorn(dr.d_h_hc, (const float *) dl.hc_ffn_fn.ptr,
                                              (const float *) dl.hc_ffn_scale.ptr, (const float *) dl.hc_ffn_base.ptr,
                                              dr.d_pre_mix, dr.d_post_mix, dr.d_comb_mix,
                                              cur_T, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
            }
            if (!ds41_->imatrix_out_path.empty() && r == 0) {
                std::vector<float> h_xn((size_t) cur_T * D);
                (void) hipMemcpyAsync(h_xn.data(), dr.d_norm, h_xn.size() * sizeof(float), hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);
                double * gd = ds41_->im_gu.data() + (size_t) il * D;
                for (int t = 0; t < cur_T; ++t) {
                    const float * row = h_xn.data() + (size_t) t * D;
                    for (int c = 0; c < D; ++c) gd[c] += (double) row[c] * (double) row[c];
                }
                ds41_->im_gu_cnt[(size_t) il] += (uint64_t) cur_T;
            }

            // Router logits -> sqrt(softplus) + exp_probs_b Top-6!
            launch_linear(rs.kctx, dl.w_router, dr.d_norm, dr.d_router_log, cur_T, nullptr, st, false, false, false);
            int32_t * rtr_ids = (cur_T > 16) ? dr.d_pf_topk_ids : rs.kctx.moe_topk_ids;
            float *   rtr_wts = (cur_T > 16) ? dr.d_pf_topk_wts : rs.kctx.moe_topk_weights;
            launch_ds41_router_sqrtsoftplus(dr.d_router_log, (const float *) dl.exp_probs_b.ptr,
                                            rtr_ids, rtr_wts,
                                            cur_T, n_exp, top_k, cfg.moe_routed_scale, st);

            // Fast Zero-Host-Sync Direct-VRAM MXFP4 MoE path (Strix UMA: all 384 experts resident in VRAM!)
            // T == 1: zero-atomic Tile16 MXFP4 fused MoE; T >= 2 (DSpark verify & Prefill): GPU-bucketed deduplicated MoE!
            if (dl.strix_w_gate_exps.ptr != nullptr) {
                if (cur_T == 1) {
                    (void) launch_ggml_moe_experts_gpu(rs.kctx, dl.strix_w_gate_exps, dl.strix_w_up_exps, dl.strix_w_down_exps,
                                                       dr.d_norm, dr.d_sub_out, 1, top_k, st,
                                                       /*reuse_q8=*/false, /*use_geglu=*/false, cfg.swiglu_limit);
                    const bool sh_reuse_q8 = linear_uses_q8(rs.kctx, dl.w_gate_shexp, 1);
                    launch_linear(rs.kctx, dl.w_gate_shexp, dr.d_norm, dr.d_shexp_g, 1, nullptr, st, false, sh_reuse_q8, false);
                    launch_linear(rs.kctx, dl.w_up_shexp,   dr.d_norm, dr.d_shexp_u, 1, nullptr, st, false, sh_reuse_q8, false);
                    launch_ds41_clamped_swiglu(dr.d_shexp_g, dr.d_shexp_u, dr.d_shexp_g,
                                               (int64_t) dr.shexp_ff_loc, cfg.swiglu_limit, st);
                    launch_linear(rs.kctx, dl.w_down_shexp, dr.d_shexp_g, dr.d_sub_out, 1, nullptr, st, /*accumulate=*/true, false, false);
                    return;
                }
                // Run Shared Expert first into dr.d_sub_out, then atomically accumulate GPU-bucketed MXFP4 routed experts!
                launch_linear(rs.kctx, dl.w_gate_shexp, dr.d_norm, dr.d_shexp_g, cur_T, nullptr, st, false, false, false);
                launch_linear(rs.kctx, dl.w_up_shexp,   dr.d_norm, dr.d_shexp_u, cur_T, nullptr, st, false, true,  false);
                launch_ds41_clamped_swiglu(dr.d_shexp_g, dr.d_shexp_u, dr.d_shexp_g,
                                           (int64_t) cur_T * dr.shexp_ff_loc, cfg.swiglu_limit, st);
                launch_linear(rs.kctx, dl.w_down_shexp, dr.d_shexp_g, dr.d_sub_out, cur_T, nullptr, st, false, false, false);
                if (launch_strix_mxfp4_moe_grouped(rs.kctx, dl.strix_w_gate_exps, dl.strix_w_up_exps, dl.strix_w_down_exps,
                                                   dr.d_norm, dr.d_sub_out, rtr_ids, rtr_wts,
                                                   dr.d_q, dr.q_buf_bytes, cur_T, top_k, cfg.swiglu_limit, st)) {
                    return;
                }
            }

            (void) hipMemcpyAsync(dr.h_topk_ids, rtr_ids,
                                  (size_t) cur_T * top_k * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            if (cur_T > 16) {
                (void) hipMemcpyAsync(dr.h_topk_weights, rtr_wts,
                                      (size_t) cur_T * top_k * sizeof(float), hipMemcpyDeviceToHost, st);
            }
            // Persistent router sync event (ZERO hipEventCreate/Destroy in hot loop!)
            (void) hipEventRecord(dr.ev_router, st);

            // Launch Shared Expert on compute_stream CONCURRENTLY while CPU fetches L1-miss MoE experts!
            launch_linear(rs.kctx, dl.w_gate_shexp, dr.d_norm, dr.d_shexp_g, cur_T, nullptr, st, false, false, false);
            launch_linear(rs.kctx, dl.w_up_shexp,   dr.d_norm, dr.d_shexp_u, cur_T, nullptr, st, false, true,  false);
            launch_ds41_clamped_swiglu(dr.d_shexp_g, dr.d_shexp_u, dr.d_shexp_g,
                                       (int64_t) cur_T * dr.shexp_ff_loc, cfg.swiglu_limit, st);
            launch_linear(rs.kctx, dl.w_down_shexp, dr.d_shexp_g, dr.d_sub_out, cur_T, nullptr, st, false, false, false);

            // Wait for router IDs (completes immediately since router ran before shared expert!)
            const double tr0 = do_prof ? ds41_now_ms() : 0.0;
            (void) hipEventSynchronize(dr.ev_router);
            if (do_prof) rank_router_ms[r] = ds41_now_ms() - tr0;

            if (cur_T <= 16) {
                run_moe_decode_rank(r, il, do_prof ? &rank_fetch_ms[r] : nullptr, do_prof ? &rank_moegpu_ms[r] : nullptr);
            } else {
                // Wave 11E Zero-Stall Overlapped L1/L2 Prefill MoE (T > 16):
                // 1) Pack ALL active experts' (tids, wts) into ONE pinned H2D transfer per layer (0 pageable stalls!).
                // 2) Execute ALL L1-resident experts FIRST on compute_stream (0 DMA wait!).
                // 3) Double-buffer L2 misses in 16-expert batches so PCIe Gen5 H2D overlaps 100% with GPU MoE compute!
                std::vector<std::vector<std::pair<int32_t, float>>> exp_toks((size_t) n_exp);
                std::vector<int32_t> active_eids;
                active_eids.reserve(256);
                for (int t = 0; t < cur_T; ++t) {
                    for (int k = 0; k < top_k; ++k) {
                        const int32_t eid = dr.h_topk_ids[t * top_k + k];
                        const float   wt  = dr.h_topk_weights[t * top_k + k];
                        if (eid >= dr.exp_start && eid < dr.exp_end) {
                            if (exp_toks[(size_t) eid].empty()) active_eids.push_back(eid);
                            exp_toks[(size_t) eid].push_back({ t, wt });
                        }
                    }
                }
                if (!active_eids.empty()) {
                    // Pack all (tids, wts) contiguously into pinned buffer and issue ONE H2D copy!
                    std::vector<int> exp_off((size_t) n_exp, 0);
                    int total_pairs = 0;
                    for (int32_t eid : active_eids) {
                        exp_off[(size_t) eid] = total_pairs;
                        for (const auto & pr : exp_toks[(size_t) eid]) {
                            dr.h_pf_tids[total_pairs] = pr.first;
                            dr.h_pf_wts[total_pairs]  = pr.second;
                            ++total_pairs;
                        }
                    }
                    (void) hipMemcpyAsync(dr.d_pf_tids, dr.h_pf_tids, (size_t) total_pairs * sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void) hipMemcpyAsync(dr.d_pf_wts,  dr.h_pf_wts,  (size_t) total_pairs * sizeof(float),   hipMemcpyHostToDevice, st);

                    const WeightLayout elay = dl.exp_is_swiz ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
                    static const bool disable_batched_pf =
                        (std::getenv("ROCMFPX_NO_BATCHED_PF_MOE") && std::atoi(std::getenv("ROCMFPX_NO_BATCHED_PF_MOE")) != 0);
                    const bool use_batched_pf_trellis =
                        !disable_batched_pf &&
                        rs.kctx.is_gfx12 &&
                        dl.exp_is_swiz &&
                        ds41_->imatrix_out_path.empty() &&
                        (dl.exp_gate_type == dl.exp_up_type) &&
                        (dl.exp_gate_type == TensorType::Q1_5_ROCMFPX || dl.exp_gate_type == TensorType::Q2_T_ROCMFPX) &&
                        (dl.exp_down_type == TensorType::Q1_5_ROCMFPX || dl.exp_down_type == TensorType::Q2_T_ROCMFPX) &&
                        (D % 256 == 0) && (d_ff_exp % 256 == 0);

                    uint32_t * pf_x_fp8   = nullptr;
                    float *    pf_x_sc    = nullptr;
                    uint32_t * pf_h_fp8   = nullptr;
                    float *    pf_h_sc    = nullptr;
                    float *    pf_h_f32   = nullptr;
                    float *    pf_y_pair  = nullptr;
                    uint32_t * pf_w_pool  = (uint32_t *) rs.kctx.bf16_weight_buf;
                    size_t     pf_sub_cap = 0; // max pairs in a B_sub-expert L3 sub-batch
                    int        pf_b_sub   = 0;
                    int        pf_slot_cursor = 0;
                    if (use_batched_pf_trellis && pf_w_pool) {
                        const size_t exp_w_b = (size_t) D * (size_t) d_ff_exp;
                        const size_t w_pool_b = rs.kctx.bf16_weight_elems * sizeof(uint16_t);
                        int req_b = 4; // 4 * 11.25 MiB = 45 MiB <= 64 MiB R9700 Infinity Cache (L3)!
                        if (const char * eb = std::getenv("ROCMFPX_DS41_PF_SUB_B")) {
                            const int v = std::atoi(eb);
                            if (v >= 1 && v <= 6) req_b = v;
                        }
                        pf_b_sub = (int) std::min<size_t>((size_t) req_b, w_pool_b / std::max<size_t>(1, exp_w_b));
                        uint8_t * ao_base = (uint8_t *) dr.d_attn_o;
                        auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
                        const size_t x_fp8_b = align256((size_t) n_tokens * (size_t) D);
                        const size_t x_sc_b  = align256((size_t) n_tokens * sizeof(float));
                        const size_t h_base_off = x_fp8_b + x_sc_b;
                        const size_t rem_ao = (dr.attn_o_buf_bytes > h_base_off + 512ull)
                                                  ? (dr.attn_o_buf_bytes - h_base_off - 512ull)
                                                  : 0ull;
                        const size_t cap_ao = rem_ao / ((size_t) d_ff_exp + sizeof(float));
                        const size_t cap_q  = dr.q_buf_bytes / ((size_t) std::max(D, d_ff_exp) * sizeof(float));
                        pf_sub_cap = std::min(cap_ao, cap_q);
                        if (pf_b_sub >= 1 && pf_sub_cap >= (size_t) n_tokens) {
                            pf_x_fp8  = (uint32_t *) ao_base;
                            pf_x_sc   = (float *) (ao_base + x_fp8_b);
                            pf_h_fp8  = (uint32_t *) (ao_base + h_base_off);
                            pf_h_sc   = (float *) (ao_base + h_base_off + align256(pf_sub_cap * (size_t) d_ff_exp));
                            pf_h_f32  = dr.d_q;
                            pf_y_pair = dr.d_q; // Disjoint: Y_pair runs AFTER quant_f32_to_fp8_perrow(H_f32 -> H_fp8)!
                            // Quantize dr.d_norm ONCE per layer for ALL active experts (eliminates 192 gather + 192 quant_x)!
                            launch_ds41_quant_f32_to_fp8_perrow(dr.d_norm, pf_x_fp8, pf_x_sc, n_tokens, D, st);
                        }
                    }
                    const bool batched_pf_ready = use_batched_pf_trellis && (pf_b_sub >= 1) && (pf_sub_cap >= (size_t) n_tokens);

                    auto run_one_pf_expert = [&](int32_t eid, const MoEExpertPtrs & ep) {
                        const int m_e = (int) exp_toks[(size_t) eid].size();
                        const int pof = exp_off[(size_t) eid];
                        const int32_t * d_tids_e = dr.d_pf_tids + pof;
                        const float *   d_wts_e  = dr.d_pf_wts  + pof;
                        const int ff_loc = (dr.d_ff_exp_loc > 0) ? dr.d_ff_exp_loc : d_ff_exp;
                        launch_ds41_gather_rows(dr.d_norm, d_tids_e, dr.d_pf_x, m_e, D, st);

                        DeviceTensor wg{}, wu{}, wd{};
                        wg.ptr = ep.gate; wg.type = dl.exp_gate_type; wg.layout = elay; wg.tier = MemoryTier::VRAM; wg.ne[0] = D; wg.ne[1] = ff_loc;
                        wu.ptr = ep.up;   wu.type = dl.exp_up_type;   wu.layout = elay; wu.tier = MemoryTier::VRAM; wu.ne[0] = D; wu.ne[1] = ff_loc;
                        wd.ptr = ep.down; wd.type = dl.exp_down_type; wd.layout = elay; wd.tier = MemoryTier::VRAM; wd.ne[0] = ff_loc; wd.ne[1] = D;

                        launch_linear(rs.kctx, wg, dr.d_pf_x, dr.d_pf_g, m_e, nullptr, st, false, false, false);
                        launch_linear(rs.kctx, wu, dr.d_pf_x, dr.d_pf_u, m_e, nullptr, st, false, true,  false);
                        launch_ds41_clamped_swiglu(dr.d_pf_g, dr.d_pf_u, dr.d_pf_g, (int64_t) m_e * ff_loc, cfg.swiglu_limit, st);
                        if (!ds41_->imatrix_out_path.empty()) {
                            std::vector<float> h_sw((size_t) m_e * ff_loc);
                            (void) hipMemcpyAsync(h_sw.data(), dr.d_pf_g, h_sw.size() * sizeof(float), hipMemcpyDeviceToHost, st);
                            (void) hipStreamSynchronize(st);
                            double * dd = ds41_->im_dn.data() + ((size_t) il * n_exp + eid) * d_ff_exp;
                            for (int i = 0; i < m_e; ++i) {
                                const float * row = h_sw.data() + (size_t) i * ff_loc;
                                for (int c = 0; c < ff_loc; ++c) dd[c] += (double) row[c] * (double) row[c];
                            }
                            ds41_->im_dn_cnt[(size_t) il * n_exp + eid] += (uint64_t) m_e;
                        }
                        launch_linear(rs.kctx, wd, dr.d_pf_g, dr.d_pf_out, m_e, nullptr, st, false, false, false);
                        launch_ds41_scatter_add_rows(dr.d_pf_out, d_tids_e, d_wts_e, dr.d_sub_out, m_e, D, st);
                    };

                    auto run_pf_batch = [&](const int32_t * batch_eids, const MoEExpertPtrs * batch_ptrs, size_t cnt) {
                        if (cnt == 0) return;
                        if (!batched_pf_ready) {
                            for (size_t bi = 0; bi < cnt; ++bi) {
                                run_one_pf_expert(batch_eids[bi], batch_ptrs[bi]);
                            }
                            return;
                        }
                        // Execute in L3-resident sub-batches of up to pf_b_sub (default 4 -> 45 MiB <= 64 MiB L3)!
                        size_t idx = 0;
                        while (idx < cnt) {
                            Ds41PfSubBatch sb_g{}, sb_u{}, sb_d{};
                            Ds41PfSubTiles tiles{};
                            int h_pairs = 0;
                            while (idx < cnt && sb_g.n_exp < pf_b_sub) {
                                const int32_t eid = batch_eids[idx];
                                const int m_e = (int) exp_toks[(size_t) eid].size();
                                const int t_need = (m_e + 127) / 128;
                                if (sb_g.n_exp > 0 && ((size_t) (h_pairs + m_e) > pf_sub_cap || tiles.n_tiles + t_need > 64)) {
                                    break;
                                }
                                if ((size_t) m_e > pf_sub_cap || t_need > 64 || m_e > 32767) {
                                    run_one_pf_expert(eid, batch_ptrs[idx]);
                                    ++idx;
                                    continue;
                                }
                                const int bi = sb_g.n_exp++;
                                sb_u.n_exp = sb_g.n_exp;
                                sb_d.n_exp = sb_g.n_exp;
                                sb_g.w[bi] = batch_ptrs[idx].gate;
                                sb_u.w[bi] = batch_ptrs[idx].up;
                                sb_d.w[bi] = batch_ptrs[idx].down;
                                sb_g.pair_off[bi] = sb_u.pair_off[bi] = sb_d.pair_off[bi] = exp_off[(size_t) eid];
                                sb_g.h_off[bi]    = sb_u.h_off[bi]    = sb_d.h_off[bi]    = h_pairs;
                                sb_g.m_e[bi]      = sb_u.m_e[bi]      = sb_d.m_e[bi]      = m_e;
                                for (int n0 = 0; n0 < m_e; n0 += 128) {
                                    tiles.exp_idx[tiles.n_tiles] = (int16_t) bi;
                                    tiles.n0[tiles.n_tiles]      = (int16_t) n0;
                                    ++tiles.n_tiles;
                                }
                                h_pairs += m_e;
                                ++idx;
                            }
                            if (sb_g.n_exp == 0 || tiles.n_tiles == 0) continue;

                            // Build O(h_pairs) zero-atomic gather-reduce map in pinned ring slot!
                            const int slot = (pf_slot_cursor++) & (Ds41Rank::PF_RED_SLOTS - 1);
                            if (dr.ev_pf_armed[slot]) {
                                (void) hipEventSynchronize(dr.ev_pf_desc[slot]);
                                dr.ev_pf_armed[slot] = false;
                            }
                            int32_t * h_tok  = dr.h_pf_act_tok[slot];
                            int32_t * h_rows = dr.h_pf_act_rows[slot];
                            uint8_t * h_cnt  = dr.h_pf_act_cnt[slot];
                            int n_act = 0;
                            for (int bi = 0; bi < sb_g.n_exp; ++bi) {
                                const int pof = sb_g.pair_off[bi];
                                const int hof = sb_g.h_off[bi];
                                const int me  = sb_g.m_e[bi];
                                for (int i = 0; i < me; ++i) {
                                    const int32_t tk = dr.h_pf_tids[pof + i];
                                    int32_t s = dr.pf_tok_slot[(size_t) tk];
                                    if (s < 0) {
                                        s = n_act++;
                                        dr.pf_tok_slot[(size_t) tk] = s;
                                        h_tok[s] = tk;
                                        h_cnt[s] = 0;
                                    }
                                    const uint8_t c = h_cnt[s]++;
                                    h_rows[(size_t) s * 6u + c] = hof + i;
                                }
                            }
                            for (int s = 0; s < n_act; ++s) dr.pf_tok_slot[(size_t) h_tok[s]] = -1;

                            (void) hipMemcpyAsync(dr.d_pf_act_tok[slot],  h_tok,  (size_t) n_act * sizeof(int32_t),      hipMemcpyHostToDevice, st);
                            (void) hipMemcpyAsync(dr.d_pf_act_rows[slot], h_rows, (size_t) n_act * 6u * sizeof(int32_t), hipMemcpyHostToDevice, st);
                            (void) hipMemcpyAsync(dr.d_pf_act_cnt[slot],  h_cnt,  (size_t) n_act * sizeof(uint8_t),      hipMemcpyHostToDevice, st);
                            (void) hipEventRecord(dr.ev_pf_desc[slot], st);
                            dr.ev_pf_armed[slot] = true;

                            (void) launch_ds41_trellis_moe_prefill_l3_fp8(
                                dl.exp_gate_type, dl.exp_down_type,
                                sb_g, sb_u, sb_d, tiles, h_pairs,
                                dr.d_pf_tids, dr.d_pf_wts,
                                pf_x_fp8, pf_x_sc, pf_w_pool,
                                pf_h_f32, pf_h_fp8, pf_h_sc, pf_y_pair,
                                dr.d_pf_act_tok[slot], dr.d_pf_act_rows[slot], dr.d_pf_act_cnt[slot],
                                n_act, dr.d_sub_out,
                                D, d_ff_exp, cfg.swiglu_limit, st);
                        }
                    };

                    if (dl.strix_w_gate_exps.ptr != nullptr) {
                        const int ff_loc = (dr.d_ff_exp_loc > 0) ? dr.d_ff_exp_loc : d_ff_exp;
                        const size_t gu_eb = (size_t) ff_loc * (size_t) (D / 32) * 17u;
                        const size_t dn_eb = (size_t) D * (size_t) (ff_loc / 32) * 17u;
                        for (int32_t eid : active_eids) {
                            MoEExpertPtrs ep{};
                            ep.gate = (uint8_t *) dl.strix_w_gate_exps.ptr + (size_t) eid * gu_eb;
                            ep.up   = (uint8_t *) dl.strix_w_up_exps.ptr   + (size_t) eid * gu_eb;
                            ep.down = (uint8_t *) dl.strix_w_down_exps.ptr + (size_t) eid * dn_eb;
                            run_one_pf_expert(eid, ep);
                        }
                    } else if (dr.moe_cache->is_exclusive()) {
                        std::vector<MoEExpertPtrs> l1_ptrs(active_eids.size());
                        std::vector<uint8_t>       is_hit(active_eids.size(), 0);
                        dr.moe_cache->lookup_l1_exclusive(il, active_eids.data(), active_eids.size(), l1_ptrs.data(), is_hit.data());
                        std::vector<int32_t> hit_eids, miss_eids;
                        std::vector<MoEExpertPtrs> hit_ptrs;
                        hit_eids.reserve(active_eids.size());
                        hit_ptrs.reserve(active_eids.size());
                        miss_eids.reserve(active_eids.size());
                        for (size_t i = 0; i < active_eids.size(); ++i) {
                            if (is_hit[i]) {
                                hit_eids.push_back(active_eids[i]);
                                hit_ptrs.push_back(l1_ptrs[i]);
                            } else {
                                miss_eids.push_back(active_eids[i]);
                            }
                        }
                        // Wave 11L True 2-Stage Double-Buffered Async Prefetch + Batched In-Kernel Trellis FP8 MoE!
                        const bool l2_async_pf = dr.moe_cache->is_layer_l2_registered(il);
                        const size_t batch_e = batched_pf_ready ? 24 : 16;
                        MoEExpertPtrs ptrs_buf[2][24];
                        int bank_cur = -1;
                        int buf_cur  = 0;
                        if (l2_async_pf && !miss_eids.empty()) {
                            const size_t cnt0 = std::min(batch_e, miss_eids.size());
                            bank_cur = dr.moe_cache->prefetch_experts_exclusive(il, miss_eids.data(), cnt0, ptrs_buf[0]);
                        }
                        // Execute ALL L1-resident experts in ONE batched FP8 WMMA launch (overlaps with L2 DMA/staging!)
                        if (!hit_eids.empty()) {
                            run_pf_batch(hit_eids.data(), hit_ptrs.data(), hit_eids.size());
                        }
                        if (!l2_async_pf && !miss_eids.empty()) {
                            const size_t cnt0 = std::min(batch_e, miss_eids.size());
                            bank_cur = dr.moe_cache->prefetch_experts_exclusive(il, miss_eids.data(), cnt0, ptrs_buf[0]);
                        }
                        for (size_t off = 0; off < miss_eids.size(); off += batch_e) {
                            const size_t cnt = std::min(batch_e, miss_eids.size() - off);
                            const size_t next_off = off + batch_e;
                            int bank_next = -1;
                            const int buf_next = buf_cur ^ 1;
                            if (l2_async_pf && next_off < miss_eids.size()) {
                                const size_t cnt_n = std::min(batch_e, miss_eids.size() - next_off);
                                bank_next = dr.moe_cache->prefetch_experts_exclusive(il, miss_eids.data() + next_off, cnt_n, ptrs_buf[buf_next]);
                            }
                            if (bank_cur >= 0) {
                                dr.moe_cache->wait_prefetched_exclusive(bank_cur, st);
                                run_pf_batch(miss_eids.data() + off, ptrs_buf[buf_cur], cnt);
                                dr.moe_cache->release_prefetched_exclusive(bank_cur, st);
                            }
                            // For pageable L2 layers, enqueue GPU compute of `bank_cur` FIRST so the GPU runs
                            // the full batch in parallel while the CPU executes blocking pageable H2D for `next`!
                            if (!l2_async_pf && next_off < miss_eids.size()) {
                                const size_t cnt_n = std::min(batch_e, miss_eids.size() - next_off);
                                bank_next = dr.moe_cache->prefetch_experts_exclusive(il, miss_eids.data() + next_off, cnt_n, ptrs_buf[buf_next]);
                            }
                            bank_cur = bank_next;
                            buf_cur  = buf_next;
                        }
                    } else {
                        const size_t batch_e = std::max<size_t>(1, std::min<size_t>(24, dr.moe_cache->l1_capacity_for_layer(il)));
                        std::vector<MoEExpertPtrs> ptrs(batch_e);
                        for (size_t off = 0; off < active_eids.size(); off += batch_e) {
                            const size_t cnt = std::min(batch_e, active_eids.size() - off);
                            if (!dr.moe_cache->fetch_experts(il, active_eids.data() + off, cnt, st, ptrs.data())) continue;
                            run_pf_batch(active_eids.data() + off, ptrs.data(), cnt);
                        }
                    }
                }
            }
        });

        if (do_prof) {
            max_router_ms = std::max(rank_router_ms[0], rank_router_ms[1]);
            max_fetch_ms  = std::max(rank_fetch_ms[0],  rank_fetch_ms[1]);
            max_moegpu_ms = std::max(rank_moegpu_ms[0], rank_moegpu_ms[1]);
            ds41_->prof_router_ms  += max_router_ms;
            ds41_->prof_fetch_ms   += max_fetch_ms;
            ds41_->prof_moe_gpu_ms += max_moegpu_ms;
        }

        // 1 Combined Direct PCIe P2P AllReduce for (MoE Routed + Shared Expert) across TP/EP=2!
        if (do_detail) { sync_all_streams(); det_moe += (ds41_now_ms() - tm0); dt0 = ds41_now_ms(); }
        if (W > 1) {
            const double tar0 = do_prof ? ds41_now_ms() : 0.0;
            if (!do_all_reduce_f32(ds41_->ranks[0].d_sub_out, (L > 1) ? ds41_->ranks[1].d_sub_out : nullptr,
                                   (size_t) cur_T * (size_t) D)) return false;
            if (do_prof || do_detail) {
                sync_all_streams();
                if (do_prof) ds41_->prof_ar_ms += (ds41_now_ms() - tar0);
                if (do_detail) { det_ar2 += (ds41_now_ms() - dt0); }
            }
        }

        // FFN hc_post (in-place on d_h_hc! Defer & fuse 3-in-1 with next layer's attn mHC on prefill when safe!)
        bool can_defer_post = (cur_T >= 32 && hc == 4 && ((D & 3) == 0) && D <= 5120 && il + 1 < n_layers);
        if (can_defer_post) {
            const auto & dl_next0 = ds41_->ranks[0].layers[(size_t) (il + 1)];
            if (dl_next0.engram_idx >= 0 && ds41_->has_engram) can_defer_post = false;
            if (can_defer_post && ds41_->dspark.enabled && ds_n > 0) {
                for (int tl : ds41_->dspark.target_layers) {
                    if (tl == il + 1) { can_defer_post = false; break; }
                }
            }
        }
        if (can_defer_post) {
            deferred_ffn_hc_post = true;
        } else {
            run_all_ranks([&](int r) {
                auto & dr = ds41_->ranks[(size_t) r];
                hipStream_t st = streams[(size_t) r];
                (void) hipSetDevice(dr.device_id);
                launch_ds41_hc_post(dr.d_sub_out, dr.d_h_hc, dr.d_post_mix, dr.d_comb_mix, dr.d_h_hc, cur_T, D, hc, st);
            });
        }
        ds41_->prof_moe_ms += (ds41_now_ms() - tm0);
    }
    if (do_detail && n_tokens >= 1024) {
        std::fprintf(stderr, "[DETAIL T=%d%s] qkv+eng=%.1fms idx=%.1fms swa=%.1fms oproj=%.1fms ar1=%.1fms moe=%.1fms ar2=%.1fms | sum=%.1fms\n",
                     n_tokens, swa_bounded_active ? ",BOUNDED" : "", det_qkv, det_idx, det_swa, det_oproj, det_ar1, det_moe, det_ar2,
                     det_qkv + det_idx + det_swa + det_oproj + det_ar1 + det_moe + det_ar2);
    }

    // 3. Final hc_pre + output_norm + Sharded LM Head + Argmax (and populate ranks_[0].d_logits!)
    const int final_row_off = swa_bounded_active ? (cur_T - 1) : row_off;
    run_all_ranks([&](int r) {
        auto & rs = ranks_[(size_t) r];
        auto & dr = ds41_->ranks[(size_t) r];
        hipStream_t st = streams[(size_t) r];
        (void) hipSetDevice(dr.device_id);
        launch_ds41_hc_pre_rmsnorm(dr.d_h_hc + (int64_t) final_row_off * hc * D,
                                   dr.d_pre_mix + (int64_t) final_row_off * hc,
                                   (const float *) dr.output_norm.ptr,
                                   dr.d_norm, n_logit_rows, D, hc, cfg.rms_eps, st);
        // Compute sharded LM head rows [n_logit_rows, vocab_loc] (chunk <= 16 if compute_all_logits & large T!)
        for (int off = 0; off < n_logit_rows; off += 16) {
            const int tc = std::min(16, n_logit_rows - off);
            launch_linear(rs.kctx, dr.lm_head_shard, dr.d_norm + (int64_t) off * D,
                          dr.d_logits_loc + (int64_t) off * dr.vocab_loc, tc, nullptr, st, false, false, false);
        }
        launch_argmax_f32(dr.d_logits_loc, dr.d_am_id, dr.d_am_val, n_logit_rows, dr.vocab_loc, st);
        (void) hipMemcpyAsync(dr.h_am_id,  dr.d_am_id,  (size_t) n_logit_rows * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(dr.h_am_val, dr.d_am_val, (size_t) n_logit_rows * sizeof(float),   hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
    });
    } // end else (!use_single_loop)

    // Merge global argmax across TP ranks (ranks_[r].d_logits ALREADY points to dr.d_logits_loc -> 0 P2P logits copy!)
    if (skip_argmax_sync && use_single_loop) {
        out_argmax.assign((size_t) n_logit_rows, 0);
    } else if (is_usb4 && W == 2) {
        auto & dr0 = ds41_->ranks[0];
        out_argmax.resize((size_t) n_logit_rows);
        if (comm_.global_rank(0) == 0) {
            std::vector<int32_t> p_id((size_t) n_logit_rows);
            std::vector<float>   p_val((size_t) n_logit_rows);
            if (!comm_.ctrl().recv_exact(p_id.data(),  (size_t) n_logit_rows * sizeof(int32_t)) ||
                !comm_.ctrl().recv_exact(p_val.data(), (size_t) n_logit_rows * sizeof(float))) {
                return false;
            }
            const int32_t peer_off = (int32_t) ((int64_t) cfg.n_vocab / 2);
            for (int i = 0; i < n_logit_rows; ++i) {
                if (p_val[(size_t) i] > dr0.h_am_val[i]) {
                    out_argmax[(size_t) i] = p_id[(size_t) i] + peer_off;
                } else {
                    out_argmax[(size_t) i] = dr0.h_am_id[i] + (int32_t) dr0.vocab_off;
                }
            }
        } else {
            if (!comm_.ctrl().send_exact(dr0.h_am_id,  (size_t) n_logit_rows * sizeof(int32_t)) ||
                !comm_.ctrl().send_exact(dr0.h_am_val, (size_t) n_logit_rows * sizeof(float))) {
                return false;
            }
            for (int i = 0; i < n_logit_rows; ++i) out_argmax[(size_t) i] = dr0.h_am_id[i] + (int32_t) dr0.vocab_off;
        }
    } else {
        out_argmax.resize((size_t) n_logit_rows);
        for (int i = 0; i < n_logit_rows; ++i) {
            int32_t best_id = ds41_->ranks[0].h_am_id[i] + (int32_t) ds41_->ranks[0].vocab_off;
            float   best_v  = ds41_->ranks[0].h_am_val[i];
            for (int r = 1; r < L; ++r) {
                if (ds41_->ranks[(size_t) r].h_am_val[i] > best_v) {
                    best_v  = ds41_->ranks[(size_t) r].h_am_val[i];
                    best_id = ds41_->ranks[(size_t) r].h_am_id[i] + (int32_t) ds41_->ranks[(size_t) r].vocab_off;
                }
            }
            out_argmax[(size_t) i] = best_id;
        }
    }

    // 4. Inject committed context into DSpark window KV ring (last <= 128 window tokens; deferred during speculative verify!)
    if (ds41_->dspark.enabled && do_commit && ds_n > 0) {
        ds41_dspark_inject(pos + ds_beg, ds_n, 0);
        if (!skip_argmax_sync || !use_single_loop) {
            (void) hipSetDevice(ds41_->ranks[ds41_->dspark.owner_rank].device_id);
            (void) hipStreamSynchronize(mem_.compute_stream(ds41_->dspark.owner_rank));
        }
    }

    // Track exact live KV token prefix for zero-latency multi-turn prefix reuse & checkpointing!
    if (pos > (int) live_kv_tokens_.size()) {
        live_kv_tokens_.clear();
    } else {
        live_kv_tokens_.resize((size_t) (pos + n_tokens));
        for (int t = 0; t < n_tokens; ++t) live_kv_tokens_[(size_t) (pos + t)] = token_ids[t];
    }

    ++ds41_->prof_steps;
    // Dynamic Hot-Expert L1 Promotion now runs between requests via rebalance_ds41_hot_experts()
    // so synchronous D2H/H2D expert swaps NEVER stall prefill TTFT or mid-stream decode 1%-low ITL!
    // (Set ROCMFPX_HOT_L1_INLINE=1 to opt back into inline rebalancing for single-shot CLI runs.)
    static const bool inline_hot_l1 = (std::getenv("ROCMFPX_HOT_L1_INLINE") && std::atoi(std::getenv("ROCMFPX_HOT_L1_INLINE")) != 0);
    const char * no_hot_l1 = std::getenv("ROCMFPX_NO_HOT_L1");
    if (inline_hot_l1 && (!no_hot_l1 || std::atoi(no_hot_l1) == 0) &&
        (n_tokens > 16 || ds41_->prof_steps == 6 || ds41_->prof_steps == 20 || (ds41_->prof_steps % 64 == 0))) {
        const int max_sw = (n_tokens > 16) ? 24 : 8;
        run_all_ranks([&](int r) {
            auto & dr = ds41_->ranks[(size_t) r];
            if (dr.moe_cache && dr.moe_cache->is_exclusive()) {
                (void) dr.moe_cache->rebalance_l1_hot(max_sw);
            }
        });
    }
    if (std::getenv("ROCMFPX_PROFILE") && (ds41_->prof_steps % 10 == 0 || n_tokens > 16)) {
        std::fprintf(stderr, "[PROF ds41 step=%llu T=%d] eng=%.1f attn=%.1f rtr=%.1f fetch=%.1f moegpu=%.1f ar=%.1f moe=%.1f dspk=%.1f",
                     (unsigned long long) ds41_->prof_steps, n_tokens,
                     ds41_->prof_engram_ms, ds41_->prof_attn_ms, ds41_->prof_router_ms,
                     ds41_->prof_fetch_ms, ds41_->prof_moe_gpu_ms, ds41_->prof_ar_ms,
                     ds41_->prof_moe_ms, ds41_->prof_dspark_ms);
        for (int r = 0; r < L; ++r) {
            if (!ds41_->ranks[(size_t) r].moe_cache) continue;
            const auto stc = ds41_->ranks[(size_t) r].moe_cache->stats();
            std::fprintf(stderr, " | G%d(L1=%llu L2=%llu L3=%llu dma=%.1f io=%.1f)",
                         ds41_->ranks[(size_t) r].device_id,
                         (unsigned long long) stc.l1_hits, (unsigned long long) stc.l2_hits, (unsigned long long) stc.l3_misses,
                         stc.l2_dma_ms, stc.l3_io_ms);
        }
        std::fprintf(stderr, "\n");
    }
    return true;
}

// =============================================================================
// Speculative Verify Commit (Zero-Replay Exact Rollback for Ring KV + Compressor + DSpark!)
// =============================================================================

bool InferenceEngine::ds41_commit_verify(int pos_start, int n_accepted_total) {
    if (!ds41_) return false;
    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd  = (uint32_t) DistCmdType::DS41_COMMIT_VERIFY;
        hdr.arg0 = pos_start;
        hdr.arg1 = n_accepted_total;
        if (!comm_.ctrl().send_cmd(hdr)) return false;
    }
    const ModelConfig & cfg = gguf_.config();
    const int L        = (int) ds41_->ranks.size();
    const int n_layers = (int) cfg.n_layer;
    const int hd       = (int) cfg.head_dim_k;
    const int win_size = (int) (cfg.sliding_window > 0 ? cfg.sliding_window : 128);
    const int n_acc    = std::max(1, std::min(n_accepted_total, ds41_->verify_n_tokens));

    for (int r = 0; r < L; ++r) {
        auto & dr = ds41_->ranks[(size_t) r];
        hipStream_t st = mem_.compute_stream(r);
        (void) hipSetDevice(dr.device_id);
        // Wave 11L: Single-launch batched KV ring commit across ALL 40 layers (80 launches -> 2!)
        if (dr.d_verify_kv_ptrs && dr.d_win_ring_ptrs) {
            launch_ds41_kv_ring_store_batched(dr.d_verify_kv_ptrs, dr.d_win_ring_ptrs,
                                              n_layers, n_acc, hd, pos_start, win_size, st);
        }
        for (int il = 0; il < n_layers; ++il) {
            auto & dl = dr.layers[(size_t) il];
            if (!dr.d_verify_kv_ptrs || !dr.d_win_ring_ptrs) {
                launch_ds41_kv_ring_store(dl.verify_kv_buf, dl.window_ring_f16, n_acc, hd, pos_start, win_size, st);
            }
            // For ratio==2 kv_source_layers, restore pre-verify state and update tail if (pos_start + n_acc) is odd!
            if (dl.is_kv_source && dl.compress_ratio > 1) {
                (void) hipMemcpyAsync(dl.comp_kv_state,    dl.snap_comp_kv, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                (void) hipMemcpyAsync(dl.comp_score_state, dl.snap_comp_sc, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                if (((pos_start + n_acc) & 1) != 0) {
                    const int tail = n_acc - 1;
                    (void) hipMemcpyAsync(dl.comp_kv_state,    dl.verify_comp_kv_s + (int64_t) tail * hd, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(dl.comp_score_state, dl.verify_comp_sc_s + (int64_t) tail * hd, hd * sizeof(float), hipMemcpyDeviceToDevice, st);
                }
            }
        }
    }
    if (ds41_->has_engram && (int) ds41_->engram_comp_hist.size() > pos_start + n_acc) {
        ds41_->engram_comp_hist.resize((size_t) (pos_start + n_acc));
    }
    if (ds41_->dspark.enabled) {
        ds41_dspark_inject(pos_start, n_acc, 0);
    }
    for (int r = 0; r < L; ++r) {
        (void) hipSetDevice(ds41_->ranks[(size_t) r].device_id);
        (void) hipStreamSynchronize(mem_.compute_stream(r));
    }
    ds41_->verify_mode = false;
    return true;
}

// =============================================================================
// DSpark 3-Layer Parallel Block Drafter (100% Resident on GPU[last], ZERO AllReduce!)
// =============================================================================

bool InferenceEngine::ds41_dspark_run_layers(int32_t anchor_tok, int pos_anchor) {
    if (!ds41_ || !ds41_->dspark.enabled) return false;
    auto & ds = ds41_->dspark;
    if (ds.ring_end_pos < 0 || pos_anchor <= 0) return false;

    const ModelConfig & cfg = gguf_.config();
    const int r        = ds.owner_rank;
    const int B        = ds.block_size; // 5
    const int D        = (int) cfg.n_embd;
    const int hc       = (int) cfg.hc_count;
    const int n_head   = (int) cfg.n_head;
    const int hd       = (int) cfg.head_dim_k;
    const int rd       = (int) cfg.rope_dim;
    const int q_lora   = (int) cfg.q_lora_rank;
    const int o_groups = (int) (cfg.o_groups > 0 ? cfg.o_groups : 8);
    const int o_rank   = (int) (cfg.o_lora_rank > 0 ? cfg.o_lora_rank : 1024);
    const float attn_scale = 1.0f / std::sqrt((float) hd);

    auto & rs = ranks_[(size_t) r];
    auto & dr = ds41_->ranks[(size_t) r];
    hipStream_t st = mem_.compute_stream(r);
    (void) hipSetDevice(dr.device_id);

    // 1. Update [anchor_tok, noise..noise] + [pos_anchor, ring_end_pos] in ONE tiny 40B H2D copy!
    ds.h_blk_ids[0] = anchor_tok;
    for (int i = 1; i < B; ++i) ds.h_blk_ids[i] = ds.noise_tok_id;
    ds.h_dyn_pos[0] = pos_anchor;
    ds.h_dyn_pos[1] = ds.ring_end_pos;
    (void) hipMemcpyAsync(ds.d_blk_ids, ds.h_blk_ids, 10 * sizeof(int32_t), hipMemcpyHostToDevice, st);

    auto emit_body = [&](bool use_dev_pos) {
        const int32_t * d_pos_ptr = use_dev_pos ? ds.d_dyn_pos : nullptr;
        launch_embed_lookup(dr.tok_embd, ds.d_blk_ids, ds.d_embd, B, st);
        launch_ds41_hc_expand(ds.d_embd, ds.d_h_hc, ds.d_pre_mix, B, D, hc, st);

        // 2. Run all 3 DSpark layers (bidirectional attention over window_ring[..ring_end_pos] + B draft tokens,
        //    128 preswizzled MXFP4 experts top-3 + 1 Q8_0 shared expert — ZERO AllReduce!)
        for (int l = 0; l < ds.n_layers; ++l) {
            auto & dl = ds.layers[(size_t) l];
            launch_ds41_hc_mixes_sinkhorn(ds.d_h_hc, (const float *) dl.hc_attn_fn.ptr,
                                          (const float *) dl.hc_attn_scale.ptr, (const float *) dl.hc_attn_base.ptr,
                                          ds.d_pre_next, ds.d_post_mix, ds.d_comb_mix,
                                          B, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
            launch_ds41_hc_pre_rmsnorm(ds.d_h_hc, ds.d_pre_mix, (const float *) dl.attn_norm.ptr,
                                       ds.d_norm, B, D, hc, cfg.rms_eps, st);

            launch_linear(rs.kctx, dl.w_q_a, ds.d_norm, ds.d_qr, B, nullptr, st, false, false, false);
            const bool ds_share_qkv_q8 = (dl.w_q_a.type == dl.w_kv.type && dl.w_q_a.layout == dl.w_kv.layout &&
                                          dl.w_q_a.has_hadamard == dl.w_kv.has_hadamard &&
                                          linear_uses_q8(rs.kctx, dl.w_q_a, B) && linear_uses_q8(rs.kctx, dl.w_kv, B));
            launch_linear(rs.kctx, dl.w_kv, ds.d_norm, ds.d_kv, B, nullptr, st, false, ds_share_qkv_q8, false);
            launch_ds41_rmsnorm(ds.d_qr, (const float *) dl.q_a_norm.ptr, ds.d_qr, B, q_lora, cfg.rms_eps, st);
            launch_linear(rs.kctx, dl.w_q_b, ds.d_qr, ds.d_q, B, nullptr, st, false, false, false);
            launch_ds41_rope_interleaved(ds.d_q, dr.d_cos_swa, dr.d_sin_swa, B, n_head, hd, rd, pos_anchor, 1, false, st, d_pos_ptr);

            launch_ds41_rmsnorm(ds.d_kv, (const float *) dl.kv_a_norm.ptr, ds.d_kv, B, hd, cfg.rms_eps, st);
            launch_ds41_rope_interleaved(ds.d_kv, dr.d_cos_swa, dr.d_sin_swa, B, 1, hd, rd, pos_anchor, 1, false, st, d_pos_ptr);

            // Bidirectional DSpark attention + FUSED inverse interleaved tail RoPE + direct group-major output!
            const int ds_g_heads = (B > 1 && o_groups > 1) ? (n_head / o_groups) : 0;
            launch_ds41_sparse_swa_attn(ds.d_q, ds.d_kv, dl.window_ring_f16, nullptr, nullptr,
                                        (const float *) dl.attn_sinks.ptr, dr.d_cos_swa, dr.d_sin_swa,
                                        ds.d_attn_o, B, n_head, hd, rd, pos_anchor, ds.window_size, 0,
                                        attn_scale, /*is_dspark_draft=*/true, ds.ring_end_pos, st, nullptr, ds_g_heads,
                                        nullptr, 0, d_pos_ptr);

            const int g_in = (n_head / o_groups) * hd; // 4096
            const float * oa_in_ptr = ds.d_attn_o;
            if (ds_g_heads == 0) {
                launch_ds41_transpose_groups(ds.d_attn_o, dr.d_oa_tmp, B, o_groups, g_in, true, st);
                oa_in_ptr = dr.d_oa_tmp;
            }
            if (!launch_linear_grouped_t16(rs.kctx, dl.w_o_a_groups.data(), o_groups,
                                           oa_in_ptr, ds.d_o_a, B, st)) {
                for (int g = 0; g < o_groups; ++g) {
                    launch_linear(rs.kctx, dl.w_o_a_groups[(size_t) g],
                                  oa_in_ptr       + (int64_t) g * B * g_in,
                                  dr.d_oa_out_tmp + (int64_t) g * B * o_rank,
                                  B, nullptr, st, false, false, false);
                }
                launch_ds41_transpose_groups(dr.d_oa_out_tmp, ds.d_o_a, B, o_groups, o_rank, false, st);
            }
            launch_linear(rs.kctx, dl.w_o_b, ds.d_o_a, ds.d_sub_out, B, nullptr, st, false, false, false);
            launch_ds41_hc_post(ds.d_sub_out, ds.d_h_hc, ds.d_post_mix, ds.d_comb_mix, ds.d_h_hc, B, D, hc, st);

            // FFN mHC + Router (128 -> 3) + VRAM-resident MXFP4 Fused MoE + Shared Expert!
            launch_ds41_hc_mixes_sinkhorn(ds.d_h_hc, (const float *) dl.hc_ffn_fn.ptr,
                                          (const float *) dl.hc_ffn_scale.ptr, (const float *) dl.hc_ffn_base.ptr,
                                          ds.d_pre_mix, ds.d_post_mix, ds.d_comb_mix,
                                          B, D, hc, (int) cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, st);
            launch_ds41_hc_pre_rmsnorm(ds.d_h_hc, ds.d_pre_next, (const float *) dl.ffn_norm.ptr,
                                       ds.d_norm, B, D, hc, cfg.rms_eps, st);

            launch_linear(rs.kctx, dl.w_router, ds.d_norm, ds.d_router_log, B, nullptr, st, false, false, false);
            launch_ds41_router_sqrtsoftplus(ds.d_router_log, (const float *) dl.exp_probs_b.ptr,
                                            rs.kctx.moe_topk_ids, rs.kctx.moe_topk_weights,
                                            B, ds.n_expert, ds.n_expert_used, cfg.moe_routed_scale, st);
            // Deduplicated B=5 MXFP4 MoE (speeds up both R9700 & Strix!) with clean fallback to non-dedup kernel!
            launch_linear(rs.kctx, dl.w_gate_shexp, ds.d_norm, ds.d_shexp_g, B, nullptr, st, false, false, false);
            const bool ds_share_sh_q8 = (dl.w_gate_shexp.type == dl.w_up_shexp.type && dl.w_gate_shexp.layout == dl.w_up_shexp.layout &&
                                         dl.w_gate_shexp.has_hadamard == dl.w_up_shexp.has_hadamard &&
                                         linear_uses_q8(rs.kctx, dl.w_gate_shexp, B) && linear_uses_q8(rs.kctx, dl.w_up_shexp, B));
            launch_linear(rs.kctx, dl.w_up_shexp,   ds.d_norm, ds.d_shexp_u, B, nullptr, st, false, ds_share_sh_q8, false);
            launch_ds41_clamped_swiglu(ds.d_shexp_g, ds.d_shexp_u, ds.d_shexp_g, (int64_t) B * (int) cfg.n_ff_exp, cfg.swiglu_limit, st);
            launch_linear(rs.kctx, dl.w_down_shexp, ds.d_shexp_g, ds.d_sub_out, B, nullptr, st, /*accumulate=*/false, false, false);
            if (!launch_strix_mxfp4_moe_grouped(rs.kctx, dl.w_gate_exps, dl.w_up_exps, dl.w_down_exps,
                                                ds.d_norm, ds.d_sub_out,
                                                rs.kctx.moe_topk_ids, rs.kctx.moe_topk_weights,
                                                dr.d_q, dr.q_buf_bytes, B, ds.n_expert_used, cfg.swiglu_limit, st)) {
                (void) launch_ggml_moe_experts_gpu(rs.kctx, dl.w_gate_exps, dl.w_up_exps, dl.w_down_exps,
                                                   ds.d_norm, ds.d_sub_out, B, ds.n_expert_used, st,
                                                   /*reuse_q8=*/false, /*use_geglu=*/false, cfg.swiglu_limit);
                launch_linear(rs.kctx, dl.w_down_shexp, ds.d_shexp_g, ds.d_sub_out, B, nullptr, st, /*accumulate=*/true, false, false);
            }
            launch_ds41_hc_post(ds.d_sub_out, ds.d_h_hc, ds.d_post_mix, ds.d_comb_mix, ds.d_h_hc, B, D, hc, st);
        }

        // 3. Final hc_pre (un-normed -> d_x_final for conf_proj!), out_norm -> draft LM head (Q4_0 on Strix, Q8_0 on R9700)!
        launch_ds41_hc_pre(ds.d_h_hc, ds.d_pre_mix, ds.d_x_final, B, D, hc, st);
        launch_ds41_rmsnorm(ds.d_x_final, (const float *) ds.out_norm.ptr, ds.d_norm, B, D, cfg.rms_eps, st);
        launch_linear(rs.kctx, ds.lm_head_draft.ptr ? ds.lm_head_draft : dr.lm_head_full,
                      ds.d_norm, ds.d_logits, B, nullptr, st, false, false, false);
    };

    static const bool no_graph = (std::getenv("ROCMFPX_NO_HIP_GRAPH") && std::atoi(std::getenv("ROCMFPX_NO_HIP_GRAPH")) != 0);
    if (!no_graph && !ds.graph_exec && !ds.graph_tried) {
        ds.graph_tried = true;
        (void) hipStreamSynchronize(st);
        if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            emit_body(/*use_dev_pos=*/true);
            hipGraph_t g = nullptr;
            if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                if (hipGraphInstantiate(&ds.graph_exec, g, nullptr, nullptr, 0) != hipSuccess) {
                    ds.graph_exec = nullptr;
                }
                (void) hipGraphDestroy(g);
            }
        }
    }
    if (ds.graph_exec) {
        (void) hipGraphLaunch(ds.graph_exec, st);
    } else {
        emit_body(/*use_dev_pos=*/false);
    }
    return true;
}

bool InferenceEngine::ds41_dspark_draft(int32_t anchor_tok, int pos_anchor,
                                        std::vector<int32_t> & out_tokens,
                                        std::vector<float> & out_probs) {
    out_tokens.clear();
    out_probs.clear();
    if (!ds41_ || !ds41_->dspark.enabled) return false;
    auto & ds = ds41_->dspark;
    if (ds.ring_end_pos < 0 || pos_anchor <= 0) return false;

    const double td0 = ds41_now_ms();
    if (!ds41_dspark_run_layers(anchor_tok, pos_anchor)) return false;

    const ModelConfig & cfg = gguf_.config();
    const int r = ds.owner_rank;
    const int B = ds.block_size; // 5
    const int D = (int) cfg.n_embd;
    const int64_t vocab = (int64_t) cfg.n_vocab;
    hipStream_t st = mem_.compute_stream(r);

    // 4. Wave 11J Zero-Sync Chained GPU Markov Refinement + Confidence-Scheduled Truncation over i = 0..B-1!
    //    Chains all B=5 steps on GPU via device pointer ds.d_am_id[i] -> ONE single D2H sync (eliminates 4 stalls/draft!).
    ds.h_draft_ids[0] = anchor_tok;
    (void) hipMemcpyAsync(ds.d_am_id, ds.h_draft_ids, sizeof(int32_t), hipMemcpyHostToDevice, st);
    for (int i = 0; i < B; ++i) {
        float * lrow = ds.d_logits + (int64_t) i * vocab;
        launch_ds41_dspark_markov_bias_and_conf_ptr((const uint16_t *) ds.markov_w1.ptr,
                                                    (const uint16_t *) ds.markov_w2.ptr,
                                                    (const float *) ds.conf_proj.ptr,
                                                    ds.d_x_final + (int64_t) i * D,
                                                    ds.d_am_id + i, lrow, ds.d_conf_scalar + i,
                                                    (int) vocab, D, ds.markov_rank, st);
        launch_argmax_f32(lrow, ds.d_am_id + i + 1, ds.d_am_val, 1, vocab, st);
    }
    (void) hipMemcpyAsync(ds.h_draft_ids,   ds.d_am_id + 1,   (size_t) B * sizeof(int32_t), hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(ds.h_draft_confs, ds.d_conf_scalar, (size_t) B * sizeof(float),   hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);

    float cum_conf = 1.0f;
    for (int i = 0; i < B; ++i) {
        const float p_conf = 1.0f / (1.0f + std::exp(-ds.h_draft_confs[i]));
        cum_conf *= p_conf;
        // Always propose at least 1 token, then stop early when cumulative confidence falls below threshold!
        if (i >= 1 && ds.conf_threshold > 0.0f && cum_conf < ds.conf_threshold) {
            break;
        }
        out_tokens.push_back(ds.h_draft_ids[i]);
        out_probs.push_back(p_conf);
    }

    ds41_->prof_dspark_ms += (ds41_now_ms() - td0);
    return !out_tokens.empty();
}

bool InferenceEngine::ds41_dspark_draft_stochastic(int32_t anchor_tok, int pos_anchor,
                                                   const SamplingParams & sp,
                                                   std::mt19937_64 & rng,
                                                   std::vector<int32_t> & out_tokens,
                                                   std::vector<std::vector<SampleCand>> & out_dists) {
    out_tokens.clear();
    out_dists.clear();
    if (!ds41_ || !ds41_->dspark.enabled) return false;
    auto & ds = ds41_->dspark;
    if (ds.ring_end_pos < 0 || pos_anchor <= 0) return false;

    const int r = ds.owner_rank;
    auto & rs = ranks_[(size_t) r];
    if (!rs.d_sample_topk_ids || !rs.d_sample_topk_vals || !rs.h_sample_topk_ids || !rs.h_sample_topk_vals) {
        return false;
    }

    const double td0 = ds41_now_ms();
    if (!ds41_dspark_run_layers(anchor_tok, pos_anchor)) return false;

    const ModelConfig & cfg = gguf_.config();
    const int B = ds.block_size; // 5
    const int D = (int) cfg.n_embd;
    const int64_t vocab = (int64_t) cfg.n_vocab;
    hipStream_t st = mem_.compute_stream(r);

    static const float temp_scale = []() {
        const char * e = std::getenv("ROCMFPX_DSPARK_TEMP_SCALE");
        float v = (e && *e) ? (float) std::atof(e) : 1.0f;
        return (v > 0.05f && v <= 4.0f) ? v : 1.0f;
    }();
    const float eff_temp = std::max(1e-6f, sp.temperature * temp_scale);
    const int top_k_fetch = (sp.top_k > 0) ? std::min(32, sp.top_k) : 32;
    const double top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? (double) sp.top_p : 1.0;

    float cum_conf = 1.0f;
    int32_t prev_tok = anchor_tok;
    out_tokens.reserve((size_t) B);
    out_dists.reserve((size_t) B);

    // Wave 11L Strike E: Temperature-Matched Stochastic Markov Chaining + Exact Draft Distributions q_i!
    // Each step chains the SAMPLED token d_{i-1} into step i's Markov bigram bias, builds normalized top-K/top-p/min-p
    // distribution q_i matching target sampling parameters, and stops early when cumulative confidence drops.
    for (int i = 0; i < B; ++i) {
        ds.h_draft_ids[0] = prev_tok;
        (void) hipMemcpyAsync(ds.d_am_id, ds.h_draft_ids, sizeof(int32_t), hipMemcpyHostToDevice, st);
        float * lrow = ds.d_logits + (int64_t) i * vocab;
        launch_ds41_dspark_markov_bias_and_conf_ptr((const uint16_t *) ds.markov_w1.ptr,
                                                    (const uint16_t *) ds.markov_w2.ptr,
                                                    (const float *) ds.conf_proj.ptr,
                                                    ds.d_x_final + (int64_t) i * D,
                                                    ds.d_am_id, lrow, ds.d_conf_scalar + i,
                                                    (int) vocab, D, ds.markov_rank, st);
        launch_topk_f32(lrow, rs.d_sample_topk_ids, rs.d_sample_topk_vals,
                        1, vocab, top_k_fetch, st, &rs.kctx);
        (void) hipMemcpyAsync(rs.h_sample_topk_ids,  rs.d_sample_topk_ids,  (size_t) top_k_fetch * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(rs.h_sample_topk_vals, rs.d_sample_topk_vals, (size_t) top_k_fetch * sizeof(float),   hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ds.h_draft_confs + i,  ds.d_conf_scalar + i,  sizeof(float),                         hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        const float p_conf = 1.0f / (1.0f + std::exp(-ds.h_draft_confs[i]));
        cum_conf *= p_conf;
        if (i >= 1 && ds.conf_threshold > 0.0f && cum_conf < ds.conf_threshold) {
            break;
        }

        std::vector<SampleCand> q;
        q.reserve((size_t) top_k_fetch);
        for (int k = 0; k < top_k_fetch; ++k) {
            const int32_t id = rs.h_sample_topk_ids[k];
            if (id >= 0 && id < vocab) {
                q.push_back({ id, rs.h_sample_topk_vals[k], 0.0 });
            }
        }
        if (q.empty()) break;

        std::sort(q.begin(), q.end(), [](const SampleCand & a, const SampleCand & b) {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.id < b.id;
        });

        const float max_l = q[0].logit;
        if (eff_temp <= 1e-6f || top_k_fetch == 1) {
            q.resize(1);
            q[0].prob = 1.0;
        } else {
            const float inv_t = 1.0f / eff_temp;
            float cutoff_scaled = -20.0f;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                cutoff_scaled = std::max(cutoff_scaled, std::log(sp.min_p));
            }
            const float raw_thresh = max_l + cutoff_scaled * eff_temp;
            size_t valid_n = 0;
            for (size_t k = 0; k < q.size(); ++k) {
                if (q[k].logit >= raw_thresh) ++valid_n;
                else break;
            }
            if (valid_n == 0) valid_n = 1;
            q.resize(valid_n);

            double sum_p = 0.0;
            for (auto & c : q) {
                c.prob = std::exp((double) (c.logit - max_l) * (double) inv_t);
                sum_p += c.prob;
            }
            if (sum_p <= 0.0) {
                q.resize(1);
                q[0].prob = 1.0;
            } else {
                for (auto & c : q) c.prob /= sum_p;
                const double min_p_cut = (sp.min_p > 0.0f) ? ((double) sp.min_p * q[0].prob) : 0.0;
                size_t keep = 0;
                double cum  = 0.0;
                for (size_t k = 0; k < q.size(); ++k) {
                    if (k > 0 && q[k].prob < min_p_cut) break;
                    cum += q[k].prob;
                    keep = k + 1;
                    if (cum >= top_p) break;
                }
                if (keep == 0) keep = 1;
                q.resize(keep);
                if (cum > 0.0) {
                    for (auto & c : q) c.prob /= cum;
                } else {
                    q[0].prob = 1.0;
                }
            }
        }

        // Sample d_i ~ q_i
        int32_t picked = q[0].id;
        if (q.size() > 1) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const double r_u = u01(rng);
            double acc = 0.0;
            picked = q.back().id;
            for (const auto & c : q) {
                acc += c.prob;
                if (r_u <= acc) { picked = c.id; break; }
            }
        }
        out_tokens.push_back(picked);
        out_dists.push_back(std::move(q));
        prev_tok = picked;
    }

    ds41_->prof_dspark_ms += (ds41_now_ms() - td0);
    return !out_tokens.empty();
}

} // namespace rocmfpx
