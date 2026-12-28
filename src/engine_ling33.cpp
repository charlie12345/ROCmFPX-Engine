#include "rocmfpx/engine.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/kernels.hpp"
#include "rocmfpx/kernels_ds41.hpp"
#include "rocmfpx/kernels_ggml.hpp"
#include "rocmfpx/kernels_ling33.hpp"
#include "win_compat.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace rocmfpx {

namespace {

static double l33_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static bool l33_is_csa_layer(int lid) {
    // Ling-3.3-flash: 7:1 hybrid — CSA/MLA on layers 7, 15, 23, 31, 39, 47, 55, 63, 71
    return ((lid + 1) % 8 == 0);
}

static TensorType l33_parse_dtype(const std::string & s) {
    if (s == "MXFP4")      return TensorType::MXFP4;
    if (s == "Q4_16_UNIQ") return TensorType::Q4_16_UNIQ;
    if (s == "Q8_0")       return TensorType::Q8_0;
    if (s == "BF16")       return TensorType::BF16;
    if (s == "F16")        return TensorType::F16;
    return TensorType::F32;
}

static WeightLayout l33_parse_layout(const std::string & s) {
    if (s == "TILE16_SWIZ" || s == "AMD_TILE16_SWIZ") return WeightLayout::AMD_TILE16_SWIZ;
    return WeightLayout::GGUF_ROW_MAJOR;
}

struct RfxEntry {
    std::string  name;
    TensorType   type   = TensorType::F32;
    WeightLayout layout = WeightLayout::GGUF_ROW_MAJOR;
    std::vector<int64_t> shape;
    uint64_t     offset = 0; // relative to payload start
    uint64_t     nbytes = 0;
};

struct RfxFile {
    std::string path;
    uint64_t    payload_base = 0;
    std::unordered_map<std::string, RfxEntry> entries;

    bool parse_header(const std::string & p) {
        path = p;
        int fd = fpx::open_read(p.c_str());
        if (fd < 0) return false;
        uint8_t prefix[16];
        if (fpx::pread_some(fd, prefix, 16, 0) != 16) {
            fpx::close_file(fd);
            return false;
        }
        if (std::memcmp(prefix, "RFX1\0\0\0\0", 8) != 0) {
            fpx::close_file(fd);
            return false;
        }
        uint64_t hlen = 0;
        std::memcpy(&hlen, prefix + 8, 8);
        if (hlen == 0 || hlen > (64ull << 20)) {
            fpx::close_file(fd);
            return false;
        }
        std::string hbuf((size_t) hlen, '\0');
        if (fpx::pread_some(fd, hbuf.data(), (size_t) hlen, 16) != (ssize_t) hlen) {
            fpx::close_file(fd);
            return false;
        }
        fpx::close_file(fd);

        Json root;
        JsonParser jp(hbuf);
        if (!jp.parse(root) || !root.is_obj()) return false;
        const Json * tensors = root.get("tensors");
        if (!tensors || !tensors->is_obj()) return false;

        payload_base = 16ull + hlen;
        entries.clear();
        entries.reserve(tensors->keys.size());
        for (size_t i = 0; i < tensors->keys.size(); ++i) {
            const Json & val = tensors->vals[i];
            if (!val.is_obj()) continue;
            RfxEntry e;
            e.name   = tensors->keys[i];
            e.type   = l33_parse_dtype(val.str_or("dtype", "F32"));
            e.layout = l33_parse_layout(val.str_or("layout", "ROW_MAJOR"));
            e.offset = (uint64_t) val.int_or("offset", 0);
            e.nbytes = (uint64_t) val.int_or("nbytes", 0);
            if (const Json * sh = val.get("shape"); sh && sh->is_arr()) {
                for (const auto & d : sh->arr) e.shape.push_back(d.ival);
            }
            entries.emplace(e.name, std::move(e));
        }
        return true;
    }
};

static bool pread_full(int fd, void * dst, size_t nbytes, uint64_t off) {
    uint8_t * p = reinterpret_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull << 20);
        const ssize_t r = fpx::pread_some(fd, p + done, chunk, (int64_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static void fadvise_drop(int fd, int64_t fsize) {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && fsize > 0) {
        (void) posix_fadvise(fd, 0, (off_t) fsize, POSIX_FADV_DONTNEED);
    }
#else
    (void) fd; (void) fsize;
#endif
}

static void build_rope_tables(std::vector<float> & cos_t, std::vector<float> & sin_t,
                              int max_seq, int rope_dim, double rope_theta) {
    const int half = rope_dim / 2;
    cos_t.resize((size_t) max_seq * (size_t) half);
    sin_t.resize((size_t) max_seq * (size_t) half);
    std::vector<double> inv_freq((size_t) half);
    for (int i = 0; i < half; ++i) {
        inv_freq[(size_t) i] = 1.0 / std::pow(rope_theta, (double) (2 * i) / (double) rope_dim);
    }
    for (int p = 0; p < max_seq; ++p) {
        for (int i = 0; i < half; ++i) {
            const double ang = (double) p * inv_freq[(size_t) i];
            cos_t[(size_t) p * (size_t) half + (size_t) i] = (float) std::cos(ang);
            sin_t[(size_t) p * (size_t) half + (size_t) i] = (float) std::sin(ang);
        }
    }
}

} // namespace

// =============================================================================
// Runtime Data Structures
// =============================================================================

struct Ling33LayerWeights {
    bool is_csa = false;
    bool is_moe = false;
    float swiglu_limit = 0.0f; // 10.0f on layers 64..71, 0.0f otherwise

    DeviceTensor input_layernorm;
    DeviceTensor post_attention_layernorm;

    // KDA attention (63 layers)
    DeviceTensor kda_q, kda_k, kda_v, kda_f, kda_g, kda_o; // Q8_0 TILE16_SWIZ
    DeviceTensor kda_b;                                    // F32 [32, 4096]
    DeviceTensor kda_q_conv, kda_k_conv, kda_v_conv;       // F32 [4096, 4]
    DeviceTensor kda_A_log;                                // F32 [32]
    DeviceTensor kda_dt_bias;                              // F32 [4096]
    DeviceTensor kda_o_norm;                               // F32 [128]

    // CSA / MLA attention (9 layers: 7,15,23,31,39,47,55,63,71)
    DeviceTensor csa_q_a, csa_q_b, csa_kv_a, csa_dense;    // Q8_0 TILE16_SWIZ
    DeviceTensor csa_q_a_norm, csa_kv_a_norm;              // F32
    DeviceTensor csa_w_kc, csa_w_vc;                       // BF16 [32, 128, 512] / [32, 512, 128]
    DeviceTensor csa_g_proj;                               // F32 [32, 4096]
    // CSA Indexer (replicated -> 0 AR!)
    DeviceTensor idx_wq_b, idx_wk, idx_wk_gate;            // Q8_0 TILE16_SWIZ
    DeviceTensor idx_wk_gate_ape;                          // F32 [4, 128]
    DeviceTensor idx_k_norm_w, idx_k_norm_b;               // F32 [128]
    DeviceTensor idx_weights_proj;                         // F32 [32, 4096]

    // Dense MLP (layers 0..3)
    DeviceTensor mlp_gate, mlp_up, mlp_down;               // Q8_0 TILE16_SWIZ

    // MoE (layers 4..71)
    DeviceTensor gate_weight;                              // F32 [512, 4096]
    DeviceTensor gate_bias;                                // F32 [512]
    DeviceTensor shexp_gate, shexp_up, shexp_down;         // Q8_0 TILE16_SWIZ
    DeviceTensor exps_gate, exps_up, exps_down;            // MXFP4 TILE16_SWIZ [512, ...]

    // Per-layer live KV / Recurrent state
    float *    d_kda_state    = nullptr; // [32, 128, 128] F32 (2 MiB/layer)
    float *    d_conv_q_state = nullptr; // [4096, 3] F32
    float *    d_conv_k_state = nullptr; // [4096, 3] F32
    float *    d_conv_v_state = nullptr; // [4096, 3] F32

    uint16_t * d_csa_kv_f16   = nullptr; // [max_seq, 576] FP16
    uint16_t * d_idx_k_f16    = nullptr; // [max_blocks, 128] FP16
    float *    d_csa_part_wk  = nullptr; // [3, 128] F32
    float *    d_csa_part_gt  = nullptr; // [3, 128] F32

    // Speculative verify staging buffers (MAX_SPEC=32 tokens -> O(1) zero-copy rollback!)
    float *    d_spec_q_pre   = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_k_pre   = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_v_pre   = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_q_c     = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_k_c     = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_v_c     = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_f       = nullptr; // [MAX_SPEC, 4096]
    float *    d_spec_b       = nullptr; // [MAX_SPEC, 32]

    float *    d_spec_csa_kv  = nullptr; // [MAX_SPEC, 576]
    float *    d_spec_idx_wk  = nullptr; // [MAX_SPEC, 128]
    float *    d_spec_idx_gt  = nullptr; // [MAX_SPEC, 128]
};

struct Ling33DSparkLayer {
    DeviceTensor input_layernorm, post_attention_layernorm;
    DeviceTensor q_a_norm, kv_a_norm;
    DeviceTensor q_a_proj, q_b_proj, kv_a_proj, dense; // Q8_0 TILE16_SWIZ
    DeviceTensor w_kc, w_vc;                           // BF16 [64, 128, 512] / [64, 512, 128]
    DeviceTensor g_proj;                               // F32 [64, 4096]
    DeviceTensor gate_weight, gate_bias;               // F32 [128, 4096] / [128]
    DeviceTensor exps_gate, exps_up, exps_down;        // MXFP4 TILE16_SWIZ [128, ...]
    uint16_t *   d_swa_ring_f16 = nullptr;             // [2048, 576] FP16
};

struct Ling33DSparkState {
    bool enabled = false;
    int  n_layers = 3;
    int  block_size = 5;
    int  mask_tok_id = 156894;
    int  swa_window = 2048;
    int  markov_rank = 256;
    int  ring_end_pos = -1;
    float conf_threshold = 0.0f;

    DeviceTensor target_proj;    // Q8_0 [4096, 12288]
    DeviceTensor target_norm;    // F32 [4096]
    DeviceTensor final_norm;     // F32 [4096]
    DeviceTensor markov_w1;      // BF16 [157184, 256]
    DeviceTensor markov_w2;      // BF16 [157184, 256]
    DeviceTensor conf_weight;    // F32 [4352]
    DeviceTensor conf_bias;      // F32 [1]
    Ling33DSparkLayer layers[3];

    // Draft scratch buffers (Rank 0 only)
    int32_t * d_blk_ids     = nullptr; // [10] ([0..4] blk ids, [5]=pos_anchor, [6]=ring_end)
    int32_t * d_dyn_pos     = nullptr; // d_blk_ids + 5
    int32_t * h_blk_ids     = nullptr; // pinned [10]
    float *   d_h           = nullptr; // [B, 4096]
    float *   d_norm        = nullptr; // [B, 4096]
    float *   d_sub         = nullptr; // [B, 4096]
    float *   d_q_lora      = nullptr; // [B, 1536]
    float *   d_q_raw       = nullptr; // [B, 64*192=12288]
    float *   d_q_abs       = nullptr; // [B, 64*576=36864]
    float *   d_kv          = nullptr; // [B, 576]
    float *   d_ctx         = nullptr; // [B, 64*512=32768]
    float *   d_g_log       = nullptr; // [B, 64]
    float *   d_attn_o      = nullptr; // [B, 8192]
    float *   d_r_logits    = nullptr; // [B, 128]
    int32_t * d_topk_ids    = nullptr; // [B, 4]
    float *   d_topk_wts    = nullptr; // [B, 4]
    float *   d_logits      = nullptr; // [B, 157184]
    float *   d_conf_scalar = nullptr; // [B]
    int32_t * d_am_id       = nullptr; // [B + 1]
    float *   d_am_val      = nullptr; // [B + 1]
    int32_t * h_draft_ids   = nullptr; // pinned [B + 1]
    float *   h_draft_confs = nullptr; // pinned [B]

    // Target-hidden-state capture & injection scratch (for layers 55, 63, 71)
    float *   d_tap[3]       = { nullptr, nullptr, nullptr }; // [PF_CHUNK, 4096]
    float *   d_spec_tap[3]  = { nullptr, nullptr, nullptr }; // [MAX_SPEC, 4096]
    float *   d_ctx_cat      = nullptr; // [PF_CHUNK, 12288]
    float *   d_ctx_h        = nullptr; // [PF_CHUNK, 4096]
    float *   d_ctx_kv       = nullptr; // [PF_CHUNK, 576]

    // HIP Graph for 3-layer DSpark forward pass
    hipGraphExec_t graph_exec  = nullptr;
    bool           graph_tried = false;
};

struct Ling33VisionBlockWeights {
    DeviceTensor norm1_w, norm1_b; // F32 [1152]
    DeviceTensor norm2_w, norm2_b; // F32 [1152]
    DeviceTensor qkv_w;            // BF16 [3456, 1152]
    DeviceTensor qkv_b;            // F32 [3456]
    DeviceTensor proj_w;           // BF16 [1152, 1152]
    DeviceTensor proj_b;           // F32 [1152]
    DeviceTensor fc1_w;            // BF16 [4304, 1152]
    DeviceTensor fc1_b;            // F32 [4304]
    DeviceTensor fc2_w;            // BF16 [1152, 4304]
    DeviceTensor fc2_b;            // F32 [1152]
};

struct Ling33VisionState {
    static constexpr int DEPTH    = 27;
    static constexpr int V_H      = 1152;
    static constexpr int V_FF     = 4304;
    static constexpr int V_HEADS  = 16;
    static constexpr int V_HDIM   = 72;
    static constexpr int V_SIDE   = 48;
    static constexpr int V_PDIM   = 1536;
    static constexpr int V_MERGED = 4608;
    static constexpr int V_OUT    = 4096;

    bool enabled = false;
    DeviceTensor patch_embed_w; // BF16 [1152, 1536]
    DeviceTensor patch_embed_b; // F32 [1152]
    DeviceTensor pos_embed;     // F32 [2304, 1152]
    Ling33VisionBlockWeights blocks[DEPTH];
    DeviceTensor merger_norm_w, merger_norm_b; // F32 [1152]
    DeviceTensor proj0_w;       // BF16 [4096, 4608]
    DeviceTensor proj0_b;       // F32 [4096]
    DeviceTensor proj2_w;       // BF16 [4096, 4096]
    DeviceTensor proj2_b;       // F32 [4096]

    // Dynamic reusable GPU scratch (grown lazily to fit N_p patches)
    int        cap_patches = 0;
    float *    d_x         = nullptr; // [cap_p, 1152]
    float *    d_sub       = nullptr; // [cap_p, 4304] (shared for qkv/fc1/proj/fc2)
    float *    d_q         = nullptr; // [cap_p, 1152]
    float *    d_k         = nullptr; // [cap_p, 1152]
    float *    d_v         = nullptr; // [cap_p, 1152]
    uint16_t * d_bf16_a    = nullptr; // [cap_p, 4304] (input patches/norm/attn_o/gelu)
    float *    d_proj_f32  = nullptr; // [cap_p/4, 4096]
    uint16_t * d_proj_bf16 = nullptr; // [cap_p/4, 4096]
};

struct Ling33PrefixCkpt {
    bool valid = false;
    int  seq_len = 0;
    bool has_mrope = false;
    int  mrope_delta = 0;
    std::vector<float> mrope_cos; // [seq_len, 32]
    std::vector<float> mrope_sin; // [seq_len, 32]
    // 63 KDA layers: FP32 state + 3 conv states
    std::vector<std::vector<float>>    kda_states;
    std::vector<std::vector<float>>    conv_states; // concatenated [q,k,v] 3*4096*3 floats
    // 9 CSA layers: FP16 kv [seq_len, 576], FP16 idx_k [seq_len/4, 128], partial [2*3*128]
    std::vector<std::vector<uint16_t>> csa_kv;
    std::vector<std::vector<uint16_t>> idx_k;
    std::vector<std::vector<float>>    csa_part;
    // DSpark SWA ring (Rank 0 only)
    int                                dspark_ring_end_pos = -1;
    std::vector<std::vector<uint16_t>> dspark_ring;
};

struct InferenceEngine::Ling33Runtime {
    static constexpr int N_LAYERS    = 72;
    static constexpr int FIRST_MOE   = 4;
    static constexpr int N_EXPERTS   = 512;
    static constexpr int TOP_K       = 8;
    static constexpr int N_GROUP     = 8;
    static constexpr int TOPK_GROUP  = 4;
    static constexpr float ROUTE_SC  = 2.5f;
    static constexpr int H           = 4096;
    static constexpr int VOCAB       = 157184;
    static constexpr int H_LOC       = 32;   // 64 / TP=2
    static constexpr int HEAD_DIM    = 128;
    static constexpr int Q_LORA      = 1536;
    static constexpr int KV_LORA     = 512;
    static constexpr int ROPE_DIM    = 64;
    static constexpr int DENSE_LOC   = 5120; // 10240 / TP=2
    static constexpr int MOE_LOC     = 640;  // 1280 / TP=2
    static constexpr int IDX_HEADS   = 32;
    static constexpr int IDX_DIM     = 128;
    static constexpr int IDX_TOPK_B  = 512;  // 2048 tokens / 4
    static constexpr int PF_CHUNK    = 4096; // Amortizes 68L x 512E MXFP4 weights (145.5 GB) across 4K tokens!
    static constexpr int KDA_WY_SUB  = 512;  // Keeps KDA WY scratch compact at 134 MiB!
    static constexpr int MAX_SPEC    = 32;
    static constexpr float RMS_EPS   = 1e-6f;
    static constexpr float KDA_LB    = -5.0f;

    int device_id = 0;
    int tp_rank   = 0;
    int tp_world  = 2;
    int max_seq   = 131072;
    int max_blocks = 32768;

    bool in_verify_mode = false;
    int  verify_T       = 0;
    int  verify_pos     = 0;
    std::vector<int32_t> verify_tokens;

    DeviceTensor word_embeddings; // BF16 [157184, 4096]
    DeviceTensor final_norm;      // F32 [4096]
    DeviceTensor lm_head;         // Q8_0 TILE16_SWIZ [157184, 4096] (Rank 0 only)
    std::vector<Ling33LayerWeights> layers;

    // RoPE cos/sin tables [max_seq, 32] F32 (rope_theta = 20000000.0)
    float * d_cos = nullptr;
    float * d_sin = nullptr;
    std::vector<float> h_base_cos; // clean 1D RoPE backup
    std::vector<float> h_base_sin;
    bool               mrope_active = false;
    int                mrope_delta  = 0;
    std::vector<float> h_mrope_cos; // current multimodal prompt M-RoPE prefix
    std::vector<float> h_mrope_sin;

    // Native Qwen3-MoE-ViT Vision Encoder (Rank 0) + Active Visual Embeddings (both ranks)
    Ling33VisionState vis;
    std::unordered_map<int32_t, int> vis_syn_to_slot;
    uint16_t * d_vis_embeds_bf16 = nullptr;
    int        vis_embeds_cap    = 0;
    int32_t *  d_vis_tok_slots   = nullptr; // [PF_CHUNK]
    std::vector<int32_t> h_safe_ids;
    std::vector<int32_t> h_vis_slots;

    // Main scratch buffers (allocated once for PF_CHUNK)
    int32_t * d_tok_ids    = nullptr; // [PF_CHUNK]
    float *   d_h          = nullptr; // [PF_CHUNK, H]
    float *   d_norm       = nullptr; // [PF_CHUNK, H]
    float *   d_sub        = nullptr; // [PF_CHUNK, H]
    float *   d_q          = nullptr; // [PF_CHUNK, H]
    float *   d_k          = nullptr; // [PF_CHUNK, H]
    float *   d_v          = nullptr; // [PF_CHUNK, H]
    float *   d_f          = nullptr; // [PF_CHUNK, H]
    float *   d_g          = nullptr; // [PF_CHUNK, H]
    float *   d_q_c        = nullptr; // [PF_CHUNK, H]
    float *   d_k_c        = nullptr; // [PF_CHUNK, H]
    float *   d_v_c        = nullptr; // [PF_CHUNK, H]
    float *   d_b          = nullptr; // [PF_CHUNK, 32]
    float *   d_kda_o      = nullptr; // [PF_CHUNK, H]
    void *    d_kda_wy_scr = nullptr;
    size_t    kda_wy_bytes = 0;

    // CSA / MLA scratch
    float *   d_q_lora     = nullptr; // [PF_CHUNK, 1536]
    float *   d_q_raw      = nullptr; // [PF_CHUNK, 32*192=6144]
    float *   d_q_abs      = nullptr; // [PF_CHUNK, 32*576=18432]
    float *   d_kv         = nullptr; // [PF_CHUNK, 576]
    float *   d_ctx        = nullptr; // [PF_CHUNK, 32*512=16384]
    float *   d_g_log      = nullptr; // [PF_CHUNK, 32]
    float *   d_attn_o     = nullptr; // [PF_CHUNK, 4096]
    float *   d_idx_q      = nullptr; // [PF_CHUNK, 32*128=4096]
    float *   d_idx_wk     = nullptr; // [PF_CHUNK, 128]
    float *   d_idx_gate   = nullptr; // [PF_CHUNK, 128]
    float *   d_idx_w      = nullptr; // [PF_CHUNK, 32]
    float *   d_idx_scores = nullptr; // [64, max_blocks] F32
    int32_t * d_topk_blk   = nullptr; // [PF_CHUNK, 512]

    // MLP / MoE scratch
    float *   d_mlp_g      = nullptr; // [PF_CHUNK, DENSE_LOC]
    float *   d_mlp_u      = nullptr; // [PF_CHUNK, DENSE_LOC]
    float *   d_r_logits   = nullptr; // [PF_CHUNK, N_EXPERTS]
    int32_t * d_topk_ids   = nullptr; // [PF_CHUNK, TOP_K]
    float *   d_topk_wts   = nullptr; // [PF_CHUNK, TOP_K]
    void *    d_moe_scr    = nullptr;
    size_t    moe_scr_bytes = 0;

    // Split-KV scratch for MLA decode & DSpark
    float *   d_splitkv    = nullptr;
    size_t    splitkv_bytes = 0;

    // DSpark drafter (Rank 0 only)
    Ling33DSparkState dspark;

    // Prefix cache checkpoints (slots 0..5)
    Ling33PrefixCkpt ckpts[6];

    // Timing / telemetry
    double load_ms = 0.0;
    double prof_dspark_ms = 0.0;
};

// =============================================================================
// Query Helpers & State Reset
// =============================================================================

bool InferenceEngine::has_ling33_dspark() const {
    return ling33_ != nullptr && ling33_->dspark.enabled;
}

bool InferenceEngine::has_vision() const {
    if (!dp_replicas_.empty()) return dp_replicas_[0]->has_vision();
    return ling33_ != nullptr && ling33_->vis.enabled;
}

void InferenceEngine::ling33_set_verify_mode(bool on) {
    if (!ling33_) return;
    ling33_->in_verify_mode = on;
    if (!on) ling33_->verify_T = 0;
}

void InferenceEngine::reset_ling33_state() {
    if (!ling33_) return;
    auto & rt = *ling33_;
    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);
    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        auto & lw = rt.layers[(size_t) l];
        if (!lw.is_csa) {
            if (lw.d_kda_state)    (void) hipMemsetAsync(lw.d_kda_state,    0, (size_t) Ling33Runtime::H_LOC * 128 * 128 * sizeof(float), st);
            if (lw.d_conv_q_state) (void) hipMemsetAsync(lw.d_conv_q_state, 0, (size_t) Ling33Runtime::H * 3 * sizeof(float), st);
            if (lw.d_conv_k_state) (void) hipMemsetAsync(lw.d_conv_k_state, 0, (size_t) Ling33Runtime::H * 3 * sizeof(float), st);
            if (lw.d_conv_v_state) (void) hipMemsetAsync(lw.d_conv_v_state, 0, (size_t) Ling33Runtime::H * 3 * sizeof(float), st);
        } else {
            if (lw.d_csa_part_wk)  (void) hipMemsetAsync(lw.d_csa_part_wk,  0, 3u * 128u * sizeof(float), st);
            if (lw.d_csa_part_gt)  (void) hipMemsetAsync(lw.d_csa_part_gt,  0, 3u * 128u * sizeof(float), st);
        }
    }
    rt.dspark.ring_end_pos = -1;
    rt.in_verify_mode = false;
    rt.verify_T = 0;
    (void) hipStreamSynchronize(st);
}

void InferenceEngine::clear_ling33_prefix_checkpoints() {
    if (!ling33_) return;
    for (int i = 0; i < 6; ++i) {
        ling33_->ckpts[i] = Ling33PrefixCkpt{};
    }
}

void InferenceEngine::unload_ling33() {
    if (!ling33_) return;
    auto & rt = *ling33_;
    (void) hipSetDevice(rt.device_id);
    if (rt.dspark.graph_exec) {
        (void) hipGraphExecDestroy(rt.dspark.graph_exec);
        rt.dspark.graph_exec = nullptr;
    }
    if (rt.dspark.h_blk_ids)     (void) hipHostFree(rt.dspark.h_blk_ids);
    if (rt.dspark.h_draft_ids)   (void) hipHostFree(rt.dspark.h_draft_ids);
    if (rt.dspark.h_draft_confs) (void) hipHostFree(rt.dspark.h_draft_confs);
    if (rt.vis.d_x)              (void) hipFree(rt.vis.d_x);
    if (rt.vis.d_sub)            (void) hipFree(rt.vis.d_sub);
    if (rt.vis.d_q)              (void) hipFree(rt.vis.d_q);
    if (rt.vis.d_k)              (void) hipFree(rt.vis.d_k);
    if (rt.vis.d_v)              (void) hipFree(rt.vis.d_v);
    if (rt.vis.d_bf16_a)         (void) hipFree(rt.vis.d_bf16_a);
    if (rt.vis.d_proj_f32)       (void) hipFree(rt.vis.d_proj_f32);
    if (rt.vis.d_proj_bf16)      (void) hipFree(rt.vis.d_proj_bf16);
    if (rt.d_vis_embeds_bf16)    (void) hipFree(rt.d_vis_embeds_bf16);
    delete ling33_;
    ling33_ = nullptr;
}

// =============================================================================
// 1. Ultra-Fast Parallel Pre-Swizzled TP=2 Loader (load_ling33)
// =============================================================================

bool InferenceEngine::load_ling33() {
    const double t0 = l33_now_ms();
    const ModelConfig & cfg = gguf_.config();

    const bool is_usb4 = comm_.is_usb4_distributed();
    if (opts_.max_seq_len <= 0) {
        opts_.max_seq_len = 131072; // default 128K (supports up to 262144 with --ctx)
    }
    if (opts_.max_batch_tokens <= 0) opts_.max_batch_tokens = 2048;

    if (!is_usb4) {
        if (!mem_.init(opts_.mem)) return false;
        if (!comm_.init(opts_.mem.device_ids)) return false;
    }

    const int my_rank = comm_.global_rank(0);
    const int world   = comm_.world_size();
    const int dev     = opts_.mem.device_ids.empty() ? 0 : opts_.mem.device_ids[0];
    const std::string base_dir = gguf_.path();

    // Synchronize architecture fingerprint & max_seq_len across Dual-USB4 ranks
    if (is_usb4) {
        const uint64_t fp = ((uint64_t) cfg.n_layer << 32) | (uint64_t) cfg.n_vocab;
        uint64_t peer_fp = 0;
        if (!comm_.ctrl().exchange_u64(fp, peer_fp) || peer_fp != fp) {
            std::fprintf(stderr, "rocmfpx[ling33]: model mismatch between rank 0 and rank 1!\n");
            return false;
        }
        uint64_t seq_mine = (my_rank == 0) ? (uint64_t) opts_.max_seq_len : 0ull;
        uint64_t seq_peer = 0;
        if (!comm_.ctrl().exchange_u64(seq_mine, seq_peer)) return false;
        if (my_rank != 0 && seq_peer > 0) opts_.max_seq_len = (int) seq_peer;
    }

    // Initialize RankState[0] kernel context + standard logits/sampling buffers
    unload_ling33();
    ranks_.clear();
    ranks_.resize(1);
    RankState & rs = ranks_[0];
    rs.rank         = 0;
    rs.global_rank  = my_rank;
    rs.device_id    = dev;
    rs.max_verify_T = Ling33Runtime::MAX_SPEC;

    (void) hipSetDevice(dev);
    hipStream_t st_init = mem_.compute_stream(0);
    const size_t staging_w_elems = 36ull * 1024 * 1024;
    const size_t max_act_elems   = (size_t) Ling33Runtime::PF_CHUNK * (size_t) std::max({ Ling33Runtime::DENSE_LOC, 12288, 6144 });
    if (!rs.kctx.init(dev, staging_w_elems, max_act_elems, st_init, /*need_fwht=*/false)) return false;
    if (!rs.kctx.init_moe(Ling33Runtime::MAX_SPEC, Ling33Runtime::N_EXPERTS, Ling33Runtime::TOP_K,
                          Ling33Runtime::H, 1280)) return false;

    auto * rt = new Ling33Runtime();
    rt->device_id  = rs.device_id;
    rt->tp_rank    = my_rank;
    rt->tp_world   = world;
    rt->max_seq    = opts_.max_seq_len;
    rt->max_blocks = (rt->max_seq + 3) / 4;
    rt->layers.resize(Ling33Runtime::N_LAYERS);
    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        rt->layers[(size_t) l].is_csa = l33_is_csa_layer(l);
        rt->layers[(size_t) l].is_moe = (l >= Ling33Runtime::FIRST_MOE);
        rt->layers[(size_t) l].swiglu_limit = (l >= 64) ? 10.0f : 0.0f;
    }

    // Build list of RFX1 files to load in parallel!
    std::vector<std::string> rfx_files;
    rfx_files.push_back(base_dir + "/globals.rfx");
    for (int g = 0; g < 9; ++g) {
        rfx_files.push_back(base_dir + "/trunk_g" + std::to_string(g) + ".rfx");
    }
    for (int l = Ling33Runtime::FIRST_MOE; l < Ling33Runtime::N_LAYERS; ++l) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/exps_%02d.rfx", l);
        rfx_files.push_back(base_dir + buf);
    }

    const bool no_dspark_env = (std::getenv("ROCMFPX_NO_DSPARK") && std::atoi(std::getenv("ROCMFPX_NO_DSPARK")) != 0);
    const std::string dspark_path = base_dir + "/dspark.rfx";
    std::error_code ec;
    const bool load_dspark = (my_rank == 0) && !no_dspark_env &&
                             (opts_.spec.mode != SpecMode::NONE) &&
                             std::filesystem::exists(dspark_path, ec);
    if (load_dspark) {
        rfx_files.push_back(dspark_path);
    }

    const bool no_vision_env = (std::getenv("ROCMFPX_NO_VISION") && std::atoi(std::getenv("ROCMFPX_NO_VISION")) != 0);
    const std::string vision_path = base_dir + "/vision.rfx";
    const bool load_vision = (my_rank == 0) && !no_vision_env &&
                             std::filesystem::exists(vision_path, ec);
    if (load_vision) {
        rfx_files.push_back(vision_path);
    }

    // Parse all 79 tiny RFX headers first (< 5 ms total)
    std::vector<RfxFile> parsed(rfx_files.size());
    size_t total_weight_bytes = 0;
    for (size_t i = 0; i < rfx_files.size(); ++i) {
        if (!parsed[i].parse_header(rfx_files[i])) {
            std::fprintf(stderr, "rocmfpx[ling33]: failed to parse RFX shard: %s\n", rfx_files[i].c_str());
            delete rt;
            return false;
        }
        for (const auto & kv : parsed[i].entries) total_weight_bytes += kv.second.nbytes;
    }

    // Helper: map tensor name -> target DeviceTensor*
    auto resolve_target = [&](const std::string & name) -> DeviceTensor * {
        if (name == "word_embeddings") return &rt->word_embeddings;
        if (name == "norm")            return &rt->final_norm;
        if (name == "lm_head")         return &rt->lm_head;

        if (name.rfind("vis.", 0) == 0) {
            auto & v = rt->vis;
            if (name == "vis.patch_embed.w") return &v.patch_embed_w;
            if (name == "vis.patch_embed.b") return &v.patch_embed_b;
            if (name == "vis.pos_embed")     return &v.pos_embed;
            if (name == "vis.merger.norm.w") return &v.merger_norm_w;
            if (name == "vis.merger.norm.b") return &v.merger_norm_b;
            if (name == "vis.proj0.w")       return &v.proj0_w;
            if (name == "vis.proj0.b")       return &v.proj0_b;
            if (name == "vis.proj2.w")       return &v.proj2_w;
            if (name == "vis.proj2.b")       return &v.proj2_b;
            if (name.size() > 6 && name[4] == 'b') {
                const size_t dot = name.find('.', 5);
                if (dot != std::string::npos) {
                    const int bi = std::atoi(name.substr(5, dot - 5).c_str());
                    if (bi >= 0 && bi < Ling33VisionState::DEPTH) {
                        auto & blk = v.blocks[bi];
                        const std::string sub = name.substr(dot + 1);
                        if (sub == "norm1.w") return &blk.norm1_w;
                        if (sub == "norm1.b") return &blk.norm1_b;
                        if (sub == "norm2.w") return &blk.norm2_w;
                        if (sub == "norm2.b") return &blk.norm2_b;
                        if (sub == "qkv.w")   return &blk.qkv_w;
                        if (sub == "qkv.b")   return &blk.qkv_b;
                        if (sub == "proj.w")  return &blk.proj_w;
                        if (sub == "proj.b")  return &blk.proj_b;
                        if (sub == "fc1.w")   return &blk.fc1_w;
                        if (sub == "fc1.b")   return &blk.fc1_b;
                        if (sub == "fc2.w")   return &blk.fc2_w;
                        if (sub == "fc2.b")   return &blk.fc2_b;
                    }
                }
            }
            return nullptr;
        }

        if (name.rfind("dspark.", 0) == 0) {
            if (name == "dspark.target_proj")     return &rt->dspark.target_proj;
            if (name == "dspark.target_norm")     return &rt->dspark.target_norm;
            if (name == "dspark.final_layernorm") return &rt->dspark.final_norm;
            if (name == "dspark.markov_w1")       return &rt->dspark.markov_w1;
            if (name == "dspark.markov_w2")       return &rt->dspark.markov_w2;
            if (name == "dspark.conf_weight")     return &rt->dspark.conf_weight;
            if (name == "dspark.conf_bias")       return &rt->dspark.conf_bias;
            if (name.size() > 10 && name[7] == 'l' && name[9] == '.') {
                const int d = name[8] - '0';
                if (d >= 0 && d < 3) {
                    auto & dl = rt->dspark.layers[d];
                    const std::string sub = name.substr(10);
                    if (sub == "input_layernorm")          return &dl.input_layernorm;
                    if (sub == "post_attention_layernorm") return &dl.post_attention_layernorm;
                    if (sub == "q_a_layernorm")            return &dl.q_a_norm;
                    if (sub == "kv_a_layernorm")           return &dl.kv_a_norm;
                    if (sub == "q_a_proj")                 return &dl.q_a_proj;
                    if (sub == "q_b_proj")                 return &dl.q_b_proj;
                    if (sub == "kv_a_proj")                return &dl.kv_a_proj;
                    if (sub == "dense")                    return &dl.dense;
                    if (sub == "w_kc")                     return &dl.w_kc;
                    if (sub == "w_vc")                     return &dl.w_vc;
                    if (sub == "g_proj")                   return &dl.g_proj;
                    if (sub == "gate_weight")              return &dl.gate_weight;
                    if (sub == "gate_bias")                return &dl.gate_bias;
                    if (sub == "exps_gate")                return &dl.exps_gate;
                    if (sub == "exps_up")                  return &dl.exps_up;
                    if (sub == "exps_down")                return &dl.exps_down;
                }
            }
            return nullptr;
        }

        if (name.size() > 2 && name[0] == 'l') {
            const size_t dot = name.find('.');
            if (dot != std::string::npos) {
                const int lid = std::atoi(name.substr(1, dot - 1).c_str());
                if (lid >= 0 && lid < Ling33Runtime::N_LAYERS) {
                    auto & lw = rt->layers[(size_t) lid];
                    const std::string sub = name.substr(dot + 1);
                    if (sub == "input_layernorm")          return &lw.input_layernorm;
                    if (sub == "post_attention_layernorm") return &lw.post_attention_layernorm;
                    if (sub == "attn.q_proj")              return &lw.kda_q;
                    if (sub == "attn.k_proj")              return &lw.kda_k;
                    if (sub == "attn.v_proj")              return &lw.kda_v;
                    if (sub == "attn.f_proj")              return &lw.kda_f;
                    if (sub == "attn.g_proj")              return lw.is_csa ? &lw.csa_g_proj : &lw.kda_g;
                    if (sub == "attn.o_proj")              return &lw.kda_o;
                    if (sub == "attn.b_proj")              return &lw.kda_b;
                    if (sub == "attn.q_conv1d")            return &lw.kda_q_conv;
                    if (sub == "attn.k_conv1d")            return &lw.kda_k_conv;
                    if (sub == "attn.v_conv1d")            return &lw.kda_v_conv;
                    if (sub == "attn.A_log")               return &lw.kda_A_log;
                    if (sub == "attn.dt_bias")             return &lw.kda_dt_bias;
                    if (sub == "attn.o_norm")              return &lw.kda_o_norm;
                    if (sub == "attn.q_a_proj")            return &lw.csa_q_a;
                    if (sub == "attn.q_a_layernorm")       return &lw.csa_q_a_norm;
                    if (sub == "attn.q_b_proj")            return &lw.csa_q_b;
                    if (sub == "attn.kv_a_proj")           return &lw.csa_kv_a;
                    if (sub == "attn.kv_a_layernorm")      return &lw.csa_kv_a_norm;
                    if (sub == "attn.w_kc")                return &lw.csa_w_kc;
                    if (sub == "attn.w_vc")                return &lw.csa_w_vc;
                    if (sub == "attn.dense")               return &lw.csa_dense;
                    if (sub == "idx.wq_b")                 return &lw.idx_wq_b;
                    if (sub == "idx.wk")                   return &lw.idx_wk;
                    if (sub == "idx.wk_gate")              return &lw.idx_wk_gate;
                    if (sub == "idx.wk_gate_ape")          return &lw.idx_wk_gate_ape;
                    if (sub == "idx.k_norm_w")             return &lw.idx_k_norm_w;
                    if (sub == "idx.k_norm_b")             return &lw.idx_k_norm_b;
                    if (sub == "idx.weights_proj")         return &lw.idx_weights_proj;
                    if (sub == "mlp.gate_proj")            return &lw.mlp_gate;
                    if (sub == "mlp.up_proj")              return &lw.mlp_up;
                    if (sub == "mlp.down_proj")            return &lw.mlp_down;
                    if (sub == "mlp.gate_weight")          return &lw.gate_weight;
                    if (sub == "mlp.gate_bias")            return &lw.gate_bias;
                    if (sub == "mlp.shexp_gate")           return &lw.shexp_gate;
                    if (sub == "mlp.shexp_up")             return &lw.shexp_up;
                    if (sub == "mlp.shexp_down")           return &lw.shexp_down;
                    if (sub == "mlp.exps_gate")            return &lw.exps_gate;
                    if (sub == "mlp.exps_up")              return &lw.exps_up;
                    if (sub == "mlp.exps_down")            return &lw.exps_down;
                }
            }
        }
        return nullptr;
    };

    // Helper: map optional *.scale tensor name -> parent DeviceTensor* for expert_scales_dev binding
    auto resolve_expert_scale = [&](const std::string & name) -> DeviceTensor * {
        if (name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0) {
            return resolve_target(name.substr(0, name.size() - 6));
        }
        return nullptr;
    };

    // Pre-allocate ALL weight VRAM slots on the main thread (single-threaded hipMalloc avoids lock contention!)
    (void) hipSetDevice(rt->device_id);
    struct LoadJob {
        size_t file_idx;
        const RfxEntry * entry;
        void * dev_ptr;
    };
    std::vector<std::vector<LoadJob>> file_jobs(parsed.size());
    for (size_t fi = 0; fi < parsed.size(); ++fi) {
        for (const auto & kv : parsed[fi].entries) {
            const RfxEntry & e = kv.second;
            DeviceTensor * dt = resolve_target(e.name);
            if (!dt) {
                DeviceTensor * parent = resolve_expert_scale(e.name);
                if (parent) {
                    void * dev = mem_.alloc_vram(0, e.nbytes);
                    if (!dev) {
                        std::fprintf(stderr, "rocmfpx[ling33]: VRAM alloc failed for scale %s\n", e.name.c_str());
                        delete rt;
                        return false;
                    }
                    parent->expert_scales_dev = (const float *) dev;
                    file_jobs[fi].push_back({ fi, &e, dev });
                }
                continue;
            }
            void * dev = mem_.alloc_vram(0, e.nbytes);
            if (!dev) {
                std::fprintf(stderr, "rocmfpx[ling33]: VRAM alloc failed for %s (%.2f MiB)\n",
                             e.name.c_str(), (double) e.nbytes / (1024.0 * 1024.0));
                delete rt;
                return false;
            }
            dt->ptr    = dev;
            dt->nbytes = e.nbytes;
            dt->type   = e.type;
            dt->layout = e.layout;
            dt->tier   = MemoryTier::VRAM;
            // DeviceTensor ne[] is GGML-ordered: ne[0] = innermost (K), ne[1] = M, ne[2] = E
            if (e.shape.size() == 1) {
                dt->ne[0] = (uint64_t) e.shape[0]; dt->ne[1] = 1; dt->ne[2] = 1; dt->ne[3] = 1;
            } else if (e.shape.size() == 2) {
                dt->ne[0] = (uint64_t) e.shape[1]; dt->ne[1] = (uint64_t) e.shape[0]; dt->ne[2] = 1; dt->ne[3] = 1;
            } else if (e.shape.size() == 3) {
                dt->ne[0] = (uint64_t) e.shape[2]; dt->ne[1] = (uint64_t) e.shape[1]; dt->ne[2] = (uint64_t) e.shape[0]; dt->ne[3] = 1;
            }
            file_jobs[fi].push_back({ fi, &e, dev });
        }
    }

    // Parallel NVMe pread directly into Strix Halo UMA / VRAM (8 threads -> saturates NVMe 5-7 GB/s!)
    // On UMA (gfx1151) we still use bounce buffer + hipMemcpyHtoD (32 MiB/thread) so it works identically
    // on both UMA (Strix Halo) AND discrete VRAM (R9700)!
    const int n_threads = 8;
    std::atomic<size_t> next_fi{ 0 };
    std::atomic<bool> load_ok{ true };
    std::vector<std::thread> workers;
    workers.reserve((size_t) n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            (void) hipSetDevice(rt->device_id);
            const size_t kBounce = 32ull << 20;
            std::vector<uint8_t> bounce(kBounce);
            while (load_ok.load(std::memory_order_relaxed)) {
                const size_t fi = next_fi.fetch_add(1, std::memory_order_relaxed);
                if (fi >= parsed.size()) break;
                const auto & rf = parsed[fi];
                const auto & jobs = file_jobs[fi];
                if (jobs.empty()) continue;

                int fd = fpx::open_read(rf.path.c_str());
                if (fd < 0) {
                    load_ok.store(false);
                    break;
                }
                const int64_t fsz = fpx::file_size(fd);
                for (const auto & job : jobs) {
                    size_t done = 0;
                    const size_t tot = job.entry->nbytes;
                    const uint64_t base = rf.payload_base + job.entry->offset;
                    while (done < tot) {
                        const size_t c = std::min<size_t>(tot - done, kBounce);
                        if (!pread_full(fd, bounce.data(), c, base + done)) {
                            load_ok.store(false);
                            break;
                        }
                        if (hipMemcpy(reinterpret_cast<uint8_t *>(job.dev_ptr) + done,
                                      bounce.data(), c, hipMemcpyHostToDevice) != hipSuccess) {
                            load_ok.store(false);
                            break;
                        }
                        done += c;
                    }
                    if (!load_ok.load()) break;
                }
                fadvise_drop(fd, fsz);
                fpx::close_file(fd);
            }
        });
    }
    for (auto & th : workers) th.join();
    if (!load_ok.load()) {
        std::fprintf(stderr, "rocmfpx[ling33]: error reading RFX weight shards!\n");
        delete rt;
        return false;
    }

    // Allocate RoPE tables (rope_theta = 20000000.0, rope_dim = 64 -> 32 pairs)
    {
        const double theta = (cfg.rope_freq_base > 0.0f) ? (double) cfg.rope_freq_base : 20000000.0;
        build_rope_tables(rt->h_base_cos, rt->h_base_sin, rt->max_seq, Ling33Runtime::ROPE_DIM, theta);
        rt->d_cos = (float *) mem_.alloc_vram(0, rt->h_base_cos.size() * sizeof(float));
        rt->d_sin = (float *) mem_.alloc_vram(0, rt->h_base_sin.size() * sizeof(float));
        (void) hipMemcpy(rt->d_cos, rt->h_base_cos.data(), rt->h_base_cos.size() * sizeof(float), hipMemcpyHostToDevice);
        (void) hipMemcpy(rt->d_sin, rt->h_base_sin.data(), rt->h_base_sin.size() * sizeof(float), hipMemcpyHostToDevice);
    }

    // Allocate per-layer KV / KDA recurrent state & spec-verify staging buffers
    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        auto & lw = rt->layers[(size_t) l];
        if (!lw.is_csa) {
            lw.d_kda_state    = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::H_LOC * 128 * 128 * sizeof(float));
            lw.d_conv_q_state = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::H * 3 * sizeof(float));
            lw.d_conv_k_state = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::H * 3 * sizeof(float));
            lw.d_conv_v_state = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::H * 3 * sizeof(float));
            lw.d_spec_q_pre   = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_k_pre   = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_v_pre   = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_q_c     = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_k_c     = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_v_c     = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_f       = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
            lw.d_spec_b       = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H_LOC * sizeof(float));
        } else {
            lw.d_csa_kv_f16   = (uint16_t *) mem_.alloc_vram(0, (size_t) rt->max_seq * 576u * sizeof(uint16_t));
            lw.d_idx_k_f16    = (uint16_t *) mem_.alloc_vram(0, (size_t) rt->max_blocks * 128u * sizeof(uint16_t));
            lw.d_csa_part_wk  = (float *) mem_.alloc_vram(0, 3u * 128u * sizeof(float));
            lw.d_csa_part_gt  = (float *) mem_.alloc_vram(0, 3u * 128u * sizeof(float));
            lw.d_spec_csa_kv  = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * 576u * sizeof(float));
            lw.d_spec_idx_wk  = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * 128u * sizeof(float));
            lw.d_spec_idx_gt  = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * 128u * sizeof(float));
        }
    }

    // Allocate main activation & MoE scratch buffers
    const size_t PF = Ling33Runtime::PF_CHUNK;
    rt->d_tok_ids       = (int32_t *) mem_.alloc_vram(0, PF * sizeof(int32_t));
    rt->d_vis_tok_slots = (int32_t *) mem_.alloc_vram(0, PF * sizeof(int32_t));
    rt->d_h          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_norm       = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_sub        = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_q          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_k          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_v          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_f          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_g          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_q_c        = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_k_c        = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_v_c        = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_b          = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H_LOC * sizeof(float));
    rt->d_kda_o      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->kda_wy_bytes = ling33_kda_chunk_scratch_bytes(Ling33Runtime::KDA_WY_SUB, Ling33Runtime::H_LOC);
    rt->d_kda_wy_scr = mem_.alloc_vram(0, rt->kda_wy_bytes);

    rt->d_q_lora     = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::Q_LORA * sizeof(float));
    rt->d_q_raw      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H_LOC * 192u * sizeof(float));
    rt->d_q_abs      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H_LOC * 576u * sizeof(float));
    rt->d_kv         = (float *)   mem_.alloc_vram(0, PF * 576u * sizeof(float));
    rt->d_ctx        = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H_LOC * 512u * sizeof(float));
    rt->d_g_log      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H_LOC * sizeof(float));
    rt->d_attn_o     = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
    rt->d_idx_q      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::IDX_HEADS * 128u * sizeof(float));
    rt->d_idx_wk     = (float *)   mem_.alloc_vram(0, PF * 128u * sizeof(float));
    rt->d_idx_gate   = (float *)   mem_.alloc_vram(0, PF * 128u * sizeof(float));
    rt->d_idx_w      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::IDX_HEADS * sizeof(float));
    rt->d_idx_scores = (float *)   mem_.alloc_vram(0, 64u * (size_t) rt->max_blocks * sizeof(float));
    rt->d_topk_blk   = (int32_t *) mem_.alloc_vram(0, PF * Ling33Runtime::IDX_TOPK_B * sizeof(int32_t));

    rt->d_mlp_g      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::DENSE_LOC * sizeof(float));
    rt->d_mlp_u      = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::DENSE_LOC * sizeof(float));
    rt->d_r_logits   = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::N_EXPERTS * sizeof(float));
    rt->d_topk_ids   = (int32_t *) mem_.alloc_vram(0, PF * Ling33Runtime::TOP_K * sizeof(int32_t));
    rt->d_topk_wts   = (float *)   mem_.alloc_vram(0, PF * Ling33Runtime::TOP_K * sizeof(float));
    // Strix MXFP4 grouped WMMA MoE scratch (PF=4096, top_k=8, d_ff=640 -> ~44 MiB)
    rt->moe_scr_bytes = 80ull << 20;
    rt->d_moe_scr     = mem_.alloc_vram(0, rt->moe_scr_bytes);

    // Split-KV scratch (T<=8, H=64 max for DSpark, S=8 splits, 514 floats -> 8.5 MiB)
    rt->splitkv_bytes = 16ull << 20;
    rt->d_splitkv     = (float *) mem_.alloc_vram(0, rt->splitkv_bytes);

    // Wire standard RankState[0] logits / sampling buffers so engine.cpp sampling works out-of-the-box!
    const int max_V = Ling33Runtime::MAX_SPEC;
    rs.d_tok_ids    = (int32_t *) mem_.alloc_vram(dev, PF * sizeof(int32_t));
    rs.h_tok_ids    = (int32_t *) mem_.alloc_pinned(PF * sizeof(int32_t));
    rs.d_argmax_id  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * sizeof(int32_t));
    rs.d_argmax_val = (float *)   mem_.alloc_vram(dev, (size_t) max_V * sizeof(float));
    rs.h_argmax_id  = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
    rs.h_argmax_val = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
    rs.tp_lm_sharded = false; // Rank 0 holds full Q8_0 lm_head (0 vocab AllGather!)
    if (my_rank == 0) {
        rs.lm_head_vocab_local  = Ling33Runtime::VOCAB;
        rs.lm_head_vocab_offset = 0;
        rs.d_logits           = (float *)   mem_.alloc_vram(dev, (size_t) max_V * (size_t) Ling33Runtime::VOCAB * sizeof(float));
        rs.d_sample_topk_ids  = (int32_t *) mem_.alloc_vram(dev, (size_t) max_V * 32u * sizeof(int32_t));
        rs.d_sample_topk_vals = (float *)   mem_.alloc_vram(dev, (size_t) max_V * 32u * sizeof(float));
        rs.h_sample_topk_ids  = (int32_t *) mem_.alloc_pinned((size_t) max_V * 32u * sizeof(int32_t));
        rs.h_sample_topk_vals = (float *)   mem_.alloc_pinned((size_t) max_V * 32u * sizeof(float));
        rs.pen_cap            = 4096;
        rs.d_pen_ids          = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.d_pen_cnts         = (int32_t *) mem_.alloc_vram(dev, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.h_pen_ids          = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
        rs.h_pen_cnts         = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
    }

    // Initialize DSpark runtime buffers on Rank 0 if dspark.rfx loaded
    if (load_dspark && rt->dspark.target_proj.ptr && rt->dspark.markov_w1.ptr) {
        auto & ds = rt->dspark;
        ds.enabled = true;
        if (const char * ce = std::getenv("ROCMFPX_DSPARK_CONF"); ce && *ce) {
            ds.conf_threshold = (float) std::atof(ce);
        }
        const int B = ds.block_size; // 5
        for (int d = 0; d < 3; ++d) {
            ds.layers[d].d_swa_ring_f16 = (uint16_t *) mem_.alloc_vram(0, (size_t) ds.swa_window * 576u * sizeof(uint16_t));
        }
        ds.d_blk_ids     = (int32_t *) mem_.alloc_vram(0, 16u * sizeof(int32_t));
        ds.d_dyn_pos     = ds.d_blk_ids + 5;
        (void) hipHostMalloc((void **) &ds.h_blk_ids,     16u * sizeof(int32_t));
        (void) hipHostMalloc((void **) &ds.h_draft_ids,   16u * sizeof(int32_t));
        (void) hipHostMalloc((void **) &ds.h_draft_confs, 16u * sizeof(float));
        ds.d_h           = (float *)   mem_.alloc_vram(0, (size_t) B * Ling33Runtime::H * sizeof(float));
        ds.d_norm        = (float *)   mem_.alloc_vram(0, (size_t) B * Ling33Runtime::H * sizeof(float));
        ds.d_sub         = (float *)   mem_.alloc_vram(0, (size_t) B * Ling33Runtime::H * sizeof(float));
        ds.d_q_lora      = (float *)   mem_.alloc_vram(0, (size_t) B * Ling33Runtime::Q_LORA * sizeof(float));
        ds.d_q_raw       = (float *)   mem_.alloc_vram(0, (size_t) B * 64u * 192u * sizeof(float));
        ds.d_q_abs       = (float *)   mem_.alloc_vram(0, (size_t) B * 64u * 576u * sizeof(float));
        ds.d_kv          = (float *)   mem_.alloc_vram(0, (size_t) B * 576u * sizeof(float));
        ds.d_ctx         = (float *)   mem_.alloc_vram(0, (size_t) B * 64u * 512u * sizeof(float));
        ds.d_g_log       = (float *)   mem_.alloc_vram(0, (size_t) B * 64u * sizeof(float));
        ds.d_attn_o      = (float *)   mem_.alloc_vram(0, (size_t) B * 8192u * sizeof(float));
        ds.d_r_logits    = (float *)   mem_.alloc_vram(0, (size_t) B * 128u * sizeof(float));
        ds.d_topk_ids    = (int32_t *) mem_.alloc_vram(0, (size_t) B * 4u * sizeof(int32_t));
        ds.d_topk_wts    = (float *)   mem_.alloc_vram(0, (size_t) B * 4u * sizeof(float));
        ds.d_logits      = (float *)   mem_.alloc_vram(0, (size_t) B * Ling33Runtime::VOCAB * sizeof(float));
        ds.d_conf_scalar = (float *)   mem_.alloc_vram(0, (size_t) B * sizeof(float));
        ds.d_am_id       = (int32_t *) mem_.alloc_vram(0, (size_t) (B + 1) * sizeof(int32_t));
        ds.d_am_val      = (float *)   mem_.alloc_vram(0, (size_t) (B + 1) * sizeof(float));

        for (int k = 0; k < 3; ++k) {
            ds.d_tap[k]      = (float *) mem_.alloc_vram(0, PF * Ling33Runtime::H * sizeof(float));
            ds.d_spec_tap[k] = (float *) mem_.alloc_vram(0, (size_t) Ling33Runtime::MAX_SPEC * Ling33Runtime::H * sizeof(float));
        }
        const size_t inj_max = std::min<size_t>(PF, (size_t) ds.swa_window);
        ds.d_ctx_cat = (float *) mem_.alloc_vram(0, inj_max * 3u * Ling33Runtime::H * sizeof(float));
        ds.d_ctx_h   = (float *) mem_.alloc_vram(0, inj_max * Ling33Runtime::H * sizeof(float));
        ds.d_ctx_kv  = (float *) mem_.alloc_vram(0, inj_max * 576u * sizeof(float));
    }

    if (load_vision && rt->vis.patch_embed_w.ptr && rt->vis.proj2_w.ptr) {
        rt->vis.enabled = true;
    }

    ling33_ = rt;
    reset_ling33_state();

    rt->load_ms = l33_now_ms() - t0;
    const double vram_gib = (double) mem_.stats().vram_bytes_per_gpu[0] / (1024.0 * 1024.0 * 1024.0);
    const double w_gib    = (double) total_weight_bytes / (1024.0 * 1024.0 * 1024.0);
    const bool exps_uniq = (rt->layers[Ling33Runtime::FIRST_MOE].exps_gate.type == TensorType::Q4_16_UNIQ);
    std::fprintf(stderr,
                 "rocmfpx[ling33]: Loaded Ling-3.3-flash %s-Tuned rank %d/%d (%s, 72L [63 KDA + 9 CSA], "
                 "512E %s + Q8_0 trunk, weights=%.2f GiB, VRAM=%.2f GiB, ctx=%d, DSpark=%s, Vision=%s) in %.2f s (%.2f GB/s)\n",
                 exps_uniq ? "UniQ4" : "MXFP4",
                 my_rank, world, comm_.transport_desc().c_str(),
                 exps_uniq ? "Q4_16_UNIQ" : "MXFP4",
                 w_gib, vram_gib, rt->max_seq,
                 rt->dspark.enabled ? "ON (3L MLA+128E, B=5)" : "OFF",
                 rt->vis.enabled ? "ON (27L Qwen3-MoE-ViT)" : "OFF",
                 rt->load_ms / 1000.0,
                 (rt->load_ms > 0.0) ? ((double) total_weight_bytes / (rt->load_ms * 1e6)) : 0.0);
    return true;
}

// =============================================================================
// 1b. Native Qwen3-MoE-ViT Vision Encoder & 3D M-RoPE Context
// =============================================================================

bool InferenceEngine::encode_ling33_image(const VisionPatches & vp, std::vector<uint16_t> & out_embeds_bf16) {
    out_embeds_bf16.clear();
    if (!ling33_ || !ling33_->vis.enabled) return false;
    auto & rt  = *ling33_;
    auto & vis = rt.vis;
    RankState & rs = ranks_[0];
    if (!rs.kctx.blas) return false;

    const int gh = vp.grid_h;
    const int gw = vp.grid_w;
    if (gh <= 0 || gw <= 0 || (gh & 1) != 0 || (gw & 1) != 0) return false;
    const int N_p = gh * gw;
    const int N_v = N_p / 4;
    if (N_p != vp.n_patches || N_v <= 0 ||
        vp.patches.size() < (size_t) N_p * (size_t) Ling33VisionState::V_PDIM) {
        return false;
    }

    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);

    // Lazily allocate / grow reusable ViT scratch buffers to fit N_p patches
    if (N_p > vis.cap_patches) {
        if (vis.d_x)         (void) hipFree(vis.d_x);
        if (vis.d_sub)       (void) hipFree(vis.d_sub);
        if (vis.d_q)         (void) hipFree(vis.d_q);
        if (vis.d_k)         (void) hipFree(vis.d_k);
        if (vis.d_v)         (void) hipFree(vis.d_v);
        if (vis.d_bf16_a)    (void) hipFree(vis.d_bf16_a);
        if (vis.d_proj_f32)  (void) hipFree(vis.d_proj_f32);
        if (vis.d_proj_bf16) (void) hipFree(vis.d_proj_bf16);
        vis.d_x = vis.d_sub = vis.d_q = vis.d_k = vis.d_v = vis.d_proj_f32 = nullptr;
        vis.d_bf16_a = vis.d_proj_bf16 = nullptr;
        vis.cap_patches = 0;

        const int new_cap  = ((std::max(N_p, 256) + 255) / 256) * 256;
        const int new_vcap = new_cap / 4;
        bool ok = true;
        ok = ok && (hipMalloc((void **) &vis.d_x,         (size_t) new_cap  * Ling33VisionState::V_H   * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_sub,       (size_t) new_cap  * Ling33VisionState::V_FF  * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_q,         (size_t) new_cap  * Ling33VisionState::V_H   * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_k,         (size_t) new_cap  * Ling33VisionState::V_H   * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_v,         (size_t) new_cap  * Ling33VisionState::V_H   * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_bf16_a,    (size_t) new_cap  * Ling33VisionState::V_FF  * sizeof(uint16_t)) == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_proj_f32,  (size_t) new_vcap * Ling33VisionState::V_OUT * sizeof(float))    == hipSuccess);
        ok = ok && (hipMalloc((void **) &vis.d_proj_bf16, (size_t) new_vcap * Ling33VisionState::V_OUT * sizeof(uint16_t)) == hipSuccess);
        if (!ok) {
            std::fprintf(stderr, "rocmfpx[ling33-vis]: VRAM scratch alloc failed for N_p=%d\n", N_p);
            return false;
        }
        vis.cap_patches = new_cap;
    }

    const double tv0 = l33_now_ms();
    (void) rocblas_set_stream(rs.kctx.blas, st);
    const float one = 1.0f, zero = 0.0f;
    auto bf16_gemm = [&](int M, int N, int K, const void * W_bf16, const void * X_bf16, float * Y_f32) {
        // Row-major Y[N, M] = X[N, K] @ W[M, K]^T  <==>  Col-major Y_col[M, N] = W_col[K, M]^T @ X_col[K, N]
        (void) rocblas_gemm_ex(
            rs.kctx.blas, rocblas_operation_transpose, rocblas_operation_none,
            (rocblas_int) M, (rocblas_int) N, (rocblas_int) K, &one,
            W_bf16, rocblas_datatype_bf16_r, (rocblas_int) K,
            X_bf16, rocblas_datatype_bf16_r, (rocblas_int) K, &zero,
            Y_f32, rocblas_datatype_f32_r, (rocblas_int) M,
            Y_f32, rocblas_datatype_f32_r, (rocblas_int) M,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    };

    // 1. Patch embedding: [N_p, 1536] -> BF16 -> [N_p, 1152] + bias + bilinear 48x48 pos_embed
    (void) hipMemcpyAsync(vis.d_sub, vp.patches.data(),
                          (size_t) N_p * Ling33VisionState::V_PDIM * sizeof(float), hipMemcpyHostToDevice, st);
    launch_ling33_vis_f32_to_bf16(vis.d_sub, vis.d_bf16_a, (int64_t) N_p * Ling33VisionState::V_PDIM, st);
    bf16_gemm(Ling33VisionState::V_H, N_p, Ling33VisionState::V_PDIM, vis.patch_embed_w.ptr, vis.d_bf16_a, vis.d_x);
    launch_ling33_vis_bias_add(vis.d_x, nullptr, (const float *) vis.patch_embed_b.ptr, nullptr,
                               N_p, Ling33VisionState::V_H, /*add_sub=*/false, st);
    launch_ling33_vis_pos_embed_add(vis.d_x, (const float *) vis.pos_embed.ptr,
                                    gh, gw, Ling33VisionState::V_SIDE, Ling33VisionState::V_H, st);

    // 2. 27 ViT Transformer blocks (LayerNorm 1e-6 -> QKV + 2D RoPE -> FlashAttn -> Proj -> LN -> MLP tanh-GELU)
    for (int b = 0; b < Ling33VisionState::DEPTH; ++b) {
        const auto & blk = vis.blocks[b];
        launch_ling33_vis_layernorm(vis.d_x, (const float *) blk.norm1_w.ptr, (const float *) blk.norm1_b.ptr,
                                    nullptr, vis.d_bf16_a, N_p, Ling33VisionState::V_H, 1e-6f, st);
        bf16_gemm(3 * Ling33VisionState::V_H, N_p, Ling33VisionState::V_H, blk.qkv_w.ptr, vis.d_bf16_a, vis.d_sub);
        launch_ling33_vis_rope_split_qkv(vis.d_sub, (const float *) blk.qkv_b.ptr,
                                         vis.d_q, vis.d_k, vis.d_v,
                                         gh, gw, Ling33VisionState::V_HEADS, Ling33VisionState::V_HDIM, st);
        launch_ling33_vis_flash_attn(vis.d_q, vis.d_k, vis.d_v, vis.d_bf16_a,
                                     N_p, Ling33VisionState::V_HEADS, Ling33VisionState::V_HDIM, st);
        bf16_gemm(Ling33VisionState::V_H, N_p, Ling33VisionState::V_H, blk.proj_w.ptr, vis.d_bf16_a, vis.d_sub);
        launch_ling33_vis_bias_add(vis.d_x, vis.d_sub, (const float *) blk.proj_b.ptr, nullptr,
                                   N_p, Ling33VisionState::V_H, /*add_sub=*/true, st);

        launch_ling33_vis_layernorm(vis.d_x, (const float *) blk.norm2_w.ptr, (const float *) blk.norm2_b.ptr,
                                    nullptr, vis.d_bf16_a, N_p, Ling33VisionState::V_H, 1e-6f, st);
        bf16_gemm(Ling33VisionState::V_FF, N_p, Ling33VisionState::V_H, blk.fc1_w.ptr, vis.d_bf16_a, vis.d_sub);
        launch_ling33_vis_bias_gelu_bf16(vis.d_sub, (const float *) blk.fc1_b.ptr, vis.d_bf16_a,
                                         N_p, Ling33VisionState::V_FF, /*use_tanh_approx=*/true, st);
        bf16_gemm(Ling33VisionState::V_H, N_p, Ling33VisionState::V_FF, blk.fc2_w.ptr, vis.d_bf16_a, vis.d_sub);
        launch_ling33_vis_bias_add(vis.d_x, vis.d_sub, (const float *) blk.fc2_b.ptr, nullptr,
                                   N_p, Ling33VisionState::V_H, /*add_sub=*/true, st);
    }

    // 3. PatchMerger LayerNorm (1e-6) + 2x2 merge view [N_v, 4608] -> linear_proj (exact erf GELU!) -> [N_v, 4096] BF16
    launch_ling33_vis_layernorm(vis.d_x, (const float *) vis.merger_norm_w.ptr, (const float *) vis.merger_norm_b.ptr,
                                nullptr, vis.d_bf16_a, N_p, Ling33VisionState::V_H, 1e-6f, st);
    bf16_gemm(Ling33VisionState::V_OUT, N_v, Ling33VisionState::V_MERGED, vis.proj0_w.ptr, vis.d_bf16_a, vis.d_proj_f32);
    launch_ling33_vis_bias_gelu_bf16(vis.d_proj_f32, (const float *) vis.proj0_b.ptr, vis.d_proj_bf16,
                                     N_v, Ling33VisionState::V_OUT, /*use_tanh_approx=*/false, st);
    bf16_gemm(Ling33VisionState::V_OUT, N_v, Ling33VisionState::V_OUT, vis.proj2_w.ptr, vis.d_proj_bf16, vis.d_proj_f32);
    launch_ling33_vis_bias_add(vis.d_proj_f32, nullptr, (const float *) vis.proj2_b.ptr, vis.d_proj_bf16,
                               N_v, Ling33VisionState::V_OUT, /*add_sub=*/false, st);

    out_embeds_bf16.resize((size_t) N_v * Ling33VisionState::V_OUT);
    (void) hipMemcpyAsync(out_embeds_bf16.data(), vis.d_proj_bf16,
                          out_embeds_bf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);

    const double vis_ms = l33_now_ms() - tv0;
    std::fprintf(stderr, "rocmfpx[ling33-vis]: encoded %dx%d grid (%d patches -> %d vis tokens) in %.1f ms\n",
                 gw * 16, gh * 16, N_p, N_v, vis_ms);
    return true;
}

void InferenceEngine::set_ling33_vision_context(const std::vector<int32_t> & syn_ids,
                                                const std::vector<uint16_t> & embeds_bf16,
                                                const std::vector<float> & mrope_cos,
                                                const std::vector<float> & mrope_sin,
                                                int mrope_n_pos, int mrope_delta) {
    if (!ling33_) return;
    auto & rt = *ling33_;
    const int n_vis = (int) syn_ids.size();
    const int n_pos = std::clamp(mrope_n_pos, 0, rt.max_seq);

    // Replicate visual embeddings + 3D M-RoPE table to Rank 1 over Dual-USB4 control plane
    if (comm_.is_usb4_distributed() && rt.tp_rank == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd   = (uint32_t) DistCmdType::LING33_SET_VISION_CTX;
        hdr.arg0  = (int32_t) n_vis;
        hdr.arg1  = (int32_t) n_pos;
        hdr.flags = (uint32_t) (int32_t) mrope_delta;
        if (comm_.ctrl().send_cmd(hdr)) {
            if (n_vis > 0) {
                (void) comm_.ctrl().send_exact(syn_ids.data(), (size_t) n_vis * sizeof(int32_t));
                (void) comm_.ctrl().send_exact(embeds_bf16.data(), (size_t) n_vis * Ling33Runtime::H * sizeof(uint16_t));
            }
            if (n_pos > 0) {
                (void) comm_.ctrl().send_exact(mrope_cos.data(), (size_t) n_pos * 32u * sizeof(float));
                (void) comm_.ctrl().send_exact(mrope_sin.data(), (size_t) n_pos * 32u * sizeof(float));
            }
        }
    }

    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);

    rt.vis_syn_to_slot.clear();
    rt.vis_syn_to_slot.reserve((size_t) std::max(n_vis, 1));
    for (int i = 0; i < n_vis; ++i) {
        rt.vis_syn_to_slot[syn_ids[(size_t) i]] = i;
    }
    if (n_vis > 0 && embeds_bf16.size() >= (size_t) n_vis * Ling33Runtime::H) {
        if (n_vis > rt.vis_embeds_cap) {
            if (rt.d_vis_embeds_bf16) (void) hipFree(rt.d_vis_embeds_bf16);
            rt.d_vis_embeds_bf16 = nullptr;
            rt.vis_embeds_cap = 0;
            const int new_cap = ((n_vis + 255) / 256) * 256;
            if (hipMalloc((void **) &rt.d_vis_embeds_bf16,
                          (size_t) new_cap * Ling33Runtime::H * sizeof(uint16_t)) == hipSuccess) {
                rt.vis_embeds_cap = new_cap;
            }
        }
        if (rt.d_vis_embeds_bf16) {
            (void) hipMemcpyAsync(rt.d_vis_embeds_bf16, embeds_bf16.data(),
                                  (size_t) n_vis * Ling33Runtime::H * sizeof(uint16_t),
                                  hipMemcpyHostToDevice, st);
        }
    }

    // Upload exact 3D M-RoPE prefix [0..n_pos-1] AND shift tail [n_pos..max_seq-1] by mrope_delta!
    if (n_pos > 0 && mrope_cos.size() >= (size_t) n_pos * 32u && mrope_sin.size() >= (size_t) n_pos * 32u) {
        (void) hipMemcpyAsync(rt.d_cos, mrope_cos.data(), (size_t) n_pos * 32u * sizeof(float), hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(rt.d_sin, mrope_sin.data(), (size_t) n_pos * 32u * sizeof(float), hipMemcpyHostToDevice, st);

        if (n_pos < rt.max_seq) {
            const int src_start = std::clamp(n_pos + mrope_delta, 0, rt.max_seq - 1);
            const int tail_len  = std::min(rt.max_seq - n_pos, rt.max_seq - src_start);
            if (tail_len > 0) {
                (void) hipMemcpyAsync(rt.d_cos + (size_t) n_pos * 32u,
                                      rt.h_base_cos.data() + (size_t) src_start * 32u,
                                      (size_t) tail_len * 32u * sizeof(float), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(rt.d_sin + (size_t) n_pos * 32u,
                                      rt.h_base_sin.data() + (size_t) src_start * 32u,
                                      (size_t) tail_len * 32u * sizeof(float), hipMemcpyHostToDevice, st);
            }
        }
        rt.mrope_active = true;
        rt.mrope_delta  = mrope_delta;
        rt.h_mrope_cos.assign(mrope_cos.begin(), mrope_cos.begin() + (size_t) n_pos * 32u);
        rt.h_mrope_sin.assign(mrope_sin.begin(), mrope_sin.begin() + (size_t) n_pos * 32u);
    }
    (void) hipStreamSynchronize(st);
}

void InferenceEngine::reset_ling33_mrope_if_active() {
    if (!ling33_ || !ling33_->mrope_active) return;
    auto & rt = *ling33_;
    if (comm_.is_usb4_distributed() && rt.tp_rank == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd = (uint32_t) DistCmdType::LING33_RESET_MROPE;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);
    (void) hipMemcpyAsync(rt.d_cos, rt.h_base_cos.data(), rt.h_base_cos.size() * sizeof(float), hipMemcpyHostToDevice, st);
    (void) hipMemcpyAsync(rt.d_sin, rt.h_base_sin.data(), rt.h_base_sin.size() * sizeof(float), hipMemcpyHostToDevice, st);
    (void) hipStreamSynchronize(st);
    rt.mrope_active = false;
    rt.mrope_delta  = 0;
    rt.h_mrope_cos.clear();
    rt.h_mrope_sin.clear();
    rt.vis_syn_to_slot.clear();
}

// =============================================================================
// 2. DSpark Context Injection (Layers [55, 63, 71] -> 3-Layer SWA MLA Ring)
// =============================================================================

void InferenceEngine::ling33_dspark_inject(int pos_start, int n_tokens, bool from_spec_tap) {
    if (!ling33_ || !ling33_->dspark.enabled || n_tokens <= 0) return;
    auto & rt = *ling33_;
    auto & ds = rt.dspark;
    RankState & rs = ranks_[0];
    hipStream_t st = mem_.compute_stream(0);
    (void) hipSetDevice(rt.device_id);

    // If prefilling > swa_window tokens, only the last min(n_tokens, swa_window) tokens survive in the ring!
    int skip = 0;
    if (n_tokens > ds.swa_window) {
        skip = n_tokens - ds.swa_window;
    }
    const int eff_T   = n_tokens - skip;
    const int eff_pos = pos_start + skip;

    const float * t0 = (from_spec_tap ? ds.d_spec_tap[0] : ds.d_tap[0]) + (int64_t) skip * Ling33Runtime::H;
    const float * t1 = (from_spec_tap ? ds.d_spec_tap[1] : ds.d_tap[1]) + (int64_t) skip * Ling33Runtime::H;
    const float * t2 = (from_spec_tap ? ds.d_spec_tap[2] : ds.d_tap[2]) + (int64_t) skip * Ling33Runtime::H;

    // 1. Concat [h_55, h_63, h_71] -> target_proj [4096, 12288] -> target_norm
    launch_ling33_concat3(t0, t1, t2, ds.d_ctx_cat, eff_T, Ling33Runtime::H, st);
    launch_linear(rs.kctx, ds.target_proj, ds.d_ctx_cat, ds.d_ctx_h, eff_T, nullptr, st, false, false, false);
    launch_ds41_rmsnorm(ds.d_ctx_h, (const float *) ds.target_norm.ptr, ds.d_ctx_h,
                        eff_T, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);

    // 2. For each draft layer d=0..2: kv_a_proj -> fused kv_a_norm[:512] + interleaved RoPE[512:] + SWA ring store!
    for (int d = 0; d < 3; ++d) {
        auto & dl = ds.layers[d];
        launch_linear(rs.kctx, dl.kv_a_proj, ds.d_ctx_h, ds.d_ctx_kv, eff_T, nullptr, st, false, (d > 0), false);
        launch_ling33_mla_kv_norm_rope(ds.d_ctx_kv, (const float *) dl.kv_a_norm.ptr,
                                       rt.d_cos, rt.d_sin, eff_T, eff_pos, Ling33Runtime::RMS_EPS,
                                       st, nullptr, dl.d_swa_ring_f16, ds.swa_window);
    }
    ds.ring_end_pos = pos_start + n_tokens - 1;
}

// =============================================================================
// 3. Target Forward Chunk (63 KDA + 9 CSA/MLA + 4 Dense + 68 512E MXFP4 MoE)
// =============================================================================

bool InferenceEngine::forward_chunk_ling33(const int32_t * token_ids, int n_tokens, int pos,
                                           std::vector<int32_t> & out_argmax,
                                           bool compute_all_logits, bool skip_argmax_sync) {
    if (!ling33_ || n_tokens <= 0) return false;
    auto & rt = *ling33_;
    RankState & rs = ranks_[0];
    hipStream_t st = mem_.compute_stream(0);
    (void) hipSetDevice(rt.device_id);

    const bool is_usb4 = comm_.is_usb4_distributed() && (rt.tp_world > 1);
    // rt.d_sub is always FP32 in GPU memory; CommGroup automatically applies usb4_bf16_wire_ on the wire!
    const CommDtype ar_dt = CommDtype::F32;
    const bool do_commit = !rt.in_verify_mode;
    const float mla_scale = 1.0f / std::sqrt(192.0f); // qk_head_dim = 128 + 64 = 192!

    // Dispatch FORWARD RPC to Dual-USB4 worker rank 1 (packs verify_mode in flags bit 2!)
    if (is_usb4 && rt.tp_rank == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd   = (uint32_t) DistCmdType::FORWARD;
        hdr.arg0  = (int32_t) pos;
        hdr.arg1  = (int32_t) n_tokens;
        hdr.flags = (compute_all_logits ? 1u : 0u) | (rt.in_verify_mode ? 4u : 0u);
        if (!comm_.ctrl().send_cmd(hdr, token_ids, (size_t) n_tokens * sizeof(int32_t))) {
            std::fprintf(stderr, "rocmfpx[ling33]: failed dispatching FORWARD RPC to USB4 worker\n");
            return false;
        }
    }

    if (rt.in_verify_mode) {
        rt.verify_T   = n_tokens;
        rt.verify_pos = pos;
        rt.verify_tokens.assign(token_ids, token_ids + n_tokens);
    }

    int done = 0;
    while (done < n_tokens) {
        const int cur_T   = std::min(n_tokens - done, Ling33Runtime::PF_CHUNK);
        const int cur_pos = pos + done;
        const bool is_last_chunk = (done + cur_T == n_tokens);

        // 1. Token embedding lookup (BF16 -> F32), replacing negative synthetic visual IDs with encoded ViT embeddings!
        bool has_vis_in_chunk = false;
        for (int t = 0; t < cur_T; ++t) {
            if (token_ids[done + t] < 0) { has_vis_in_chunk = true; break; }
        }
        if (!has_vis_in_chunk) {
            (void) hipMemcpyAsync(rt.d_tok_ids, token_ids + done, (size_t) cur_T * sizeof(int32_t), hipMemcpyHostToDevice, st);
            launch_ling33_embed_bf16((const uint16_t *) rt.word_embeddings.ptr, rt.d_tok_ids, rt.d_h,
                                     cur_T, Ling33Runtime::H, st);
        } else {
            rt.h_safe_ids.resize((size_t) cur_T);
            rt.h_vis_slots.assign((size_t) cur_T, -1);
            for (int t = 0; t < cur_T; ++t) {
                const int32_t id = token_ids[done + t];
                if (id < 0) {
                    rt.h_safe_ids[(size_t) t] = 157157; // safe <|image_pad|> fallback index
                    auto it = rt.vis_syn_to_slot.find(id);
                    if (it != rt.vis_syn_to_slot.end()) rt.h_vis_slots[(size_t) t] = it->second;
                } else {
                    rt.h_safe_ids[(size_t) t] = id;
                }
            }
            (void) hipMemcpyAsync(rt.d_tok_ids,       rt.h_safe_ids.data(),  (size_t) cur_T * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(rt.d_vis_tok_slots, rt.h_vis_slots.data(), (size_t) cur_T * sizeof(int32_t), hipMemcpyHostToDevice, st);
            launch_ling33_embed_bf16((const uint16_t *) rt.word_embeddings.ptr, rt.d_tok_ids, rt.d_h,
                                     cur_T, Ling33Runtime::H, st);
            if (rt.d_vis_embeds_bf16) {
                launch_ling33_scatter_vis_embeds_bf16(rt.d_h, rt.d_vis_embeds_bf16, rt.d_vis_tok_slots,
                                                      cur_T, Ling33Runtime::H, st);
            }
        }

        // Dual-USB4 Dual-Batch Overlap (DBO) for prefill (cur_T >= 256)
        const int dbo_T0 = (cur_T / 2) & ~15;
        const int dbo_T1 = cur_T - dbo_T0;
        static const bool no_dbo = (std::getenv("ROCMFPX_NO_DBO") && std::atoi(std::getenv("ROCMFPX_NO_DBO")) != 0);
        const bool use_dbo = is_usb4 && !no_dbo && (cur_T >= 256) && (dbo_T0 >= 128) && (dbo_T1 >= 128);

        static const bool do_prof = (std::getenv("ROCMFPX_LING33_PROF") && std::atoi(std::getenv("ROCMFPX_LING33_PROF")) != 0);
        const bool prof_this = do_prof && (rt.tp_rank == 0) && (cur_T >= 64 || (rt.in_verify_mode && cur_T >= 2));
        double p_kda_proj = 0, p_kda_conv = 0, p_kda_core = 0, p_kda_oar = 0;
        double p_csa_proj = 0, p_csa_attn = 0, p_csa_oar = 0;
        double p_dense = 0, p_moe_rtr = 0, p_moe_sh = 0, p_moe_exp = 0, p_moe_ar = 0;
        auto mark = [&](double & bucket, double & t_prev) {
            if (!prof_this) return;
            (void) hipStreamSynchronize(st);
            const double now = l33_now_ms();
            bucket += (now - t_prev);
            t_prev = now;
        };
        double t_p = 0.0;
        if (prof_this) {
            (void) hipStreamSynchronize(st);
            t_p = l33_now_ms();
        }

        for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
            auto & lw = rt.layers[(size_t) l];

            // Pre-Attention RMSNorm
            launch_ds41_rmsnorm(rt.d_h, (const float *) lw.input_layernorm.ptr, rt.d_norm,
                                cur_T, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);

            if (!lw.is_csa) {
                // =========================================================
                // A. Kimi Delta Attention (63 layers, 32 local heads x 128)
                // =========================================================
                // Share Q8 activation quantization across q, k, v, f, g projections (5x fewer act quant launches!)
                const bool share_q8 = linear_uses_q8(rs.kctx, lw.kda_q, cur_T);
                launch_linear(rs.kctx, lw.kda_q, rt.d_norm, rt.d_q, cur_T, nullptr, st, false, false, false);
                launch_linear(rs.kctx, lw.kda_k, rt.d_norm, rt.d_k, cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.kda_v, rt.d_norm, rt.d_v, cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.kda_f, rt.d_norm, rt.d_f, cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.kda_g, rt.d_norm, rt.d_g, cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.kda_b, rt.d_norm, rt.d_b, cur_T, nullptr, st, false, false, false);
                mark(p_kda_proj, t_p);

                // Save pre-conv inputs during speculative verify for O(1) commit
                if (!do_commit && cur_T <= Ling33Runtime::MAX_SPEC) {
                    const size_t nb = (size_t) cur_T * Ling33Runtime::H * sizeof(float);
                    (void) hipMemcpyAsync(lw.d_spec_q_pre, rt.d_q, nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_k_pre, rt.d_k, nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_v_pre, rt.d_v, nb, hipMemcpyDeviceToDevice, st);
                }

                // Short causal Conv1D (k=4) + SiLU
                launch_ling33_kda_conv1d_silu(rt.d_q, (const float *) lw.kda_q_conv.ptr, lw.d_conv_q_state,
                                              rt.d_q_c, cur_T, Ling33Runtime::H, do_commit, st);
                launch_ling33_kda_conv1d_silu(rt.d_k, (const float *) lw.kda_k_conv.ptr, lw.d_conv_k_state,
                                              rt.d_k_c, cur_T, Ling33Runtime::H, do_commit, st);
                launch_ling33_kda_conv1d_silu(rt.d_v, (const float *) lw.kda_v_conv.ptr, lw.d_conv_v_state,
                                              rt.d_v_c, cur_T, Ling33Runtime::H, do_commit, st);
                mark(p_kda_conv, t_p);

                // Save post-conv Q/K/V + f + b during spec verify so commit_verify advances state in < 0.15ms!
                if (!do_commit && cur_T <= Ling33Runtime::MAX_SPEC) {
                    const size_t nb = (size_t) cur_T * Ling33Runtime::H * sizeof(float);
                    (void) hipMemcpyAsync(lw.d_spec_q_c, rt.d_q_c, nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_k_c, rt.d_k_c, nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_v_c, rt.d_v_c, nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_f,   rt.d_f,   nb, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_b,   rt.d_b,   (size_t) cur_T * Ling33Runtime::H_LOC * sizeof(float), hipMemcpyDeviceToDevice, st);
                }

                // KDA recurrence: O(T) WY-chunked prefill for cur_T > 32 (commit), or fused recurrent for decode/verify!
                if (do_commit && cur_T > 32) {
                    launch_ling33_kda_chunk_prefill(rt.d_q_c, rt.d_k_c, rt.d_v_c, rt.d_f, rt.d_b,
                                                    (const float *) lw.kda_A_log.ptr,
                                                    (const float *) lw.kda_dt_bias.ptr,
                                                    lw.d_kda_state, rt.d_kda_o, rt.d_kda_wy_scr,
                                                    cur_T, Ling33Runtime::H_LOC, Ling33Runtime::KDA_LB, st);
                } else {
                    launch_ling33_kda_recurrent(rt.d_q_c, rt.d_k_c, rt.d_v_c, rt.d_f, rt.d_b,
                                                (const float *) lw.kda_A_log.ptr,
                                                (const float *) lw.kda_dt_bias.ptr,
                                                lw.d_kda_state, rt.d_kda_o,
                                                cur_T, Ling33Runtime::H_LOC, Ling33Runtime::KDA_LB,
                                                do_commit, st);
                }

                // FusedRMSNormGated(128, sigmoid)
                launch_ling33_rmsnorm_gated_sigmoid(rt.d_kda_o, rt.d_g, (const float *) lw.kda_o_norm.ptr,
                                                    rt.d_kda_o, cur_T, Ling33Runtime::H_LOC,
                                                    Ling33Runtime::HEAD_DIM, Ling33Runtime::RMS_EPS, st);
                mark(p_kda_core, t_p);

                // o_proj + Dual-USB4 AllReduce (with DBO overlap on prefill!)
                if (use_dbo) {
                    launch_linear(rs.kctx, lw.kda_o, rt.d_kda_o, rt.d_sub, dbo_T0, nullptr, st, false, false, false);
                    const bool ar0_ok = comm_.all_reduce_sum_begin(rt.d_sub, (size_t) dbo_T0 * Ling33Runtime::H, ar_dt, st);
                    launch_linear(rs.kctx, lw.kda_o, rt.d_kda_o + (int64_t) dbo_T0 * Ling33Runtime::H,
                                  rt.d_sub + (int64_t) dbo_T0 * Ling33Runtime::H, dbo_T1, nullptr, st, false, false, false);
                    if (ar0_ok) (void) comm_.all_reduce_sum_finish(rt.d_sub, (size_t) dbo_T0 * Ling33Runtime::H, ar_dt, st);
                    else (void) comm_.all_reduce_sum({ rt.d_sub }, (size_t) dbo_T0 * Ling33Runtime::H, ar_dt, { st });
                    (void) comm_.all_reduce_sum({ rt.d_sub + (int64_t) dbo_T0 * Ling33Runtime::H },
                                                (size_t) dbo_T1 * Ling33Runtime::H, ar_dt, { st });
                } else {
                    launch_linear(rs.kctx, lw.kda_o, rt.d_kda_o, rt.d_sub, cur_T, nullptr, st, false, false, false);
                    if (is_usb4) {
                        (void) comm_.all_reduce_sum({ rt.d_sub }, (size_t) cur_T * Ling33Runtime::H, ar_dt, { st });
                    }
                }
                mark(p_kda_oar, t_p);
            } else {
                // =========================================================
                // B. CSA Sparse Absorbed MLA (9 layers: 7,15,23,...,71)
                // =========================================================
                const bool share_q8 = linear_uses_q8(rs.kctx, lw.csa_q_a, cur_T);
                launch_linear(rs.kctx, lw.csa_q_a,    rt.d_norm, rt.d_q_lora,   cur_T, nullptr, st, false, false, false);
                launch_linear(rs.kctx, lw.csa_kv_a,   rt.d_norm, rt.d_kv,       cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.idx_wk,     rt.d_norm, rt.d_idx_wk,   cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.idx_wk_gate,rt.d_norm, rt.d_idx_gate, cur_T, nullptr, st, false, share_q8, false);
                launch_linear(rs.kctx, lw.csa_g_proj, rt.d_norm, rt.d_g_log,    cur_T, nullptr, st, false, false, false);

                // q_a_layernorm -> q_b_proj -> trailing interleaved RoPE -> absorb w_kc
                launch_ds41_rmsnorm(rt.d_q_lora, (const float *) lw.csa_q_a_norm.ptr, rt.d_q_lora,
                                    cur_T, Ling33Runtime::Q_LORA, Ling33Runtime::RMS_EPS, st);
                launch_linear(rs.kctx, lw.csa_q_b, rt.d_q_lora, rt.d_q_raw, cur_T, nullptr, st, false, false, false);
                launch_ds41_rope_interleaved(rt.d_q_raw, rt.d_cos, rt.d_sin, cur_T,
                                             Ling33Runtime::H_LOC, 192, Ling33Runtime::ROPE_DIM, cur_pos, 1, false, st);
                launch_ling33_mla_absorb_q(rt.d_q_raw, (const uint16_t *) lw.csa_w_kc.ptr, rt.d_q_abs,
                                           cur_T, Ling33Runtime::H_LOC, st);

                // kv_a_layernorm on [:512] + interleaved RoPE on [512:] (fused 576-stride kernel!)
                launch_ling33_mla_kv_norm_rope(rt.d_kv, (const float *) lw.csa_kv_a_norm.ptr,
                                               rt.d_cos, rt.d_sin, cur_T, cur_pos, Ling33Runtime::RMS_EPS, st);

                // CSA ratio-4 weighted pooling -> idx_k_cache
                launch_ling33_csa_pool4(rt.d_idx_wk, rt.d_idx_gate,
                                        (const float *) lw.idx_wk_gate_ape.ptr,
                                        (const float *) lw.idx_k_norm_w.ptr,
                                        (const float *) lw.idx_k_norm_b.ptr,
                                        rt.d_cos, rt.d_sin,
                                        lw.d_csa_part_wk, lw.d_csa_part_gt,
                                        lw.d_idx_k_f16, cur_T, cur_pos, Ling33Runtime::RMS_EPS,
                                        do_commit, st);

                // Save CSA verify state if in verify mode
                if (!do_commit && cur_T <= Ling33Runtime::MAX_SPEC) {
                    (void) hipMemcpyAsync(lw.d_spec_csa_kv, rt.d_kv,       (size_t) cur_T * 576u * sizeof(float), hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_idx_wk, rt.d_idx_wk,   (size_t) cur_T * 128u * sizeof(float), hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(lw.d_spec_idx_gt, rt.d_idx_gate, (size_t) cur_T * 128u * sizeof(float), hipMemcpyDeviceToDevice, st);
                }

                // Determine whether sparse indexing is active (total >= (512 + 1) * 4 = 2052!)
                const int total_seq = cur_pos + cur_T;
                const int comp_len  = total_seq / 4;
                const bool use_sparse = (total_seq >= (Ling33Runtime::IDX_TOPK_B + 1) * 4) && (comp_len > Ling33Runtime::IDX_TOPK_B);

                if (use_sparse) {
                    launch_linear(rs.kctx, lw.idx_wq_b, rt.d_q_lora, rt.d_idx_q, cur_T, nullptr, st, false, false, false);
                    launch_ling33_rope_leading_interleaved(rt.d_idx_q, rt.d_cos, rt.d_sin, cur_T,
                                                           Ling33Runtime::IDX_HEADS, Ling33Runtime::IDX_DIM,
                                                           Ling33Runtime::ROPE_DIM, cur_pos, st);
                    launch_linear(rs.kctx, lw.idx_weights_proj, rt.d_norm, rt.d_idx_w, cur_T, nullptr, st, false, false, false);

                    // Compute scores + Radix-Select Top-512 blocks in 64-token chunks (keeps d_idx_scores tiny!)
                    for (int t0 = 0; t0 < cur_T; t0 += 64) {
                        const int tc = std::min(64, cur_T - t0);
                        launch_ds41_indexer_scores(rt.d_idx_q + (int64_t) t0 * Ling33Runtime::IDX_HEADS * 128,
                                                   lw.d_idx_k_f16,
                                                   rt.d_idx_w + (int64_t) t0 * Ling33Runtime::IDX_HEADS,
                                                   rt.d_idx_scores, tc, comp_len,
                                                   Ling33Runtime::IDX_HEADS, Ling33Runtime::IDX_HEADS,
                                                   Ling33Runtime::IDX_DIM, st, nullptr, cur_pos + t0, 4, 1);
                        launch_ds41_indexer_topk(rt.d_idx_scores, nullptr,
                                                 rt.d_topk_blk + (int64_t) t0 * Ling33Runtime::IDX_TOPK_B,
                                                 tc, comp_len, cur_pos + t0, 4, Ling33Runtime::IDX_TOPK_B, st, 1);
                    }
                }
                mark(p_csa_proj, t_p);

                // Absorbed MLA Attention (K=576, V=512; dense when total < 2052, sparse top-512 blocks + tail when >= 2052)
                launch_ling33_mla_attn(rt.d_q_abs, rt.d_kv, lw.d_csa_kv_f16,
                                       use_sparse ? rt.d_topk_blk : nullptr,
                                       rt.d_ctx, cur_T, Ling33Runtime::H_LOC, cur_pos,
                                       use_sparse ? Ling33Runtime::IDX_TOPK_B : 0,
                                       mla_scale, false, 0, 0,
                                       rt.d_splitkv, rt.splitkv_bytes, st);

                // Commit KV cache (when not in spec verify)
                if (do_commit) {
                    launch_ds41_f32_to_f16_store(rt.d_kv, lw.d_csa_kv_f16, cur_T, 576, cur_pos, st);
                }
                mark(p_csa_attn, t_p);

                // Unabsorb ctx @ w_vc * sigmoid(g_proj) -> dense + Dual-USB4 AllReduce
                launch_ling33_mla_unabsorb_v_gated(rt.d_ctx, (const uint16_t *) lw.csa_w_vc.ptr,
                                                   rt.d_g_log, rt.d_attn_o, cur_T, Ling33Runtime::H_LOC, st);
                launch_linear(rs.kctx, lw.csa_dense, rt.d_attn_o, rt.d_sub, cur_T, nullptr, st, false, false, false);
                if (is_usb4) {
                    (void) comm_.all_reduce_sum({ rt.d_sub }, (size_t) cur_T * Ling33Runtime::H, ar_dt, { st });
                }
                mark(p_csa_oar, t_p);
            }

            // Attention Residual + Post-Attention RMSNorm
            launch_ling33_add_inplace(rt.d_h, rt.d_sub, (int64_t) cur_T * Ling33Runtime::H, st);
            launch_ds41_rmsnorm(rt.d_h, (const float *) lw.post_attention_layernorm.ptr, rt.d_norm,
                                cur_T, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);

            // =========================================================
            // C. Feed-Forward: Dense MLP (L0..3) or 512E MXFP4 MoE (L4..71)
            // =========================================================
            if (!lw.is_moe) {
                const bool share_q8 = linear_uses_q8(rs.kctx, lw.mlp_gate, cur_T);
                launch_linear(rs.kctx, lw.mlp_gate, rt.d_norm, rt.d_mlp_g, cur_T, nullptr, st, false, false, false);
                launch_linear(rs.kctx, lw.mlp_up,   rt.d_norm, rt.d_mlp_u, cur_T, nullptr, st, false, share_q8, false);
                launch_ling33_swiglu_step(rt.d_mlp_g, rt.d_mlp_u, rt.d_mlp_g,
                                          (int64_t) cur_T * Ling33Runtime::DENSE_LOC, 0.0f, st);
                launch_linear(rs.kctx, lw.mlp_down, rt.d_mlp_g, rt.d_sub, cur_T, nullptr, st, false, false, false);
                if (is_usb4) {
                    (void) comm_.all_reduce_sum({ rt.d_sub }, (size_t) cur_T * Ling33Runtime::H, ar_dt, { st });
                }
                mark(p_dense, t_p);
            } else {
                // 1) Exact FP32 Router (k_gemm_f32_tn_k4 for T<=128, rocblas_sgemm for T>128) + Grouped-TopK Sigmoid
                launch_linear(rs.kctx, lw.gate_weight, rt.d_norm, rt.d_r_logits, cur_T, nullptr, st, false, false, false);
                launch_ling33_router_grouped_sigmoid(rt.d_r_logits, (const float *) lw.gate_bias.ptr,
                                                     rt.d_topk_ids, rt.d_topk_wts,
                                                     cur_T, Ling33Runtime::N_EXPERTS, Ling33Runtime::TOP_K,
                                                     Ling33Runtime::N_GROUP, Ling33Runtime::TOPK_GROUP,
                                                     Ling33Runtime::ROUTE_SC, st);
                mark(p_moe_rtr, t_p);

                // 2) Shared Expert (Q8_0 Tile16-Swiz, swiglu_limit=10 on L64..71) -> writes rt.d_sub
                const bool sh_q8 = linear_uses_q8(rs.kctx, lw.shexp_gate, cur_T);
                launch_linear(rs.kctx, lw.shexp_gate, rt.d_norm, rt.d_mlp_g, cur_T, nullptr, st, false, false, false);
                launch_linear(rs.kctx, lw.shexp_up,   rt.d_norm, rt.d_mlp_u, cur_T, nullptr, st, false, sh_q8, false);
                launch_ling33_swiglu_step(rt.d_mlp_g, rt.d_mlp_u, rt.d_mlp_g,
                                          (int64_t) cur_T * Ling33Runtime::MOE_LOC, lw.swiglu_limit, st);

                // 2) Shared Expert -> writes rt.d_sub, then Strix MXFP4 / Q4_16_UNIQ Routed MoE accumulates directly into rt.d_sub!
                launch_linear(rs.kctx, lw.shexp_down, rt.d_mlp_g, rt.d_sub, cur_T, nullptr, st, false, false, false);
                mark(p_moe_sh, t_p);
                if (lw.exps_gate.type == TensorType::Q4_16_UNIQ) {
                    (void) launch_strix_uniq4_16_moe_grouped(rs.kctx, lw.exps_gate, lw.exps_up, lw.exps_down,
                                                             rt.d_norm, rt.d_sub, rt.d_topk_ids, rt.d_topk_wts,
                                                             rt.d_moe_scr, rt.moe_scr_bytes,
                                                             cur_T, Ling33Runtime::TOP_K, lw.swiglu_limit, st);
                } else {
                    (void) launch_strix_mxfp4_moe_grouped(rs.kctx, lw.exps_gate, lw.exps_up, lw.exps_down,
                                                          rt.d_norm, rt.d_sub, rt.d_topk_ids, rt.d_topk_wts,
                                                          rt.d_moe_scr, rt.moe_scr_bytes,
                                                          cur_T, Ling33Runtime::TOP_K, lw.swiglu_limit, st);
                }
                mark(p_moe_exp, t_p);
                if (is_usb4) {
                    (void) comm_.all_reduce_sum({ rt.d_sub }, (size_t) cur_T * Ling33Runtime::H, ar_dt, { st });
                }
                mark(p_moe_ar, t_p);
            }

            // MLP Residual
            launch_ling33_add_inplace(rt.d_h, rt.d_sub, (int64_t) cur_T * Ling33Runtime::H, st);

            // Capture post-residual outputs of the last 3 CSA layers [55, 63, 71] for DSpark on Rank 0!
            if (rt.dspark.enabled && (l == 55 || l == 63 || l == 71)) {
                const int slot = (l == 55) ? 0 : (l == 63 ? 1 : 2);
                const size_t nb = (size_t) cur_T * Ling33Runtime::H * sizeof(float);
                if (do_commit) {
                    (void) hipMemcpyAsync(rt.dspark.d_tap[slot], rt.d_h, nb, hipMemcpyDeviceToDevice, st);
                } else if (cur_T <= Ling33Runtime::MAX_SPEC) {
                    (void) hipMemcpyAsync(rt.dspark.d_spec_tap[slot], rt.d_h, nb, hipMemcpyDeviceToDevice, st);
                }
            }
        } // end 72 layers

        if (prof_this) {
            static int ver_prints = 0;
            if (cur_T >= 64 || ver_prints++ < 5) {
                const double tot = p_kda_proj + p_kda_conv + p_kda_core + p_kda_oar +
                                   p_csa_proj + p_csa_attn + p_csa_oar +
                                   p_dense + p_moe_rtr + p_moe_sh + p_moe_exp + p_moe_ar;
                std::fprintf(stderr,
                             "  [LING33_PROF T=%d pos=%d tot=%.1fms (%.0f tok/s)] "
                             "kda(proj=%.0f conv=%.0f core=%.0f oar=%.0f) "
                             "csa(proj=%.0f attn=%.0f oar=%.0f) "
                             "dense=%.0f moe(rtr=%.0f sh=%.0f exp=%.0f ar=%.0f)\n",
                             cur_T, cur_pos, tot, (tot > 0 ? 1000.0 * cur_T / tot : 0.0),
                             p_kda_proj, p_kda_conv, p_kda_core, p_kda_oar,
                             p_csa_proj, p_csa_attn, p_csa_oar,
                             p_dense, p_moe_rtr, p_moe_sh, p_moe_exp, p_moe_ar);
            }
        }

        // Inject committed chunk hidden states into DSpark SWA ring (skip chunks earlier than n_tokens - 2048!)
        if (do_commit && rt.dspark.enabled) {
            const int tail_needed_from = std::max(0, n_tokens - rt.dspark.swa_window);
            if (done + cur_T > tail_needed_from) {
                ling33_dspark_inject(cur_pos, cur_T, /*from_spec_tap=*/false);
            }
        }

        // Compute logits on Rank 0 for the final chunk (either all rows or just last token!)
        if (is_last_chunk && rt.tp_rank == 0) {
            const int n_log = compute_all_logits ? cur_T : 1;
            const int row0  = compute_all_logits ? 0 : (cur_T - 1);
            launch_ds41_rmsnorm(rt.d_h + (int64_t) row0 * Ling33Runtime::H,
                                (const float *) rt.final_norm.ptr,
                                rt.d_norm, n_log, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);
            launch_linear(rs.kctx, rt.lm_head, rt.d_norm, rs.d_logits, n_log, nullptr, st, false, false, false);
            if (!skip_argmax_sync) {
                launch_argmax_f32(rs.d_logits, rs.d_argmax_id, rs.d_argmax_val, n_log, Ling33Runtime::VOCAB, st);
                out_argmax.resize((size_t) n_log);
                (void) hipMemcpyAsync(out_argmax.data(), rs.d_argmax_id, (size_t) n_log * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);
            } else {
                out_argmax.assign((size_t) n_log, 0);
            }
        } else if (is_last_chunk) {
            // Rank 1: ensure stream finishes cleanly
            (void) hipStreamSynchronize(st);
            out_argmax.assign(compute_all_logits ? (size_t) cur_T : 1u, 0);
        }

        done += cur_T;
    }

    // Track exact live KV token prefix for 0-ms multi-turn continuation & prefix cache hits!
    if (do_commit && pos >= 0 && n_tokens > 0) {
        if (pos > (int) live_kv_tokens_.size()) {
            live_kv_tokens_.clear();
        } else {
            live_kv_tokens_.resize((size_t) (pos + n_tokens));
            for (int t = 0; t < n_tokens; ++t) {
                live_kv_tokens_[(size_t) (pos + t)] = token_ids[t];
            }
        }
    }
    return true;
}

// =============================================================================
// 4. O(1) Speculative Verify Commit (Zero Rollback, Zero Re-Forward!)
// =============================================================================

bool InferenceEngine::ling33_commit_verify(int pos_start, int n_accepted_total) {
    if (!ling33_) return false;
    auto & rt = *ling33_;
    rt.in_verify_mode = false;

    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd  = (uint32_t) DistCmdType::DS41_COMMIT_VERIFY;
        hdr.arg0 = (int32_t) pos_start;
        hdr.arg1 = (int32_t) n_accepted_total;
        if (!comm_.ctrl().send_cmd(hdr)) return false;
    }

    if (n_accepted_total <= 0) return true;
    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);

    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        auto & lw = rt.layers[(size_t) l];
        if (!lw.is_csa) {
            // Advance conv states + KDA recurrent state by EXACTLY n_accepted_total tokens!
            launch_ling33_kda_conv1d_commit(lw.d_spec_q_pre, lw.d_conv_q_state, n_accepted_total, Ling33Runtime::H, st);
            launch_ling33_kda_conv1d_commit(lw.d_spec_k_pre, lw.d_conv_k_state, n_accepted_total, Ling33Runtime::H, st);
            launch_ling33_kda_conv1d_commit(lw.d_spec_v_pre, lw.d_conv_v_state, n_accepted_total, Ling33Runtime::H, st);
            launch_ling33_kda_recurrent(lw.d_spec_q_c, lw.d_spec_k_c, lw.d_spec_v_c,
                                        lw.d_spec_f, lw.d_spec_b,
                                        (const float *) lw.kda_A_log.ptr,
                                        (const float *) lw.kda_dt_bias.ptr,
                                        lw.d_kda_state, nullptr,
                                        n_accepted_total, Ling33Runtime::H_LOC,
                                        Ling33Runtime::KDA_LB, /*commit_state=*/true, st);
        } else {
            // Commit accepted KV rows + ratio-4 indexer pooling state
            launch_ds41_f32_to_f16_store(lw.d_spec_csa_kv, lw.d_csa_kv_f16, n_accepted_total, 576, pos_start, st);
            launch_ling33_csa_pool4_commit(lw.d_spec_idx_wk, lw.d_spec_idx_gt,
                                           (const float *) lw.idx_wk_gate_ape.ptr,
                                           (const float *) lw.idx_k_norm_w.ptr,
                                           (const float *) lw.idx_k_norm_b.ptr,
                                           rt.d_cos, rt.d_sin,
                                           lw.d_csa_part_wk, lw.d_csa_part_gt,
                                           lw.d_idx_k_f16, n_accepted_total, pos_start,
                                           Ling33Runtime::RMS_EPS, st);
        }
    }

    if (rt.dspark.enabled) {
        ling33_dspark_inject(pos_start, n_accepted_total, /*from_spec_tap=*/true);
    }
    if (pos_start >= 0 && n_accepted_total > 0 && n_accepted_total <= (int) rt.verify_tokens.size()) {
        if (pos_start > (int) live_kv_tokens_.size()) {
            live_kv_tokens_.clear();
        } else {
            live_kv_tokens_.resize((size_t) (pos_start + n_accepted_total));
            for (int t = 0; t < n_accepted_total; ++t) {
                live_kv_tokens_[(size_t) (pos_start + t)] = rt.verify_tokens[(size_t) t];
            }
        }
    }
    return true;
}

// =============================================================================
// 5. DSpark 3-Layer MLA + 128E MoE Drafter (Rank 0 Only, HIP-Graphed!)
// =============================================================================

bool InferenceEngine::ling33_dspark_run_layers(int32_t anchor_tok, int pos_anchor) {
    if (!ling33_ || !ling33_->dspark.enabled) return false;
    auto & rt = *ling33_;
    auto & ds = rt.dspark;
    if (ds.ring_end_pos < 0 || pos_anchor <= 0) return false;

    RankState & rs = ranks_[0];
    hipStream_t st = mem_.compute_stream(0);
    (void) hipSetDevice(rt.device_id);

    const int B = ds.block_size; // 5
    const float mla_scale = 1.0f / std::sqrt(192.0f);

    ds.h_blk_ids[0] = anchor_tok;
    for (int i = 1; i < B; ++i) ds.h_blk_ids[i] = ds.mask_tok_id;
    ds.h_blk_ids[5] = pos_anchor;
    ds.h_blk_ids[6] = ds.ring_end_pos;
    (void) hipMemcpyAsync(ds.d_blk_ids, ds.h_blk_ids, 7u * sizeof(int32_t), hipMemcpyHostToDevice, st);

    auto emit_body = [&](bool use_dev_pos) {
        const int32_t * d_pos = use_dev_pos ? ds.d_dyn_pos : nullptr;
        launch_ling33_embed_bf16((const uint16_t *) rt.word_embeddings.ptr, ds.d_blk_ids, ds.d_h,
                                 B, Ling33Runtime::H, st);

        for (int d = 0; d < 3; ++d) {
            auto & dl = ds.layers[d];
            launch_ds41_rmsnorm(ds.d_h, (const float *) dl.input_layernorm.ptr, ds.d_norm,
                                B, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);

            const bool sh_q8 = linear_uses_q8(rs.kctx, dl.q_a_proj, B);
            launch_linear(rs.kctx, dl.q_a_proj,  ds.d_norm, ds.d_q_lora, B, nullptr, st, false, false, false);
            launch_linear(rs.kctx, dl.kv_a_proj, ds.d_norm, ds.d_kv,     B, nullptr, st, false, sh_q8, false);
            launch_linear(rs.kctx, dl.g_proj,    ds.d_norm, ds.d_g_log,  B, nullptr, st, false, false, false);

            launch_ds41_rmsnorm(ds.d_q_lora, (const float *) dl.q_a_norm.ptr, ds.d_q_lora,
                                B, Ling33Runtime::Q_LORA, Ling33Runtime::RMS_EPS, st);
            launch_linear(rs.kctx, dl.q_b_proj, ds.d_q_lora, ds.d_q_raw, B, nullptr, st, false, false, false);
            launch_ds41_rope_interleaved(ds.d_q_raw, rt.d_cos, rt.d_sin, B, 64, 192,
                                         Ling33Runtime::ROPE_DIM, pos_anchor, 1, false, st, d_pos);
            launch_ling33_mla_absorb_q(ds.d_q_raw, (const uint16_t *) dl.w_kc.ptr, ds.d_q_abs, B, 64, st);

            launch_ling33_mla_kv_norm_rope(ds.d_kv, (const float *) dl.kv_a_norm.ptr,
                                           rt.d_cos, rt.d_sin, B, pos_anchor, Ling33Runtime::RMS_EPS, st, d_pos);

            // Bidirectional draft MLA attention over SWA ring [..ring_end_pos] + all B=5 draft tokens!
            launch_ling33_mla_attn(ds.d_q_abs, ds.d_kv, dl.d_swa_ring_f16, nullptr, ds.d_ctx,
                                   B, 64, pos_anchor, 0, mla_scale,
                                   /*is_dspark_draft=*/true, ds.swa_window, ds.ring_end_pos,
                                   rt.d_splitkv, rt.splitkv_bytes, st, d_pos);

            launch_ling33_mla_unabsorb_v_gated(ds.d_ctx, (const uint16_t *) dl.w_vc.ptr,
                                               ds.d_g_log, ds.d_attn_o, B, 64, st);
            launch_linear(rs.kctx, dl.dense, ds.d_attn_o, ds.d_sub, B, nullptr, st, false, false, false);
            launch_ling33_add_inplace(ds.d_h, ds.d_sub, (int64_t) B * Ling33Runtime::H, st);

            // MoE: 128E top-4 grouped sigmoid + bias (NO shared expert!)
            launch_ds41_rmsnorm(ds.d_h, (const float *) dl.post_attention_layernorm.ptr, ds.d_norm,
                                B, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);
            launch_linear(rs.kctx, dl.gate_weight, ds.d_norm, ds.d_r_logits, B, nullptr, st, false, false, false);
            launch_ling33_router_grouped_sigmoid(ds.d_r_logits, (const float *) dl.gate_bias.ptr,
                                                 ds.d_topk_ids, ds.d_topk_wts,
                                                 B, 128, 4, Ling33Runtime::N_GROUP, Ling33Runtime::TOPK_GROUP,
                                                 Ling33Runtime::ROUTE_SC, st);
            (void) hipMemsetAsync(ds.d_sub, 0, (size_t) B * Ling33Runtime::H * sizeof(float), st);
            if (dl.exps_gate.type == TensorType::Q4_16_UNIQ) {
                (void) launch_strix_uniq4_16_moe_grouped(rs.kctx, dl.exps_gate, dl.exps_up, dl.exps_down,
                                                         ds.d_norm, ds.d_sub, ds.d_topk_ids, ds.d_topk_wts,
                                                         rt.d_moe_scr, rt.moe_scr_bytes,
                                                         B, 4, 0.0f, st);
            } else {
                (void) launch_strix_mxfp4_moe_grouped(rs.kctx, dl.exps_gate, dl.exps_up, dl.exps_down,
                                                      ds.d_norm, ds.d_sub, ds.d_topk_ids, ds.d_topk_wts,
                                                      rt.d_moe_scr, rt.moe_scr_bytes,
                                                      B, 4, 0.0f, st);
            }
            launch_ling33_add_inplace(ds.d_h, ds.d_sub, (int64_t) B * Ling33Runtime::H, st);
        }

        // Final norm + shared target Q8_0 lm_head -> base_logits [B, 157184]
        launch_ds41_rmsnorm(ds.d_h, (const float *) ds.final_norm.ptr, ds.d_norm,
                            B, Ling33Runtime::H, Ling33Runtime::RMS_EPS, st);
        launch_linear(rs.kctx, rt.lm_head, ds.d_norm, ds.d_logits, B, nullptr, st, false, false, false);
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
        std::fprintf(stderr, "rocmfpx[ling33]: DSpark 3L HIP Graph capture %s\n",
                     ds.graph_exec ? "OK" : "FALLBACK (eager)");
    }
    if (ds.graph_exec) {
        (void) hipGraphLaunch(ds.graph_exec, st);
    } else {
        emit_body(/*use_dev_pos=*/false);
    }
    return true;
}

bool InferenceEngine::ling33_dspark_draft(int32_t anchor_tok, int pos_anchor,
                                          std::vector<int32_t> & out_tokens,
                                          std::vector<float> & out_probs) {
    out_tokens.clear();
    out_probs.clear();
    if (!ling33_ || !ling33_->dspark.enabled) return false;
    auto & rt = *ling33_;
    auto & ds = rt.dspark;

    const double td0 = l33_now_ms();
    if (!ling33_dspark_run_layers(anchor_tok, pos_anchor)) return false;

    const int B = ds.block_size;
    hipStream_t st = mem_.compute_stream(0);

    // Zero-sync chained GPU Markov + Confidence (1 single D2H sync for all B=5 steps!)
    ds.h_draft_ids[0] = anchor_tok;
    (void) hipMemcpyAsync(ds.d_am_id, ds.h_draft_ids, sizeof(int32_t), hipMemcpyHostToDevice, st);
    for (int i = 0; i < B; ++i) {
        float * lrow = ds.d_logits + (int64_t) i * Ling33Runtime::VOCAB;
        launch_ling33_dspark_markov_bias_and_conf_ptr((const uint16_t *) ds.markov_w1.ptr,
                                                      (const uint16_t *) ds.markov_w2.ptr,
                                                      (const float *) ds.conf_weight.ptr,
                                                      (const float *) ds.conf_bias.ptr,
                                                      ds.d_norm + (int64_t) i * Ling33Runtime::H,
                                                      ds.d_am_id + i, lrow, ds.d_conf_scalar + i,
                                                      Ling33Runtime::VOCAB, Ling33Runtime::H, ds.markov_rank, st);
        launch_argmax_f32(lrow, ds.d_am_id + i + 1, ds.d_am_val, 1, Ling33Runtime::VOCAB, st);
    }
    (void) hipMemcpyAsync(ds.h_draft_ids,   ds.d_am_id + 1,   (size_t) B * sizeof(int32_t), hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(ds.h_draft_confs, ds.d_conf_scalar, (size_t) B * sizeof(float),   hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);

    float cum_conf = 1.0f;
    for (int i = 0; i < B; ++i) {
        const float p_conf = 1.0f / (1.0f + std::exp(-ds.h_draft_confs[i]));
        cum_conf *= p_conf;
        if (i >= 1 && ds.conf_threshold > 0.0f && cum_conf < ds.conf_threshold) break;
        out_tokens.push_back(ds.h_draft_ids[i]);
        out_probs.push_back(p_conf);
    }
    rt.prof_dspark_ms += (l33_now_ms() - td0);
    return !out_tokens.empty();
}

bool InferenceEngine::ling33_dspark_draft_stochastic(int32_t anchor_tok, int pos_anchor,
                                                     const SamplingParams & sp,
                                                     std::mt19937_64 & rng,
                                                     std::vector<int32_t> & out_tokens,
                                                     std::vector<std::vector<SampleCand>> & out_dists) {
    out_tokens.clear();
    out_dists.clear();
    if (!ling33_ || !ling33_->dspark.enabled) return false;
    auto & rt = *ling33_;
    auto & ds = rt.dspark;
    RankState & rs = ranks_[0];
    if (!rs.d_sample_topk_ids || !rs.h_sample_topk_ids) return false;

    const double td0 = l33_now_ms();
    if (!ling33_dspark_run_layers(anchor_tok, pos_anchor)) return false;

    const int B = ds.block_size;
    hipStream_t st = mem_.compute_stream(0);
    const float eff_temp = std::max(1e-6f, sp.temperature);
    const int top_k_fetch = (sp.top_k > 0) ? std::min(32, sp.top_k) : 32;
    const double top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? (double) sp.top_p : 1.0;

    float cum_conf = 1.0f;
    int32_t prev_tok = anchor_tok;
    out_tokens.reserve((size_t) B);
    out_dists.reserve((size_t) B);

    for (int i = 0; i < B; ++i) {
        ds.h_draft_ids[0] = prev_tok;
        (void) hipMemcpyAsync(ds.d_am_id, ds.h_draft_ids, sizeof(int32_t), hipMemcpyHostToDevice, st);
        float * lrow = ds.d_logits + (int64_t) i * Ling33Runtime::VOCAB;
        launch_ling33_dspark_markov_bias_and_conf_ptr((const uint16_t *) ds.markov_w1.ptr,
                                                      (const uint16_t *) ds.markov_w2.ptr,
                                                      (const float *) ds.conf_weight.ptr,
                                                      (const float *) ds.conf_bias.ptr,
                                                      ds.d_norm + (int64_t) i * Ling33Runtime::H,
                                                      ds.d_am_id, lrow, ds.d_conf_scalar + i,
                                                      Ling33Runtime::VOCAB, Ling33Runtime::H, ds.markov_rank, st);
        launch_topk_f32(lrow, rs.d_sample_topk_ids, rs.d_sample_topk_vals,
                        1, Ling33Runtime::VOCAB, top_k_fetch, st, &rs.kctx);
        (void) hipMemcpyAsync(rs.h_sample_topk_ids,  rs.d_sample_topk_ids,  (size_t) top_k_fetch * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(rs.h_sample_topk_vals, rs.d_sample_topk_vals, (size_t) top_k_fetch * sizeof(float),   hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ds.h_draft_confs + i,  ds.d_conf_scalar + i,  sizeof(float),                         hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        const float p_conf = 1.0f / (1.0f + std::exp(-ds.h_draft_confs[i]));
        cum_conf *= p_conf;
        if (i >= 1 && ds.conf_threshold > 0.0f && cum_conf < ds.conf_threshold) break;

        std::vector<SampleCand> q;
        q.reserve((size_t) top_k_fetch);
        for (int k = 0; k < top_k_fetch; ++k) {
            const int32_t id = rs.h_sample_topk_ids[k];
            if (id >= 0 && id < Ling33Runtime::VOCAB) q.push_back({ id, rs.h_sample_topk_vals[k], 0.0 });
        }
        if (q.empty()) break;
        std::sort(q.begin(), q.end(), [](const SampleCand & a, const SampleCand & b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
        });

        const float max_l = q[0].logit;
        const float inv_t = 1.0f / eff_temp;
        double sum_p = 0.0;
        for (auto & c : q) {
            c.prob = std::exp((double) ((c.logit - max_l) * inv_t));
            sum_p += c.prob;
        }
        if (sum_p <= 0.0) break;
        for (auto & c : q) c.prob /= sum_p;
        if (top_p < 1.0 && q.size() > 1) {
            double cum = 0.0;
            size_t cut = q.size();
            for (size_t k = 0; k < q.size(); ++k) {
                cum += q[k].prob;
                if (cum >= top_p) { cut = k + 1; break; }
            }
            q.resize(cut);
            double ns = 0.0;
            for (auto & c : q) ns += c.prob;
            for (auto & c : q) c.prob /= ns;
        }

        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double u = uni(rng);
        double acc = 0.0;
        int32_t picked = q[0].id;
        for (const auto & c : q) {
            acc += c.prob;
            if (u <= acc) { picked = c.id; break; }
        }
        out_tokens.push_back(picked);
        out_dists.push_back(std::move(q));
        prev_tok = picked;
    }

    rt.prof_dspark_ms += (l33_now_ms() - td0);
    return !out_tokens.empty();
}

// =============================================================================
// 6. Prefix Cache Save / Restore (63 KDA FP32 states + 9 CSA KV + DSpark Ring)
// =============================================================================

void InferenceEngine::save_ling33_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv) {
    if (!ling33_ || slot < 0 || slot >= 6) return;
    auto & rt = *ling33_;
    auto & ck = rt.ckpts[slot];
    const int slen = (int) prefix_tokens.size();
    ck = Ling33PrefixCkpt{};
    ck.valid       = true;
    ck.seq_len     = slen;
    ck.has_mrope   = rt.mrope_active;
    ck.mrope_delta = rt.mrope_delta;
    if (rt.mrope_active && (size_t) slen * 32u <= rt.h_mrope_cos.size()) {
        ck.mrope_cos.assign(rt.h_mrope_cos.begin(), rt.h_mrope_cos.begin() + (size_t) slen * 32u);
        ck.mrope_sin.assign(rt.h_mrope_sin.begin(), rt.h_mrope_sin.begin() + (size_t) slen * 32u);
    }

    if (slen <= 0) return;

    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);
    const size_t kda_elems  = (size_t) Ling33Runtime::H_LOC * 128u * 128u;
    const size_t conv_elems = (size_t) Ling33Runtime::H * 3u;
    const int n_blks = slen / 4;

    // ALWAYS save 63 KDA recurrent + conv states, 9 CSA partial pool-4 states, and DSpark SWA ring!
    // (Even when save_kv=false or need_kv_restore=false, recurrent states MUST rewind to exact slen!)
    ck.kda_states.reserve(63);
    ck.conv_states.reserve(63);
    ck.csa_part.reserve(9);
    if (save_kv) {
        ck.csa_kv.reserve(9);
        ck.idx_k.reserve(9);
    }

    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        auto & lw = rt.layers[(size_t) l];
        if (!lw.is_csa) {
            std::vector<float> ks(kda_elems);
            std::vector<float> cs(conv_elems * 3u);
            (void) hipMemcpyAsync(ks.data(), lw.d_kda_state, kda_elems * sizeof(float), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(cs.data() + 0 * conv_elems, lw.d_conv_q_state, conv_elems * sizeof(float), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(cs.data() + 1 * conv_elems, lw.d_conv_k_state, conv_elems * sizeof(float), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(cs.data() + 2 * conv_elems, lw.d_conv_v_state, conv_elems * sizeof(float), hipMemcpyDeviceToHost, st);
            ck.kda_states.push_back(std::move(ks));
            ck.conv_states.push_back(std::move(cs));
        } else {
            std::vector<float> pt(2u * 3u * 128u);
            (void) hipMemcpyAsync(pt.data(),             lw.d_csa_part_wk, 3u * 128u * sizeof(float), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(pt.data() + 3u * 128u, lw.d_csa_part_gt, 3u * 128u * sizeof(float), hipMemcpyDeviceToHost, st);
            ck.csa_part.push_back(std::move(pt));
            if (save_kv) {
                std::vector<uint16_t> kv((size_t) slen * 576u);
                std::vector<uint16_t> ik((size_t) n_blks * 128u);
                (void) hipMemcpyAsync(kv.data(), lw.d_csa_kv_f16, kv.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st);
                if (n_blks > 0) {
                    (void) hipMemcpyAsync(ik.data(), lw.d_idx_k_f16, ik.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, st);
                }
                ck.csa_kv.push_back(std::move(kv));
                ck.idx_k.push_back(std::move(ik));
            }
        }
    }

    if (rt.dspark.enabled) {
        ck.dspark_ring_end_pos = rt.dspark.ring_end_pos;
        ck.dspark_ring.resize(3);
        const size_t r_elems = (size_t) rt.dspark.swa_window * 576u;
        for (int d = 0; d < 3; ++d) {
            ck.dspark_ring[(size_t) d].resize(r_elems);
            (void) hipMemcpyAsync(ck.dspark_ring[(size_t) d].data(), rt.dspark.layers[d].d_swa_ring_f16,
                                  r_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st);
        }
    }
    (void) hipStreamSynchronize(st);
}

bool InferenceEngine::restore_ling33_prefix_checkpoint(int slot, bool need_kv_restore) {
    if (!ling33_ || slot < 0 || slot >= 6) return false;
    auto & rt = *ling33_;
    const auto & ck = rt.ckpts[slot];
    if (!ck.valid || ck.kda_states.size() != 63 || ck.csa_part.size() != 9) return false;
    if (need_kv_restore && ck.csa_kv.size() != 9) return false;

    (void) hipSetDevice(rt.device_id);
    hipStream_t st = mem_.compute_stream(0);
    const size_t kda_elems  = (size_t) Ling33Runtime::H_LOC * 128u * 128u;
    const size_t conv_elems = (size_t) Ling33Runtime::H * 3u;

    size_t k_i = 0, c_i = 0;
    for (int l = 0; l < Ling33Runtime::N_LAYERS; ++l) {
        auto & lw = rt.layers[(size_t) l];
        if (!lw.is_csa) {
            const auto & ks = ck.kda_states[k_i];
            const auto & cs = ck.conv_states[k_i];
            (void) hipMemcpyAsync(lw.d_kda_state,    ks.data(),                 kda_elems * sizeof(float), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(lw.d_conv_q_state, cs.data() + 0 * conv_elems, conv_elems * sizeof(float), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(lw.d_conv_k_state, cs.data() + 1 * conv_elems, conv_elems * sizeof(float), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(lw.d_conv_v_state, cs.data() + 2 * conv_elems, conv_elems * sizeof(float), hipMemcpyHostToDevice, st);
            ++k_i;
        } else {
            const auto & pt = ck.csa_part[c_i];
            (void) hipMemcpyAsync(lw.d_csa_part_wk, pt.data(),             3u * 128u * sizeof(float), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(lw.d_csa_part_gt, pt.data() + 3u * 128u, 3u * 128u * sizeof(float), hipMemcpyHostToDevice, st);
            if (need_kv_restore) {
                const auto & kv = ck.csa_kv[c_i];
                const auto & ik = ck.idx_k[c_i];
                if (!kv.empty()) (void) hipMemcpyAsync(lw.d_csa_kv_f16, kv.data(), kv.size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
                if (!ik.empty()) (void) hipMemcpyAsync(lw.d_idx_k_f16,  ik.data(), ik.size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
            }
            ++c_i;
        }
    }

    if (rt.dspark.enabled && ck.dspark_ring.size() == 3) {
        rt.dspark.ring_end_pos = ck.dspark_ring_end_pos;
        for (int d = 0; d < 3; ++d) {
            (void) hipMemcpyAsync(rt.dspark.layers[d].d_swa_ring_f16, ck.dspark_ring[(size_t) d].data(),
                                  ck.dspark_ring[(size_t) d].size() * sizeof(uint16_t), hipMemcpyHostToDevice, st);
        }
    }
    (void) hipStreamSynchronize(st);
    rt.in_verify_mode = false;
    rt.verify_T = 0;
    if (slot >= 0 && slot < RankState::MAX_PREFIX_CKPTS && !ckpt_tokens_[slot].empty()) {
        cur_pos_       = ck.seq_len;
        cached_tokens_ = ckpt_tokens_[slot];
        if (need_kv_restore) {
            live_kv_tokens_ = ckpt_tokens_[slot];
        } else if ((int) live_kv_tokens_.size() > ck.seq_len) {
            live_kv_tokens_.resize((size_t) ck.seq_len);
        }
    }
    return true;
}

} // namespace rocmfpx
