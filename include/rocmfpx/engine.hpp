#pragma once

#include "comm.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "memory.hpp"
#include "speculative.hpp"
#include "think_guard.hpp"
#include "types.hpp"
#include "vision.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocmfpx {

enum class KvCacheType {
    F16  = 0,
    Q8_0 = 1,
    K8V4 = 2, // Asymmetric Q8_0 Keys (1.0625 B/el) + packed Q4_0 Values (0.5625 B/el) = 0.8125 B/el (2.46x context vs F16!)
};

inline bool kv_is_quantized(KvCacheType t) { return t == KvCacheType::Q8_0 || t == KvCacheType::K8V4; }
inline bool kv_is_v4(KvCacheType t)        { return t == KvCacheType::K8V4; }
inline const char * kv_type_name(KvCacheType t) {
    return (t == KvCacheType::K8V4) ? "k8v4" : ((t == KvCacheType::Q8_0) ? "q8_0" : "f16");
}

struct EngineOptions {
    std::string      model_path;
    std::string      ple_model_path;   // Optional external Engram/PLE shard GGUF (e.g. shared Q5_K Engram for DeepSeek-V4.1)
    std::string      draft_model_path; // Optional standalone MTP / DFlash / DFlash2 / DSpark GGUF
    std::string      kv_cache_dir;     // Optional NVMe directory for persistent agent session KV+SSM checkpoints (or ROCMFPX_CKPT_DIR)
    MemoryPolicy     mem;
    DistConfig       dist;
    SpecConfig       spec;
    int              max_seq_len      = 4096; // <= 0 uses model native context_length
    int              max_batch_tokens = 2048;
    int              parallel_slots   = 1;    // 1..64 per GPU (1..128 total in --dp) concurrent continuous-batching slots
    bool             data_parallel    = false; // Wave 7B: 1 independent replica per GPU behind unified scheduler (ZERO AllReduce!)
    size_t           kv_pool_mb       = 0;    // 0 = auto-size paged KV pool from free VRAM
    KvCacheType      kv_type          = KvCacheType::F16;
    bool             kv_type_auto     = true;
    bool             use_hip_graphs   = true;
    bool             exact_prefill    = false; // Use 0-ULP batch-invariant non-FP8 prefill while keeping full-speed decode
    bool             verbose          = false;
};

struct LayerWeights {
    bool     is_recurrent  = false;
    bool     is_moe        = false;
    bool     is_swa        = false;
    bool     k_eq_v        = false;
    bool     kv_is_ring    = false;
    bool     has_dual_ffn  = false;
    int      owner_rank    = 0; // For LAYER_PARALLEL
    uint32_t head_dim_k    = 0;
    uint32_t head_dim_v    = 0;
    uint32_t n_head_kv_loc = 0;
    int64_t  kv_cap        = 0; // Allocated KV slots for this layer
    float    layer_scalar  = 1.0f;

    DeviceTensor attn_norm;
    DeviceTensor post_attn_norm;  // Pre-FFN norm on Llama/Qwen/DeepSeek/HY4
    DeviceTensor attn_post_norm;  // Post-attention norm on Gemma2/3/4 & HY4 (self_attn.post_proj_norm)
    DeviceTensor ffn_pre_norm;    // Separate pre-FFN norm on Gemma2/3/4 (pre_feedforward_layernorm)
    DeviceTensor ffn_pre_norm_2;  // Gemma 4 MoE branch pre-FFN norm (pre_feedforward_layernorm_2)
    DeviceTensor ffn_post_norm;   // Post-FFN norm on Gemma2/3/4 & HY4 (post_feedforward_layernorm / combine_output_norm)
    DeviceTensor ffn_post_norm_1; // Gemma 4 Dense branch post-FFN norm (post_feedforward_layernorm_1)
    DeviceTensor ffn_post_norm_2; // Gemma 4 MoE branch post-FFN norm (post_feedforward_layernorm_2)

    // Standard full-attention weights (+ optional QKV/O biases & learnable sink)
    DeviceTensor w_q;
    DeviceTensor w_k;
    DeviceTensor w_v;
    DeviceTensor w_o;
    DeviceTensor b_q;
    DeviceTensor b_k;
    DeviceTensor b_v;
    DeviceTensor b_o;
    DeviceTensor q_norm;
    DeviceTensor k_norm;
    DeviceTensor attn_sink;

    // DeepSeek-V2/V3/R1 & Tencent HY4 Multi-Head Latent Attention (MLA) + Gated MLA
    DeviceTensor w_q_a;
    DeviceTensor q_a_norm;
    DeviceTensor w_q_b;
    DeviceTensor w_kv_a;
    DeviceTensor kv_a_norm;
    DeviceTensor w_kv_b;
    DeviceTensor w_mla_gate;      // HY4 linear_gate [n_head * v_head_dim, d_model]

    // Hyper-Connection weights (Qwen4 / Qwen3.8 / DeepSeek-V4 / Tencent HY4 iHC)
    DeviceTensor hc_attn_norm;
    DeviceTensor hc_attn_down_inject;
    DeviceTensor hc_attn_down;
    DeviceTensor hc_attn_inject;
    DeviceTensor hc_attn_up;
    float        hc_attn_inj_scale = 0.0f; // >0 when hc_attn_down + hc_attn_inject were fused at load time
    DeviceTensor hc_ffn_norm;
    DeviceTensor hc_ffn_down_inject;
    DeviceTensor hc_ffn_down;
    DeviceTensor hc_ffn_inject;
    DeviceTensor hc_ffn_up;
    float        hc_ffn_inj_scale  = 0.0f; // >0 when hc_ffn_down + hc_ffn_inject were fused at load time
    // Tencent HY4 Independent Hyper-Connections (iHC)
    DeviceTensor ihc_attn_fn;
    DeviceTensor ihc_attn_scale;
    DeviceTensor ihc_attn_base;
    DeviceTensor ihc_mlp_fn;
    DeviceTensor ihc_mlp_scale;
    DeviceTensor ihc_mlp_base;

    // Gated DeltaNet (GDN) recurrent attention weights (Qwen3.5 / Qwen3.8 / Qwen4)
    DeviceTensor w_qkv_gate; // merged QKV+Z (Qwen4)
    DeviceTensor w_qkv;
    DeviceTensor w_attn_gate;
    DeviceTensor w_ssm_ba;   // merged beta+alpha (native or load-time fused)
    float        w_ssm_ba_alpha_scale = 0.0f; // >0 when beta+alpha had distinct tensor_scales at load-time merge
    DeviceTensor w_ssm_alpha;
    DeviceTensor w_ssm_beta;
    DeviceTensor ssm_conv1d;
    DeviceTensor ssm_dt;
    DeviceTensor ssm_a;
    DeviceTensor ssm_norm;
    DeviceTensor w_ssm_out;

    // Dense FFN weights
    DeviceTensor w_ffn_gate;
    DeviceTensor w_ffn_up;
    DeviceTensor w_ffn_down;

    // MoE FFN weights (Qwen4 / Qwen3.8 / DeepSeek / Mixtral / MiniCPM5 / Gemma 4)
    DeviceTensor w_router;
    uint16_t *   w_router_bf16 = nullptr; // 0-ULP lossless BF16 mirror when all F32 low-16 bits == 0
    DeviceTensor ffn_router_scale; // Gemma 4 router.scale pre-scaled by hidden_size^-0.5
    DeviceTensor exp_probs_b;
    DeviceTensor exp_probs_scale;  // Gemma 4 router.per_expert_scale [n_expert]
    DeviceTensor w_gate_exps;
    DeviceTensor w_up_exps;
    DeviceTensor w_down_exps;
    DeviceTensor w_gate_shexp;
    DeviceTensor w_up_shexp;
    DeviceTensor w_down_shexp;
    DeviceTensor w_router_shexp;
    // Tencent HY4-flash latent-routed MoE input/output bottleneck projections
    DeviceTensor w_moe_in_proj;
    DeviceTensor w_moe_out_proj;

    // Optional Per-Layer Embedding (PLE) weights (e.g., Qwen4 layer 1)
    bool         has_ple = false;
    DeviceTensor ple_key;
    DeviceTensor ple_value;
    DeviceTensor ple_norm_key;
    DeviceTensor ple_norm_query;
    DeviceTensor ple_norm_conv;
    DeviceTensor ple_conv1d;
};

// Per-GPU shard state (1 instance for single GPU, 2 instances for dual-GPU RCCL TP!).
struct RankState {
    int           rank        = 0;
    int           global_rank = 0;
    int           device_id   = 0;
    KernelContext kctx;

    DeviceTensor  tok_embd;
    DeviceTensor  output_norm;
    DeviceTensor  output_hc_norm;
    DeviceTensor  output_hc_down;
    DeviceTensor  output_hc_up;
    DeviceTensor  ihc_head_fn;
    DeviceTensor  ihc_head_scale;
    DeviceTensor  ihc_head_base;
    DeviceTensor  lm_head;
    LmHead2StageState lm_head_2s;

    std::vector<LayerWeights> layers;
    std::unordered_map<uint32_t, int8_t *> hadamard_signs_dev;

    // Activation buffers (sized for max_batch_tokens)
    float * d_x         = nullptr; // [T, n_embd]
    float * d_res_hc    = nullptr; // [T, hc * n_embd] (when hc > 1)
    float * d_hc_xn     = nullptr; // [T, hc * n_embd]
    float * d_hc_gate   = nullptr; // [T, hc * n_embd]
    float * d_hc_lo_inj = nullptr; // [T, hc_lr + hc]
    float * d_hc_lo     = nullptr; // [T, hc_lr]
    float * d_hc_inject = nullptr; // [T, hc]
    float * d_norm      = nullptr; // [T, n_embd]
    float * d_qkvz_raw  = nullptr; // [T, qkv + z] (for merged attn_qkv_gate)
    float * d_ba_raw    = nullptr; // [T, 2 * n_v_heads] (for merged ssm_beta_alpha)
    float * d_qkv_full  = nullptr; // [T, max_qkv_dim]
    float * d_q         = nullptr; // [T, n_head_local * head_dim]
    float * d_k         = nullptr; // [T, n_head_kv_local * head_dim]
    float * d_v         = nullptr; // [T, n_head_kv_local * head_dim]
    float * d_gate_attn = nullptr; // [T, n_head_local * head_dim]
    float * d_attn_out  = nullptr; // [T, max(n_head_local*head_dim, ssm_inner_local)]
    float * d_proj_out  = nullptr; // [T, n_embd]
    float * d_ffn_a     = nullptr; // [T, n_ff_local]
    float * d_ffn_b     = nullptr; // [T, n_ff_local]
    float * d_shexp_a   = nullptr; // [T, n_ff_shexp]
    float * d_shexp_b   = nullptr; // [T, n_ff_shexp]
    float * d_shexp_out = nullptr; // [T, n_embd]
    // Optional MLA / HY4 iHC / HY4-flash latent-MoE scratch buffers (allocated only when used!)
    float * d_mla_qa      = nullptr; // [T, q_lora_rank]
    float * d_mla_kva     = nullptr; // [T, kv_lora_rank + qk_rope_head_dim]
    float * d_ihc_mix     = nullptr; // [T, 2 * hc_count]
    float * d_moe_lat_in  = nullptr; // [T, routed_expert_hidden_size]
    float * d_moe_lat_out = nullptr; // [T, routed_expert_hidden_size]
    float * d_ffn_branch1 = nullptr; // [T, n_embd] Gemma 4 parallel dense MLP branch output
    float * d_router_in   = nullptr; // [T, n_embd] Gemma 4 RMSNorm'd router input
    float * d_logits    = nullptr; // [max_verify_T, n_vocab]
    int32_t * d_tok_ids = nullptr; // [max_batch_tokens]
    int32_t * d_pos     = nullptr; // [1] device position scalar for zero-recapture HIP Graphs!
    int32_t * d_argmax_id        = nullptr; // [max_verify_T]
    float *   d_argmax_val       = nullptr; // [max_verify_T]
    int32_t * d_sample_topk_ids  = nullptr; // [max_verify_T * 32] GPU Top-K sampling IDs
    float *   d_sample_topk_vals = nullptr; // [max_verify_T * 32] GPU Top-K sampling logits
    int32_t * d_pen_ids          = nullptr; // [pen_cap] unique generated token IDs for GPU penalty pass
    int32_t * d_pen_cnts         = nullptr; // [pen_cap] unique generated token counts
    int       max_verify_T       = 32;
    int       pen_cap            = 0;
    // Persistent pinned host staging buffers (zero-alloc, true async DMA for decode/verify/sampling!)
    int32_t * h_tok_ids          = nullptr; // [max_batch_tokens]
    int32_t * h_pos_epoch        = nullptr; // [2]: [0]=pos, [1]=p2p_epoch
    int32_t * h_argmax_id        = nullptr; // [max_verify_T]
    float *   h_argmax_val       = nullptr; // [max_verify_T]
    int32_t * h_sample_topk_ids  = nullptr; // [max_verify_T * 32]
    float *   h_sample_topk_vals = nullptr; // [max_verify_T * 32]
    int32_t * h_pen_ids          = nullptr; // [pen_cap]
    int32_t * h_pen_cnts         = nullptr; // [pen_cap]

    // Full-model HIP Graph cache for T=1 decode, T=2..32 speculative verification, & O(1) state rollback!
    hipGraphExec_t graph_exec_t1          = nullptr;
    bool           graph_t1_tried         = false;
    hipGraphExec_t graph_exec_t1_exact    = nullptr;
    bool           graph_t1_exact_tried   = false;
    hipGraphExec_t graph_exec_verify[33]  = {};
    bool           graph_verify_tried[33] = {};
    int            graph_verify_hits[33]  = {};
    hipGraphExec_t graph_exec_paged[65]   = {};
    bool           graph_paged_tried[65]  = {};
    int            graph_paged_hits[65]   = {};
    hipGraphExec_t graph_exec_spec_paged[17][17]  = {};
    bool           graph_spec_paged_tried[17][17] = {};
    int            graph_spec_paged_hits[17][17]  = {};
    hipGraphExec_t graph_exec_mtp_paged[17]      = {};
    bool           graph_mtp_paged_tried[17]     = {};
    int            graph_mtp_paged_hits[17]      = {};
    hipGraphExec_t graph_exec_restore[32] = {};
    bool           graph_restore_tried[32]= {};
    hipGraphExec_t graph_exec_mtp_t1      = nullptr;
    bool           graph_mtp_t1_tried     = false;
    int32_t *      d_mtp_pos              = nullptr; // [1] device pos scalar for MTP HIP Graph
    float *        d_mtp_h_in_fixed       = nullptr; // [hc * n_embd] fixed input for MTP HIP Graph
    float *        d_mtp_h_out_fixed      = nullptr; // [hc * n_embd] fixed output for MTP HIP Graph

    // Direct PCIe-P2P 2-GPU Ping-Pong Buffers + 4-Slot Posted-Write Recv Ring + Uncached Atomic Signal Flags
    float *        d_p2p_buf[2]           = { nullptr, nullptr };
    float *        d_p2p_recv[4]          = { nullptr, nullptr, nullptr, nullptr };
    uint8_t *      d_p2p_sp_ag            = nullptr; // Dedicated Q8 AllGather buffer (never clobbered by compute!)
    uint8_t *      d_p2p_sp_rs            = nullptr; // Dedicated Q8 ReduceScatter buffer (never clobbered by HC!)
    uint32_t *     d_p2p_sig              = nullptr; // [512] uncached SCOPE_SYS flags (SP-HC prefill)
    uint32_t *     d_p2p_tok_sig          = nullptr; // [slots * 64] uncached per-(slot, tok) flags (posted-write decode P2P)
    uint32_t *     d_p2p_epoch            = nullptr; // [1] monotonic pass epoch scalar
    hipEvent_t     p2p_ev_wr              = nullptr; // GPU-side P2P write-ready event (zero CPU sync!)
    hipEvent_t     p2p_ev_rd              = nullptr; // GPU-side P2P read-done event (zero CPU sync!)
    hipEvent_t     ple_ev                 = nullptr; // GPU-side async PLE H2D ready event (overlaps with Layer 0!)

    // GDN scratch buffers
    float * d_conv_out  = nullptr;
    float * d_gdn_alpha = nullptr;
    float * d_gdn_beta  = nullptr;
    float * d_gdn_g     = nullptr;
    float * d_gdn_b     = nullptr;

    // PLE scratch & recurrent dilated-conv state (Qwen4)
    float * d_ple_emb        = nullptr; // [T, ple_n_heads * ple_head_dim]
    float * d_ple_key        = nullptr; // [T, hc * n_embd]
    float * d_ple_val        = nullptr; // [T, n_embd]
    float * d_ple_gated      = nullptr; // [T, hc * n_embd]
    float * ple_conv_state   = nullptr; // [hc * n_embd * (kern-1) * dil]
    float * ple_conv_snap    = nullptr;
    size_t  ple_conv_bytes   = 0;

    // Tier-1 Host RAM staging buffer on VRAM for async DMA overlapped layers
    void *  d_dma_stage = nullptr;
    size_t  dma_stage_bytes = 0;

    // KV Cache (FP16, Q8_0 per-32, or compressed MLA [c_kv | k_pe] FP16) + Conv/SSM state for recurrent layers
    std::vector<uint16_t *> kv_k;   // FP16 KV (when kv_type == F16)
    std::vector<uint16_t *> kv_v;
    std::vector<uint16_t *> kv_mla; // Compressed MLA FP16 KV [max_seq, kv_lora_rank + qk_rope_head_dim]
    std::vector<int8_t *>   kv_k_q; // Q8_0 KV quants [n_head_kv, max_seq, head_dim]
    std::vector<uint16_t *> kv_k_s; // Q8_0 KV FP16 scales [n_head_kv, max_seq, head_dim/32]
    std::vector<int8_t *>   kv_v_q;
    std::vector<uint16_t *> kv_v_s;
    std::vector<float *>    ssm_conv_state; // [d_conv - 1, conv_dim]
    std::vector<float *>    ssm_state;      // [n_v_heads, head_dim, head_dim]
    // Snapshot buffers for ZERO-REPLAY per-step speculative rollback of GDN & PLE states!
    int                     spec_snap_slots = 0; // up to 16 steps recorded on-the-fly during verify!
    std::vector<float *>    ssm_conv_snap;       // [spec_snap_slots * conv_dim * (d_conv-1)]
    std::vector<float *>    ssm_state_snap;      // [spec_snap_slots * n_v_heads * hd * hd]

    // Wave 4: Unified Paged KV Pool (PAGE_SIZE=16) + 1-Layer Prefill Scratch + Lazy Per-Slot Exact FP32 GDN/PLE!
    int                      num_kv_pages       = 0;
    int                      max_pages_per_slot = 0;
    std::vector<void *>      paged_k;            // [n_layer]: uint16_t* (F16) or int8_t* (Q8_0)
    std::vector<void *>      paged_v;
    std::vector<uint16_t *>  paged_k_s;          // [n_layer]: Q8_0 scales
    std::vector<uint16_t *>  paged_v_s;
    void *                   kv_scratch_k       = nullptr; // 1-layer contiguous scratch for FP16-WMMA FA2 prefill
    void *                   kv_scratch_v       = nullptr;
    uint16_t *               kv_scratch_k_s     = nullptr;
    uint16_t *               kv_scratch_v_s     = nullptr;
    int32_t *                d_page_table       = nullptr; // [parallel_slots * max_pages_per_slot]
    int32_t *                h_page_table       = nullptr;
    int32_t *                d_batch_slots      = nullptr; // [64]
    int32_t *                h_batch_slots      = nullptr;
    int32_t *                d_batch_pos        = nullptr; // [64]
    int32_t *                h_batch_pos        = nullptr;
    float **                 d_batch_conv_ptrs  = nullptr; // [n_layer * 64]
    float **                 h_batch_conv_ptrs  = nullptr;
    float **                 d_batch_ssm_ptrs   = nullptr; // [n_layer * 64]
    float **                 h_batch_ssm_ptrs   = nullptr;
    float **                 d_batch_ple_ptrs   = nullptr; // [64]
    float **                 h_batch_ple_ptrs   = nullptr;
    std::vector<bool>                   slot_state_alloc; // [parallel_slots] lazy FP32 GDN/PLE allocation!
    std::vector<std::vector<float *>>   slot_ssm_conv;    // [parallel_slots][n_layer]
    std::vector<std::vector<float *>>   slot_ssm_state;   // [parallel_slots][n_layer]
    std::vector<float *>                slot_ple_conv;    // [parallel_slots]
    // Wave 7C: Paged MTP KV layer + per-slot MTP hidden states + exact batched spec commit staging!
    void *                              mtp_paged_k         = nullptr;
    void *                              mtp_paged_v         = nullptr;
    uint16_t *                          mtp_paged_k_s       = nullptr;
    uint16_t *                          mtp_paged_v_s       = nullptr;
    float *                             d_slot_mtp_h        = nullptr; // [parallel_slots * hc_dim]
    float *                             d_mtp_batch_a       = nullptr; // [64 * hc_dim]
    float *                             d_mtp_batch_b       = nullptr; // [64 * hc_dim]
    bool                                has_spec_rec_scratch = false;
    std::vector<float *>                d_spec_gdn_qkv;      // [n_layer]: [64 * conv_dim]
    std::vector<float *>                d_spec_gdn_conv;     // [n_layer]: [64 * conv_dim]
    std::vector<float *>                d_spec_gdn_g;        // [n_layer]: [64 * nv_loc]
    std::vector<float *>                d_spec_gdn_b;        // [n_layer]: [64 * nv_loc]
    float *                             d_spec_ple_ng        = nullptr; // [64 * hc_dim]
    int32_t *                           d_spec_commit_steps  = nullptr; // [64]
    int32_t *                           h_spec_commit_steps  = nullptr; // [64] pinned

    // Host-RAM Prefix-cache checkpoint slots (0 bytes VRAM!, ~1.5ms PCIe H2D restore!):
    // slots 0..3  = LRU Multi-Session System+Tools prefixes (full KV + recurrent state in Host RAM!),
    // slot 4      = Last Turn's End-of-Prompt (recurrent state),
    // slots 5..20 = Periodic 4K-token recurrent checkpoint ring!
    static constexpr int NUM_SESSION_KV_SLOTS = 4;
    static constexpr int END_OF_PROMPT_SLOT   = NUM_SESSION_KV_SLOTS;
    static constexpr int RING_CKPT_START_SLOT = NUM_SESSION_KV_SLOTS + 1;
    static constexpr int MAX_PREFIX_CKPTS     = 21;
    struct PrefixCkptSlot {
        std::vector<std::vector<float>>   ssm_conv;
        std::vector<std::vector<float>>   ssm_state;
        std::vector<float>                ple_conv;
        std::vector<float>                d_h_pending;
        bool                              has_kv = false;
        int                               kv_len = 0;
        std::vector<std::vector<uint8_t>> kv_k_raw;
        std::vector<std::vector<uint8_t>> kv_k_s_raw;
        std::vector<std::vector<uint8_t>> kv_v_raw;
        std::vector<std::vector<uint8_t>> kv_v_s_raw;
        std::vector<uint8_t>              mtp_kv_mla_raw;
        std::vector<uint8_t>              mtp_kv_k_raw;
        std::vector<uint8_t>              mtp_kv_k_s_raw;
        std::vector<uint8_t>              mtp_kv_v_raw;
        std::vector<uint8_t>              mtp_kv_v_s_raw;
    };
    PrefixCkptSlot          prefix_ckpts[MAX_PREFIX_CKPTS];

    // Built-in or external blk.40 / blk.48 MTP Neural Draft Head (Rank 0)
    bool          has_mtp          = false;
    DeviceTensor  mtp_enorm;
    DeviceTensor  mtp_hnorm;
    DeviceTensor  mtp_eh_proj;
    DeviceTensor  mtp_hc_head_norm;
    DeviceTensor  mtp_hc_head_down;
    DeviceTensor  mtp_hc_head_up;
    DeviceTensor  mtp_head_norm;   // Non-HC MLA MTP shared_head_norm (DeepSeek-V3 / GLM-4.7-Flash)
    DeviceTensor  mtp_lm_head;     // Fast Q4_0_ROCMI4 swizzled draft LM head (~0.45ms!, shared by MTP & DFlash2)
    LayerWeights  mtp_layer;
    uint16_t *    mtp_kv_k         = nullptr;
    uint16_t *    mtp_kv_v         = nullptr;
    uint16_t *    mtp_kv_mla       = nullptr; // Compressed MLA FP16 KV for MTP layer [max_seq, kv_lora + qk_rope]
    int8_t *      mtp_kv_k_q       = nullptr;
    uint16_t *    mtp_kv_k_s       = nullptr;
    int8_t *      mtp_kv_v_q       = nullptr;
    uint16_t *    mtp_kv_v_s       = nullptr;
    float *       d_h_verify       = nullptr; // [max_verify_T, hc * n_embd] saved trunk res_hc
    float *       d_h_pending      = nullptr; // [hc * n_embd] pending trunk h for next MTP step
    float *       d_mtp_h_a        = nullptr; // [hc * n_embd]
    float *       d_mtp_h_b        = nullptr; // [hc * n_embd]
    float *       d_mtp_enorm      = nullptr; // [max_batch_tokens, n_embd]
    float *       d_mtp_eh_in      = nullptr; // [max_batch_tokens * hc, 2 * n_embd]
    float *       d_mtp_hnorm_buf  = nullptr; // [max_batch_tokens * hc, n_embd]
    int32_t *     d_mtp_top2_id    = nullptr; // [2]
    float *       d_mtp_top2_val   = nullptr; // [2]
    int           mtp_kv_pos       = 0;

    // External DFlash2 Block-Diffusion Neural Drafter + Low-Rank Candidate Selector (Rank 0)
    struct DFlash2Layer {
        float *      d_in_norm        = nullptr;
        float *      d_post_norm      = nullptr;
        float *      d_q_norm         = nullptr;
        float *      d_k_norm         = nullptr;
        float *      d_attn_conv_base = nullptr; // [2, k_size, D] F32
        float *      d_mlp_conv_base  = nullptr; // [2, k_size, D] F32
        DeviceTensor attn_conv_proj;             // [2*k_size*n_groups, D] BF16
        DeviceTensor mlp_conv_proj;              // [2*k_size*n_groups, D] BF16
        DeviceTensor w_q;
        DeviceTensor w_k;
        DeviceTensor w_v;
        DeviceTensor w_qkv; // Wave 9L-2: Contiguous [w_q; w_k; w_v] view (zero extra VRAM, -10 launches/step!)
        DeviceTensor w_kv;  // Wave 9L-2: Contiguous [w_k; w_v] tail view into w_qkv (-5 inject launches/step!)
        DeviceTensor w_o;
        DeviceTensor w_gate;
        DeviceTensor w_up;
        DeviceTensor w_down;
    };
    struct DFlash2State {
        ModelConfig::DFlash2Config cfg;
        int           n_layers         = 0;
        int           d_model          = 0;
        int           d_ff             = 0;
        int           n_head           = 0;
        int           n_head_kv        = 0;
        int           head_dim         = 0;
        float         rope_freq_base   = 10000.0f;
        float         rms_eps          = 1e-6f;
        int           ctx_len          = 0;
        int           kv_cap           = 0;
        int           ring_valid_from  = 0;
        std::vector<int> layer_to_slot; // [target n_layer] -> -1 or slot 0..n_slots-1
        DeviceTensor  fc;               // [D, n_slots * D] BF16
        float *       d_hidden_norm    = nullptr;
        float *       d_final_norm     = nullptr;
        DeviceTensor  sel_hidden_proj;  // [rank, D] BF16
        const uint16_t * h_pred_cb     = nullptr; // Host mmap'd BF16 [vocab, rank]
        const uint16_t * h_succ_cb     = nullptr; // Host mmap'd BF16 [vocab, rank]
        std::vector<uint16_t> h_pred_cb_owned;
        std::vector<uint16_t> h_succ_cb_owned;
        std::vector<DFlash2Layer> layers;
        std::vector<uint16_t *>   kv_k; // [n_layers] each [n_head_kv, max_seq, head_dim] FP16
        std::vector<uint16_t *>   kv_v;
        float *       d_feats          = nullptr; // [Tmax, n_slots * D] captured target layer means
        float *       d_ctx_h          = nullptr; // [256, D]
        float *       d_ctx_k          = nullptr; // [256, n_head_kv * head_dim]
        float *       d_ctx_v          = nullptr; // [256, n_head_kv * head_dim]
        int32_t *     d_blk_ids        = nullptr; // [16]
        float *       d_h              = nullptr; // [16, D]
        float *       d_hn             = nullptr; // [16, D]
        float *       d_dyn            = nullptr; // [16, 2 * k_size * n_groups]
        float *       d_conv_out       = nullptr; // [16, D]
        float *       d_sub_out        = nullptr; // [16, D]
        float *       d_q              = nullptr; // [16, n_head * head_dim]
        float *       d_k              = nullptr; // [16, n_head_kv * head_dim]
        float *       d_v              = nullptr; // [16, n_head_kv * head_dim]
        float *       d_attn_out       = nullptr; // [16, n_head * head_dim]
        float *       d_mlp_a          = nullptr; // [16, d_ff]
        float *       d_mlp_b          = nullptr; // [16, d_ff]
        float *       d_hproj          = nullptr; // [16, rank]
        int32_t *     d_topk_ids       = nullptr; // [16, 32]
        float *       d_topk_vals      = nullptr; // [16, 32]
        // Dynamic metadata [pos_start, ctx_len, ring_valid_from, inject_pos] + captured HIP Graphs per B / inject N <= 16
        int32_t *     d_dyn_meta             = nullptr;
        int32_t *     h_dyn_meta             = nullptr; // Pinned host staging [3] + 16-slot inject pos ring [3..18]
        int32_t *     h_blk_ids              = nullptr; // Pinned host [16]
        int32_t *     h_topk_ids             = nullptr; // Pinned host [16 * 32]
        float *       h_topk_vals            = nullptr; // Pinned host [16 * 32]
        float *       h_hproj                = nullptr; // Pinned host [16 * rank]
        int           inject_ring_idx        = 0;
        hipGraphExec_t graph_exec[17]         = {};
        bool          graph_tried[17]         = {};
        int           graph_hits[17]          = {};
        hipGraphExec_t inject_graph_exec[17]  = {};
        bool          inject_graph_tried[17]  = {};
        int           inject_graph_hits[17]   = {};
        // Wave 8D: Multi-slot batched DFlash2 state (C = 1..16 concurrent streams, 10 MiB/slot ring KV!)
        int           n_kv_slots              = 1;
        int           max_batch_t             = 16;
        std::vector<int> slot_ctx_len;
        std::vector<int> slot_ring_valid;
        int32_t *     d_batch_slot_ids        = nullptr; // [16]
        int32_t *     d_batch_pos             = nullptr; // [16]
        int32_t *     d_batch_ctx             = nullptr; // [16]
        int32_t *     d_batch_ring            = nullptr; // [16]
        int32_t *     d_mask_gather_idx       = nullptr; // [64]
        int32_t *     d_inj_slots             = nullptr; // [512]
        int32_t *     d_inj_pos               = nullptr; // [512]
        int32_t *     d_inj_src_idx           = nullptr; // [64]
        int32_t *     h_batch_meta            = nullptr; // Pinned [64]: 16 slot_ids + 16 pos + 16 ctx + 16 ring
        int32_t *     h_mask_gather_idx       = nullptr; // Pinned [64]
        int32_t *     h_inj_slots             = nullptr; // Pinned [2048]
        int32_t *     h_inj_pos               = nullptr; // Pinned [2048]
        int32_t *     h_inj_src_idx           = nullptr; // Pinned [64]
        float *       d_hn_all                = nullptr; // [max_batch_t, D] P2P-gathered hidden states for TP-sharded LM head
        hipEvent_t    ev_hn_ready             = nullptr;
        hipGraphExec_t batched_graph_exec[17] = {};
        bool          batched_graph_tried[17] = {};
        int           batched_graph_hits[17]  = {};
        hipGraphExec_t dual_body_graph[17][17] = {};
        bool          dual_body_tried[17][17]  = {};
        int           dual_body_hits[17][17]   = {};
        hipGraphExec_t dual_lm_graph[65]      = {};
        bool          dual_lm_tried[65]       = {};
        int           dual_lm_hits[65]        = {};
        hipGraphExec_t dual_lm_q8_graph[17]   = {};
        bool          dual_lm_q8_tried[17]    = {};
        int           dual_lm_q8_hits[17]     = {};
        hipGraphExec_t dual_inj_graph[65]     = {};
        bool          dual_inj_tried[65]      = {};
        int           dual_inj_hits[65]       = {};
    };
    bool         has_dflash2 = false;
    DFlash2State dflash2;

    hipStream_t  commit_stream               = nullptr;
    hipEvent_t   ev_verify_done              = nullptr;
    hipEvent_t   ev_commit_done              = nullptr;
    bool         commit_pending              = false;
    hipGraphExec_t commit_graph_exec[17][17] = {};
    bool         commit_graph_tried[17][17]  = {};
    int          commit_graph_hits[17][17]   = {};

    // Local dimensions for Tensor Parallelism
    int     n_head_local         = 0;
    int     n_head_kv_local      = 0;
    int     n_ff_local           = 0;
    int     ssm_inner_local      = 0;
    int     ssm_k_heads_local    = 0;
    int     ssm_v_heads_local    = 0;
    int64_t lm_head_vocab_local  = 0;
    int64_t lm_head_vocab_offset = 0;
    bool    tp_gdn_sharded       = false;
    bool    tp_shexp_sharded     = false;
    bool    tp_lm_sharded        = false;
};

struct SamplingParams {
    float    temperature        = 0.0f; // <= 0 -> exact greedy + full speculative decoding
    float    top_p              = 1.0f;
    int      top_k              = 0;
    float    min_p              = 0.0f;
    float    repetition_penalty = 1.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    uint64_t seed               = 0;
    bool     cache_prompt       = true;
    std::vector<int32_t>     stop_token_ids;
    std::vector<std::string> stop_strings;
    ThinkGuardConfig         think_guard;
};

using StreamTokenCallback     = std::function<bool(int32_t token_id, const std::string & piece)>;
using PrefillProgressCallback = std::function<bool(int done_tokens, int total_tokens)>;

struct RunMetrics {
    int    prompt_tokens        = 0;
    int    cached_prefix_tokens = 0;
    int    generated_tokens     = 0;
    double load_time_ms         = 0.0;
    double ttft_ms              = 0.0;
    double prefill_ms           = 0.0;
    double decode_ms            = 0.0;
    double prefill_tok_s        = 0.0;
    double decode_tok_s         = 0.0;
    std::string finish_reason   = "stop";
    SpecStats       spec;
    MemoryStats     mem;
    ThinkGuardStats think_guard;
    std::string generated_text;
    std::vector<int32_t> generated_ids;
};

struct LiveBatchMetrics {
    int      parallel_slots         = 1;
    int      active_slots           = 0;
    int      queued_requests        = 0;
    int      kv_pages_used          = 0;
    int      kv_pages_total         = 0;
    int      kv_tokens_used         = 0;
    int      kv_tokens_total        = 0;
    int      lazy_state_slots_alloc = 0;
    double   lazy_state_mib         = 0.0;
    double   live_agg_tok_s         = 0.0;
    double   live_per_stream_tok_s  = 0.0;
    double   last_ttft_ms           = 0.0;
    uint64_t batch_steps_total      = 0;
    uint64_t solo_spec_drafted      = 0;
    uint64_t solo_spec_accepted     = 0;
    std::string spec_mode           = "none";
    std::string kv_type             = "f16";
    std::vector<int> device_ids;
};

class InferenceEngine : public NeuralDraftHook {
public:
    InferenceEngine() = default;
    ~InferenceEngine() override;

    bool load(const EngineOptions & opts);
    void unload();
    bool is_loaded() const { return !ranks_.empty() || !dp_replicas_.empty(); }
    bool is_dp() const { return !dp_replicas_.empty(); }
    int  dp_size() const { return dp_replicas_.empty() ? 1 : (int) dp_replicas_.size(); }
    LiveBatchMetrics batch_metrics() const;
    bool run_worker_loop();
    bool is_distributed_worker() const { return comm_.is_usb4_distributed() && comm_.global_rank(0) != 0; }
    void reset_kv_cache();
    void reset_ple_cache(bool drop_os_pagecache = false);
    void set_spec_mode(SpecMode m) {
        opts_.spec.mode = m;
        for (auto & rep : dp_replicas_) rep->set_spec_mode(m);
    }

    // Forward pass for `tokens` starting at sequence position `pos`.
    // Populates `out_argmax` (len = tokens.size()) with exact greedy target token IDs!
    // When `skip_argmax_sync` is true (sampled rounds followed immediately by GPU Top-K), skips host sync!
    bool forward_tokens(const std::vector<int32_t> & tokens,
                        int pos,
                        std::vector<int32_t> & out_argmax,
                        bool compute_all_logits = false,
                        int total_prefill_end = 0,
                        bool skip_argmax_sync = false);

    // High-level end-to-end generation with full prefill + pluggable speculative decoding!
    bool generate(const std::string & prompt, int max_new_tokens, RunMetrics & out);

    // Server/streaming generation with sampling, stop conditions, token callback, and exact multi-turn prefix reuse!
    bool generate_tokens(const std::vector<int32_t> & prompt_ids,
                         int max_new_tokens,
                         const SamplingParams & sp,
                         RunMetrics & out,
                         const StreamTokenCallback & on_token = nullptr,
                         int prefix_ckpt_len = 0,
                         const PrefillProgressCallback & on_prefill = nullptr);

    int max_seq_len() const { return opts_.max_seq_len; }
    int parallel_slots() const { return opts_.parallel_slots; }
    int num_kv_pages() const {
        if (!dp_replicas_.empty()) {
            int s = 0;
            for (const auto & r : dp_replicas_) s += r->num_kv_pages();
            return s;
        }
        return ranks_.empty() ? 0 : ranks_[0].num_kv_pages;
    }
    const EngineOptions & options() const { return opts_; }

    // Pure prefill & decode throughput micro-benchmark (arbitrary prompt len + gen len).
    bool benchmark_throughput(int prompt_len, int gen_len, RunMetrics & out, bool skip_warmup = false);

    // Concurrent continuous-batching throughput & bit-exact parity benchmark (C = 1..64).
    bool benchmark_concurrency(int concurrency, int prompt_len, int gen_len);

    // Built-in exact FP32 WikiText-2 / text perplexity evaluation (supports raw text or pre-tokenized .tok files).
    bool eval_perplexity(const std::string & path, int n_chunks, int chunk_len,
                         double & out_ppl, double & out_stderr, double & out_ms, int & out_scored_tokens);

    struct TokenLogprobResult {
        std::vector<float>   logprobs;     // size == tokens.size(); [0..eval_from-1] are NaN, [eval_from..] hold exact log P(tok[i] | tok[0..i-1])
        std::vector<int32_t> top_ids;      // size == tokens.size(); argmax token ID predicted for position i
        std::vector<float>   top_logprobs; // size == tokens.size(); log P(top_ids[i] | tok[0..i-1])
        double               elapsed_ms = 0.0;
    };

    // Exact FP64-accumulated per-token log-probabilities for /v1/completions (echo + logprobs) & lm-evaluation-harness.
    bool eval_token_logprobs(const std::vector<int32_t> & tokens, int eval_from, TokenLogprobResult & out);

    // Snapshot & restore recurrent GDN/PLE states for exact zero-replay speculative rollback.
    void snapshot_recurrent_state();
    void restore_recurrent_state(int step_idx = -1);

    // Built-in / external blk.40 / blk.48 MTP & DFlash2 neural draft helpers
    bool has_mtp() const {
        if (!dp_replicas_.empty()) return dp_replicas_[0]->has_mtp();
        return !ranks_.empty() && ranks_[0].has_mtp;
    }
    bool has_dflash2() const {
        if (!dp_replicas_.empty()) return dp_replicas_[0]->has_dflash2();
        return !ranks_.empty() && ranks_[0].has_dflash2;
    }
    bool has_ds41_dspark() const;
    bool has_ling33_dspark() const;
    bool has_vision() const;
    bool is_ds41_strix_direct() const;
    bool is_deepseek41() const { return ds41_ != nullptr; }
    bool is_nemochonk() const { return nc_ != nullptr; }
    bool is_ling33() const { return ling33_ != nullptr; }
    bool encode_ling33_image(const VisionPatches & vp, std::vector<uint16_t> & out_embeds_bf16);
    void set_ling33_vision_context(const std::vector<int32_t> & syn_ids,
                                   const std::vector<uint16_t> & embeds_bf16,
                                   const std::vector<float> & mrope_cos,
                                   const std::vector<float> & mrope_sin,
                                   int mrope_n_pos, int mrope_delta);
    void reset_ling33_mrope_if_active();
    bool has_nc_mtp() const;
    // Idle/post-response L1 hot-expert promotion (runs outside client TTFT & streaming ITL windows).
    size_t rebalance_ds41_hot_experts(int max_swaps_per_layer = 8, uint64_t min_steps_interval = 64);
    bool dflash2_inject_context(int pos_start, int n_new, int skip_head = 0);
    bool mtp_forward_batch(const int32_t * token_ids, const float * d_h_seq, int n_tokens, int pos,
                           bool compute_logits, int32_t * out_top2_id = nullptr, float * out_top2_val = nullptr,
                           float * d_h_out = nullptr);

    // NeuralDraftHook overrides (MTP / DFlash / DFlash2 / DSpark self-conditioned or external head).
    bool draft_linear(const std::vector<int32_t> & history, int32_t last_token,
                      int count, bool greedy,
                      std::vector<int32_t> & out_tokens, std::vector<float> & out_probs) override;
    bool draft_block_parallel(const std::vector<int32_t> & history, int32_t last_token,
                              int block_size, int diffusion_steps,
                              std::vector<int32_t> & out_tokens, std::vector<float> & out_probs) override;
    bool draft_tree(const std::vector<int32_t> & history, int32_t last_token,
                    int max_nodes, int branches,
                    std::vector<int32_t> & out_tokens, std::vector<int32_t> & out_parents,
                    std::vector<float> & out_probs) override;

    const ModelConfig &     config() const { return !dp_replicas_.empty() ? dp_replicas_[0]->config() : gguf_.config(); }
    const SimpleTokenizer & tokenizer() const { return !dp_replicas_.empty() ? dp_replicas_[0]->tokenizer() : gguf_.tokenizer(); }
    const std::string &     container_format() const { return !dp_replicas_.empty() ? dp_replicas_[0]->container_format() : gguf_.container_format(); }
    const MemoryStats &     mem_stats() const { return !dp_replicas_.empty() ? dp_mem_stats_ : mem_.stats(); }
    const CommGroup &       comm() const { return comm_; }

private:
    struct IncrementalPenTable {
        std::unordered_map<int32_t, int> slot_of;
        int n_pen    = 0;
        int dirty_lo = 0;
        int dirty_hi = 0;
        bool full_sync_needed = true;
    };

    struct PrefillSeg {
        int  slot_id     = -1;
        int  tok_off     = 0;
        int  pos_start   = 0;
        int  len         = 0;
        bool want_logits = false;
    };

    struct BatchContext {
        bool               is_paged_prefill  = false;
        bool               is_paged_decode   = false;
        bool               is_packed_prefill = false; // Wave 5B: 0-ULP bit-exact packed multi-prompt prefill!
        int                single_slot_id    = -1;
        int                B                 = 0;
        int                spec_group_len    = 1;     // Wave 7C: S = K+1 consecutive candidate tokens per stream (C = B/S)
        const int *        slot_ids          = nullptr;
        const int *        positions         = nullptr;
        int                n_segs            = 0;
        const PrefillSeg * segs              = nullptr;
    };

    struct SlotMeta {
        bool                 in_use = false;
        int                  seq_len = 0;
        std::vector<int32_t> pages;
        std::vector<int32_t> ple_tok_history;
        bool                 pt_dirty = false;
    };

    struct BatchedRequest {
        std::vector<int32_t>     prompt_ids;
        std::vector<int32_t>     history;
        int                      max_new_tokens = 128;
        SamplingParams           sp;
        double                   submit_ms      = 0.0;
        double                   first_tok_ms   = 0.0;
        double                   prefill_ms     = 0.0;
        int                      slot_id        = -1;
        int                      prefill_done   = 0;
        int32_t                  cur_tok        = 0;
        int                      generated      = 0;
        int                      spec_rounds    = 0;
        int                      spec_drafted   = 0;
        int                      spec_accepted  = 0;
        int                      spec_neural    = 0;
        int                      spec_ngram     = 0;
        bool                     is_greedy      = true;
        std::mt19937_64          rng;
        std::unordered_map<int32_t, int> gen_counts;
        std::vector<int32_t>     stop_ids;
        ThinkLoopGuard           think_guard;

        std::mutex               mtx;
        std::condition_variable  cv;
        std::deque<int32_t>      out_queue;
        bool                     finished       = false;
        bool                     failed         = false;
        bool                     cancelled      = false;
        std::string              finish_reason  = "stop";
        RunMetrics               metrics;
    };

    bool forward_chunk(const int32_t * token_ids, int n_tokens, int pos,
                       std::vector<int32_t> & out_argmax, bool compute_all_logits,
                       int dflash2_keep_from = 0, bool skip_argmax_sync = false,
                       const BatchContext * bctx = nullptr);
    bool init_paged_slot_pool();
    bool ensure_slot_state_allocated(int slot_id);
    bool ensure_slot_pages(int slot_id, int required_tokens);
    void release_slot(int slot_id);
    bool mtp_forward_paged(const int32_t * token_ids, const float * d_h_seq,
                           const int * slot_ids, const int * positions, int n_tokens,
                           bool compute_logits, std::vector<int32_t> * out_argmax = nullptr,
                           float * d_h_out = nullptr, int single_slot_id = -1, int single_pos_start = 0,
                           std::vector<std::vector<std::pair<int32_t, float>>> * out_topk = nullptr);
    bool dflash2_inject_context_paged(int single_slot_id, int single_pos_start, int n_new, int skip_head,
                                      const int32_t * inj_slots = nullptr, const int32_t * inj_pos = nullptr,
                                      const int32_t * inj_src_idx = nullptr, int feats_row_off = 0);
    bool dflash2_draft_paged(const std::vector<int> & slot_ids, const std::vector<int> & positions,
                             const std::vector<int32_t> & last_toks, const std::vector<uint8_t> & is_greedy,
                             int B_blk, std::vector<std::vector<int32_t>> & out_drafts,
                             const std::function<int32_t(int, int, const std::vector<std::pair<int32_t, float>> &)> & sample_step = nullptr,
                             const std::function<void(int, int, const std::function<void(int, int32_t, std::vector<std::pair<int32_t, float>> &)> &)> & on_tree_build = nullptr,
                             const std::vector<std::vector<int32_t>> * prefix_toks = nullptr);
    void commit_spec_recurrent_states(int C, int S, const int32_t * commit_steps);
    void start_batch_scheduler();
    void stop_batch_scheduler();
    void batch_scheduler_loop();
    bool generate_tokens_batched(const std::vector<int32_t> & prompt_ids,
                                 int max_new_tokens,
                                 const SamplingParams & sp,
                                 RunMetrics & out,
                                 const StreamTokenCallback & on_token);
    bool copy_logits_row(int row_idx, std::vector<float> & out_logits);
    bool copy_last_logits(std::vector<float> & out_logits);
    bool fetch_gpu_topk_rows(int n_rows, int top_k_fetch,
                             const SamplingParams & sp,
                             const std::unordered_map<int32_t, int> & gen_counts,
                             std::vector<std::vector<std::pair<int32_t, float>>> & out_rows,
                             IncrementalPenTable * pen_tbl = nullptr);
    void save_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv = false);
    bool restore_prefix_checkpoint(int slot);
    uint64_t compute_model_ckpt_sig() const;
    void disk_ckpt_scan_index();
    void disk_ckpt_save(int slot);
    bool disk_ckpt_try_restore(const std::vector<int32_t> & prompt_ids, int & out_slot);
    void disk_ckpt_prune_lru();
    void reset_live_state_only();
    void prefetch_ple_for_token(const std::vector<int32_t> & prev_hist, int32_t tok);
    void start_rank_pool(int n_ranks);
    void stop_rank_pool();
    void parallel_ranks(const std::function<void(int)> & fn);

    // Wave 11C: Dedicated DeepSeek-V4.1 + DSpark Runtime (src/engine_ds41.cpp)
    struct Ds41Runtime;
    Ds41Runtime * ds41_ = nullptr;
    bool load_deepseek41();
    bool load_deepseek41_strix();
    void unload_deepseek41();
    void reset_deepseek41_state();
    bool forward_chunk_deepseek41(const int32_t * token_ids, int n_tokens, int pos,
                                  std::vector<int32_t> & out_argmax,
                                  bool compute_all_logits, bool skip_argmax_sync);
    void ds41_set_verify_mode(bool on);
    bool ds41_commit_verify(int pos_start, int n_accepted_total);
    bool ds41_dspark_run_layers(int32_t anchor_tok, int pos_anchor);
    bool ds41_dspark_draft(int32_t anchor_tok, int pos_anchor,
                           std::vector<int32_t> & out_tokens,
                           std::vector<float> & out_probs);
    bool ds41_dspark_draft_stochastic(int32_t anchor_tok, int pos_anchor,
                                      const SamplingParams & sp,
                                      std::mt19937_64 & rng,
                                      std::vector<int32_t> & out_tokens,
                                      std::vector<std::vector<SampleCand>> & out_dists);
    void ds41_dspark_inject(int pos_start, int n_tokens, int feats_row_off = 0);
    void save_ds41_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv);
    bool restore_ds41_prefix_checkpoint(int slot, bool need_kv_restore);
    void clear_ds41_prefix_checkpoints();

    // Dedicated Mistral 5 / NemoChonk-Nano Runtime (src/engine_nemochonk.cpp)
    struct NemoChonkRuntime;
    NemoChonkRuntime * nc_ = nullptr;
    bool load_nemochonk();
    void unload_nemochonk();
    void reset_nemochonk_state();
    bool forward_chunk_nemochonk(const int32_t * token_ids, int n_tokens, int pos,
                                 std::vector<int32_t> & out_argmax,
                                 bool compute_all_logits, bool skip_argmax_sync);
    void nc_set_verify_mode(bool on);
    bool nc_commit_verify(int pos_start, int n_accepted_total);
    bool nc_mtp_forward(const int32_t * token_ids, int h_src_mode_or_off, int cnt, int pos,
                        bool compute_logits, int32_t * out_argmax_1 = nullptr, bool chain_step = false);
    bool nc_mtp_draft(int32_t last_token, int count,
                      std::vector<int32_t> & out_tokens,
                      std::vector<float> & out_probs);
    void nc_mtp_sync_accepted(const int32_t * verify_tokens, int n_accepted, int pos_start, bool used_mtp);
    void save_nc_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv);
    bool restore_nc_prefix_checkpoint(int slot, bool need_kv_restore);
    void clear_nc_prefix_checkpoints();

    // Dedicated Ling-3.3-flash (63 KDA + 9 CSA/MLA + 512E MoE + DSpark) Runtime (src/engine_ling33.cpp)
    struct Ling33Runtime;
    Ling33Runtime * ling33_ = nullptr;
    bool load_ling33();
    void unload_ling33();
    void reset_ling33_state();
    bool forward_chunk_ling33(const int32_t * token_ids, int n_tokens, int pos,
                              std::vector<int32_t> & out_argmax,
                              bool compute_all_logits, bool skip_argmax_sync);
    void ling33_set_verify_mode(bool on);
    bool ling33_commit_verify(int pos_start, int n_accepted_total);
    bool ling33_dspark_run_layers(int32_t anchor_tok, int pos_anchor);
    bool ling33_dspark_draft(int32_t anchor_tok, int pos_anchor,
                             std::vector<int32_t> & out_tokens,
                             std::vector<float> & out_probs);
    bool ling33_dspark_draft_stochastic(int32_t anchor_tok, int pos_anchor,
                                        const SamplingParams & sp,
                                        std::mt19937_64 & rng,
                                        std::vector<int32_t> & out_tokens,
                                        std::vector<std::vector<SampleCand>> & out_dists);
    void ling33_dspark_inject(int pos_start, int n_tokens, bool from_spec_tap = false);
    void save_ling33_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv);
    bool restore_ling33_prefix_checkpoint(int slot, bool need_kv_restore);
    void clear_ling33_prefix_checkpoints();

    PrefillProgressCallback prefill_progress_cb_;

    EngineOptions          opts_;
    GgufFile               gguf_;
    GgufFile               draft_gguf_;
    bool                   has_draft_gguf_ = false;
    MemoryManager          mem_;
    CommGroup              comm_;
    std::vector<RankState> ranks_;
    SsdRowCache            ple_ssd_cache_;
    bool                   has_ple_cache_   = false;
    const uint8_t *        ple_mmap_base_   = nullptr; // Zero-syscall direct mmap base for PLE table when mapped!
    size_t                 ple_row_bytes_   = 0;
    size_t                 ple_n_rows_      = 0;
    std::atomic<bool>      ple_warm_stop_{false};
    std::vector<std::thread> ple_warm_threads_;
    bool                   in_parity_bench_ = false;   // Set inside benchmark_concurrency() to enforce 0-ULP batch invariance
    TensorType             ple_table_type_  = TensorType::UNKNOWN;
    float                  ple_table_scale_ = 1.0f;
    float *                ple_host_pinned_ = nullptr; // persistent pinned staging for async PLE H2D
    size_t                 ple_host_elems_  = 0;
    std::vector<int32_t>   ple_tok_history_;
    std::vector<int32_t>   cached_tokens_;
    std::vector<int32_t>   live_kv_tokens_;
    std::vector<int32_t>   ckpt_tokens_[RankState::MAX_PREFIX_CKPTS];
    bool                   ckpt_has_kv_[RankState::MAX_PREFIX_CKPTS]         = {};
    int                    ckpt_mtp_kv_pos_[RankState::MAX_PREFIX_CKPTS]     = {};
    int                    ckpt_dflash2_ctx_len_[RankState::MAX_PREFIX_CKPTS]= {};
    uint64_t               ckpt_last_used_[RankState::MAX_PREFIX_CKPTS]      = {};
    uint64_t               ckpt_lru_clock_                                   = 0;
    int                    next_ring_ckpt_slot_                              = RankState::RING_CKPT_START_SLOT;
    struct DiskCkptEntry {
        std::string          path;
        std::vector<int32_t> tokens;
        uint64_t             file_bytes = 0;
        uint64_t             mtime_ns   = 0;
    };
    std::vector<DiskCkptEntry> disk_ckpts_;
    uint64_t                   disk_ckpt_sig_ = 0;
    int                    cur_pos_                                          = 0;
    uint32_t               p2p_epoch_             = 0;
    bool                   dist_has_draft_        = false;
    bool                   need_full_exact_logits_= false;
    bool                   in_prefill_            = false;
    bool                   mtp_pause_defer_sync_  = false;
    int                    dist_force_usb4_fused_ = -1;
    double                 load_time_ms_          = 0.0;

    // Optional 512K+ per-neuron calibration Hessian collector (active only when ROCMFPX_IMATRIX_OUT is set)
    std::string            calib_imatrix_out_;
    double *               d_calib_gu_     = nullptr; // [NL * D]
    double *               d_calib_dn_     = nullptr; // [NL * NE * FF]
    uint64_t *             d_calib_dn_cnt_ = nullptr; // [NL * NE]
    double *               d_calib_attn_   = nullptr; // [NL * D]
    uint64_t               calib_tok_cnt_  = 0;
    int                    calib_nl_       = 0;
    int                    calib_ne_       = 0;
    int                    calib_d_        = 0;
    int                    calib_ff_       = 0;

    // Persistent zero-spawn multi-GPU dispatch pool (prevents MoE host sync from serializing GPUs in prefill!)
    std::vector<std::thread>             rank_workers_;
    std::mutex                           rank_mtx_;
    std::condition_variable              rank_cv_;
    std::condition_variable              rank_done_cv_;
    const std::function<void(int)> *     rank_fn_     = nullptr;
    uint64_t                             rank_gen_    = 0;
    int                                  rank_active_ = 0;
    bool                                 rank_stop_   = false;

    // Wave 4 Continuous Batching Scheduler + Paged KV Free-Page Stack
    std::vector<SlotMeta>                           slots_;
    std::vector<int32_t>                            free_pages_;
    std::thread                                     sched_thread_;
    mutable std::mutex                              sched_mtx_;
    std::condition_variable                         sched_cv_;
    std::deque<std::shared_ptr<BatchedRequest>>     pending_reqs_;
    bool                                            sched_stop_ = false;
    size_t                                          gdn_bytes_per_slot_ = 0;
    mutable std::mutex                              live_metrics_mtx_;
    LiveBatchMetrics                                live_metrics_;

    // Wave 7B: Native Multi-GPU Data-Parallel Pool (1 independent replica per GPU, ZERO PCIe AllReduce!)
    int pick_dp_replica(const std::vector<int32_t> & prompt_ids);
    std::vector<std::unique_ptr<InferenceEngine>>   dp_replicas_;
    std::vector<std::unique_ptr<std::mutex>>        dp_rep_mtx_;
    std::vector<std::unique_ptr<std::atomic<int>>>  dp_inflight_;
    std::atomic<uint64_t>                           dp_rr_{ 0 };
    mutable std::mutex                              dp_aff_mtx_;
    std::unordered_map<uint64_t, int>               dp_prefix_owner_;
    MemoryStats                                     dp_mem_stats_;
};

} // namespace rocmfpx
