#pragma once

#include "types.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdint>
#include <string>

namespace rocmfpx {

// Reusable per-GPU kernel workspace (dequant BF16 staging, rocBLAS handle, MoE sorting scratch).
struct KernelContext {
    int             device_id         = 0;
    std::string     arch_name;         // e.g. "gfx1201", "gfx1151", "gfx1100", "gfx1030"
    std::string     device_name;       // e.g. "AMD Radeon AI PRO R9700"
    int             gfx_major         = 0;
    int             gfx_minor         = 0;
    bool            is_gfx12          = false; // RDNA4 (gfx1200/1201): native WMMA i8/bf16/f16
    bool            is_gfx11          = false; // RDNA3 / Strix / Halo / Gorgon (gfx110x/115x)
    bool            is_gfx10          = false; // RDNA2 (gfx103x)
    bool            is_uma            = false; // Integrated unified-memory APU (Strix Point/Halo/Gorgon)
    bool            batch_invariant   = false; // Force identical B=1..64 kernel order for bit-exact solo==batch SHA-256 parity
    rocblas_handle  blas              = nullptr;
    uint16_t *      bf16_weight_buf   = nullptr; // Reusable BF16 scratch for streaming prefill GEMM
    size_t          bf16_weight_elems = 0;
    uint16_t *      bf16_act_buf      = nullptr; // Reusable BF16 activation scratch
    size_t          bf16_act_elems    = 0;
    float *         fwht_buf          = nullptr; // Reusable rotated activation scratch
    size_t          fwht_elems        = 0;
    int32_t *       q8_x_qs           = nullptr; // Q8_1 quantized activation int8x4 buffer [max_act / 4]
    float *         q8_x_d            = nullptr; // Q8_1 per-32-elem scales [max_act / 32]
    size_t          q8_act_elems      = 0;       // Capacity of q8_x_qs / q8_x_d in elements
    int32_t *       moe_tile_desc     = nullptr; // [max_tiles * 3]: (expert_id, entry_start, count<=4)
    int32_t *       moe_tile_desc_host = nullptr;
    size_t          moe_max_tiles     = 0;

    // Split-KV FlashAttention decode scratch (max_heads * max_T * 8 splits)
    float *         fa_split_m        = nullptr;
    float *         fa_split_l        = nullptr;
    float *         fa_split_o        = nullptr;
    uint8_t *       fa_fp8_buf        = nullptr; // Lazily-sized FP8-E4M3 prefill KV scratch (100% L3-hot!)
    size_t          fa_fp8_bytes      = 0;
    int32_t *       moe_batch_eids    = nullptr; // [512] active expert IDs for batched BF16 dequant
    int32_t *       moe_batch_eids_h  = nullptr;
    void **         moe_ptr_A_d       = nullptr; // [64] device pointer arrays for rocblas_gemm_batched_ex
    void **         moe_ptr_B_d       = nullptr;
    void **         moe_ptr_C_d       = nullptr;
    void **         moe_ptr_A_h       = nullptr;
    void **         moe_ptr_B_h       = nullptr;
    void **         moe_ptr_C_h       = nullptr;
    int32_t *       moe_batch_meta_d  = nullptr; // [64 * 2]: (off, c_e) for padded pack/unpack
    int32_t *       moe_batch_meta_h  = nullptr;

    // MoE grouped-GEMM prefill & fused-decode scratch
    int32_t *       moe_topk_ids      = nullptr; // [max_tokens * max_k]
    float *         moe_topk_weights  = nullptr; // [max_tokens * max_k]
    int32_t *       moe_expert_counts = nullptr; // [max_experts]
    int32_t *       moe_expert_offs   = nullptr; // [max_experts + 1]
    int32_t *       moe_sorted_idx    = nullptr; // [max_tokens * max_k] (packed tok*k + slot)
    int32_t *       moe_inv_idx       = nullptr; // [max_tokens * max_k] (tok*k + slot -> sorted_entry, zero-atomic!)
    float *         d_splitk_buf      = nullptr; // [16 * 8192] zero-memset Split-K partial sums (512 KB in L3!)
    int32_t *       d_sync_ctr        = nullptr; // [4096] self-resetting zero-init device atomic barriers (HIP-Graph safe!)
    float *         d_hc_sumsq        = nullptr; // [16] zero-init HC channel sum-of-squares scratch (HIP-Graph safe!)
    // Optional 512K+ per-neuron calibration Hessian accumulators (nullptr in normal inference -> zero overhead!)
    double *        calib_gu_sumsq    = nullptr; // [D]    MoE gate/up input channel E[x^2] accumulator
    double *        calib_dn_sumsq    = nullptr; // [E*FF] MoE down per-expert per-neuron E[h^2] accumulator
    uint64_t *      calib_dn_cnt      = nullptr; // [E]    MoE per-expert routing token count
    float *         moe_gathered_x    = nullptr; // [max_tokens * max_k * d_model] (lazily allocated for fallback MoE)
    size_t          moe_gathered_bytes = 0;
    float *         moe_inter_gate    = nullptr; // [max_tokens * max_k * d_ff_exp]
    size_t          moe_inter_gate_elems = 0;
    float *         moe_inter_up      = nullptr; // [max_tokens * max_k * d_ff_exp]
    float *         moe_inter_out     = nullptr; // [max_tokens * max_k * d_model]
    int32_t *       moe_counts_host   = nullptr; // pinned host copy of counts for active-expert dispatch
    int32_t *       moe_offs_host     = nullptr; // pinned host copy of offsets
    void *          moe_stage_g       = nullptr; // per-expert Tier-1 HOST_RAM DMA staging (gate)
    void *          moe_stage_u       = nullptr; // per-expert Tier-1 HOST_RAM DMA staging (up)
    void *          moe_stage_d       = nullptr; // per-expert Tier-1 HOST_RAM DMA staging (down)
    size_t          moe_stage_bytes   = 0;

    // Hand-crafted pure RDNA4 (gfx1201) AMDGPU ISA assembly module (0-spill SGPR-uniform kernels)
    hipModule_t     rdna4_asm_mod            = nullptr;
    hipFunction_t   rdna4_gemv_rocmi4_2w_fn  = nullptr;
    hipFunction_t   rdna4_moe_gu_fn          = nullptr;
    hipFunction_t   rdna4_hc_combine_fn      = nullptr;
    hipFunction_t   rdna4_moe_down_fn        = nullptr;

    bool init(int dev, size_t max_weight_elems, size_t max_act_elems, hipStream_t stream, bool need_fwht = true);
    bool init_moe(int max_tokens, int max_experts, int max_k, int d_model, int d_ff_exp);
    void destroy();
};

// 1. High-bandwidth ROCmFPX / ROCmTrellis -> BF16 stream dequantizer (supports raw & AMD_TILE16_SWIZ).
void launch_dequant_to_bf16(const void * src, uint16_t * dst_bf16,
                            TensorType type, WeightLayout layout,
                            int64_t n_rows, int64_t n_cols, hipStream_t stream);

// 2. F32 <-> BF16 / Q8_0 packed conversion & sum (47% less PCIe P2P traffic than BF16!).
void launch_f32_to_bf16(const float * src, uint16_t * dst, int64_t n, hipStream_t stream);
void launch_bf16_to_f32(const uint16_t * src, float * dst, int64_t n, hipStream_t stream);
void launch_add_bf16_f32acc(const uint16_t * a, const uint16_t * b, uint16_t * dst, int64_t n, hipStream_t stream);
void launch_f32_to_q8_packed(const float * src, uint8_t * dst_q8, int64_t n, hipStream_t stream);
void launch_q8_packed_to_f32(const uint8_t * src_q8, float * dst, int64_t n, hipStream_t stream);
void launch_add_q8_packed_to_bf16(const uint8_t * a_q8, const uint8_t * b_q8, uint16_t * dst_bf16, int64_t n, hipStream_t stream);
void launch_add_f32_q8_to_bf16(const float * local_f32, const uint8_t * local_q8, uint16_t * dst_bf16, int64_t n, hipStream_t stream);
// Direct PCIe-Gen5 Posted-Write 2-GPU Q8 AllGather & ReduceScatter (ZERO PCIe reads, ZERO hipMemcpyPeerAsync!)
void launch_p2p_q8_push(const float * src_f32, uint8_t * peer_q8,
                        uint32_t * peer_sig, const uint32_t * d_epoch,
                        int slot, int64_t n, hipStream_t stream);
void launch_p2p_q8_push_bf16(const uint16_t * src_bf16, uint8_t * peer_q8,
                             uint32_t * peer_sig, const uint32_t * d_epoch,
                             int slot, int64_t n, hipStream_t stream);
void launch_p2p_wait_unpack_f32(const uint8_t * local_q8, float * dst_f32,
                                uint32_t * local_sig, const uint32_t * d_epoch,
                                int slot, int64_t n, hipStream_t stream);
void launch_p2p_wait_add_f32_q8_to_bf16(const float * local_f32, const uint8_t * local_q8, uint16_t * dst_bf16,
                                        uint32_t * local_sig, const uint32_t * d_epoch,
                                        int slot, int64_t n, hipStream_t stream);
void launch_p2p_wait_add_bf16_q8_to_bf16(const uint16_t * local_bf16, const uint8_t * local_q8, uint16_t * dst_bf16,
                                         uint32_t * local_sig, const uint32_t * d_epoch,
                                         int slot, int64_t n, hipStream_t stream);
// Wave 9A: RDNA4 gfx12 Single-Read Per-Row FP8-E4M3 Coalesced uint4 PCIe-Gen5 Posted-Write AllGather & ReduceScatter!
void launch_p2p_fp8_push(const float * src_f32, uint8_t * peer_fp8,
                         uint32_t * peer_sig, const uint32_t * d_epoch,
                         int slot, int64_t n_rows, int64_t d_model, hipStream_t stream,
                         uint32_t * local_fp8 = nullptr, float * local_sc = nullptr);
void launch_p2p_fp8_push_bf16(const uint16_t * src_bf16, uint8_t * peer_fp8,
                              uint32_t * peer_sig, const uint32_t * d_epoch,
                              int slot, int64_t n_rows, int64_t d_model, hipStream_t stream);
void launch_p2p_wait_unpack_fp8_f32(const uint8_t * local_fp8, float * dst_f32,
                                    uint32_t * local_sig, const uint32_t * d_epoch,
                                    int slot, int64_t n_rows, int64_t d_model, hipStream_t stream,
                                    uint32_t * cache_fp8 = nullptr, float * cache_sc = nullptr);
void launch_p2p_wait_add_f32_fp8_to_bf16(const float * local_f32, const uint8_t * local_fp8, uint16_t * dst_bf16,
                                         uint32_t * local_sig, const uint32_t * d_epoch,
                                         int slot, int64_t n_rows, int64_t d_model, hipStream_t stream);
void launch_p2p_wait_add_bf16_fp8_to_bf16(const uint16_t * local_bf16, const uint8_t * local_fp8, uint16_t * dst_bf16,
                                          uint32_t * local_sig, const uint32_t * d_epoch,
                                          int slot, int64_t n_rows, int64_t d_model, hipStream_t stream);

// 3. Fused Hadamard-256 FWHT + sign flip (Prism Hadamard-256 input rotation, Wave32 register butterfly).
void launch_fwht256_f32(const float * x, const int8_t * signs, float * y,
                        int64_t n_tokens, int64_t dim, hipStream_t stream);

// 4. Unified ROCmFPX Linear Projection: Y[n_tokens, M] = X[n_tokens, K] @ W[M, K]^T
//    - Automatically applies Hadamard-256 rotation if W.has_hadamard && signs != nullptr.
//    - T == 1: Preswizzled Wave32 register-direct decode GEMV (zero dequant scratch, max GDDR BW!).
//    - T >= 2: Stream-dequant W -> BF16 + rocBLAS BF16 WMMA Tensor-Core GEMM (10-18k tok/s prefill!).
bool linear_uses_q8(const KernelContext & kctx, const DeviceTensor & W, int64_t n_tokens);
bool linear_uses_fwht_perrow(const KernelContext & kctx, const DeviceTensor & W, int64_t n_tokens);
bool linear_uses_fp8_perrow(const KernelContext & kctx, const DeviceTensor & W, int64_t n_tokens);

void launch_linear(KernelContext & kctx,
                   const DeviceTensor & W,
                   const float * X_f32,
                   float * Y_f32,
                   int64_t n_tokens,
                   const int8_t * hadamard_signs,
                   hipStream_t stream,
                   bool accumulate = false,
                   bool reuse_q8 = false,
                   bool out_bf16 = false);

// Fused T=1 dual GEMV (e.g. w_k + w_v in ONE launch saturating all 64 CUs!). Returns false to fallback.
bool launch_linear_pair_t1(KernelContext & kctx,
                           const DeviceTensor & W1, const DeviceTensor & W2,
                           const float * X_f32, float * Y1, float * Y2,
                           bool reuse_q8, hipStream_t stream);

// Wave 11L: Single-launch Batched Grouped GEMM for T=1..16 (e.g. DeepSeek-V4.1 4/8-group w_o_a)!
// Takes group-major X [G, T, K], quantizes ONCE, computes ALL G groups in 1 kernel launch,
// and writes DIRECTLY to token-major Y [T, G * M_g] (eliminates G-1 GEMMs, G-1 quantizes, and transpose!).
bool launch_linear_grouped_t16(KernelContext & kctx,
                               const DeviceTensor * W_groups,
                               int n_groups,
                               const float * X_group_major,
                               float * Y_token_major,
                               int64_t n_tokens,
                               hipStream_t stream);

// 5. Fused SwiGLU MLP / Gate+Up projection:
//    Out = SiLU(X @ W_gate^T) * (X @ W_up^T)
void launch_fused_gate_up_silu(KernelContext & kctx,
                               const DeviceTensor & W_gate,
                               const DeviceTensor & W_up,
                               const float * X_f32,
                               float * out_f32,
                               float * scratch_up,
                               int64_t n_tokens,
                               const int8_t * hadamard_signs,
                               hipStream_t stream);

// 6. Token-Sorted Grouped-GEMM MoE (Prefill T >= 16) + Fast Active-Expert MoE (Decode T = 1..15):
//    Computes Router -> Softmax -> Top-K -> Gate/Up/SiLU -> Down -> Weighted Sum!
bool launch_moe_ffn(KernelContext & kctx,
                    const DeviceTensor & W_router,
                    const DeviceTensor & W_gate_exps,
                    const DeviceTensor & W_up_exps,
                    const DeviceTensor & W_down_exps,
                    const float * X_f32,
                    float * Y_f32,
                    int64_t n_tokens,
                    int n_experts,
                    int n_expert_used,
                    const int8_t * hadamard_signs_in,
                    const int8_t * hadamard_signs_down,
                    bool norm_topk_prob,
                    hipStream_t stream,
                    bool reuse_q8 = false,
                    const DeviceTensor * W_gate_shexp = nullptr,
                    const DeviceTensor * W_up_shexp = nullptr,
                    const DeviceTensor * W_down_shexp = nullptr,
                    const float * w_router_shexp = nullptr,
                    const float * exp_probs_b = nullptr,
                    bool use_sigmoid = false,
                    float routed_scaling_factor = 1.0f,
                    float swiglu_limit = 0.0f,
                    int moe_n_group = 1,
                    int moe_topk_group = 1,
                    const float * X_router = nullptr,
                    const float * exp_probs_scale = nullptr,
                    bool use_geglu = false,
                    float * hc_res_combine = nullptr,
                    const float * hc_inject = nullptr,
                    int hc_count = 0,
                    bool * out_hc_combined_partsq = nullptr,
                    bool out_bf16 = false,
                    bool * out_moe_deferred_reduce = nullptr,
                    const uint16_t * W_router_bf16 = nullptr);

// 6b. Exact-BF16 check & lossless pack for F32 MoE router weights (returns true iff all low-16 bits == 0).
bool launch_check_and_pack_f32_to_bf16_exact(const float * src_f32, uint16_t * dst_bf16,
                                             int64_t n_elems, hipStream_t stream);

// 7. Embedding lookup (supports Q6_K, Q8_0, Q8_0_ROCMFPX, Q4_0_ROCMI4, Q4_T/Q3_T/Q2_T, F16, BF16, F32).
void launch_embed_lookup(const DeviceTensor & embd, const int32_t * token_ids_dev,
                         float * out_f32, int64_t n_tokens, hipStream_t stream);

// 8. RMSNorm (supports standard w and Gemma/Qwen3.5/Qwen4-style (1 + w) or pre-baked w).
void launch_rmsnorm(const float * x, const float * w, float * y,
                    int64_t n_tokens, int64_t dim, float eps, bool add_one, hipStream_t stream);

// 9. Fused Residual Add + RMSNorm.
void launch_add_f32(const float * a, const float * b, float * out, int64_t n, hipStream_t stream);
void launch_mul_silu_f32(const float * gate, const float * up, float * out, int64_t n, hipStream_t stream);
void launch_mul_sigmoid_f32(const float * x, const float * gate, float * out, int64_t n, hipStream_t stream);

// 10. Split QG [n_tokens, n_head * 2 * head_dim] -> Q [n_tokens, n_head, head_dim] + G [n_tokens, n_head * head_dim].
void launch_split_qg(const float * qg, float * q, float * g,
                     int64_t n_tokens, int64_t n_head, int64_t head_dim, hipStream_t stream);

// 11. Per-head RMSNorm + Partial/Full NeoX RoPE + KV Cache write (FP16 KV & Q8_0 per-32 KV).
void launch_head_rmsnorm(float * x, const float * w,
                         int64_t n_tokens, int64_t n_heads, int64_t head_dim, float eps, hipStream_t stream,
                         bool add_one = false);
void launch_rope_and_kv_store(float * q, float * k, const float * v,
                              uint16_t * k_cache, uint16_t * v_cache,
                              int64_t n_tokens, int64_t pos_start,
                              int64_t n_head, int64_t n_head_kv,
                              int64_t head_dim, int64_t rope_dim, float freq_base,
                              int64_t max_seq, hipStream_t stream,
                              const int32_t * d_pos = nullptr,
                              const float * q_norm_w = nullptr,
                              const float * k_norm_w = nullptr,
                              float norm_eps = 1e-6f,
                              bool kv_ring = false,
                              const float * qg_src = nullptr);
void launch_rope_and_kv_store_q8(float * q, float * k, const float * v,
                                 int8_t * k_q, uint16_t * k_s,
                                 int8_t * v_q, uint16_t * v_s,
                                 int64_t n_tokens, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim, int64_t rope_dim, float freq_base,
                                 int64_t max_seq, hipStream_t stream,
                                 const int32_t * d_pos = nullptr,
                                 const float * q_norm_w = nullptr,
                                 const float * k_norm_w = nullptr,
                                 float norm_eps = 1e-6f,
                                 const float * qg_src = nullptr,
                                 bool v_is_q4 = false);

// 12. FlashAttention-2 (Fused FP16-WMMA prefill + Batched-T Split-KV decode/spec-verify; FP16 & Q8_0 KV).
void launch_flash_attention(const float * q, const uint16_t * k_cache, const uint16_t * v_cache,
                            float * out, int64_t n_tokens, int64_t pos_start,
                            int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                            int64_t max_seq, float scale, hipStream_t stream,
                            const int32_t * d_pos = nullptr,
                            KernelContext * kctx = nullptr,
                            const float * attn_gate = nullptr,
                            int64_t gate_head_stride = 0,
                            bool quant_out_q8 = false,
                            bool * out_q8_ready = nullptr,
                            bool * out_gate_applied = nullptr);
void launch_flash_attention_q8(const float * q,
                               const int8_t * k_q, const uint16_t * k_s,
                               const int8_t * v_q, const uint16_t * v_s,
                               float * out, int64_t n_tokens, int64_t pos_start,
                               int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                               int64_t max_seq, float scale, hipStream_t stream,
                               const int32_t * d_pos = nullptr,
                               KernelContext * kctx = nullptr,
                               const float * attn_gate = nullptr,
                               int64_t gate_head_stride = 0,
                               bool quant_out_q8 = false,
                               bool * out_q8_ready = nullptr,
                               bool * out_gate_applied = nullptr,
                               bool v_is_q4 = false);

// 13. Gated DeltaNet (GDN) kernels for Qwen3.5 / Qwen3.8 / Qwen4:
//     - Causal depthwise Conv1D (d_conv=4) + SiLU + rolling conv state update (+ optional step-history snapshots!)
//     - L2 norm + GDN recurrent state update (+ optional step-history snapshots for zero-replay spec rollback!)
//     - Gated RMSNorm (RMSNorm(out, ssm_norm) * SiLU/Sigmoid(z))
void launch_ssm_conv1d_silu(const float * qkv_mixed, const float * conv_w,
                            float * conv_state, float * conv_out,
                            int64_t n_tokens, int64_t conv_dim, int64_t d_conv, hipStream_t stream,
                            float * conv_state_hist = nullptr, int max_hist_steps = 0,
                            int64_t qkv_stride = 0,
                            int64_t l2_n_k_heads = 0, int64_t l2_head_dim = 0, float l2_eps = 1e-6f);
void launch_gdn_gates(const float * alpha, const float * beta,
                      const float * ssm_dt, const float * ssm_a,
                      float * out_g, float * out_beta,
                      int64_t n_tokens, int64_t n_v_heads, hipStream_t stream,
                      bool interleaved_ba = false, float alpha_ratio = 1.0f);
// Fused T=1..16 Split-K (SK=16) w_ssm_ba + GDN gates (64 blocks saturating all 64 CUs!).
bool launch_gdn_ba_gates_t1(KernelContext & kctx, const DeviceTensor & W_ba,
                            const float * X_norm, const float * ssm_dt, const float * ssm_a,
                            float * out_g, float * out_beta, int64_t n_v_heads,
                            bool reuse_q8, hipStream_t stream, int64_t n_tokens = 1,
                            float alpha_scale = 0.0f);
void launch_gdn_step(const float * conv_out, const float * g_in, const float * beta_in,
                     float * ssm_state, float * out,
                     int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads,
                     int64_t head_dim, float eps, hipStream_t stream,
                     float * ssm_state_hist = nullptr, int max_hist_steps = 0,
                     KernelContext * kctx = nullptr, bool qk_already_normed = false);
// Fused T=1 Conv1D + SiLU + Q/K L2-Norm + Race-Free Conv-State Update + 4-Col Exact-FP32 GDN Step!
bool launch_gdn_conv1d_step_t1(KernelContext & kctx,
                               const float * qkv_mixed, const float * conv_w, float * conv_state,
                               const float * g_in, const float * beta_in,
                               float * ssm_state, float * out,
                               int64_t n_k_heads, int64_t n_v_heads, int64_t head_dim,
                               int64_t d_conv, int64_t qkv_stride, float eps, hipStream_t stream,
                               const float * w_ssm_norm = nullptr, const float * z_in = nullptr,
                               bool use_sigmoid_gate = false, bool fuse_norm_q8 = false,
                               const uint8_t * w_ba = nullptr, const float * x_norm = nullptr,
                               const float * ssm_dt = nullptr, const float * ssm_a = nullptr,
                               int64_t ba_K = 0, float scale_b = 0.0f, float scale_a = 0.0f);
// Fused Prefill Conv1D (d_conv=4) + SiLU + Q/K L2-Norm + WY Pack + WMMA Chunked GDN (ZERO d_conv_out DRAM!)
bool launch_gdn_conv1d_wy_prefill(KernelContext & kctx,
                                  const float * qkv_mixed, const float * conv_w, float * conv_state,
                                  const float * g_in, const float * beta_in,
                                  float * ssm_state, float * out,
                                  int64_t n_tokens, int64_t n_k_heads, int64_t n_v_heads,
                                  int64_t head_dim, int64_t d_conv, int64_t qkv_stride, float eps,
                                  hipStream_t stream, bool qkv_is_bf16 = false);
void launch_gated_rmsnorm(const float * x, const float * w, const float * z, float * out,
                          int64_t n_tokens, int64_t n_heads, int64_t head_dim, float eps,
                          bool use_sigmoid_gate, hipStream_t stream,
                          int64_t z_stride = 0, KernelContext * q8_kctx = nullptr,
                          bool fwht_perrow = false, const int8_t * fwht_signs = nullptr,
                          bool z_is_bf16 = false, bool fp8_perrow = false);

// 14. Hyper-Connections (Qwen4 / DeepSeek-V4) + Merged GDN Split + Shared-Expert Gate
void launch_hc_init(const float * embd, float * res_hc, int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
void launch_hc_norm(const float * res_hc, const float * w_norm, float * xn,
                    int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream);
void launch_hc_split_silu(const float * lo_inj, float * lo, float * inject,
                          int64_t n_tokens, int64_t lr_dim, int hc, bool has_inject, hipStream_t stream,
                          float inj_ratio = 1.0f);
void launch_hc_pre_mix(const float * xn, const float * gate, float * mixed,
                       int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
void launch_hc_combine(float * res_hc, const float * block_out, const float * inject,
                       int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
bool launch_hc_mix_fast(KernelContext & kctx, const float * res_hc,
                        const DeviceTensor & w_norm, const DeviceTensor & w_down, const DeviceTensor & w_up,
                        bool has_inject, int64_t n_tokens, int64_t d_model, int hc, int64_t lr_dim, float eps,
                        float * d_hc_xn, float * d_hc_lo_inj, float * d_hc_lo, float * d_hc_inject,
                        float * d_hc_gate, float * out_mixed, hipStream_t stream,
                        bool norm_q8_ready = false, bool norm_bf16_ready = false,
                        uint16_t * out_mixed_bf16 = nullptr,
                        const DeviceTensor * w_inject = nullptr,
                        float inj_scale = 0.0f,
                        bool norm_partsq_ready = false,
                        bool norm_fp8_ready = false);
// Fused HC Combine + Next Sub-Layer HC RMSNorm -> xn + Q8 (eliminates 80 k_hc_norm_to_q8 launches/tok!).
bool launch_hc_combine_norm_q8(KernelContext & kctx, float * res_hc, const float * block_out,
                               const float * inject, const float * w_next_norm, float * next_xn,
                               int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream);
// Fused Prefill HC Combine + Next Sub-Layer HC RMSNorm -> xn_bf16 or xn_fp8 (eliminates 80 res_hc DRAM passes in prefill!).
bool launch_hc_combine_norm_bf16(float * res_hc, const float * block_out,
                                 const float * inject, const float * w_next_norm, uint16_t * next_xn_bf16,
                                 int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream,
                                 const uint16_t * block_out_bf16 = nullptr, bool out_fp8 = false);
void launch_hc_combine_bf16_in(float * res_hc, const uint16_t * block_out_bf16, const float * inject,
                               int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
// Direct PCIe-P2P 2-GPU Fused 1x Posted-Write Push + Local Spin + HC Combine (+ optional next HC RMSNorm -> xn + Q8) for T=1..64!
// 100% HIP-Graph capturable across both GPUs via uncached SCOPE_SYS per-(slot, tok) atomic flags (ZERO PCIe reads!).
bool launch_p2p_hc_combine_norm_q8(KernelContext & kctx,
                                   const float * self_buf, const float * self_recv, float * peer_recv,
                                   uint32_t * self_sig, uint32_t * peer_sig,
                                   const uint32_t * d_epoch, int slot, int rank,
                                   float * res_hc, const float * inject,
                                   const float * w_next_norm, float * next_xn,
                                   int64_t n_tokens, int64_t d_model, int hc, float eps, hipStream_t stream,
                                   const float * moe_entry_out = nullptr,
                                   const float * moe_topk_weights = nullptr,
                                   const float * moe_shexp_gate = nullptr,
                                   int moe_top_k = 0);
// Fused T=1..16 Split-K (SK=4) Output Projection + HC Combine (+ optional next HC RMSNorm -> xn + Q8!).
bool launch_linear_splitk_hc_combine(KernelContext & kctx, const DeviceTensor & W,
                                     const float * X_f32, float * res_hc, const float * inject,
                                     int64_t d_model, int hc, bool reuse_q8, hipStream_t stream,
                                     const float * w_next_norm = nullptr, float * next_xn = nullptr,
                                     float eps = 1e-6f, int64_t n_tokens = 1,
                                     const int8_t * hadamard_signs = nullptr,
                                     bool * out_partsq_ready = nullptr);
// Mega-Fused Shared Expert (Gate+Up Split-K -> Reduce+SiLU+Q8 -> Down*Gate += dst) for T=1..16!
void launch_shexp_fast(KernelContext & kctx,
                       const DeviceTensor & W_gate, const DeviceTensor & W_up, const DeviceTensor & W_down,
                       const float * w_router_shexp, const float * X_norm,
                       float * scratch_a, float * scratch_b, float * scratch_out,
                       float * dst_proj_out, int64_t n_tokens,
                       const int8_t * signs_in, const int8_t * signs_down,
                       bool add_to_dst, bool reuse_q8, hipStream_t stream,
                       float swiglu_limit = 0.0f, bool out_bf16 = false);
void launch_split_qkv_gate(const float * qkvz, float * qkv, float * z,
                           int64_t n_tokens, int64_t qkv_dim, int64_t z_dim, hipStream_t stream);
void launch_split_ba(const float * ba, float * beta, float * alpha,
                     int64_t n_tokens, int64_t n_heads, hipStream_t stream);
void launch_shexp_gate_add(const float * x_norm, const float * w_gate_shexp,
                           const float * shexp_out, float * dst,
                           int64_t n_tokens, int64_t d_model, hipStream_t stream);

// 14b. Per-Layer Embeddings (PLE) Gate + Dilated Causal Conv1D + Residual Add (Qwen4)
void launch_ple_gate_value(const float * key_n, const float * query_n, const float * value,
                           float * gated_out, int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
void launch_ple_conv_silu_add(const float * norm_gated, const float * gated,
                              const void * conv_w, TensorType conv_w_type,
                              float * conv_state, float * res_hc,
                              int64_t n_tokens, int64_t hc_dim, int kern, int dil, hipStream_t stream,
                              float * conv_state_hist = nullptr, int max_hist_steps = 0);

// 14c. MTP (Multi-Token Prediction) & Fast Draft LM Head Helpers
void launch_mtp_eh_concat(const float * e_norm, const float * h_norm, float * eh_out,
                          int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
void launch_quant_bf16_to_rocmi4_swiz(const uint16_t * src_bf16, uint8_t * dst_swiz,
                                      int64_t n_rows, int64_t n_cols, hipStream_t stream);
void launch_quant_bf16_to_q8_swiz(const uint16_t * src_bf16, uint8_t * dst_swiz,
                                  int64_t n_rows, int64_t n_cols, hipStream_t stream);
void launch_quant_bf16_to_rocmfp6_swiz(const uint16_t * src_bf16, uint8_t * dst_swiz,
                                       int64_t n_rows, int64_t n_cols, hipStream_t stream);
void launch_p2p_push_q8(const int32_t * src_qs, const float * src_d,
                        int32_t * peer_qs, float * peer_d,
                        int64_t n_qs, int64_t n_d, hipStream_t stream);

// 14d. DFlash2 Block-Diffusion Drafter Helpers (Target Feature Capture, Dynamic Conv, Non-Causal Sliding Attn, Top-K)
void launch_hc_mean_capture(const float * res_hc, float * dst_feats,
                            int64_t n_tokens, int64_t d_model, int hc,
                            int slot, int n_slots, hipStream_t stream);
void launch_dflash2_conv(const float * x, const float * dyn, const float * base_kernel,
                         float * out, int64_t B, int64_t D,
                         int k_size, int group_size, int side, hipStream_t stream,
                         int blk_stride = 0);
void launch_rmsnorm_to_q8(KernelContext & kctx, const float * x, const float * w, float * y,
                          int64_t n_tokens, int64_t dim, float eps, hipStream_t stream);
void launch_dflash2_conv_to_q8(KernelContext & kctx, const float * x, const float * dyn,
                               const float * base_kernel, int64_t B, int64_t D,
                               int k_size, int group_size, int blk_stride, hipStream_t stream);
void launch_dflash2_conv_add_rmsnorm_to_q8(KernelContext & kctx, const float * x, const float * dyn,
                                           const float * base_kernel, float * h_res,
                                           const float * w_next_norm, float * out_hn,
                                           int64_t B, int64_t D, int k_size, int group_size,
                                           int blk_stride, float eps, hipStream_t stream);
bool launch_wmma_gate_up_silu_to_q8(KernelContext & kctx, const DeviceTensor & W_gate, const DeviceTensor & W_up,
                                    int32_t * out_qs, float * out_d, int64_t n_tokens, hipStream_t stream);
void launch_dflash2_qk_norm_rope(float * q, float * k,
                                 const float * q_norm_w, const float * k_norm_w,
                                 int64_t B, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim, float freq_base, float norm_eps,
                                 hipStream_t stream,
                                 const int32_t * d_pos = nullptr,
                                 int blk_stride = 0,
                                 int64_t qkv_stride = 0);
void launch_dflash2_attn(const float * q_blk,
                         const uint16_t * k_ctx, const uint16_t * v_ctx,
                         const float * k_blk, const float * v_blk,
                         float * out, int64_t B, int64_t ctx_len, int64_t sliding_window,
                         int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                         int64_t max_seq, float scale, hipStream_t stream,
                         KernelContext * kctx = nullptr,
                         const int32_t * d_ctx_meta = nullptr,
                         bool is_causal = false);
void launch_dflash2_attn_batched(const float * q_blk,
                                 const uint16_t * k_ctx_slots, const uint16_t * v_ctx_slots,
                                 const float * k_blk, const float * v_blk,
                                 float * out, int C, int B_blk,
                                 const int32_t * d_slot_ids, const int32_t * d_slot_ctx, const int32_t * d_slot_ring,
                                 int64_t sliding_window, int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim, int64_t max_seq, float scale,
                                 hipStream_t stream, KernelContext * kctx, bool is_causal = false,
                                 int64_t qkv_stride = 0);
void launch_dflash2_rope_kv_store_batched(float * k, const float * v,
                                          uint16_t * k_ctx_slots, uint16_t * v_ctx_slots,
                                          int64_t n_tokens, const int32_t * d_slot_ids, const int32_t * d_pos,
                                          int single_slot_id, int64_t single_pos_start,
                                          int64_t n_head_kv, int64_t head_dim, float freq_base,
                                          int64_t kv_cap, const float * k_norm_w, float norm_eps,
                                          hipStream_t stream, int64_t kv_stride = 0);

// Wave 9L-1: Packed multi-segment GDN Conv1D+SiLU+L2Norm + 4-col Exact FP32 Recurrence (1 launch for all N<=16 segments!)
struct PackedGdnSegs {
    int     n_segs;
    int32_t tok_off[16];
    int32_t len[16];
    float * conv_ptrs[16];
    float * ssm_ptrs[16];
};
bool launch_gdn_packed_prefill(const float * qkv_mixed, const float * conv_w,
                               const float * g_in, const float * beta_in,
                               float * conv_out, float * out,
                               const PackedGdnSegs & segs,
                               int64_t n_k_heads, int64_t n_v_heads,
                               int64_t head_dim, int64_t d_conv, int64_t qkv_stride,
                               float eps, hipStream_t stream);
void launch_gather_rows_f32(const float * src, float * dst, const int32_t * d_indices,
                            int n_rows, int64_t row_elems, hipStream_t stream);
void launch_apply_penalties_f32(float * logits, int64_t n_rows, int64_t vocab_local, int64_t vocab_offset,
                                const int32_t * pen_ids, const int32_t * pen_cnts, int n_pen,
                                float rep_pen, float pres_pen, float freq_pen, hipStream_t stream);
void launch_topk_f32(const float * logits, int32_t * out_ids, float * out_vals,
                     int64_t n_slots, int64_t vocab_size, int top_k,
                     hipStream_t stream, KernelContext * kctx = nullptr);

// 15. GPU-resident Argmax & Top-2 (zero full-vocab D2H copy during greedy decode, MTP, & DSpark!).
void launch_argmax_f32(const float * logits, int32_t * out_ids, float * out_vals,
                       int64_t n_tokens, int64_t vocab_size, hipStream_t stream,
                       KernelContext * kctx = nullptr);
void launch_top2_f32(const float * logits, int32_t * out_ids2, float * out_vals2,
                     int64_t n_tokens, int64_t vocab_size, hipStream_t stream,
                     KernelContext * kctx = nullptr);

// 15b. Clean-Room Two-Stage 2-Bit LM-Head Screen + 64-CU Parallel Shortlist + Exact Q6_K Rescore.
struct LmHead2StageState {
    uint8_t *  d_q2s        = nullptr; // [M/16, K/64, 288] AMD_TILE16_SWIZ 2-bit symmetric screening weights
    uint32_t * d_max_u32    = nullptr; // [1] ordered-float atomicMax (self-reset to 0)
    uint32_t * d_hist       = nullptr; // [2048] GL2 histogram (self-reset to 0)
    int32_t *  d_done_ctr   = nullptr; // [1] self-resetting 64-block barrier counter
    int32_t *  d_thresh_bin = nullptr; // [1] selected threshold bin
    int32_t *  d_cand_cnt   = nullptr; // [1] number of emitted shortlist candidates
    int32_t *  d_cand_ids   = nullptr; // [1024] candidate vocab IDs
    float *    d_cand_vals  = nullptr; // [1024] exact rescored logits
    int64_t    M            = 0;
    int64_t    K            = 0;
    int        k_target     = 512;
};

void launch_build_lmhead_q2s_from_q6k_swiz(const uint8_t * W_q6k_swiz, uint8_t * W_q2s_out,
                                           int64_t M, int64_t K, hipStream_t stream);
bool launch_lmhead_2stage_t1(KernelContext & kctx, const DeviceTensor & W_exact,
                             const LmHead2StageState & st2, const float * X_f32,
                             float * logits_out, int32_t * argmax_id, float * argmax_val,
                             float softcap, hipStream_t stream, bool reuse_q8);
bool launch_lmhead_2stage_top2_t1(KernelContext & kctx, const DeviceTensor & W_exact,
                                  const LmHead2StageState & st2, const float * X_f32,
                                  float * logits_out, int32_t * out_ids2, float * out_vals2,
                                  float softcap, hipStream_t stream, bool reuse_q8);
// Exact FP32 Cross-Entropy Negative Log-Likelihood per token for built-in Perplexity eval.
void launch_nll_from_logits_f32(const float * logits, const int32_t * targets, float * out_nll,
                                int64_t n_tokens, int64_t vocab_size, hipStream_t stream);
// Exact per-rank FP64 log-sum-exp & argmax summary for /v1/completions logprobs (single-GPU & TP-sharded LM head).
// Writes 4 floats per token to out_stats4[tok*4 + 0..3]: {local_max, local_sum_exp, tgt_logit, int_as_float(global_top_id)}.
void launch_logprobs_shard_f32(const float * logits, const int32_t * targets, float * out_stats4,
                               int64_t n_tokens, int64_t vocab_local, int64_t vocab_offset,
                               hipStream_t stream);

// 16. Universal Architecture Kernels: QKV Bias, Gemma2/3 (GeGLU, Softcap, Scale, SWA),
//     Scaled RoPE (Linear / Llama-3 / YaRN / Interleaved), DeepSeek MLA (Compressed KV + Matrix Absorption),
//     and Tencent HY4 (iHC Independent Hyper-Connections, Gated MLA, Learnable Sink, Clamped SwiGLU).
struct RopeScalingParams {
    uint32_t scaling_type          = 0;        // 0=NONE, 1=LINEAR, 2=LLAMA3, 3=YARN, 4=PROPORTIONAL
    float    freq_base             = 10000.0f;
    float    factor                = 1.0f;
    uint32_t orig_ctx              = 0;
    float    low_freq_factor       = 1.0f;
    float    high_freq_factor      = 4.0f;
    float    beta_fast             = 32.0f;
    float    beta_slow             = 1.0f;
    float    partial_rotary_factor = 1.0f;     // Proportional RoPE active fraction (e.g. 0.25 on Gemma 4 global)
    bool     interleaved           = false;    // false=Neox (d, d+half), true=Interleaved (2d, 2d+1)
};

void launch_add_bias_f32(float * x, const void * bias, TensorType bias_type,
                         int64_t n_tokens, int64_t dim, hipStream_t stream);
void launch_scale_f32(float * x, float scale, int64_t n, hipStream_t stream);
void launch_geglu_f32(const float * gate, const float * up, float * out, int64_t n, hipStream_t stream);
void launch_swiglu_clamped_f32(const float * gate, const float * up, float * out,
                               int64_t n, float limit, hipStream_t stream);
void launch_softcap_f32(float * x, float cap, int64_t n, hipStream_t stream);

void launch_rope_scaled_kv_store(float * q, float * k, const float * v,
                                 uint16_t * k_cache, uint16_t * v_cache,
                                 int64_t n_tokens, int64_t pos_start,
                                 int64_t n_head, int64_t n_head_kv,
                                 int64_t head_dim_k, int64_t head_dim_v, int64_t rope_dim,
                                 const RopeScalingParams & rp, int64_t max_seq, hipStream_t stream,
                                 const int32_t * d_pos = nullptr,
                                 const float * q_norm_w = nullptr,
                                 const float * k_norm_w = nullptr,
                                 float norm_eps = 1e-6f,
                                 bool norm_add_one = false,
                                 bool v_norm_no_weight = false,
                                 bool kv_ring = false);

// General FlashAttention over FP16 KV cache supporting sliding_window, kv_ring, attn_logit_softcap,
// per-head learnable_sink_param, GQA Split-KV decode, WMMA tiled prefill, and arbitrary head_dim_k/v (all AMD archs).
void launch_attention_general_f16(const float * q, const uint16_t * k_cache, const uint16_t * v_cache,
                                  float * out, int64_t n_tokens, int64_t pos_start,
                                  int64_t n_head, int64_t n_head_kv,
                                  int64_t head_dim_k, int64_t head_dim_v,
                                  int64_t max_seq, float scale,
                                  int64_t sliding_window, float attn_softcap,
                                  const float * attn_sink, hipStream_t stream,
                                  const int32_t * d_pos = nullptr,
                                  bool kv_ring = false,
                                  KernelContext * kctx = nullptr);

// DeepSeek-V2/V3/R1 & Tencent HY4 MLA: rotate Q_rope + K_rope & write compressed [c_kv | k_pe] FP16 KV cache.
void launch_mla_rope_and_kv_store(float * q_full, float * kv_a,
                                  const float * kv_a_norm_w, float norm_eps,
                                  uint16_t * kv_mla_cache,
                                  int64_t n_tokens, int64_t pos_start,
                                  int64_t n_head, int64_t qk_nope_dim,
                                  int64_t kv_lora_rank, int64_t qk_rope_dim,
                                  const RopeScalingParams & rp, int64_t max_seq,
                                  hipStream_t stream, const int32_t * d_pos = nullptr);

// DeepSeek-V2/V3/R1 & Tencent HY4 Matrix-Absorption MLA Attention (57x smaller compressed KV cache,
// supports sliding_window, attn_softcap, learnable_sink, and fused HY4 gated_mla sigmoid gate!).
void launch_mla_absorb_attention_f16(KernelContext & kctx,
                                     const float * q_full,
                                     const uint16_t * kv_mla_cache,
                                     const DeviceTensor & W_kv_b,
                                     float * out_f32,
                                     int64_t n_tokens, int64_t pos_start,
                                     int64_t n_head, int64_t qk_nope_dim,
                                     int64_t kv_lora_rank, int64_t qk_rope_dim,
                                     int64_t v_head_dim, int64_t max_seq,
                                     float scale, int64_t sliding_window,
                                     float attn_softcap, const float * attn_sink,
                                     const float * mla_gate_f32,
                                     hipStream_t stream, const int32_t * d_pos = nullptr);

// Tencent HY4 Independent Hyper-Connections (iHC): pre-mix, post-add, and final output collapse head.
void launch_ihc_apply_pre(const float * res_hc, const float * mixes_2hc,
                          const float * scale_2, const float * base_2hc,
                          float * h_out, float * post_gates_out,
                          int64_t n_tokens, int64_t d_model, int hc,
                          float norm_eps, float hc_eps, float hc_magnitude,
                          hipStream_t stream);
void launch_ihc_post_add(float * res_hc, const float * sub_out, const float * post_gates,
                         int64_t n_tokens, int64_t d_model, int hc, hipStream_t stream);
void launch_ihc_apply_head(const float * res_hc, const float * mixes_hc,
                           const float * scale_1, const float * base_hc,
                           float * h_out, int64_t n_tokens, int64_t d_model, int hc,
                           float norm_eps, float hc_eps, hipStream_t stream);

// DeepSeek-V3 group-limited Top-K router (exposed for direct unit testing & MoE dispatch).
void launch_moe_topk_group_limited(const float * router_logits, int32_t * topk_ids, float * topk_weights,
                                   int32_t * expert_counts, int n_tokens, int n_experts, int k_used,
                                   int n_group, int topk_group, bool norm_topk_prob,
                                   const float * exp_probs_b, bool use_sigmoid, float routed_scale,
                                   hipStream_t stream);

// 18. Wave 4 Concurrent Serving Kernels (Paged KV Pool PAGE_SIZE=16, Batched Exact-FP32 GDN & PLE,
//     0-ULP Bit-Exact across B = 1..64 on gfx1201 and portable RDNA2/RDNA3/Strix/Halo/Gorgon!).
static constexpr int KV_PAGE_SIZE = 16;

void launch_rope_kv_store_paged(float * q, float * k, const float * v,
                                void * k_pool, uint16_t * k_s_pool,
                                void * v_pool, uint16_t * v_s_pool,
                                bool kv_is_q8,
                                const int32_t * page_table, int64_t max_pages_per_slot,
                                const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                int64_t single_slot_id, int64_t pos_start,
                                int64_t n_tokens, int64_t n_head, int64_t n_head_kv,
                                int64_t head_dim, int64_t rope_dim, float freq_base,
                                hipStream_t stream,
                                const float * q_norm_w = nullptr,
                                const float * k_norm_w = nullptr,
                                float norm_eps = 1e-6f,
                                const float * qg_src = nullptr,
                                int64_t qkv_tok_stride = 0);

void launch_paged_kv_gather_layer(const void * k_pool, const uint16_t * k_s_pool,
                                  const void * v_pool, const uint16_t * v_s_pool,
                                  void * k_dst, uint16_t * k_s_dst,
                                  void * v_dst, uint16_t * v_s_dst,
                                  bool kv_is_q8,
                                  const int32_t * page_table, int64_t max_pages_per_slot,
                                  int64_t slot_id, int64_t kv_len, int64_t dst_max_seq,
                                  int64_t n_head_kv, int64_t head_dim,
                                  hipStream_t stream,
                                  int64_t head_dim_v = 0);

void launch_rope_scaled_kv_store_paged(float * q, float * k, const float * v,
                                       uint16_t * k_pool, uint16_t * v_pool,
                                       const int32_t * page_table, int64_t max_pages_per_slot,
                                       const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                       int64_t single_slot, int64_t pos_start,
                                       int64_t n_tokens, int64_t n_head, int64_t n_head_kv,
                                       int64_t head_dim_k, int64_t head_dim_v, int64_t rope_dim,
                                       const RopeScalingParams & rp, hipStream_t stream,
                                       const float * q_norm_w = nullptr,
                                       const float * k_norm_w = nullptr,
                                       float norm_eps = 1e-6f,
                                       bool norm_add_one = false,
                                       bool v_norm_no_weight = false);

void launch_attention_general_f16_paged(const float * q, const uint16_t * k_pool, const uint16_t * v_pool,
                                        const int32_t * page_table, int64_t max_pages_per_slot,
                                        const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                        float * out, int64_t B,
                                        int64_t n_head, int64_t n_head_kv,
                                        int64_t head_dim_k, int64_t head_dim_v,
                                        float scale, int64_t sliding_window, float attn_softcap,
                                        const float * attn_sink, hipStream_t stream,
                                        KernelContext * kctx);

void launch_mla_rope_and_kv_store_paged(float * q_full, float * kv_a,
                                        const float * kv_a_norm_w, float norm_eps,
                                        uint16_t * kv_mla_pool,
                                        const int32_t * page_table, int64_t max_pages_per_slot,
                                        const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                        int64_t single_slot, int64_t pos_start,
                                        int64_t n_tokens, int64_t n_head, int64_t qk_nope_dim,
                                        int64_t kv_lora_rank, int64_t qk_rope_dim,
                                        const RopeScalingParams & rp, hipStream_t stream);

void launch_paged_mla_kv_gather_layer(const uint16_t * kv_mla_pool, uint16_t * kv_scratch,
                                      const int32_t * page_table, int64_t max_pages_per_slot,
                                      int64_t slot_id, int64_t kv_len, int64_t kv_dim,
                                      hipStream_t stream);

void launch_mla_absorb_attention_f16_paged(KernelContext & kctx,
                                           const float * q_full,
                                           const uint16_t * kv_mla_pool,
                                           const int32_t * page_table, int64_t max_pages_per_slot,
                                           const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                           const DeviceTensor & W_kv_b,
                                           float * out_f32, int64_t B,
                                           int64_t n_head, int64_t qk_nope_dim,
                                           int64_t kv_lora_rank, int64_t qk_rope_dim,
                                           int64_t v_head_dim, float scale,
                                           int64_t sliding_window, float attn_softcap,
                                           const float * attn_sink, const float * mla_gate_f32,
                                           hipStream_t stream);

void launch_flash_attention_paged(const float * q,
                                  const void * k_pool, const uint16_t * k_s_pool,
                                  const void * v_pool, const uint16_t * v_s_pool,
                                  bool kv_is_q8,
                                  const int32_t * page_table, int64_t max_pages_per_slot,
                                  const int32_t * d_batch_slots, const int32_t * d_batch_pos,
                                  float * out, int64_t B,
                                  int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                  float scale, hipStream_t stream,
                                  KernelContext * kctx,
                                  const float * attn_gate = nullptr,
                                  int64_t gate_head_stride = 0,
                                  bool quant_out_q8 = false,
                                  bool * out_q8_ready = nullptr,
                                  bool * out_gate_applied = nullptr,
                                  int64_t gate_tok_stride = 0);

void launch_ssm_conv1d_silu_batched(const float * qkv_mixed, const float * conv_w,
                                    float * const * d_slot_conv_ptrs, float * conv_out,
                                    int64_t B, int64_t conv_dim, int64_t d_conv,
                                    int64_t qkv_stride, int64_t l2_n_k_heads, int64_t l2_head_dim,
                                    float l2_eps, hipStream_t stream);

void launch_gdn_step_batched(const float * conv_out, const float * g_in, const float * beta_in,
                             float * const * d_slot_ssm_ptrs, float * out,
                             int64_t B, int64_t n_k_heads, int64_t n_v_heads,
                             int64_t head_dim, float eps, hipStream_t stream,
                             bool qk_already_normed = true);

void launch_ple_conv_silu_add_batched(const float * norm_gated, const float * gated,
                                      const void * conv_w, TensorType conv_w_type,
                                      float * const * d_slot_ple_ptrs, float * res_hc,
                                      int64_t B, int64_t hc_dim, int kern, int dil,
                                      hipStream_t stream);

// Wave 7C: Batched Speculative Exact-FP32 GDN / Conv1D / PLE Read-Only Verify + Register-Replay Commit!
// For C streams x S = (K + 1) <= 8 consecutive candidate tokens (B = C * S <= 64):
//   - Verify reads each stream's state ONCE (0 writes to recurrent state!), computing all S outputs 0-ULP bit-exact.
//   - Commit replays exactly d_commit_steps[c] in [0..S] steps in registers and writes state ONCE.
void launch_ssm_conv1d_silu_batched_spec(const float * qkv_mixed, const float * conv_w,
                                         float * const * d_slot_conv_ptrs, float * conv_out,
                                         float * saved_qkv,
                                         int64_t C, int64_t S, int64_t conv_dim, int64_t d_conv,
                                         int64_t qkv_stride, int64_t l2_n_k_heads, int64_t l2_head_dim,
                                         float l2_eps, hipStream_t stream);

void launch_ssm_conv1d_commit_spec(const float * saved_qkv, float * const * d_slot_conv_ptrs,
                                   const int32_t * d_commit_steps,
                                   int64_t C, int64_t S, int64_t conv_dim, int64_t d_conv,
                                   hipStream_t stream);

void launch_gdn_step_batched_spec(const float * conv_out, const float * g_in, const float * beta_in,
                                  float * const * d_slot_ssm_ptrs, float * out,
                                  int64_t C, int64_t S, int64_t n_k_heads, int64_t n_v_heads,
                                  int64_t head_dim, float eps, hipStream_t stream,
                                  bool qk_already_normed = true);

void launch_gdn_commit_spec(const float * conv_out, const float * g_in, const float * beta_in,
                            float * const * d_slot_ssm_ptrs, const int32_t * d_commit_steps,
                            int64_t C, int64_t S, int64_t n_k_heads, int64_t n_v_heads,
                            int64_t head_dim, hipStream_t stream);

void launch_ple_conv_silu_add_batched_spec(const float * norm_gated, const float * gated,
                                           const void * conv_w, TensorType conv_w_type,
                                           float * const * d_slot_ple_ptrs, float * res_hc,
                                           float * saved_ng,
                                           int64_t C, int64_t S, int64_t hc_dim, int kern, int dil,
                                           hipStream_t stream);

void launch_ple_conv_commit_spec(const float * saved_ng, float * const * d_slot_ple_ptrs,
                                 const int32_t * d_commit_steps,
                                 int64_t C, int64_t S, int64_t hc_dim, int kern, int dil,
                                 hipStream_t stream);

void launch_calib_accum_f32_sumsq(const float * X_f32, double * accum,
                                  int64_t n_tokens, int64_t D, hipStream_t stream);

} // namespace rocmfpx
