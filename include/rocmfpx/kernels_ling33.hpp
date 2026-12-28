#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace rocmfpx {

// =============================================================================
// Ling-3.3-flash (BailingMoeV3 Hybrid: 63 KDA + 9 CSA/MLA + 512E MoE + DSpark)
// Native HIP Kernels — Portable across gfx1151 (Strix Halo), gfx1201 (RDNA4),
// and generic ROCm GPUs. Zero impact on existing architectures!
// =============================================================================

// 1. KDA Depthwise Causal Conv1D (kernel_size=4) + SiLU.
//    x_in:       [T, D] F32
//    conv_w:     [D, 4] F32 (k=0 oldest .. k=3 current)
//    conv_state: [D, 3] F32 (stores [x_{-3}, x_{-2}, x_{-1}])
//    y_out:      [T, D] F32
//    If commit_state=true, updates conv_state in-place with the last 3 inputs.
void launch_ling33_kda_conv1d_silu(const float * x_in,
                                   const float * conv_w,
                                   float * conv_state,
                                   float * y_out,
                                   int T, int D,
                                   bool commit_state,
                                   hipStream_t stream);

// 1b. Commit exactly n_acc tokens from saved pre-conv inputs [T_buf, D] into conv_state [D, 3].
void launch_ling33_kda_conv1d_commit(const float * saved_x,
                                     float * conv_state,
                                     int n_acc, int D,
                                     hipStream_t stream);

// 2. KDA Fused Recurrent Decode / Spec-Verify Kernel (D_k = D_v = 128).
//    Exact lower_bound gate: g[d] = lower_bound * sigmoid(exp(A_log[h]) * (f_raw[d] + dt_bias[h,d]))
//    q_in, k_in, v_in, f_raw: [T, H_loc, 128] F32
//    b_raw:                   [T, H_loc] F32 (pre-sigmoid)
//    A_log:                   [H_loc] F32
//    dt_bias:                 [H_loc, 128] F32
//    state:                   [H_loc, 128, 128] F32 (layout [H, V, K])
//    out:                     [T, H_loc, 128] F32 (may be nullptr when only committing state!)
//    If commit_state=false, state is read-only (O(1) spec-verify without copying state!).
void launch_ling33_kda_recurrent(const float * q_in,
                                 const float * k_in,
                                 const float * v_in,
                                 const float * f_raw,
                                 const float * b_raw,
                                 const float * A_log,
                                 const float * dt_bias,
                                 float * state,
                                 float * out,
                                 int T, int H_loc,
                                 float lower_bound,
                                 bool commit_state,
                                 hipStream_t stream);

// 3. KDA O(T) Chunked WY Prefill Kernel (chunk_size = 64, D = 128).
//    Mathematically identical to sequential KDA recurrence, using BT=64 WY chunks
//    with gfx1151/gfx1201 BF16 WMMA (or portable tiled F32 fallback) for inter/intra chunk matmuls!
//    scratch_dev must have >= ling33_kda_chunk_scratch_bytes(T, H_loc) bytes.
size_t ling33_kda_chunk_scratch_bytes(int T, int H_loc);

void launch_ling33_kda_chunk_prefill(const float * q_in,
                                     const float * k_in,
                                     const float * v_in,
                                     const float * f_raw,
                                     const float * b_raw,
                                     const float * A_log,
                                     const float * dt_bias,
                                     float * state,
                                     float * out,
                                     void * scratch_dev,
                                     int T, int H_loc,
                                     float lower_bound,
                                     hipStream_t stream);

// 4. KDA FusedRMSNormGated(D=128, activation='sigmoid'):
//    out[t,h,d] = (o[t,h,d] * rsqrt(mean(o[t,h]^2) + eps) * w[d]) * sigmoid(g[t,h,d])
void launch_ling33_rmsnorm_gated_sigmoid(const float * o_in,
                                         const float * g_in,
                                         const float * norm_w,
                                         float * out,
                                         int T, int H_loc, int D,
                                         float eps,
                                         hipStream_t stream);

// 5. Interleaved RoPE on the LEADING rope_dim channels of X [T, n_head, head_dim]
//    (used by Ling-3.3 BailingCSAIndexer queries; MLA uses trailing via launch_ds41_rope_interleaved).
void launch_ling33_rope_leading_interleaved(float * x,
                                            const float * cos_tbl,
                                            const float * sin_tbl,
                                            int T, int n_head, int head_dim, int rope_dim,
                                            int pos_start,
                                            hipStream_t stream,
                                            const int32_t * d_pos_start = nullptr);

// 6. Ling-3.3 CSA Ratio-4 Weighted Pooling + LayerNorm + Leading Interleaved RoPE -> FP16 idx_k_cache.
//    wk_in, gate_in: [T, 128] F32
//    ape:            [4, 128] F32 (wk_gate_ape)
//    ln_w, ln_b:     [128] F32 (LayerNorm weight & bias, eps=1e-6)
//    cos_tbl, sin_tbl: [max_seq, 32] F32 (rope_dim=64 -> 32 pairs)
//    partial_wk, partial_gate: [3, 128] F32 (holds incomplete block tokens 0..(start_pos%4)-1)
//    idx_k_cache:    [max_blocks, 128] FP16 (writes blocks [start_pos/4 .. (start_pos+T)/4 - 1])
//    If commit_state=false, partial buffers are NOT modified (spec-verify safe!).
void launch_ling33_csa_pool4(const float * wk_in,
                             const float * gate_in,
                             const float * ape,
                             const float * ln_w,
                             const float * ln_b,
                             const float * cos_tbl,
                             const float * sin_tbl,
                             float * partial_wk,
                             float * partial_gate,
                             uint16_t * idx_k_cache,
                             int T, int start_pos, float eps,
                             bool commit_state,
                             hipStream_t stream);

// 6b. Commit n_acc tokens into CSA partial_wk / partial_gate & idx_k_cache (used after spec verify).
void launch_ling33_csa_pool4_commit(const float * saved_wk,
                                    const float * saved_gate,
                                    const float * ape,
                                    const float * ln_w,
                                    const float * ln_b,
                                    const float * cos_tbl,
                                    const float * sin_tbl,
                                    float * partial_wk,
                                    float * partial_gate,
                                    uint16_t * idx_k_cache,
                                    int n_acc, int start_pos, float eps,
                                    hipStream_t stream);

// 7. Absorbed MLA Projections (BF16 weights):
//    7a. q_absorb: takes q_raw [T, H_loc, 192] (first 128 nope + last 64 post-RoPE)
//        and w_kc [H_loc, 128, 512] BF16 -> q_out [T, H_loc, 576] (512 absorbed + 64 rope).
void launch_ling33_mla_absorb_q(const float * q_raw,
                                const uint16_t * w_kc_bf16,
                                float * q_out,
                                int T, int H_loc,
                                hipStream_t stream);

//    7b. v_unabsorb + head-wise sigmoid gate:
//        takes ctx [T, H_loc, 512], w_vc [H_loc, 512, 128] BF16, g_logits [T, H_loc] F32
//        -> out [T, H_loc, 128] F32 = (ctx @ w_vc) * sigmoid(g_logits).
void launch_ling33_mla_unabsorb_v_gated(const float * ctx,
                                        const uint16_t * w_vc_bf16,
                                        const float * g_logits,
                                        float * out,
                                        int T, int H_loc,
                                        hipStream_t stream);

// 7c. Fused MLA KV-A RMSNorm on [:512] + Interleaved RoPE on [512..575] (in-place on [T, 576] F32),
//     with optional direct FP16 write into circular SWA ring_f16 (when ring_f16 != nullptr).
void launch_ling33_mla_kv_norm_rope(float * kv_576,
                                    const float * kv_a_norm_w,
                                    const float * cos_tbl,
                                    const float * sin_tbl,
                                    int T, int pos_start, float eps,
                                    hipStream_t stream,
                                    const int32_t * d_pos_start = nullptr,
                                    uint16_t * ring_f16 = nullptr,
                                    int swa_window = 0);

// 8. Unified Ling-3.3 Absorbed MLA Attention (K dim=576 [512 latent + 64 rope], V dim=512):
//    Supports THREE modes in one clean interface:
//      Mode A (target CSA sparse): topk_blocks != nullptr (each block b covers tokens [4b..4b+3]),
//              plus trailing incomplete block [4*(pos/4)..pos] (up to 3+1 tokens!).
//      Mode B (target CSA dense, total < 2052): topk_blocks == nullptr, is_dspark_draft == false.
//              Causal attention over [0 .. start_pos + t].
//      Mode C (DSpark MLA SWA bidirectional draft): is_dspark_draft == true.
//              Query t in [0..T-1] attends to ring [max(0, ring_end - win + 1)..ring_end]
//              PLUS all T current draft tokens in cur_kv_f32[0..T-1]!
void launch_ling33_mla_attn(const float * q_f32,          // [T, H_loc, 576]
                            const float * cur_kv_f32,     // [T, 576] (current batch KV, pre-commit!)
                            const uint16_t * kv_cache_f16,// [max_seq or win, 576] FP16
                            const int32_t * topk_blocks,  // [T, n_topk_blocks] or nullptr
                            float * out_f32,              // [T, H_loc, 512]
                            int T, int H_loc,
                            int start_pos, int n_topk_blocks,
                            float softmax_scale,
                            bool is_dspark_draft, int swa_window, int ring_end_pos,
                            float * splitkv_scratch, size_t splitkv_scratch_bytes,
                            hipStream_t stream,
                            const int32_t * d_dyn_pos = nullptr);

// 9. Ling-3.3 Grouped-TopK Sigmoid + Expert Bias Router (512E top-8 n_group=8 topk_group=4,
//    or DSpark 128E top-4 n_group=8 topk_group=4).
void launch_ling33_router_grouped_sigmoid(const float * logits,
                                          const float * expert_bias,
                                          int32_t * out_ids,
                                          float * out_weights,
                                          int T, int n_experts, int top_k,
                                          int n_group, int topk_group,
                                          float route_scale,
                                          hipStream_t stream);

// 10. Ling-3.3 Exact SwiGLU-Step (post-SiLU clamp: min(silu(g), lim) * clamp(u, -lim, lim)).
void launch_ling33_swiglu_step(const float * gate,
                               const float * up,
                               float * out,
                               int64_t n_elems,
                               float swiglu_limit,
                               hipStream_t stream);

// 11. Concatenate 3 target hidden states [T, D] x 3 -> [T, 3*D] for DSpark target_proj.
void launch_ling33_concat3(const float * h0, const float * h1, const float * h2,
                           float * out, int T, int D, hipStream_t stream);

// 12. DSpark Markov Bias + Confidence Head WITH Bias (exact Ling-3.3-flash-dspark!).
//     Adds conf_bias[0] to dot(conf_w, [x_norm, markov_emb]).
void launch_ling33_dspark_markov_bias_and_conf_ptr(const uint16_t * markov_w1_bf16,
                                                   const uint16_t * markov_w2_bf16,
                                                   const float * conf_w_f32,
                                                   const float * conf_b_f32,
                                                   const float * x_norm_f32,
                                                   const int32_t * prev_tok_dev_ptr,
                                                   float * logits_row,
                                                   float * out_conf_scalar,
                                                   int vocab_size, int D, int markov_rank,
                                                   hipStream_t stream);

// 13. Simple F32 elementwise residual add: dst[i] += src[i]
void launch_ling33_add_inplace(float * dst, const float * src, int64_t n, hipStream_t stream);

// 14. Small F32 matrix multiply Y[T, M] = X[T, K] @ W[M, K]^T (for tiny F32 weights: b_proj, g_proj, router gate, weights_proj).
void launch_ling33_f32_linear(const float * X, const float * W, float * Y,
                              int T, int M, int K, hipStream_t stream);

// 15. BF16 embedding lookup: out[t, d] = bf16_to_f32(embd[tok_ids[t], d]).
void launch_ling33_embed_bf16(const uint16_t * embd_bf16, const int32_t * tok_ids,
                              float * out_f32, int T, int D, hipStream_t stream);

// 16. Ling-3.3 Native Qwen3-MoE-ViT Vision Encoder Kernels (27L, H=1152, 16H x 72D, FF=4304, linear_proj -> 4096)
void launch_ling33_vis_f32_to_bf16(const float * src_f32, uint16_t * dst_bf16, int64_t n, hipStream_t stream);

void launch_ling33_vis_layernorm(const float * x, const float * w, const float * b,
                                 float * y_f32, uint16_t * y_bf16,
                                 int N, int D, float eps, hipStream_t stream);

void launch_ling33_vis_pos_embed_add(float * x, const float * pos_embed,
                                     int grid_h, int grid_w, int side, int D, hipStream_t stream);

void launch_ling33_vis_rope_split_qkv(const float * qkv_f32, const float * qkv_bias,
                                      float * Q_hnd, float * K_hnd, float * V_hnd,
                                      int grid_h, int grid_w, int H, int D, hipStream_t stream);

void launch_ling33_vis_flash_attn(const float * Q_hnd, const float * K_hnd, const float * V_hnd,
                                  uint16_t * O_nd_bf16, int N_p, int H, int D, hipStream_t stream);

void launch_ling33_vis_bias_gelu_bf16(const float * x_f32, const float * bias, uint16_t * out_bf16,
                                      int N, int D, bool use_tanh_approx, hipStream_t stream);

void launch_ling33_vis_bias_add(float * dst_f32, const float * sub_f32, const float * bias,
                                uint16_t * opt_dst_bf16, int N, int D, bool add_sub, hipStream_t stream);

void launch_ling33_scatter_vis_embeds_bf16(float * d_h_f32, const uint16_t * d_vis_bf16,
                                           const int32_t * d_tok_slots, int cur_T, int D, hipStream_t stream);

} // namespace rocmfpx
