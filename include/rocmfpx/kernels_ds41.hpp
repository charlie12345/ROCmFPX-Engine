#pragma once

#include "types.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rocmfpx {

// Clean-room DeepSeek-V4.1 & DSpark GPU kernels (FP32 exact, 0 B spills on gfx1201, multi-arch clean).

// 1. Expand token embeddings [T, D] -> hc copies [T, hc, D] and initialize identity pre_mix [T, hc] = {1, 0, ...}.
void launch_ds41_hc_expand(const float * embd,
                           float * h_hc,
                           float * pre_mix,
                           int T, int D, int hc,
                           hipStream_t stream);

// 2. Fused mHC projection + RMS scaling + Sinkhorn-Knopp doubly-stochastic iterations (hc=4, mix_hc=24).
//    h_in:     [T, hc*D] F32
//    hc_fn:    [24, hc*D] F32
//    hc_scale: [3] F32
//    hc_base:  [24] F32
//    Outputs:  out_pre [T, 4], out_post [T, 4], out_comb [T, 16] (row-major comb[i*4 + j])
void launch_ds41_hc_mixes_sinkhorn(const float * h_in,
                                   const float * hc_fn,
                                   const float * hc_scale,
                                   const float * hc_base,
                                   float * out_pre,
                                   float * out_post,
                                   float * out_comb,
                                   int T, int D, int hc,
                                   int sinkhorn_iters,
                                   float norm_eps, float hc_eps,
                                   hipStream_t stream);

// 3a. Collapse hc streams using pre_mix: out[t, d] = sum_c pre_mix[t, c] * h_in[t, c*D + d].
void launch_ds41_hc_pre(const float * h_in,
                        const float * pre_mix,
                        float * out,
                        int T, int D, int hc,
                        hipStream_t stream);

// 3b. Fused hc_pre + RMSNorm (single-pass via LDS for D <= 8192).
void launch_ds41_hc_pre_rmsnorm(const float * h_in,
                                const float * pre_mix,
                                const float * norm_w,
                                float * out_norm,
                                int T, int D, int hc,
                                float norm_eps,
                                hipStream_t stream);

// 4. In-place-safe mHC post-mix with exact DeepSeek-V4.1 transpose:
//    h_out[t, j, d] = post[t, j] * sub_out[t, d] + sum_{i=0..hc-1} comb[t, i*hc + j] * h_res[t, i, d].
void launch_ds41_hc_post(const float * sub_out,
                         const float * h_res,
                         const float * post,
                         const float * comb,
                         float * h_out,
                         int T, int D, int hc,
                         hipStream_t stream);

// 4b. Wave 11L: Lightweight 2-in-1 Fused mHC (hc_post + hc_pre_rmsnorm) for Prefill T >= 32, hc == 4, D <= 5120!
//     Eliminates hc_pre_rmsnorm's entire 640 MiB d_h_hc read with ~50 VGPRs & 0 B spills!
void launch_ds41_hc_post_pre_rmsnorm(const float * sub_out,
                                     float * h_hc,
                                     const float * post_in,
                                     const float * comb_in,
                                     const float * pre_in,
                                     const float * norm_w,
                                     float * out_norm,
                                     int T, int D, int hc,
                                     float norm_eps,
                                     hipStream_t stream);

// 4c. Wave 11L: 3-in-1 Fused mHC (hc_post + hc_mixes_sinkhorn + hc_pre_rmsnorm) for Prefill T >= 32, hc == 4, D <= 8192!
//     Reads d_h_hc ONCE instead of 3x (-44% HBM traffic, 3 launches -> 1 launch, 100% alias-safe on post/comb/h_hc!).
void launch_ds41_hc_post_mix_pre_rmsnorm(const float * sub_out,
                                         float * h_hc,
                                         const float * post_in,
                                         const float * comb_in,
                                         const float * pre_in,
                                         const float * hc_fn,
                                         const float * hc_scale,
                                         const float * hc_base,
                                         const float * norm_w,
                                         float * out_pre,
                                         float * out_post,
                                         float * out_comb,
                                         float * out_norm,
                                         int T, int D, int hc,
                                         int sinkhorn_iters,
                                         float norm_eps, float hc_eps,
                                         hipStream_t stream);

// 5. Capture hc-stream mean h.mean(dim=hc) into DSpark feature buffer d_feats[t, slot*D .. (slot+1)*D).
void launch_ds41_hc_mean_capture(const float * h_in,
                                 float * d_feats,
                                 int T, int D, int hc,
                                 int n_slots, int slot_idx,
                                 hipStream_t stream);

// 6. Engram residual gate & add (in-place on h [T, hc, D]):
//    kv_out: [T, (hc+1)*D] (key [hc, D] followed by value [D])
//    gate_w: [hc, D] F32 (pre-multiplied q_weight * k_weight)
//    Per (t, c): rstd = rsqrt(mean(h^2)+eps)*rsqrt(mean(k^2)+eps), dot = sum(h*w*k)*rstd/sqrt(D),
//    gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), h += gate * value.
void launch_ds41_engram_gate_add(float * h_hc,
                                 const float * kv_out,
                                 const float * gate_w,
                                 int T, int D, int hc,
                                 float eps,
                                 hipStream_t stream,
                                 bool slice_major = false);

// 7. Interleaved adjacent-pair RoPE on the LAST rope_dim elements of X [T, n_head, head_dim].
//    Position for token t is pos_start + t * pos_stride.
//    cos_tbl / sin_tbl: [max_seq, rope_dim/2] F32.
//    inverse=true conjugates sin -> -sin (for attention output o[..., -rope_dim:]).
void launch_ds41_rope_interleaved(float * x,
                                  const float * cos_tbl,
                                  const float * sin_tbl,
                                  int T, int n_head, int head_dim, int rope_dim,
                                  int pos_start, int pos_stride,
                                  bool inverse,
                                  hipStream_t stream,
                                  const int32_t * d_pos_start = nullptr);

// 8. Standalone RMSNorm (F32 -> F32) supporting arbitrary eps (including 1e-20) and D (e.g. 128, 512, 1280, 5120).
void launch_ds41_rmsnorm(const float * x,
                         const float * w,
                         float * y,
                         int T, int D, float eps,
                         hipStream_t stream);

// 9. CSA2 Ratio-2 Compressor pooling + RMSNorm + partial-group state update.
//    kv_in, score_in: [T, D] F32
//    kv_state, score_state: [D] F32 (slot 0 holding previous odd token when start_pos is odd)
//    latent_out: [n_out, D] F32 where n_out = (start_pos + T)/2 - start_pos/2
//    Updates kv_state/score_state if (start_pos + T) is odd (unless commit_state=false).
void launch_ds41_compressor_pool2(const float * kv_in,
                                  const float * score_in,
                                  float * kv_state,
                                  float * score_state,
                                  const float * norm_w,
                                  float * latent_out,
                                  int T, int D, int start_pos,
                                  float eps, bool commit_state,
                                  hipStream_t stream);

// 10. Store FP32 vectors -> FP16 ring buffer (sliding window) or linear compressed KV / index K cache.
void launch_ds41_kv_ring_store(const float * kv_f32,
                               uint16_t * ring_f16,
                               int T, int D, int start_pos, int window_size,
                               hipStream_t stream);

// 10b. Wave 11L: Single-launch multi-layer KV ring commit for speculative verify (40 launches -> 1!).
void launch_ds41_kv_ring_store_batched(const float * const * kv_f32_ptrs,
                                       uint16_t * const * ring_f16_ptrs,
                                       int n_layers, int T, int D, int start_pos, int window_size,
                                       hipStream_t stream);

void launch_ds41_f32_to_f16_store(const float * src_f32,
                                  uint16_t * dst_f16,
                                  int n_rows, int D, int dst_row_offset,
                                  hipStream_t stream);

// 11. Lightning Indexer: compute partial ReLU-weighted scores over local index heads.
//     q: [T, n_head_loc, head_dim] F32 (post-RoPE), k_cache: [compress_len, head_dim] FP16 (post-RoPE),
//     weights: [T, n_head_loc] F32 (raw weights_proj output; kernel applies scale = (head_dim * n_head_global)^-0.5).
//     cand_mask (optional): block-packed uint8_t [T, ceil(compress_len / cand_block_size)] (1=keep, 0=skip).
//     out_scores: [T, compress_len] F32.
void launch_ds41_indexer_scores(const float * q,
                                const uint16_t * k_cache,
                                const float * weights,
                                float * out_scores,
                                int T, int compress_len,
                                int n_head_loc, int n_head_global, int head_dim,
                                hipStream_t stream,
                                const uint8_t * cand_mask = nullptr,
                                int start_pos = 0,
                                int ratio = 0,
                                int cand_block_size = 1);

// 12. Two-level candidate block selection (layer 20, block_size=8, topk_blocks=2048).
//     Produces block-packed uint8_t mask [T, ceil(compress_len / block_size)] (1=keep, 0=mask out)
//     with causal reachability and last-block pinning (8x less VRAM & 8x faster than per-key mask!).
void launch_ds41_indexer_candidates(const float * scores,
                                    uint8_t * out_cand_mask,
                                    int T, int compress_len,
                                    int start_pos, int ratio,
                                    int block_size, int topk_blocks,
                                    hipStream_t stream);

// 13. Exact GPU Radix-Select Top-K (K <= 512) + ascending sort for Lightning Indexer.
//     Applies causal mask (c >= (start_pos + t + 1)/ratio -> -inf) and optional block-packed candidate mask.
//     out_topk: [T, out_k] int32 (sorted ascending; unreachable slots = -1).
void launch_ds41_indexer_topk(const float * scores,
                              const uint8_t * cand_mask,
                              int32_t * out_topk,
                              int T, int compress_len,
                              int start_pos, int ratio,
                              int out_k,
                              hipStream_t stream,
                              int cand_block_size = 1);

// 14. Unified Sparse + Sliding-Window Latent Attention (K==V, n_head_kv=1, head_dim=512)
//     with learnable attn_sink and FUSED inverse interleaved RoPE on last rope_dim=64 dims!
//     - Standard causal mode (is_dspark_draft=false):
//       Query t at pos = start_pos + t attends to:
//         (a) window [max(0, pos - win + 1) .. pos]: p < start_pos reads window_ring[p % win],
//             p >= start_pos reads cur_kv_f32[p - start_pos] (so ring is NEVER clobbered prematurely!).
//         (b) compressed positions topk_idxs[t, 0..n_topk-1] in compress_kv_f16 (when n_topk > 0).
//     - DSpark bidirectional draft mode (is_dspark_draft=true):
//       Query t (0..T-1) at pos = q_pos_start + t attends to ALL valid ring slots [max(0, ring_end - win + 1)..ring_end]
//       PLUS ALL T draft tokens cur_kv_f32[0..T-1].
void launch_ds41_sparse_swa_attn(const float * q_f32,
                                 const float * cur_kv_f32,
                                 const uint16_t * window_ring_f16,
                                 const uint16_t * compress_kv_f16,
                                 const int32_t * topk_idxs,
                                 const float * attn_sink,
                                 const float * cos_tbl,
                                 const float * sin_tbl,
                                 float * out_f32,
                                 int T, int n_head_loc, int head_dim, int rope_dim,
                                 int start_pos, int window_size, int n_topk,
                                 float softmax_scale,
                                 bool is_dspark_draft, int ring_end_pos,
                                 hipStream_t stream,
                                 const uint16_t * cur_kv_f16 = nullptr,
                                 int group_heads = 0,
                                 float * splitkv_scratch = nullptr,
                                 size_t splitkv_scratch_bytes = 0,
                                 const int32_t * d_dyn_pos = nullptr);

// 15. DeepSeek-V4.1 Router: sqrt(softplus(logits)) + exp_probs_b selection bias -> unbiased Top-K renorm * scale.
void launch_ds41_router_sqrtsoftplus(const float * logits,
                                     const float * bias,
                                     int32_t * out_ids,
                                     float * out_weights,
                                     int T, int n_experts, int topk,
                                     float route_scale,
                                     hipStream_t stream);

// 16. Helper: clamped SwiGLU in-place for shared expert / prefill MoE:
//     out[i] = silu(min(gate[i], lim)) * clamp(up[i], -lim, lim).
void launch_ds41_clamped_swiglu(const float * gate,
                                const float * up,
                                float * out,
                                int64_t n_elems,
                                float swiglu_limit,
                                hipStream_t stream);

// 17. Helper: Gather rows of X [T, D] by token indices idx[m] -> out [m, D], and weighted scatter-add.
void launch_ds41_gather_rows(const float * X, const int32_t * tok_ids, float * out,
                             int m, int D, hipStream_t stream);

void launch_ds41_scatter_add_rows(const float * src, const int32_t * tok_ids, const float * weights,
                                  float * dst, int m, int D, hipStream_t stream);

// 18. Fast 1-launch group transpose: [T, G, D] -> [G, T, D] (to_group_major=true) or inverse (false).
void launch_ds41_transpose_groups(const float * src, float * dst,
                                  int T, int G, int D, bool to_group_major,
                                  hipStream_t stream);

// 19. DSpark Markov Logit Bias + Confidence Head:
//     - Lookup markov_w1[tok_id] (BF16 [256]) -> d_markov_emb [256] F32
//     - logits[v] += dot(markov_w2[v], d_markov_emb) (BF16 [vocab, 256])
//     - conf = dot(conf_proj[0..5119], x_unnorm) + dot(conf_proj[5120..5375], d_markov_emb)
void launch_ds41_dspark_markov_bias_and_conf(const uint16_t * markov_w1_bf16,
                                             const uint16_t * markov_w2_bf16,
                                             const float * conf_proj_f32,
                                             const float * x_unnorm_f32,
                                             int32_t prev_tok_id,
                                             float * logits_row,
                                             float * out_conf_scalar,
                                             int vocab_size, int D, int markov_rank,
                                             hipStream_t stream);

// 19b. Wave 11J: Device-pointer chained DSpark Markov + Confidence (eliminates 4x hipStreamSynchronize/draft!)
void launch_ds41_dspark_markov_bias_and_conf_ptr(const uint16_t * markov_w1_bf16,
                                                 const uint16_t * markov_w2_bf16,
                                                 const float * conf_proj_f32,
                                                 const float * x_unnorm_f32,
                                                 const int32_t * prev_tok_dev_ptr,
                                                 float * logits_row,
                                                 float * out_conf_scalar,
                                                 int vocab_size, int D, int markov_rank,
                                                 hipStream_t stream);

// 20. Ultra-low-latency Direct PCIe P2P 2-GPU F32 AllReduce (~6 us vs ~480 us RCCL for 20 KB!).
//     Caller alternates double-buffered recv[slot & 1] with monotonic epoch per step.
void launch_ds41_p2p_allreduce_f32(float * local_buf,
                                   float * peer_recv,
                                   const float * local_recv,
                                   uint32_t * peer_sig,
                                   uint32_t * local_sig,
                                   int count, int slot, uint32_t epoch,
                                   hipStream_t stream);

// 20b. Wave 11L: Direct PCIe P2P 2-GPU BF16-Wire AllReduce (2x lower PCIe traffic, symmetric bit-exact bf16(a)+bf16(b)).
void launch_ds41_p2p_allreduce_bf16(float * local_buf,
                                    uint16_t * peer_recv_bf16,
                                    const uint16_t * local_recv_bf16,
                                    uint32_t * peer_sig,
                                    uint32_t * local_sig,
                                    int count, int slot, uint32_t epoch,
                                    hipStream_t stream);

// 20c. Wave 11L: GPU Q5_K Engram row dequantizer (176 B -> 256 FP32 per row, eliminates CPU Q5_K dequant & 5.8x H2D!).
void launch_ds41_dequant_q5k_rows_f32(const uint8_t * raw_q5k,
                                      float * out_f32,
                                      int n_rows,
                                      hipStream_t stream);

// 21. Wave 11D: Tile-16 Preswizzled Pointer-Table Fused ROCmTrellis MoE (Q1_5_ROCMFPX & Q2_T_ROCMFPX)!
//     0 LUTs, 100% coalesced 64B Wave32 loads, nullptr EP=2 skip, exact clamped SwiGLU, 0 B spills!
bool launch_ds41_trellis_moe_ptrs_gpu(struct KernelContext & kctx,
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
                                      float swiglu_limit);

// 22. Wave 11E: Active-Expert Deduplicated ROCmTrellis MoE for T=1..16!
//     Decodes each unique active expert ONCE across all tokens selecting it, loads xq ONCE for gate+up,
//     skips all nullptr/other-GPU slots at grid launch time, zero atomics, 0 B spills!
struct Ds41MoeUniqDesc {
    const void * gate;
    const void * up;
    const void * down;
    int32_t entries[16];
    int32_t toks[16];
    int32_t cnt;
    int32_t _pad;
};

bool launch_ds41_trellis_moe_dedup_gpu(struct KernelContext & kctx,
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
                                       float swiglu_limit);

// 23. Wave 11L: L3-Resident Dequant-Once Zero-Atomic Batched Trellis->FP8 WMMA Prefill MoE (gfx1200/gfx1201)!
//     Unpacks B_sub (<= 6, default 4 -> 45 MiB <= 64 MiB R9700 Infinity Cache) experts ONCE per expert
//     into L3-hot W_fp8_pool, runs fully software-pipelined BM=64,BN=128,BK=64 FP8 WMMA with fused
//     ClampedSwiGLU, and performs zero-atomic coalesced float4 scatter-reduce from L3-hot Y_pair!
struct Ds41PfSubBatch {
    const void * w[6];       // AMD_TILE16_SWIZ Q1_5 or Q2_T pointers for up to 6 experts
    int32_t      pair_off[6];
    int32_t      h_off[6];
    int32_t      m_e[6];
    int          n_exp;
};

struct Ds41PfSubTiles {
    int16_t exp_idx[64];
    int16_t n0[64];
    int     n_tiles;
};

void launch_ds41_quant_f32_to_fp8_perrow(const float * X_f32,
                                         uint32_t * X_fp8,
                                         float * X_sc,
                                         int64_t N, int64_t K,
                                         hipStream_t stream);

bool launch_ds41_trellis_moe_prefill_l3_fp8(TensorType gate_up_type,
                                            TensorType down_type,
                                            const Ds41PfSubBatch & sb_gate,
                                            const Ds41PfSubBatch & sb_up,
                                            const Ds41PfSubBatch & sb_down,
                                            const Ds41PfSubTiles & tiles,
                                            int total_sub_pairs,
                                            const int32_t * d_pf_tids,
                                            const float * d_pf_wts,
                                            const uint32_t * X_norm_fp8,
                                            const float * X_norm_sc,
                                            uint32_t * W_fp8_pool,
                                            float * H_f32,
                                            uint32_t * H_fp8,
                                            float * H_sc,
                                            float * Y_pair,
                                            const int32_t * d_act_tok,
                                            const int32_t * d_act_rows,
                                            const uint8_t * d_act_cnt,
                                            int n_act_toks,
                                            float * Y_f32,
                                            int d_model,
                                            int d_ff,
                                            float swiglu_limit,
                                            hipStream_t stream);

} // namespace rocmfpx
