#pragma once

#include "kernels.hpp"
#include "types.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rocmfpx {

// Clean-room zero-spill AMD RDNA4/CDNA HIP kernels for Mistral 5 / NemoChonk-Nano-95B-A7B:
//   - 3-stream Wide Residual (init, fused read+RMSNorm, fused dual-read+RMSNorm, write)
//   - Clamped Squared ReLU (with exact BF16 rounding point at s=16.0)
//   - Gated Delta Product (GDP, H=3 Householder updates, causal conv1d+SiLU, Mamba2 norm_before_gate=False RMSNormGated)
//   - DSA Sparse MQA (NoPE, D=256, 16Q:1KV, Lightning Indexer LayerNorm + ReLU score + top-2048)
//   - Latent Shortcut MoE (512 experts, top-10 normalized sigmoid + bias, native Tile-16 MXFP4 W1+ClampedReLU2->Q8 + W2 reduce)

// 1. Wide Residual (num_residuals = 3)
void launch_nc_wide_init(const float * emb, float * H, int T, int D, int n_streams, hipStream_t stream);

void launch_nc_wide_read_rmsnorm(const float * H, const float * read_logit, const float * norm_w,
                                 float * out_normed, int T, int D, int n_streams, float eps,
                                 hipStream_t stream, float * out_raw_opt = nullptr);

void launch_nc_wide_read2_rmsnorm(const float * H,
                                  const float * rl0, const float * nw0, float * out0,
                                  const float * rl1, const float * nw1, float * out1,
                                  int T, int D, int n_streams, float eps, hipStream_t stream);

void launch_nc_wide_write(float * H, const float * update, const float * extra_update_opt,
                          const float * write_logit, const float * ret_logit,
                          float max_forget, int T, int D, int n_streams, hipStream_t stream);

// Single-residual add + RMSNorm (for built-in MTP decoder layer)
void launch_nc_add_rmsnorm(float * residual, const float * delta, const float * norm_w,
                           float * out_normed, int T, int D, float eps, hipStream_t stream);

// 2. Clamped Squared ReLU (exact BF16 rounding point)
void launch_nc_clamped_relu2(const float * x, float * out, int64_t n_elems, float clamp_scale, hipStream_t stream);

// 3. Gated Delta Product (GDP, H=3)
// Causal depthwise conv1d (kernel=4) + SiLU over mixed_qkv [T, conv_dim] extracted from strided qkvg [T, qkvg_stride].
// conv_state: [3, conv_dim] F32 (oldest -> newest). If conv_snap != nullptr, saves post-step state for each t in [0..T-1].
void launch_nc_gdp_conv1d_silu(const float * qkvg_in, int qkvg_stride,
                               const float * conv_w, float * conv_state,
                               float * conv_out, int T, int conv_dim,
                               hipStream_t stream, float * conv_snap = nullptr);

// Exact FP32 Gated Delta Product recurrence (n_heads_loc heads, K=128, V=64, H=3 Householder updates).
// conv_out: [T, conv_dim] = [q(H*128) | k(H*3*128) | v(H*3*64)].
// decay_beta: [T, H + H*3] = [decay(H) | beta_logits(H*3)].
// ssm_state: [H, 64, 128] F32. If state_snap != nullptr, saves post-step state [T, H, 64, 128] for O(1) rollback!
void launch_nc_gdp_recurrence(const float * conv_out, const float * decay_beta,
                              const float * a_log, const float * dt_bias,
                              float * ssm_state, float * o_out,
                              int T, int n_heads_loc, int conv_dim,
                              hipStream_t stream, float * state_snap = nullptr);

// RMSNormGated(group_size=64, norm_before_gate=False, activation="silu"):
// out = RMSNorm_64(o * silu(gate), o_norm_w, eps)
void launch_nc_rmsnorm_gated_mamba2(const float * o_in, const float * qkvg_in, int gate_offset, int qkvg_stride,
                                    const float * o_norm_w, float * out,
                                    int T, int n_heads_loc, int v_hd, float eps, hipStream_t stream);

// 4. DSA Sparse MQA (NoPE, D=256, 16Q:1KV) + Lightning Indexer
void launch_nc_layernorm(const float * x, const float * w, const float * b,
                         float * out, int T, int D, float eps, hipStream_t stream);

// Store K/V [T, 256] (from strided qkv [T, qkv_stride]) into FP16 KV cache [max_seq, 256] at [pos_start..pos_start+T-1].
// When d_pos_ptr != nullptr, reads pos_start from *d_pos_ptr on GPU (enables HIP Graph capture!).
void launch_nc_mqa_kv_store(const float * qkv_in, int k_off, int v_off, int qkv_stride,
                            uint16_t * kv_k_f16, uint16_t * kv_v_f16,
                            int pos_start, int T, int head_dim, int max_seq, hipStream_t stream,
                            const int32_t * d_pos_ptr = nullptr);

// Store Indexer K [T, 128] into FP16 cache [max_seq, 128] at [pos_start..pos_start+T-1].
void launch_nc_idx_k_store(const float * idx_k_f32, uint16_t * idx_k_f16,
                           int pos_start, int T, int idx_dim, int max_seq, hipStream_t stream,
                           const int32_t * d_pos_ptr = nullptr);

// Lightning Indexer scores & exact causal top-K selection (only needed when pos_start + T > topk).
// idx_q: [T, 4, 128], idx_w: [T, 4], idx_k_cache: [max_seq, 128] FP16 -> topk_ids: [T, topk] int32.
void launch_nc_indexer_topk(const float * idx_q, const float * idx_w, const uint16_t * idx_k_cache,
                            float * score_scratch, int32_t * topk_ids,
                            int pos_start, int T, int n_idx_heads, int idx_dim, int topk,
                            hipStream_t stream, int max_seq_stride = 0,
                            const int32_t * d_pos_ptr = nullptr);

// Exact causal Flash-MQA attention (NoPE, D=256, 1 KV head).
// When topk_ids == nullptr or pos_start + t + 1 <= topk, attends densely to [0..pos_start+t].
// Otherwise attends sparsely to topk_ids[t, 0..topk-1].
void launch_nc_mqa_attn(const float * qkv_in, int qkv_stride,
                        const uint16_t * kv_k_f16, const uint16_t * kv_v_f16,
                        const int32_t * topk_ids_opt, float * out,
                        int pos_start, int T, int n_head_loc, int head_dim, int topk,
                        float scale, hipStream_t stream, const int32_t * d_pos_ptr = nullptr);

// 5. Latent Shortcut MoE (512 experts, top-10, native Tile-16 MXFP4)
void launch_nc_router_sigmoid_bias_topk(const float * logits, const float * biases,
                                        int32_t * topk_ids, float * topk_weights,
                                        int T, int n_experts, int topk, float routed_scale,
                                        hipStream_t stream);

// Zero-host-sync, zero-spill native Tile-16 MXFP4 MoE:
//   Pass 1: W1 [E, FF_loc, D_lat] * lat_in_q8 -> ClampedReLU2(16.0) -> h_q8 [T, topk, FF_loc]
//   Pass 2: sum_{slot=0..topk-1} topk_w * (W2 [E, D_lat, FF_loc] * h_q8) -> lat_out [T, D_lat]
bool launch_nc_moe_mxfp4_gpu(KernelContext & kctx,
                             const DeviceTensor & W1_exps,
                             const DeviceTensor & W2_exps,
                             const float * lat_in_f32,
                             const int32_t * topk_ids,
                             const float * topk_weights,
                             float * lat_out_f32,
                             int T, int D_lat, int FF_loc, int topk, float clamp_scale,
                             hipStream_t stream, bool reuse_q8 = false,
                             float * split_scratch_opt = nullptr);

// Concatenate two vectors [T, D] -> [T, 2*D] (for MTP [norm_e(emb), norm_h(h)])
void launch_nc_concat2(const float * a, const float * b, float * out, int T, int D, hipStream_t stream);

// Copy strided slice [T, width] from src [T, src_stride] + src_off -> dst [T, width]
void launch_nc_copy_slice(const float * src, int src_off, int src_stride, float * dst, int T, int width, hipStream_t stream);

// Fused D-dim RMSNorm + output slice [slice_off .. slice_off + slice_len) -> out [T, slice_len] (saves 28 launches/tok on TP=2!)
void launch_nc_rmsnorm_slice(const float * x, const float * w, float * out_slice,
                             int T, int D, int slice_off, int slice_len, float eps, hipStream_t stream);

// HIP-Graph-capturable PCIe P2P AllReduce reading monotonic epoch from *d_epoch_ptr on GPU!
void launch_nc_p2p_ar_bf16(float * local_buf, uint16_t * peer_recv, const uint16_t * local_recv,
                           uint32_t * peer_sig, uint32_t * local_sig,
                           int count, int slot, const uint32_t * d_epoch_ptr, hipStream_t stream);

void launch_nc_p2p_ar_f32(float * local_buf, float * peer_recv, const float * local_recv,
                          uint32_t * peer_sig, uint32_t * local_sig,
                          int count, int slot, const uint32_t * d_epoch_ptr, hipStream_t stream);

// Fused P2P BF16 AllReduce + 3-stream Wide Residual write (eliminates 72 launches + 72 d_sub_out roundtrips/token!)
void launch_nc_p2p_ar_bf16_wide_write(const float * local_buf, uint16_t * peer_recv, const uint16_t * local_recv,
                                      uint32_t * peer_sig, uint32_t * local_sig,
                                      float * H, const float * write_logit, const float * ret_logit,
                                      float max_forget, int T, int D, int n_streams,
                                      int slot, uint32_t epoch_val, const uint32_t * d_epoch_ptr, hipStream_t stream);

// Fused P2P F32 AllReduce + full-D RMSNorm + rank slice write (eliminates 28 launches + 28 d_lat_out roundtrips/token!)
// Supports T <= 16 (decode & verify, 1 block per token, 0 global round-trip of summed d_lat_out!).
void launch_nc_p2p_ar_f32_rmsnorm_slice(const float * local_buf, float * peer_recv, const float * local_recv,
                                        uint32_t * peer_sig, uint32_t * local_sig,
                                        const float * norm_w, float * out_slice,
                                        int T, int D, int slice_off, int slice_len, float eps,
                                        int slot, uint32_t epoch_val, const uint32_t * d_epoch_ptr, hipStream_t stream);

// 6. DFlash2 Integration Helpers (Post-block wide-residual readout tap & No-RoPE KV store for layer 4)
// Reads H [T, n_streams, D] using rl_opt (if nullptr -> stream mean), optional RMSNorm nw_opt,
// and writes into dst_feats[(t * n_slots + slot) * D + d].
void launch_nc_wide_read_tap(const float * H, const float * rl_opt, const float * nw_opt,
                             float * dst_feats, int T, int D, int n_streams,
                             int slot, int n_slots, float eps, hipStream_t stream);

// Exact per-head RMSNorm on K + FP16 ring/linear KV cache write [n_head_kv, kv_cap, head_dim] with ZERO RoPE!
void launch_nc_df2_kv_store_norope(const float * k_in, const float * v_in, const float * k_norm_w,
                                   uint16_t * k_cache, uint16_t * v_cache,
                                   int T, int pos_start, const int32_t * d_pos_ptr,
                                   int n_head_kv, int head_dim, int kv_cap, float eps, bool kv_ring,
                                   hipStream_t stream);

} // namespace rocmfpx
