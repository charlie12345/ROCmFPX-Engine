#pragma once

#include "kernels.hpp"
#include "kernels_ds41.hpp"
#include "types.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rocmfpx {

// Wave 11A: Native Zero-Spill AMD RDNA/CDNA HIP Kernels for Universal GGUF & Unsloth Dynamic (UD) Quants
// Supports: MXFP4, Q4_0, Q2_K, Q3_K, Q4_K, Q5_K, IQ4_NL, IQ4_XS,
//           IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M.

void launch_ggml_dequant_to_bf16(const void * src, uint16_t * dst_bf16,
                                 TensorType type, WeightLayout layout,
                                 int64_t n_rows, int64_t n_cols, hipStream_t stream);

void launch_ggml_embed_lookup(const DeviceTensor & embd, const int32_t * tok_ids_dev,
                              float * out_f32, int64_t n_tokens, hipStream_t stream);

// Direct wave32 sdot4 GEMV (T=1) & TN GEMM (T=2..16) for all extended GGML / Unsloth UD quant formats.
// Returns true if executed directly; returns false to fall through to BF16 dequant + rocBLAS WMMA prefill.
bool launch_ggml_linear(KernelContext & kctx,
                        const DeviceTensor & W,
                        const float * X_f32,
                        float * Y_f32,
                        int64_t n_tokens,
                        hipStream_t stream,
                        bool accumulate,
                        bool reuse_q8);

// 100% GPU-side zero-host-sync, zero-atomic Fused MoE (Gate+Up+SiLU/GeGLU -> Q8 + Down)
// for VRAM-resident GGML / Unsloth UD MoE experts (supports both AMD_TILE16_SWIZ and GGUF_ROW_MAJOR!).
// Note: Caller has already run router + Top-K into kctx.moe_topk_ids / kctx.moe_topk_weights.
bool launch_ggml_moe_experts_gpu(KernelContext & kctx,
                                 const DeviceTensor & W_gate_exps,
                                 const DeviceTensor & W_up_exps,
                                 const DeviceTensor & W_down_exps,
                                 const float * X_f32,
                                 float * Y_f32,
                                 int64_t n_tokens,
                                 int n_expert_used,
                                 hipStream_t stream,
                                 bool reuse_q8,
                                 bool use_geglu,
                                 float swiglu_limit);

// Wave 11C: Pointer-table Scattered-L1 Fused MoE for MoEExpertCache + Asymmetric EP=2!
// gate_ptrs/up_ptrs/down_ptrs are device arrays of length [n_tokens * n_expert_used].
// A nullptr entry skips that (tok, slot) (e.g. expert owned by peer GPU in EP=2!).
bool launch_ggml_moe_experts_ptrs_gpu(KernelContext & kctx,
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
                                      bool use_geglu,
                                      float swiglu_limit);

// Wave 11L: Active-Expert Deduplicated Parallel-U GGML MoE for T=1..16 (UD-IQ1_S / IQ2 / IQ3 / MXFP4 / K-Quants)!
// Reuses LUT/weight loads across speculative tokens hitting the same expert, skips nullptr slots, 0 atomics, 0 B spills!
bool launch_ggml_moe_dedup_gpu(KernelContext & kctx,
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
                               bool use_geglu,
                               float swiglu_limit);

// Zero-host-sync GPU-bucketed Tile16-Swizzled MXFP4 Grouped MoE (T=1..4096):
// Deduplicates active experts on GPU, unpacks MXFP4 weights once per tile,
// and accumulates directly onto Y_f32 (e.g. pre-computed Shared Expert output).
bool launch_strix_mxfp4_moe_grouped(KernelContext & kctx,
                                    const DeviceTensor & W_gate_exps,
                                    const DeviceTensor & W_up_exps,
                                    const DeviceTensor & W_down_exps,
                                    const float * X_f32,
                                    float * Y_f32,
                                    const int32_t * topk_ids_dev,
                                    const float * topk_weights_dev,
                                    void * scratch_dev,
                                    size_t scratch_bytes,
                                    int64_t n_tokens,
                                    int n_expert_used,
                                    float swiglu_limit,
                                    hipStream_t stream);

// Zero-host-sync GPU-bucketed Tile16-Swizzled Q4_16_UNIQ (4.50 bpw, dual per-16 UE4M3 scales)
// Grouped MoE (T=1..4096) for Strix Halo (gfx11) and RDNA4 (gfx12), supporting 0-ULP lossless
// Q4_16_UNIQ -> BF16 WMMA prefill (T >= 64) and carry-free SWAR sdot4 decode/verify (T=1..63).
// Implements runtime support for the Q4_16_UNIQ layout (UniQ format specification, Apache-2.0, charlie12345).
bool launch_strix_uniq4_16_moe_grouped(KernelContext & kctx,
                                       const DeviceTensor & W_gate_exps,
                                       const DeviceTensor & W_up_exps,
                                       const DeviceTensor & W_down_exps,
                                       const float * X_f32,
                                       float * Y_f32,
                                       const int32_t * topk_ids_dev,
                                       const float * topk_weights_dev,
                                       void * scratch_dev,
                                       size_t scratch_bytes,
                                       int64_t n_tokens,
                                       int n_expert_used,
                                       float swiglu_limit,
                                       hipStream_t stream);

} // namespace rocmfpx
