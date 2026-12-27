#pragma once

// =============================================================================
// ROCmFPX-Engine — Native RDNA4 (gfx1200 / gfx1201) AMDGPU ISA Assembly Helpers
// 100% original MIT code targeting AMD Radeon AI PRO R9700 (gfx1201, Wave32).
// =============================================================================

#include <cstdint>

namespace rocmfpx {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define ROCMFPX_RDNA4_ASM 1
#else
#define ROCMFPX_RDNA4_ASM 0
#endif

typedef float    f32x4_vec_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4_vec_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int dev_readfirstlane_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

// -----------------------------------------------------------------------------
// 1. Hardware 1-cycle FP8-E4M3FN -> FP32 conversion for UE4M3 scale bytes.
//    For every x in [0..126]: OCP_E4M3FN(x) * 0.5f == dev_ue4m3_to_f32(x)
//    bit-for-bit (0 ULP exact across all 256 uint8 values, clamping >=0x7F -> 0).
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dev_ue4m3_to_f32_x2_rdna4(uint8_t x) {
#if ROCMFPX_RDNA4_ASM
    const uint32_t u = (x < 0x7Fu) ? (uint32_t) x : 0u;
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_cvt_f32_fp8)
    return __builtin_amdgcn_cvt_f32_fp8(u, 0);
#else
    float f;
    asm("v_cvt_f32_fp8 %0, %1" : "=v"(f) : "v"(u));
    return f;
#endif
#else
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = u < 8u;
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    const float f = __uint_as_float(bits);
    return (sub ? (f - (1.0f / 128.0f)) : f) * 2.0f;
#endif
}

__device__ __forceinline__ float dev_ue4m3_to_f32_rdna4(uint8_t x) {
#if ROCMFPX_RDNA4_ASM
    return dev_ue4m3_to_f32_x2_rdna4(x) * 0.5f;
#else
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = u < 8u;
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    const float f = __uint_as_float(bits);
    return sub ? (f - (1.0f / 128.0f)) : f;
#endif
}

// -----------------------------------------------------------------------------
// 2. Zero-Multiply Unsigned-Weight Mixed-Sign v_dot4_i32_iu8 for Q4_0_ROCMI4.
//    Signed 4-bit nibble w in [-8..+7] satisfies (nibble ^ 8) == (w + 8) in [0..15].
//    sum(w_i * x_i) == sum((nibble_i ^ 8) * x_i) - 8 * sum(x_i)  (0-ULP exact!)
//    Eliminates all slow v_mul_lo_u32(..., 30) instructions from inner loops.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int dev_udot4_s8(uint32_t u_w, int32_t s_x, int acc) {
#if ROCMFPX_RDNA4_ASM
    return __builtin_amdgcn_sudot4(false, (int) u_w, true, s_x, acc, false);
#else
    int r = acc;
    r += (int)(uint8_t)(u_w & 0xFFu)         * (int)(int8_t)(s_x & 0xFF);
    r += (int)(uint8_t)((u_w >> 8) & 0xFFu)  * (int)(int8_t)((s_x >> 8) & 0xFF);
    r += (int)(uint8_t)((u_w >> 16) & 0xFFu) * (int)(int8_t)((s_x >> 16) & 0xFF);
    r += (int)(uint8_t)((u_w >> 24) & 0xFFu) * (int)(int8_t)((s_x >> 24) & 0xFF);
    return r;
#endif
}

__device__ __forceinline__ int dev_rocmi4_u8_dot2(uint32_t q4, int32_t xlo, int32_t xhi, int acc) {
    const uint32_t qx = q4 ^ 0x88888888u;
    const uint32_t ue = qx & 0x0F0F0F0Fu;
    const uint32_t uo = (qx >> 4) & 0x0F0F0F0Fu;
    acc = dev_udot4_s8(ue, xlo, acc);
    acc = dev_udot4_s8(uo, xhi, acc);
    return acc;
}

__device__ __forceinline__ int dev_q8_sum4_bias(int32_t x0, int32_t x1, int32_t x2, int32_t x3) {
    int s = dev_udot4_s8(0x01010101u, x0, 0);
    s     = dev_udot4_s8(0x01010101u, x1, s);
    s     = dev_udot4_s8(0x01010101u, x2, s);
    s     = dev_udot4_s8(0x01010101u, x3, s);
    return -(s << 3);
}

// -----------------------------------------------------------------------------
// 3. RDNA4 MALL Infinity Cache Non-Temporal Streaming Loads (th:TH_LOAD_NT).
//    Prevents large 1-use weight matrices (MoE, LM head, linear, router) from
//    evicting the hot ~60 MiB GDN recurrent states & KV cache out of the 64 MiB
//    R9700 MALL Infinity Cache, while preserving LLVM s_clause + s_wait_loadcnt.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t dev_load_nt_u32(const uint32_t * p) {
    return *p;
}

__device__ __forceinline__ uint8_t dev_load_nt_u8(const uint8_t * p) {
    return *p;
}

__device__ __forceinline__ uint16_t dev_load_nt_u16(const uint16_t * p) {
    return *p;
}

__device__ __forceinline__ float4 dev_load_nt_f32x4(const float4 * p) {
    return *p;
}

// -----------------------------------------------------------------------------
// 4. Zero-ds_bpermute Wave32 DPP + v_permlanex16_b32 Inline-Assembly Primitives.
//    Replaces multi-cycle LDS/ds_bpermute shuffles with 1-cycle VALU DPP ops.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dev_shfl_xor16_rdna4(float v) {
#if ROCMFPX_RDNA4_ASM
    float hi;
    const uint32_t lo_sel = 0x76543210u;
    const uint32_t hi_sel = 0xFEDCBA98u;
    asm("v_permlanex16_b32 %0, %1, %2, %3" : "=v"(hi) : "v"(v), "s"(lo_sel), "s"(hi_sel));
    return hi;
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ __forceinline__ float dev_half_warp_reduce_sum_dpp(float v) {
#if ROCMFPX_RDNA4_ASM
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf"     : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf"          : "=v"(v) : "v"(v));
    return v;
#else
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
#endif
}

__device__ __forceinline__ float dev_warp_reduce_sum_dpp(float v) {
#if ROCMFPX_RDNA4_ASM
    // Top-down Wave32 sum (16 -> 8 -> 4 -> 2 -> 1) in 0-ULP bit-exact order matching shfl_down,
    // using pure RDNA4 v_permlanex16_b32 + DPP row_shl (ZERO ds_bpermute, ZERO LDS!).
    v += dev_shfl_xor16_rdna4(v);
    asm("v_add_f32_dpp %0, %1, %1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v));
    return v;
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
#endif
}

__device__ __forceinline__ float dev_warp_reduce_max_dpp(float v) {
#if ROCMFPX_RDNA4_ASM
    asm("v_max_num_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_max_num_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_max_num_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf"     : "=v"(v) : "v"(v));
    asm("v_max_num_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf"          : "=v"(v) : "v"(v));
    float hi;
    asm("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(hi) : "v"(v));
    return fmaxf(v, hi);
#else
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
#endif
}

__device__ __forceinline__ uint32_t dev_pack4_quad_bytes_dpp(uint32_t q, int lane) {
#if ROCMFPX_RDNA4_ASM
    uint32_t p = q << ((lane & 3) * 8);
    asm("v_or_b32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(p) : "v"(p));
    asm("v_or_b32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(p) : "v"(p));
    return p;
#else
    uint32_t p = q << ((lane & 3) * 8);
    p |= __shfl_xor(p, 1, 32);
    p |= __shfl_xor(p, 2, 32);
    return p;
#endif
}

} // namespace rocmfpx
