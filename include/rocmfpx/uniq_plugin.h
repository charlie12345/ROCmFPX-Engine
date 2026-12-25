// SPDX-License-Identifier: MIT
// ROCmFPX-Engine External UniQ Quantizer Plugin C ABI
//
// Defines a zero-overhead C function-table interface loaded once at startup via
// dlopen() / LoadLibrary() when UniQ quantization (-t UNIQ-4 / --uniq-opt /
// --uniq-budget-gb / --bf16-core) is requested. Inference (rocmfpx-engine) never
// loads this plugin and executes native Q4_16_UNIQ / Q6_0 / Q8_0 / BF16 HIP
// kernels directly.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ROCMFPX_UNIQ_PLUGIN_ABI_VERSION 2u
#define ROCMFPX_UNIQ_PLUGIN_ENTRY_SYMBOL "rocmfpx_uniq_plugin_get_api"

typedef struct RocmfpxUniqMckpItem {
    int32_t layer;
    int32_t is_down;       // 0 = gate+up pair, 1 = down
    int64_t bytes_q4;
    int64_t bytes_uniq4;
    int64_t bytes_q6;
    int64_t bytes_q8;
    double  err_q4;
    double  err_uniq4;
    double  err_q6;
    double  err_q8;
    int32_t out_rung;      // output: 0 = Q4_0_ROCMI4, 1 = Q4_16_UNIQ, 2 = Q6_0_ROCMFPX, 3 = Q8_0
} RocmfpxUniqMckpItem;

typedef struct RocmfpxUniqPluginAPI {
    uint32_t     abi_version;
    const char * quantizer_name; // e.g. "UniQ v1.1.0 (charlie12345)"
    const char * version_str;    // e.g. "1.1.0"
    const char * format_str;     // e.g. "Q4_16_UNIQ"
    const char * license_str;    // e.g. "Apache-2.0"

    // Quantize one FP32 row (length K % 32 == 0) into Q4_16_UNIQ (18B / 32 weights).
    // `dst` may be NULL for error-scoring-only passes; `h_w` and `out_werr` may be NULL.
    void (*quantize_row_uniq4_16)(const float * x,
                                  uint8_t *     dst,
                                  int64_t       K,
                                  const float * h_w,
                                  double *      out_werr);

    // Compute per-expert hidden-neuron permutation + diagonal balancing scales.
    // `h_dn` may be NULL. Outputs: `perm_out[ff]`, `alpha_out[ff]`, `h_dn_out[ff]`.
    void (*compute_expert_transform)(int64_t       ff,
                                     const float * w_dn_max,
                                     const float * w_up_max,
                                     float         up_amax,
                                     const float * h_dn,
                                     uint16_t *    perm_out,
                                     float *       alpha_out,
                                     float *       h_dn_out);

    // Solve budgeted 4-rung precision allocation (Q4_0 -> Q4_16_UNIQ -> Q6_0 -> Q8_0).
    // Writes `items[i].out_rung` in-place and returns total allocated GPU bytes.
    int64_t (*solve_mckp_4rung)(RocmfpxUniqMckpItem * items,
                                int32_t               n_items,
                                int64_t               base_gpu_bytes,
                                int64_t               budget_bytes);

    // Return sub-UE4M3 plane `.scale` refinement grid: mult = 2^(kp / pow_denom) for kp in [kp_lo, kp_hi].
    void (*plane_scale_grid)(int32_t * kp_lo, int32_t * kp_hi, float * pow_denom);

    // Classify default target tier for a tensor name under UniQ mode.
    // Returns: 0 = preserve source (BF16/F16), 1 = Q4_16_UNIQ, 2 = Q6_0_ROCMFPX, 3 = Q8_0, -1 = host default.
    int32_t (*classify_core_tier)(const char * tensor_name, int32_t is_moe_model, int32_t bf16_core);
} RocmfpxUniqPluginAPI;

typedef const RocmfpxUniqPluginAPI * (*RocmfpxUniqPluginGetApiFn)(void);

#ifdef __cplusplus
}
#endif
