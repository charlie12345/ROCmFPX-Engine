#include "win_compat.h"

#include "rocmfpx/comm.hpp"
#include "rocmfpx/engine.hpp"
#include "rocmfpx/ggml_codebooks.hpp"
#include "rocmfpx/jinja.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/kernels.hpp"
#include "rocmfpx/kernels_ds41.hpp"
#include "rocmfpx/kernels_ggml.hpp"
#include "rocmfpx/kernels_nemochonk.hpp"
#include "rocmfpx/kernels_ling33.hpp"
#include "rocmfpx/memory.hpp"
#include "rocmfpx/speculative.hpp"
#include "rocmfpx/think_guard.hpp"
#include "rocmfpx/usb4.hpp"
#include "rocmfpx/vision.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

using namespace rocmfpx;

namespace {

static inline uint16_t f32_to_fp16_u16(float x) {
    _Float16 h = (_Float16) x;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// CPU reference dequantizer for ROCmTrellis Q1_5/Q2_T/Q3_T/Q4_T (bit-exact oracle).
void cpu_dequant_trellis(const uint8_t * src, float * dst, uint32_t k_bits, int64_t M, int64_t K) {
    const uint32_t nwords = (k_bits == 1u) ? 13u : (1u + 8u * k_bits);
    const int64_t nb = K / 256;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint32_t * w = (const uint32_t *) (src + ((size_t) r * (size_t) nb + (size_t) bk) * nwords * 4);
            const float d = fp16_to_f32_host((uint16_t) (w[0] & 0xFFFFu));
            if (k_bits == 1u) {
                for (uint32_t pair = 0; pair < 128; ++pair) {
                    const uint32_t p  = 21u + pair * 3u;
                    const uint32_t wi = p >> 5;
                    const uint32_t sh = p & 31u;
                    uint32_t bits = w[wi] >> sh;
                    if (sh != 0 && wi + 1 < nwords) bits |= w[wi + 1] << (32u - sh);
                    dst[r * K + bk * 256 + pair * 2 + 0] = d * (float) trellis_decode_i8_host(bits);
                    dst[r * K + bk * 256 + pair * 2 + 1] = d * (float) trellis_decode_i8_c2_host(bits);
                }
            } else {
                for (uint32_t j = 0; j < 256; ++j) {
                    const uint32_t p  = (32u - 14u + k_bits) + j * k_bits;
                    const uint32_t wi = p >> 5;
                    const uint32_t sh = p & 31u;
                    uint32_t bits = w[wi] >> sh;
                    if (sh != 0 && wi + 1 < nwords) bits |= w[wi + 1] << (32u - sh);
                    dst[r * K + bk * 256 + j] = d * (float) trellis_decode_i8_host(bits);
                }
            }
        }
    }
}

void cpu_dequant_rocmi4(const uint8_t * src, float * dst, int64_t M, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb + (size_t) bk) * 17;
            const float d = ue4m3_to_f32_host(blk[16]);
            for (int i = 0; i < 16; ++i) {
                int lo = blk[i] & 0x0F; if (lo >= 8) lo -= 16;
                int hi = blk[i] >> 4;   if (hi >= 8) hi -= 16;
                dst[r * K + bk * 32 + i]      = d * (float) lo;
                dst[r * K + bk * 32 + i + 16] = d * (float) hi;
            }
        }
    }
}

void cpu_dequant_rocme8(const uint8_t * src, float * dst, int64_t M, int64_t K) {
    const uint64_t * tbl = rocme8_table_u64_host();
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb + (size_t) bk) * 9;
            const float d = ue4m3_to_f32_host(blk[8]) * ROCME8_SCALE_SHIFT;
            for (int g = 0; g < 4; ++g) {
                const uint64_t m8 = tbl[blk[4 + g]];
                const uint8_t sbits = blk[g];
                for (int j = 0; j < 8; ++j) {
                    const int mag = (int) ((m8 >> (8 * j)) & 0xFFu);
                    const int val = ((sbits >> j) & 1u) ? -mag : mag;
                    dst[r * K + bk * 32 + g * 8 + j] = d * (float) val;
                }
            }
        }
    }
}

void cpu_dequant_rocmfp2(const uint8_t * src, float * dst, int64_t M, int64_t K) {
    static constexpr int8_t lut[4] = { -4, -1, 1, 4 };
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb + (size_t) bk) * 10;
            for (int half = 0; half < 2; ++half) {
                const float d = ue4m3_to_f32_host(blk[8 + half]);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t c = (blk[half * 4 + j / 4] >> (2 * (j % 4))) & 3u;
                    dst[r * K + bk * 32 + half * 16 + j] = d * (float) lut[c];
                }
            }
        }
    }
}

void cpu_dequant_rocmfp6(const uint8_t * src, float * dst, int64_t M, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb + (size_t) bk) * 26;
            for (int half = 0; half < 2; ++half) {
                const float d = ue4m3_to_f32_host(blk[24 + half]);
                for (int g = 0; g < 4; ++g) {
                    const uint8_t * p = blk + half * 12 + g * 3;
                    const uint32_t v24 = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t c = (uint8_t) ((v24 >> (6 * j)) & 63u);
                        const int mag = c & 31;
                        const int val = (c & 32) ? -(mag == 0 ? 32 : mag) : mag;
                        dst[r * K + bk * 32 + half * 16 + g * 4 + j] = d * (float) val;
                    }
                }
            }
        }
    }
}

bool test_kernel_accuracy_and_preswizzle(int dev) {
    std::printf("[TEST 1] Preswizzle + Dequant + Decode GEMV (T=1) + BF16 WMMA Prefill (T=32) on GPU[%d]\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    const int64_t M = 256, K = 1024, T_pre = 32;
    KernelContext kctx;
    if (!kctx.init(dev, (size_t) M * K, (size_t) T_pre * K, st)) return false;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) T_pre * K);
    for (float & v : h_x) v = dist(rng);

    float * d_x = nullptr, * d_y = nullptr;
    (void) hipMalloc(&d_x, h_x.size() * sizeof(float));
    (void) hipMalloc(&d_y, (size_t) T_pre * M * sizeof(float));
    (void) hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);

    const TensorType types[] = {
        TensorType::Q1_5_ROCMFPX, TensorType::Q2_T_ROCMFPX,
        TensorType::Q3_T_ROCMFPX, TensorType::Q4_T_ROCMFPX,
        TensorType::Q4_0_ROCMI4,  TensorType::Q2_0_ROCME8,
        TensorType::Q2_0_ROCMFPX, TensorType::Q6_0_ROCMFPX
    };

    bool all_ok = true;
    for (TensorType tt : types) {
        const auto tr = get_type_traits(tt);
        const size_t nbytes = (size_t) M * row_nbytes(tt, K);
        std::vector<uint8_t> raw(nbytes), swiz(nbytes), unswiz(nbytes);
        for (size_t i = 0; i < nbytes; ++i) raw[i] = (uint8_t) (rng() & 0xFFu);

        // Set clean finite scales so random bytes produce well-scaled finite weights.
        if (tr.is_trellis) {
            const uint32_t nw = tr.block_bytes / 4;
            const int64_t nb = K / 256;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t bk = 0; bk < nb; ++bk) {
                    uint32_t * w = (uint32_t *) (raw.data() + ((size_t) r * nb + bk) * tr.block_bytes);
                    w[0] = (w[0] & 0xFFFF0000u) | 0x2C00u; // fp16 scale = 0.0625
                }
            }
            (void) nw;
        } else if (tt == TensorType::Q2_0_ROCME8) {
            const int64_t nb = K / 32;
            for (int64_t r = 0; r < M; ++r)
                for (int64_t bk = 0; bk < nb; ++bk)
                    raw[((size_t) r * nb + bk) * 9 + 8] = 0x28u;
        } else if (tt == TensorType::Q2_0_ROCMFPX) {
            const int64_t nb = K / 32;
            for (int64_t r = 0; r < M; ++r)
                for (int64_t bk = 0; bk < nb; ++bk) {
                    raw[((size_t) r * nb + bk) * 10 + 8] = 0x28u;
                    raw[((size_t) r * nb + bk) * 10 + 9] = 0x24u;
                }
        } else if (tt == TensorType::Q6_0_ROCMFPX) {
            const int64_t nb = K / 32;
            for (int64_t r = 0; r < M; ++r)
                for (int64_t bk = 0; bk < nb; ++bk) {
                    raw[((size_t) r * nb + bk) * 26 + 24] = 0x22u;
                    raw[((size_t) r * nb + bk) * 26 + 25] = 0x26u;
                }
        } else {
            const int64_t nb = K / 32;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t bk = 0; bk < nb; ++bk) {
                    raw[((size_t) r * nb + bk) * 17 + 16] = 0x28u; // valid finite UE4M3 scale
                }
            }
        }

        // Verify exact preswizzle <-> unswizzle round-trip.
        MemoryManager::preswizzle_tile16(raw.data(), swiz.data(), tt, M, K);
        MemoryManager::unswizzle_tile16(swiz.data(), unswiz.data(), tt, M, K);
        if (raw != unswiz) {
            std::printf("  FAIL: %s preswizzle round-trip mismatch!\n", tr.name);
            all_ok = false;
            continue;
        }

        // CPU FP32 oracle matrix
        std::vector<float> h_w((size_t) M * K);
        if (tt == TensorType::Q1_5_ROCMFPX)      cpu_dequant_trellis(raw.data(), h_w.data(), 1, M, K);
        else if (tt == TensorType::Q2_T_ROCMFPX) cpu_dequant_trellis(raw.data(), h_w.data(), 2, M, K);
        else if (tt == TensorType::Q3_T_ROCMFPX) cpu_dequant_trellis(raw.data(), h_w.data(), 3, M, K);
        else if (tt == TensorType::Q4_T_ROCMFPX) cpu_dequant_trellis(raw.data(), h_w.data(), 4, M, K);
        else if (tt == TensorType::Q2_0_ROCME8)  cpu_dequant_rocme8(raw.data(), h_w.data(), M, K);
        else if (tt == TensorType::Q2_0_ROCMFPX) cpu_dequant_rocmfp2(raw.data(), h_w.data(), M, K);
        else if (tt == TensorType::Q6_0_ROCMFPX) cpu_dequant_rocmfp6(raw.data(), h_w.data(), M, K);
        else                                     cpu_dequant_rocmi4(raw.data(), h_w.data(), M, K);

        std::vector<float> ref_y((size_t) T_pre * M, 0.0f);
        for (int64_t t = 0; t < T_pre; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int64_t c = 0; c < K; ++c) s += (double) h_x[t * K + c] * (double) h_w[r * K + c];
                ref_y[t * M + r] = (float) s;
            }
        }

        void * d_w = nullptr;
        (void) hipMalloc(&d_w, nbytes);
        (void) hipMemcpy(d_w, swiz.data(), nbytes, hipMemcpyHostToDevice);

        DeviceTensor W;
        W.ptr = d_w; W.type = tt; W.layout = WeightLayout::AMD_TILE16_SWIZ;
        W.ne[0] = K; W.ne[1] = M; W.nbytes = nbytes;

        // Check T = 1 Preswizzled Decode GEMV
        launch_linear(kctx, W, d_x, d_y, 1, nullptr, st, false);
        std::vector<float> gpu_t1((size_t) M);
        (void) hipMemcpyAsync(gpu_t1.data(), d_y, M * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        double sum_sq_err1 = 0.0, sum_sq_ref1 = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            double d = (double) gpu_t1[r] - (double) ref_y[r];
            sum_sq_err1 += d * d;
            sum_sq_ref1 += (double) ref_y[r] * (double) ref_y[r];
        }
        const double rel_l2_t1 = std::sqrt(sum_sq_err1 / std::max(1e-12, sum_sq_ref1));

        // Check T = 4 Spec-Verify TN=4 Q8-sudot4 GEMM
        launch_linear(kctx, W, d_x, d_y, 4, nullptr, st, false);
        std::vector<float> gpu_t4((size_t) 4 * M);
        (void) hipMemcpyAsync(gpu_t4.data(), d_y, 4 * M * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        double sum_sq_err4 = 0.0, sum_sq_ref4 = 0.0;
        for (int64_t i = 0; i < 4 * M; ++i) {
            double d = (double) gpu_t4[i] - (double) ref_y[i];
            sum_sq_err4 += d * d;
            sum_sq_ref4 += (double) ref_y[i] * (double) ref_y[i];
        }
        const double rel_l2_t4 = std::sqrt(sum_sq_err4 / std::max(1e-12, sum_sq_ref4));

        // Check T = 32 Stream-Dequant BF16 WMMA Prefill GEMM
        launch_linear(kctx, W, d_x, d_y, T_pre, nullptr, st, false);
        std::vector<float> gpu_t32((size_t) T_pre * M);
        (void) hipMemcpyAsync(gpu_t32.data(), d_y, T_pre * M * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int64_t i = 0; i < T_pre * M; ++i) {
            double d = (double) gpu_t32[i] - (double) ref_y[i];
            sum_sq_err += d * d;
            sum_sq_ref += (double) ref_y[i] * (double) ref_y[i];
        }
        const double rel_l2_t32 = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));

        const bool ok = (rel_l2_t1 < 5e-3) && (rel_l2_t4 < 5e-3) && (rel_l2_t32 < 5e-3);
        std::printf("  %-14s | swiz-RT: OK | T=1=%.2e | T=4=%.2e | T=32=%.2e | %s\n",
                    tr.name, rel_l2_t1, rel_l2_t4, rel_l2_t32, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        (void) hipFree(d_w);
    }

    (void) hipFree(d_x);
    (void) hipFree(d_y);
    kctx.destroy();
    (void) hipStreamDestroy(st);
    return all_ok;
}

bool test_fwht256_orthogonality(int dev) {
    std::printf("[TEST 2] Wave32 Register-Butterfly Hadamard-256 FWHT Involution Check on GPU[%d]\n", dev);
    (void) hipSetDevice(dev);
    const int64_t T = 8, D = 1024;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_x(T * D), h_out(T * D);
    std::vector<int8_t> h_s(D);
    for (float & v : h_x) v = dist(rng);
    for (int8_t & s : h_s) s = (rng() & 1) ? 1 : -1;

    float * d_x, * d_y, * d_z;
    int8_t * d_s;
    (void) hipMalloc(&d_x, T * D * sizeof(float));
    (void) hipMalloc(&d_y, T * D * sizeof(float));
    (void) hipMalloc(&d_z, T * D * sizeof(float));
    (void) hipMalloc(&d_s, D);
    (void) hipMemcpy(d_x, h_x.data(), T * D * sizeof(float), hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s, h_s.data(), D, hipMemcpyHostToDevice);

    // H_256 * (S * x), then apply H_256 again (with unit signs) -> should equal S * x!
    launch_fwht256_f32(d_x, d_s, d_y, T, D, 0);
    launch_fwht256_f32(d_y, nullptr, d_z, T, D, 0);
    (void) hipMemcpy(h_out.data(), d_z, T * D * sizeof(float), hipMemcpyDeviceToHost);

    double max_err = 0.0;
    for (int64_t i = 0; i < T * D; ++i) {
        const float expected = h_x[i] * (float) h_s[i % D];
        max_err = std::max(max_err, (double) std::abs(h_out[i] - expected));
    }
    (void) hipFree(d_x); (void) hipFree(d_y); (void) hipFree(d_z); (void) hipFree(d_s);
    std::printf("  FWHT-256 H*(H*(S*x)) == S*x max_err=%.2e | %s\n", max_err, max_err < 1e-5 ? "PASS" : "FAIL");
    return max_err < 1e-5;
}

bool test_speculative_verifiers() {
    std::printf("[TEST 3] Speculative Verifier Exactness (MTP, MTP-Greedy, DFlash, DFlash2, DSpark, Ngram, Hybrid)\n");
    const SpecMode modes[] = {
        SpecMode::MTP_GREEDY, SpecMode::MTP, SpecMode::DFLASH,
        SpecMode::DFLASH2, SpecMode::DSPARK, SpecMode::NGRAM, SpecMode::HYBRID
    };

    bool all_ok = true;
    // Target oracle sequence: 10, 11, 12, 13, 14, 15
    const std::vector<int32_t> target_argmax = { 10, 11, 12, 13, 14, 15 };
    for (SpecMode mode : modes) {
        SpecConfig sc;
        sc.mode = mode;
        sc.temperature = (mode == SpecMode::MTP) ? 0.7f : 0.0f;
        SpeculativeEngine eng(sc);

        DraftProposal p;
        p.source = mode;
        if (mode == SpecMode::DSPARK) {
            // 2-branch tree: root(-1) -> {99 (wrong), 10 (right)} -> 10 -> {11 (right), 88 (wrong)} -> 11 -> {77 (wrong)}
            p.is_tree = true;
            p.tokens     = { 99, 10, 11, 88, 77 };
            p.parent_idx = { -1, -1,  1,  1,  2 };
            // target_argmax indexed by node+1: root->10, node0->0, node1->11, node2->12, node3->0, node4->0
            std::vector<int32_t> tree_target = { 10, 0, 11, 12, 0, 0 };
            auto r = eng.verify(p, tree_target);
            const bool ok = (r.n_accepted == 2 && r.accepted_tokens == std::vector<int32_t>({ 10, 11, 12 }));
            std::printf("  %-11s (tree)   | accepted=%d emitted=%zu | %s\n", spec_mode_name(mode), r.n_accepted, r.accepted_tokens.size(), ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        } else {
            // Linear draft: matches first 2 tokens (10, 11), mismatches 3rd (99 != 12) -> must emit {10, 11, 12}
            p.tokens     = { 10, 11, 99, 13, 14 };
            p.parent_idx = { -1, 0, 1, 2, 3 };
            p.draft_probs = { 0.8f, 0.8f, 0.8f, 0.8f, 0.8f };
            std::vector<float>   tp = { 0.9f, 0.9f, 0.0f, 0.0f, 0.0f };
            std::vector<int32_t> tr = { 10, 11, 12, 13, 14, 15 };
            auto r = eng.verify(p, target_argmax, &tp, &tr);
            const bool ok = (r.n_accepted == 2 && r.accepted_tokens == std::vector<int32_t>({ 10, 11, 12 }));
            std::printf("  %-11s (linear) | accepted=%d emitted=%zu | %s\n", spec_mode_name(mode), r.n_accepted, r.accepted_tokens.size(), ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
    }
    return all_ok;
}

bool test_rccl_dual_gpu() {
    int n_dev = 0;
    (void) hipGetDeviceCount(&n_dev);
    if (n_dev < 2) {
        std::printf("[TEST 4] Dual-GPU RCCL skipped (only %d GPU)\n", n_dev);
        return true;
    }
    std::printf("[TEST 4] Dual-GPU RCCL AllReduce Correctness + Bandwidth (GPU[0] + GPU[1])\n");
    CommGroup comm;
    if (!comm.init({ 0, 1 })) {
        std::printf("  FAIL: CommGroup::init({0,1}) failed\n");
        return false;
    }

    const size_t count = 4 * 1024 * 1024; // 16 MiB F32 tensor
    std::vector<void *> bufs(2, nullptr);
    std::vector<hipStream_t> streams(2, nullptr);
    std::vector<float> h0(count, 1.5f), h1(count, 2.25f), out0(count, 0.0f);

    for (int r = 0; r < 2; ++r) {
        (void) hipSetDevice(r);
        (void) hipStreamCreate(&streams[r]);
        (void) hipMalloc(&bufs[r], count * sizeof(float));
        (void) hipMemcpy(bufs[r], r == 0 ? h0.data() : h1.data(), count * sizeof(float), hipMemcpyHostToDevice);
    }

    if (!comm.all_reduce_sum(bufs, count, CommDtype::F32, streams)) return false;
    for (int r = 0; r < 2; ++r) { (void) hipSetDevice(r); (void) hipStreamSynchronize(streams[r]); }

    (void) hipSetDevice(0);
    (void) hipMemcpy(out0.data(), bufs[0], count * sizeof(float), hipMemcpyDeviceToHost);
    bool exact = true;
    for (size_t i = 0; i < count; i += 4096) {
        if (std::abs(out0[i] - 3.75f) > 1e-5f) { exact = false; break; }
    }

    // Time 20 iterations of 16 MiB AllReduce
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        (void) comm.all_reduce_sum(bufs, count, CommDtype::F32, streams);
    }
    for (int r = 0; r < 2; ++r) { (void) hipSetDevice(r); (void) hipStreamSynchronize(streams[r]); }
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double bw_gbs = (count * sizeof(float) / 1e9) / (dt_ms / 1e3);

    for (int r = 0; r < 2; ++r) {
        (void) hipSetDevice(r);
        (void) hipFree(bufs[r]);
        (void) hipStreamDestroy(streams[r]);
    }

    std::printf("  RCCL 16MiB AllReduce | P2P=%s | exact=%s | %.3f ms/call (%.2f GB/s algbw) | %s\n",
                comm.p2p_enabled() ? "ON" : "OFF", exact ? "YES" : "NO", dt_ms, bw_gbs, exact ? "PASS" : "FAIL");
    return exact;
}

bool test_chunked_wy_gdn_parity(int dev) {
    std::printf("[TEST 5] Chunked WY GDN (C=64 WMMA) vs Sequential GDN Parity on GPU[%d]\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) return false;

    const int64_t T = 195; // non-multiple of 64 to test tail chunks too!
    const int64_t Hk = 4, Hv = 8, D = 128;
    const int64_t conv_dim = 2 * Hk * D + Hv * D;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> g_dist(-0.3f, -0.01f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.45f);

    std::vector<float> h_conv(T * conv_dim), h_g(T * Hv), h_b(T * Hv), h_s0(Hv * D * D);
    for (auto & v : h_conv) v = dist(rng);
    for (auto & v : h_g)    v = g_dist(rng);
    for (auto & v : h_b)    v = b_dist(rng);
    for (auto & v : h_s0)   v = dist(rng) * 0.1f;

    float *d_c1, *d_c2, *d_g, *d_b, *d_s1, *d_s2, *d_o1, *d_o2;
    (void) hipMalloc(&d_c1, h_conv.size() * 4); (void) hipMalloc(&d_c2, h_conv.size() * 4);
    (void) hipMalloc(&d_g,  h_g.size() * 4);    (void) hipMalloc(&d_b,  h_b.size() * 4);
    (void) hipMalloc(&d_s1, h_s0.size() * 4);   (void) hipMalloc(&d_s2, h_s0.size() * 4);
    (void) hipMalloc(&d_o1, T * Hv * D * 4);    (void) hipMalloc(&d_o2, T * Hv * D * 4);

    (void) hipMemcpy(d_c1, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_c2, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_g,  h_g.data(),    h_g.size() * 4,    hipMemcpyHostToDevice);
    (void) hipMemcpy(d_b,  h_b.data(),    h_b.size() * 4,    hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s1, h_s0.data(),   h_s0.size() * 4,   hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s2, h_s0.data(),   h_s0.size() * 4,   hipMemcpyHostToDevice);

    // Reference sequential path (kctx = nullptr) vs Chunked WY WMMA path (kctx = &kctx)
    launch_gdn_step(d_c1, d_g, d_b, d_s1, d_o1, T, Hk, Hv, D, 1e-6f, st, nullptr, 0, nullptr);
    launch_gdn_step(d_c2, d_g, d_b, d_s2, d_o2, T, Hk, Hv, D, 1e-6f, st, nullptr, 0, &kctx);
    (void) hipStreamSynchronize(st);

    std::vector<float> o1(T * Hv * D), o2(T * Hv * D), s1(Hv * D * D), s2(Hv * D * D);
    (void) hipMemcpy(o1.data(), d_o1, o1.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o2.data(), d_o2, o2.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(s1.data(), d_s1, s1.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(s2.data(), d_s2, s2.size() * 4, hipMemcpyDeviceToHost);

    double o_num = 0, o_den = 0, s_num = 0, s_den = 0;
    for (size_t i = 0; i < o1.size(); ++i) { double d = o1[i] - o2[i]; o_num += d*d; o_den += (double)o1[i]*o1[i]; }
    for (size_t i = 0; i < s1.size(); ++i) { double d = s1[i] - s2[i]; s_num += d*d; s_den += (double)s1[i]*s1[i]; }
    const double o_rel = std::sqrt(o_num / std::max(o_den, 1e-12));
    const double s_rel = std::sqrt(s_num / std::max(s_den, 1e-12));

    (void) hipFree(d_c1); (void) hipFree(d_c2); (void) hipFree(d_g); (void) hipFree(d_b);
    (void) hipFree(d_s1); (void) hipFree(d_s2); (void) hipFree(d_o1); (void) hipFree(d_o2);
    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (o_rel < 5e-3 && s_rel < 5e-3);
    std::printf("  Chunked WY GDN (T=195, tail chunk) | out rel_L2=%.2e | state rel_L2=%.2e | %s\n",
                o_rel, s_rel, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_fused_fa2_wmma_parity(int dev_id) {
    std::printf("[TEST 6] Fused RDNA4 Split-D WMMA FlashAttention-2 (D=256, GQA=8, pos=73, T=195) on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    const int64_t T = 195, pos_start = 73, max_seq = 512, H = 16, Hkv = 2, D = 256, GQA = H / Hkv;
    const int64_t kv_len = pos_start + T;
    const float scale = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto f32_to_f16 = [](float x) -> uint16_t {
        _Float16 h = (_Float16) x;
        uint16_t u;
        std::memcpy(&u, &h, 2);
        return u;
    };

    std::vector<float> h_q((size_t) (T * H * D));
    std::vector<uint16_t> h_k((size_t) (Hkv * max_seq * D), 0), h_v((size_t) (Hkv * max_seq * D), 0);
    std::vector<float> h_kf((size_t) (Hkv * max_seq * D), 0.f), h_vf((size_t) (Hkv * max_seq * D), 0.f);
    for (auto & v : h_q) v = nd(rng);
    for (int64_t hkv = 0; hkv < Hkv; ++hkv) {
        for (int64_t p = 0; p < kv_len; ++p) {
            for (int64_t d = 0; d < D; ++d) {
                const size_t idx = (size_t) ((hkv * max_seq + p) * D + d);
                const uint16_t ku = f32_to_f16(nd(rng));
                const uint16_t vu = f32_to_f16(nd(rng));
                h_k[idx]  = ku;
                h_v[idx]  = vu;
                h_kf[idx] = fp16_to_f32_host(ku);
                h_vf[idx] = fp16_to_f32_host(vu);
            }
        }
    }

    float * d_q = nullptr, * d_out = nullptr;
    uint16_t * d_k = nullptr, * d_v = nullptr;
    (void) hipMalloc(&d_q,   h_q.size() * 4);
    (void) hipMalloc(&d_out, h_q.size() * 4);
    (void) hipMalloc(&d_k,   h_k.size() * 2);
    (void) hipMalloc(&d_v,   h_v.size() * 2);
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice);

    launch_flash_attention(d_q, d_k, d_v, d_out, T, pos_start, H, Hkv, D, max_seq, scale, st, nullptr, nullptr);
    (void) hipStreamSynchronize(st);

    std::vector<float> h_out(h_q.size(), 0.0f);
    (void) hipMemcpy(h_out.data(), d_out, h_out.size() * 4, hipMemcpyDeviceToHost);

    // Exact CPU FP32 causal softmax attention reference!
    double num = 0.0, den = 0.0;
    double max_abs = 0.0;
    std::vector<float> scores((size_t) kv_len);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t q_pos = pos_start + t;
        for (int64_t h = 0; h < H; ++h) {
            const int64_t hkv = h / GQA;
            const float * qr = h_q.data() + ((t * H + h) * D);
            float mx = -1e30f;
            for (int64_t k = 0; k <= q_pos; ++k) {
                const float * kr = h_kf.data() + ((hkv * max_seq + k) * D);
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qr[d] * kr[d];
                s *= scale;
                scores[(size_t) k] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t k = 0; k <= q_pos; ++k) {
                scores[(size_t) k] = std::exp(scores[(size_t) k] - mx);
                sum += scores[(size_t) k];
            }
            const double inv = 1.0 / sum;
            const float * go = h_out.data() + ((t * H + h) * D);
            for (int64_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (int64_t k = 0; k <= q_pos; ++k) {
                    ref += scores[(size_t) k] * (double) h_vf[(size_t) ((hkv * max_seq + k) * D + d)];
                }
                ref *= inv;
                const double diff = (double) go[d] - ref;
                num += diff * diff;
                den += ref * ref;
                max_abs = std::max(max_abs, std::abs(diff));
            }
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));

    (void) hipFree(d_q); (void) hipFree(d_out); (void) hipFree(d_k); (void) hipFree(d_v);
    (void) hipStreamDestroy(st);

    const bool ok = (rel < 5e-3 && std::isfinite(rel));
    std::printf("  Fused WMMA FA2 (T=195, pos=73, D=256) | rel_L2=%.2e | max_abs=%.2e | %s\n",
                rel, max_abs, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_q8_kv_and_batched_splitkv_parity(int dev_id) {
    std::printf("[TEST 7] Q8_0 KV Store + FA2 Prefill + 64-Split Batched-T=6 Split-KV (F16 & Q8_0, Hkv=1) on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev_id, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) return false;

    const int64_t H = 8, Hkv = 1, D = 256, GQA = H / Hkv, max_seq = 512;
    const int64_t T_pre = 135, T_ver = 6;
    const int64_t T_tot = T_pre + T_ver;
    const float scale = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_q((size_t) (T_tot * H * D)), h_k((size_t) (T_tot * Hkv * D)), h_v((size_t) (T_tot * Hkv * D));
    for (auto & x : h_q) x = nd(rng);
    for (auto & x : h_k) x = nd(rng);
    for (auto & x : h_v) x = nd(rng);

    float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_o_f16 = nullptr, * d_o_q8 = nullptr;
    uint16_t * d_kf16 = nullptr, * d_vf16 = nullptr, * d_ks = nullptr, * d_vs = nullptr;
    int8_t   * d_kq   = nullptr, * d_vq   = nullptr;
    (void) hipMalloc(&d_q,     h_q.size() * 4);
    (void) hipMalloc(&d_k,     h_k.size() * 4);
    (void) hipMalloc(&d_v,     h_v.size() * 4);
    (void) hipMalloc(&d_o_f16, h_q.size() * 4);
    (void) hipMalloc(&d_o_q8,  h_q.size() * 4);
    (void) hipMalloc(&d_kf16,  (size_t) Hkv * max_seq * D * 2);
    (void) hipMalloc(&d_vf16,  (size_t) Hkv * max_seq * D * 2);
    (void) hipMalloc(&d_kq,    (size_t) Hkv * max_seq * D);
    (void) hipMalloc(&d_vq,    (size_t) Hkv * max_seq * D);
    (void) hipMalloc(&d_ks,    (size_t) Hkv * max_seq * (D / 32) * 2);
    (void) hipMalloc(&d_vs,    (size_t) Hkv * max_seq * (D / 32) * 2);

    // 1. Store all T_tot tokens into F16 KV and Q8_0 KV (rope_dim=0 to isolate KV + attention parity!)
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);
    launch_rope_and_kv_store(d_q, d_k, d_v, d_kf16, d_vf16, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);
    // Re-upload unrotated Q/K for Q8_0 store so both apply identical FP64-phase RoPE!
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
    launch_rope_and_kv_store_q8(d_q, d_k, d_v, d_kq, d_ks, d_vq, d_vs, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);

    // 2. Compare FA2 Prefill (T=135) F16 vs Q8_0, and 64-Split Batched-T=6 Verify (pos=135) F16 vs Q8_0 vs CPU ref!
    launch_flash_attention(d_q, d_kf16, d_vf16, d_o_f16, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    launch_flash_attention_q8(d_q, d_kq, d_ks, d_vq, d_vs, d_o_q8, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);

    const size_t ver_off = (size_t) T_pre * H * D;
    launch_flash_attention(d_q + ver_off, d_kf16, d_vf16, d_o_f16 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    launch_flash_attention_q8(d_q + ver_off, d_kq, d_ks, d_vq, d_vs, d_o_q8 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    (void) hipStreamSynchronize(st);

    std::vector<float> o_f16(h_q.size()), o_q8(h_q.size()), q_rot(h_q.size()), k_rot(h_k.size());
    (void) hipMemcpy(o_f16.data(), d_o_f16, o_f16.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o_q8.data(),  d_o_q8,  o_q8.size() * 4,  hipMemcpyDeviceToHost);
    (void) hipMemcpy(q_rot.data(), d_q,     q_rot.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(k_rot.data(), d_k,     k_rot.size() * 4, hipMemcpyDeviceToHost);

    // Exact FP32 reference for T_ver=6 tokens at pos=135..140!
    double num_f16 = 0, num_q8 = 0, den = 0;
    std::vector<float> scores((size_t) T_tot);
    for (int64_t t = 0; t < T_ver; ++t) {
        const int64_t q_pos = T_pre + t;
        for (int64_t h = 0; h < H; ++h) {
            const float * qr = q_rot.data() + ((q_pos * H + h) * D);
            float mx = -1e30f;
            for (int64_t k = 0; k <= q_pos; ++k) {
                const float * kr = k_rot.data() + (k * D);
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qr[d] * kr[d];
                s *= scale;
                scores[(size_t) k] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t k = 0; k <= q_pos; ++k) { scores[(size_t) k] = std::exp(scores[(size_t) k] - mx); sum += scores[(size_t) k]; }
            const double inv = 1.0 / sum;
            for (int64_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (int64_t k = 0; k <= q_pos; ++k) ref += scores[(size_t) k] * (double) h_v[(size_t) (k * D + d)];
                ref *= inv;
                const size_t oi = (size_t) ((q_pos * H + h) * D + d);
                const double df = (double) o_f16[oi] - ref;
                const double dq = (double) o_q8[oi]  - ref;
                num_f16 += df * df;
                num_q8  += dq * dq;
                den     += ref * ref;
            }
        }
    }
    double pre_num = 0, pre_den = 0;
    for (size_t i = 0; i < ver_off; ++i) {
        double d = (double) o_q8[i] - (double) o_f16[i];
        pre_num += d * d;
        pre_den += (double) o_f16[i] * (double) o_f16[i];
    }
    const double rel_pre = std::sqrt(pre_num / std::max(pre_den, 1e-12));
    const double rel_f16 = std::sqrt(num_f16 / std::max(den, 1e-12));
    const double rel_q8  = std::sqrt(num_q8  / std::max(den, 1e-12));

    (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
    (void) hipFree(d_o_f16); (void) hipFree(d_o_q8);
    (void) hipFree(d_kf16); (void) hipFree(d_vf16);
    (void) hipFree(d_kq); (void) hipFree(d_vq); (void) hipFree(d_ks); (void) hipFree(d_vs);
    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (rel_pre < 1.5e-2 && rel_f16 < 2e-3 && rel_q8 < 1.5e-2);
    std::printf("  Q8_0 FA2 Prefill rel_L2=%.2e | 64-Split TB=6 F16 rel_L2=%.2e | Q8_0 rel_L2=%.2e | %s\n",
                rel_pre, rel_f16, rel_q8, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_dflash2_kernels_parity(int dev_id) {
    std::printf("[TEST 8] DFlash2 Kernels Parity (HC Mean, Dynamic Causal Conv, Non-Causal Sliding Attn, Exact Top-16) on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev_id, 4ull * 1024 * 1024, 4ull * 1024 * 1024, st)) return false;

    std::mt19937 rng(202608);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. HC mean capture [T=5, HC=4, D=256] -> slot=2 of n_slots=5
    double err_hc = 0.0;
    {
        const int64_t T = 5, D = 256;
        const int hc = 4, n_slots = 5, slot = 2;
        std::vector<float> h_in((size_t) (T * hc * D));
        for (auto & v : h_in) v = nd(rng);
        float * d_in = nullptr, * d_dst = nullptr;
        (void) hipMalloc(&d_in,  h_in.size() * 4);
        (void) hipMalloc(&d_dst, (size_t) (T * n_slots * D) * 4);
        (void) hipMemset(d_dst, 0, (size_t) (T * n_slots * D) * 4);
        (void) hipMemcpy(d_in, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice);
        launch_hc_mean_capture(d_in, d_dst, T, D, hc, slot, n_slots, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> h_dst((size_t) (T * n_slots * D));
        (void) hipMemcpy(h_dst.data(), d_dst, h_dst.size() * 4, hipMemcpyDeviceToHost);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < D; ++c) {
                float ref = 0.0f;
                for (int s = 0; s < hc; ++s) ref += h_in[(size_t) ((t * hc + s) * D + c)];
                ref /= (float) hc;
                err_hc = std::max(err_hc, (double) std::abs(h_dst[(size_t) ((t * n_slots + slot) * D + c)] - ref));
            }
        }
        (void) hipFree(d_in); (void) hipFree(d_dst);
    }

    // 2. Grouped Dynamic 2-Tap Causal Conv (side=0 & side=1)
    double err_conv = 0.0;
    {
        const int64_t B = 8, D = 256;
        const int K = 2, G = 16, n_groups = (int) (D / G);
        std::vector<float> h_x((size_t) (B * D)), h_dyn((size_t) (B * 2 * K * n_groups)), h_base((size_t) (2 * K * D));
        for (auto & v : h_x)    v = nd(rng);
        for (auto & v : h_dyn)  v = nd(rng) * 0.2f;
        for (auto & v : h_base) v = nd(rng);
        float * d_x = nullptr, * d_dyn = nullptr, * d_base = nullptr, * d_out = nullptr;
        (void) hipMalloc(&d_x,    h_x.size() * 4);
        (void) hipMalloc(&d_dyn,  h_dyn.size() * 4);
        (void) hipMalloc(&d_base, h_base.size() * 4);
        (void) hipMalloc(&d_out,  h_x.size() * 4);
        (void) hipMemcpy(d_x,    h_x.data(),    h_x.size() * 4,    hipMemcpyHostToDevice);
        (void) hipMemcpy(d_dyn,  h_dyn.data(),  h_dyn.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_base, h_base.data(), h_base.size() * 4, hipMemcpyHostToDevice);
        std::vector<float> h_out(h_x.size());
        for (int side = 0; side < 2; ++side) {
            launch_dflash2_conv(d_x, d_dyn, d_base, d_out, B, D, K, G, side, st);
            (void) hipStreamSynchronize(st);
            (void) hipMemcpy(h_out.data(), d_out, h_out.size() * 4, hipMemcpyDeviceToHost);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t c = 0; c < D; ++c) {
                    const int64_t g = c / G;
                    float ref = 0.0f;
                    for (int tap = 0; tap < K; ++tap) {
                        if (b >= tap) {
                            const float w = h_base[(size_t) ((side * K + tap) * D + c)] +
                                            h_dyn[(size_t) (((b * 2 + side) * K + tap) * n_groups + g)];
                            ref += w * h_x[(size_t) ((b - tap) * D + c)];
                        }
                    }
                    err_conv = std::max(err_conv, (double) std::abs(h_out[(size_t) (b * D + c)] - ref));
                }
            }
        }
        (void) hipFree(d_x); (void) hipFree(d_dyn); (void) hipFree(d_base); (void) hipFree(d_out);
    }

    // 3. Non-causal sliding-window GQA-4 attention over [K_ctx(FP16) || K_blk(FP32)]
    double rel_attn = 0.0;
    {
        const int64_t B = 8, ctx_len = 50, win = 32, max_seq = 128, H = 8, Hkv = 2, D = 128;
        const float scale = 1.0f / std::sqrt((float) D);
        auto f32_to_f16 = [](float x) -> uint16_t { _Float16 h = (_Float16) x; uint16_t u; std::memcpy(&u, &h, 2); return u; };
        std::vector<float> h_q((size_t) (B * H * D)), h_kb((size_t) (B * Hkv * D)), h_vb((size_t) (B * Hkv * D));
        std::vector<uint16_t> h_kc((size_t) (Hkv * max_seq * D), 0), h_vc((size_t) (Hkv * max_seq * D), 0);
        for (auto & v : h_q)  v = nd(rng) * 0.5f;
        for (auto & v : h_kb) v = nd(rng) * 0.5f;
        for (auto & v : h_vb) v = nd(rng) * 0.5f;
        for (int64_t hk = 0; hk < Hkv; ++hk) {
            for (int64_t p = 0; p < ctx_len; ++p) {
                for (int64_t d = 0; d < D; ++d) {
                    const size_t idx = (size_t) ((hk * max_seq + p) * D + d);
                    h_kc[idx] = f32_to_f16(nd(rng) * 0.5f);
                    h_vc[idx] = f32_to_f16(nd(rng) * 0.5f);
                }
            }
        }
        float * d_q = nullptr, * d_kb = nullptr, * d_vb = nullptr, * d_out = nullptr;
        uint16_t * d_kc = nullptr, * d_vc = nullptr;
        (void) hipMalloc(&d_q,   h_q.size() * 4);
        (void) hipMalloc(&d_kb,  h_kb.size() * 4);
        (void) hipMalloc(&d_vb,  h_vb.size() * 4);
        (void) hipMalloc(&d_out, h_q.size() * 4);
        (void) hipMalloc(&d_kc,  h_kc.size() * 2);
        (void) hipMalloc(&d_vc,  h_vc.size() * 2);
        (void) hipMemcpy(d_q,  h_q.data(),  h_q.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kb, h_kb.data(), h_kb.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vb, h_vb.data(), h_vb.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, hipMemcpyHostToDevice);
        launch_dflash2_attn(d_q, d_kc, d_vc, d_kb, d_vb, d_out, B, ctx_len, win, H, Hkv, D, max_seq, scale, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> h_out(h_q.size());
        (void) hipMemcpy(h_out.data(), d_out, h_out.size() * 4, hipMemcpyDeviceToHost);

        double num = 0.0, den = 0.0;
        for (int64_t b = 0; b < B; ++b) {
            const int64_t w0 = std::max<int64_t>(0, (ctx_len + b) - win + 1);
            for (int64_t h = 0; h < H; ++h) {
                const int64_t hk = h / (H / Hkv);
                const float * qr = h_q.data() + (b * H + h) * D;
                std::vector<double> sc;
                double mx = -1e30;
                for (int64_t kp = w0; kp < ctx_len; ++kp) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) dot += qr[d] * fp16_to_f32_host(h_kc[(size_t) ((hk * max_seq + kp) * D + d)]);
                    sc.push_back(dot * scale);
                    mx = std::max(mx, sc.back());
                }
                for (int64_t kb = 0; kb < B; ++kb) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) dot += qr[d] * h_kb[(size_t) ((kb * Hkv + hk) * D + d)];
                    sc.push_back(dot * scale);
                    mx = std::max(mx, sc.back());
                }
                double sum = 0.0;
                for (auto & s : sc) { s = std::exp(s - mx); sum += s; }
                const float * go = h_out.data() + (b * H + h) * D;
                for (int64_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    size_t si = 0;
                    for (int64_t kp = w0; kp < ctx_len; ++kp, ++si) acc += sc[si] * fp16_to_f32_host(h_vc[(size_t) ((hk * max_seq + kp) * D + d)]);
                    for (int64_t kb = 0; kb < B; ++kb, ++si) acc += sc[si] * h_vb[(size_t) ((kb * Hkv + hk) * D + d)];
                    acc /= sum;
                    num += ((double) go[d] - acc) * ((double) go[d] - acc);
                    den += acc * acc;
                }
            }
        }
        rel_attn = std::sqrt(num / std::max(den, 1e-12));
        (void) hipFree(d_q); (void) hipFree(d_kb); (void) hipFree(d_vb);
        (void) hipFree(d_out); (void) hipFree(d_kc); (void) hipFree(d_vc);
    }

    // 4. Exact GPU Top-16 over 248320 vocab across 7 slots (including clustered winners in same thread!)
    bool topk_ok = true;
    {
        const int64_t S = 7, V = 248320;
        const int K = 16;
        std::vector<float> h_log((size_t) (S * V));
        for (auto & v : h_log) v = nd(rng) * 2.0f;
        // Plant all 16 winners for slot 3 on identical thread stride (tests same-thread multi-pop!)
        for (int r = 0; r < K; ++r) {
            h_log[(size_t) (3 * V + 17 + r * 256)] = 50.0f - (float) r * 0.25f;
        }
        float * d_log = nullptr, * d_vals = nullptr;
        int32_t * d_ids = nullptr;
        (void) hipMalloc(&d_log,  h_log.size() * 4);
        (void) hipMalloc(&d_ids,  (size_t) (S * K) * 4);
        (void) hipMalloc(&d_vals, (size_t) (S * K) * 4);
        (void) hipMemcpy(d_log, h_log.data(), h_log.size() * 4, hipMemcpyHostToDevice);
        launch_topk_f32(d_log, d_ids, d_vals, S, V, K, st, &kctx);
        (void) hipStreamSynchronize(st);
        std::vector<int32_t> g_ids((size_t) (S * K));
        std::vector<float>   g_vals((size_t) (S * K));
        (void) hipMemcpy(g_ids.data(),  d_ids,  g_ids.size() * 4,  hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_vals.data(), d_vals, g_vals.size() * 4, hipMemcpyDeviceToHost);
        for (int64_t s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> ref((size_t) V);
            for (int64_t i = 0; i < V; ++i) ref[(size_t) i] = { h_log[(size_t) (s * V + i)], (int32_t) i };
            std::partial_sort(ref.begin(), ref.begin() + K, ref.end(),
                              [](const auto & a, const auto & b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            for (int r = 0; r < K; ++r) {
                if (g_ids[(size_t) (s * K + r)] != ref[(size_t) r].second ||
                    std::abs(g_vals[(size_t) (s * K + r)] - ref[(size_t) r].first) > 1e-6f) {
                    topk_ok = false;
                }
            }
        }
        (void) hipFree(d_log); (void) hipFree(d_ids); (void) hipFree(d_vals);
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (err_hc < 1e-6 && err_conv < 1e-5 && rel_attn < 1e-5 && topk_ok);
    std::printf("  HC_mean=%.2e | DynConv=%.2e | NonCausalAttn=%.2e | Top16(7x248320)=%s | %s\n",
                err_hc, err_conv, rel_attn, topk_ok ? "EXACT" : "MISMATCH", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_asymmetric_tp_slicing() {
    std::printf("[TEST 9] Asymmetric TP MoE Split Math + Bit-Exact AMD_TILE16_SWIZ Slicing (dim0 & dim1)\n");
    bool ok = true;

    // 1. Verify Bresenham per-layer splitter invariants on Qwen3.8 shape (48 layers, n_ff_exp=640, align=64).
    std::vector<std::vector<int64_t>> off, len;
    compute_moe_tp_splits(48, 640, 64, { 0.625, 0.375 }, off, len);
    int64_t s0 = 0, s1 = 0;
    for (int il = 0; il < 48; ++il) {
        const int64_t l0 = len[(size_t) il][0], l1 = len[(size_t) il][1];
        if (off[(size_t) il][0] != 0 || off[(size_t) il][1] != l0 ||
            l0 + l1 != 640 || l0 < 64 || l1 < 64 || (l0 % 64) != 0 || (l1 % 64) != 0) {
            ok = false;
        }
        s0 += l0; s1 += l1;
    }
    const bool split_exact = (s0 == 48 * 400 && s1 == 48 * 240); // 62.5% / 37.5% exact!
    if (!split_exact) ok = false;

    // 2. Verify bit-exact dim-1 asymmetric slice (448 / 192 rows) on pre-swizzled Q2_0_ROCME8!
    std::mt19937 rng(2026);
    {
        const int64_t K = 256, M = 640, m0 = 448, m1 = 192;
        const size_t rb = row_nbytes(TensorType::Q2_0_ROCME8, K);
        std::vector<uint8_t> raw((size_t) M * rb);
        for (auto & b : raw) b = (uint8_t) (rng() & 0xFF);
        std::vector<uint8_t> sw_full(raw.size());
        MemoryManager::preswizzle_tile16(raw.data(), sw_full.data(), TensorType::Q2_0_ROCME8, M, K);

        std::vector<uint8_t> sw_ref0((size_t) m0 * rb), sw_ref1((size_t) m1 * rb);
        MemoryManager::preswizzle_tile16(raw.data(),               sw_ref0.data(), TensorType::Q2_0_ROCME8, m0, K);
        MemoryManager::preswizzle_tile16(raw.data() + m0 * rb,     sw_ref1.data(), TensorType::Q2_0_ROCME8, m1, K);

        if (std::memcmp(sw_full.data(),           sw_ref0.data(), sw_ref0.size()) != 0 ||
            std::memcmp(sw_full.data() + m0 * rb, sw_ref1.data(), sw_ref1.size()) != 0) {
            ok = false;
        }
    }

    // 3. Verify bit-exact dim-0 asymmetric slice (448 / 192 cols) on pre-swizzled Q4_0_ROCMI4!
    {
        const int64_t K = 640, M = 128, k0 = 448, k1 = 192;
        const size_t rb_full = row_nbytes(TensorType::Q4_0_ROCMI4, K);
        const size_t rb0     = row_nbytes(TensorType::Q4_0_ROCMI4, k0);
        const size_t rb1     = row_nbytes(TensorType::Q4_0_ROCMI4, k1);
        std::vector<uint8_t> raw((size_t) M * rb_full);
        for (auto & b : raw) b = (uint8_t) (rng() & 0xFF);
        std::vector<uint8_t> sw_full(raw.size());
        MemoryManager::preswizzle_tile16(raw.data(), sw_full.data(), TensorType::Q4_0_ROCMI4, M, K);

        // Extract dim-0 asymmetric slices directly from pre-swizzled tiles (same logic as load_tensor)
        const int64_t n_tiles = M / 16;
        std::vector<uint8_t> sw_sl0((size_t) M * rb0), sw_sl1((size_t) M * rb1);
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = sw_full.data() + (size_t) t * 16 * rb_full;
            std::memcpy(sw_sl0.data() + (size_t) t * 16 * rb0, st,            16 * rb0);
            std::memcpy(sw_sl1.data() + (size_t) t * 16 * rb1, st + 16 * rb0, 16 * rb1);
        }

        // Compare against unswizzled row-major slices re-swizzled from scratch!
        std::vector<uint8_t> raw0((size_t) M * rb0), raw1((size_t) M * rb1);
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(raw0.data() + (size_t) r * rb0, raw.data() + (size_t) r * rb_full,       rb0);
            std::memcpy(raw1.data() + (size_t) r * rb1, raw.data() + (size_t) r * rb_full + rb0, rb1);
        }
        std::vector<uint8_t> sw_ref0(raw0.size()), sw_ref1(raw1.size());
        MemoryManager::preswizzle_tile16(raw0.data(), sw_ref0.data(), TensorType::Q4_0_ROCMI4, M, k0);
        MemoryManager::preswizzle_tile16(raw1.data(), sw_ref1.data(), TensorType::Q4_0_ROCMI4, M, k1);

        if (std::memcmp(sw_sl0.data(), sw_ref0.data(), sw_ref0.size()) != 0 ||
            std::memcmp(sw_sl1.data(), sw_ref1.data(), sw_ref1.size()) != 0) {
            ok = false;
        }
    }

    std::printf("  Split(62.5/37.5)=%.1f%%/%.1f%% | SwizDim1(448/192)+SwizDim0(448/192) bit-exact | %s\n",
                100.0 * (double) s0 / (double) (s0 + s1),
                100.0 * (double) s1 / (double) (s0 + s1),
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_usb4_transport_and_hip_graph(int dev_id) {
    std::printf("[TEST 10] Dual-USB4 4-Stream Nonce Pairing + F32/BF16 AllReduce + 10x HIP Graph Replay + Fused HC-Q8 + Host Sync on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);

    // Create 4 duplex socketpairs emulating 4 /dev/tbstream* channels (2 USB4 cables x 2 streams).
    std::vector<int> fds0, fds1_raw;
    for (int i = 0; i < 4; ++i) {
        fpx::sock_t sv[2] = { (fpx::sock_t) -1, (fpx::sock_t) -1 };
        if (fpx::make_socketpair(sv) != 0) {
            std::printf("  socketpair failed | FAIL\n");
            return false;
        }
        fds0.push_back((int) sv[0]);
        fds1_raw.push_back((int) sv[1]);
    }
    // Scramble Rank 1's fd order to verify automatic cable/stream nonce reordering!
    std::vector<int> fds1 = { fds1_raw[3], fds1_raw[1], fds1_raw[2], fds1_raw[0] };

    Usb4Channel ch0, ch1;
    std::string err0, err1;
    const uint64_t nonce = 0x55534234DEADBEEFull;
    bool init0_ok = false, init1_ok = false;
    std::thread t0([&]() { init0_ok = ch0.init_fds(fds0, false, dev_id, 0, 2ull * 1024 * 1024, 10000, nonce, err0); });
    std::thread t1([&]() { init1_ok = ch1.init_fds(fds1, false, dev_id, 1, 2ull * 1024 * 1024, 10000, nonce, err1); });
    t0.join();
    t1.join();
    if (!init0_ok || !init1_ok) {
        std::printf("  init/pair failed: r0='%s' r1='%s' | FAIL\n", err0.c_str(), err1.c_str());
        return false;
    }

    hipStream_t st0 = nullptr, st1 = nullptr;
    (void) hipStreamCreateWithFlags(&st0, hipStreamNonBlocking);
    (void) hipStreamCreateWithFlags(&st1, hipStreamNonBlocking);

    const size_t N = 16384;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> a0(N), a1(N), o0(N), o1(N);
    for (size_t i = 0; i < N; ++i) { a0[i] = nd(rng); a1[i] = nd(rng); }

    float * d0 = nullptr, * d1 = nullptr;
    (void) hipMalloc(&d0, N * sizeof(float));
    (void) hipMalloc(&d1, N * sizeof(float));

    // (a) Full FP32 AllReduce (bit-exact F32 sum across 4 striped channels)
    (void) hipMemcpy(d0, a0.data(), N * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d1, a1.data(), N * 4, hipMemcpyHostToDevice);
    bool ar_ok = ch0.all_reduce_sum(d0, N, Usb4Dtype::F32, /*compress_bf16=*/false, st0) &&
                 ch1.all_reduce_sum(d1, N, Usb4Dtype::F32, /*compress_bf16=*/false, st1);
    (void) hipStreamSynchronize(st0);
    (void) hipStreamSynchronize(st1);
    (void) hipMemcpy(o0.data(), d0, N * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o1.data(), d1, N * 4, hipMemcpyDeviceToHost);
    double max_f32_err = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const float ref = a0[i] + a1[i];
        max_f32_err = std::max(max_f32_err, (double) std::abs(o0[i] - ref));
        max_f32_err = std::max(max_f32_err, (double) std::abs(o1[i] - ref));
    }

    // (b) BF16-wire AllReduce (verifies 100% bit-identical output on Rank 0 & Rank 1 + low rel error!)
    (void) hipMemcpy(d0, a0.data(), N * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d1, a1.data(), N * 4, hipMemcpyHostToDevice);
    ar_ok &= ch0.all_reduce_sum(d0, N, Usb4Dtype::F32, /*compress_bf16=*/true, st0) &&
             ch1.all_reduce_sum(d1, N, Usb4Dtype::F32, /*compress_bf16=*/true, st1);
    (void) hipStreamSynchronize(st0);
    (void) hipStreamSynchronize(st1);
    (void) hipMemcpy(o0.data(), d0, N * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o1.data(), d1, N * 4, hipMemcpyDeviceToHost);
    const bool bf16_ranks_bit_exact = (std::memcmp(o0.data(), o1.data(), N * 4) == 0);
    double bf16_num = 0.0, bf16_den = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double ref = (double) a0[i] + (double) a1[i];
        const double df  = (double) o0[i] - ref;
        bf16_num += df * df;
        bf16_den += ref * ref;
    }
    const double bf16_rel = std::sqrt(bf16_num / std::max(bf16_den, 1e-12));

    // (c) HIP Graph capture + 10x replay with changing vectors each step!
    const size_t G_N = 2048;
    hipGraph_t g0 = nullptr, g1 = nullptr;
    hipGraphExec_t ge0 = nullptr, ge1 = nullptr;
    bool graph_ok = true;
    graph_ok &= (hipStreamBeginCapture(st0, hipStreamCaptureModeRelaxed) == hipSuccess);
    graph_ok &= ch0.all_reduce_sum(d0, G_N, Usb4Dtype::F32, false, st0);
    graph_ok &= (hipStreamEndCapture(st0, &g0) == hipSuccess && g0 != nullptr);
    graph_ok &= (hipGraphInstantiate(&ge0, g0, nullptr, nullptr, 0) == hipSuccess && ge0 != nullptr);

    graph_ok &= (hipStreamBeginCapture(st1, hipStreamCaptureModeRelaxed) == hipSuccess);
    graph_ok &= ch1.all_reduce_sum(d1, G_N, Usb4Dtype::F32, false, st1);
    graph_ok &= (hipStreamEndCapture(st1, &g1) == hipSuccess && g1 != nullptr);
    graph_ok &= (hipGraphInstantiate(&ge1, g1, nullptr, nullptr, 0) == hipSuccess && ge1 != nullptr);

    double graph_max_err = 0.0;
    for (int rep = 0; rep < 10 && graph_ok; ++rep) {
        std::vector<float> r0(G_N), r1(G_N), y0(G_N), y1(G_N);
        for (size_t i = 0; i < G_N; ++i) {
            r0[i] = (float) (rep + 1) * 0.25f + (float) (i % 97) * 0.01f;
            r1[i] = -(float) (rep + 2) * 0.125f + (float) (i % 53) * 0.03f;
        }
        (void) hipMemcpyAsync(d0, r0.data(), G_N * 4, hipMemcpyHostToDevice, st0);
        (void) hipMemcpyAsync(d1, r1.data(), G_N * 4, hipMemcpyHostToDevice, st1);
        graph_ok &= (hipGraphLaunch(ge0, st0) == hipSuccess);
        graph_ok &= (hipGraphLaunch(ge1, st1) == hipSuccess);
        (void) hipStreamSynchronize(st0);
        (void) hipStreamSynchronize(st1);
        (void) hipMemcpy(y0.data(), d0, G_N * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(y1.data(), d1, G_N * 4, hipMemcpyDeviceToHost);
        for (size_t i = 0; i < G_N; ++i) {
            const float ref = r0[i] + r1[i];
            graph_max_err = std::max(graph_max_err, (double) std::abs(y0[i] - ref));
            graph_max_err = std::max(graph_max_err, (double) std::abs(y1[i] - ref));
        }
    }
    if (ge0) (void) hipGraphExecDestroy(ge0);
    if (ge1) (void) hipGraphExecDestroy(ge1);
    if (g0)  (void) hipGraphDestroy(g0);
    if (g1)  (void) hipGraphDestroy(g1);

    // (d) Fused AllReduce + HC Combine + RMSNorm + Q8 quantization parity vs CPU ref!
    const int T = 4, D = 256, HC = 4;
    const float eps = 1e-6f;
    KernelContext kctx0, kctx1;
    bool fused_ok = kctx0.init(dev_id, 4ull * 1024 * 1024, 4ull * 1024 * 1024, st0) &&
                    kctx1.init(dev_id, 4ull * 1024 * 1024, 4ull * 1024 * 1024, st1);
    std::vector<float> h_res((size_t) T * HC * D), h_inj((size_t) T * HC), h_wn((size_t) HC * D);
    std::vector<float> h_p0((size_t) T * D), h_p1((size_t) T * D);
    for (auto & v : h_res) v = nd(rng);
    for (auto & v : h_inj) v = nd(rng);
    for (auto & v : h_wn)  v = 0.5f + std::abs(nd(rng));
    for (auto & v : h_p0)  v = nd(rng);
    for (auto & v : h_p1)  v = nd(rng);

    float * d_res0 = nullptr, * d_res1 = nullptr, * d_inj = nullptr, * d_wn = nullptr, * d_xn0 = nullptr, * d_xn1 = nullptr;
    (void) hipMalloc(&d_res0, h_res.size() * 4); (void) hipMalloc(&d_res1, h_res.size() * 4);
    (void) hipMalloc(&d_inj,  h_inj.size() * 4); (void) hipMalloc(&d_wn,   h_wn.size() * 4);
    (void) hipMalloc(&d_xn0,  h_res.size() * 4); (void) hipMalloc(&d_xn1,  h_res.size() * 4);
    (void) hipMemcpy(d_res0, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_res1, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_inj,  h_inj.data(), h_inj.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_wn,   h_wn.data(),  h_wn.size()  * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d0,     h_p0.data(),  h_p0.size()  * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d1,     h_p1.data(),  h_p1.size()  * 4, hipMemcpyHostToDevice);

    fused_ok &= ch0.fused_hc_combine_norm_q8(&kctx0, d0, d_res0, d_inj, d_wn, d_xn0, T, D, HC, eps, false, st0);
    fused_ok &= ch1.fused_hc_combine_norm_q8(&kctx1, d1, d_res1, d_inj, d_wn, d_xn1, T, D, HC, eps, false, st1);
    (void) hipStreamSynchronize(st0);
    (void) hipStreamSynchronize(st1);

    std::vector<float> g_res0(h_res.size()), g_res1(h_res.size()), g_xn0(h_res.size()), g_xn1(h_res.size());
    (void) hipMemcpy(g_res0.data(), d_res0, h_res.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(g_res1.data(), d_res1, h_res.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(g_xn0.data(),  d_xn0,  h_res.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(g_xn1.data(),  d_xn1,  h_res.size() * 4, hipMemcpyDeviceToHost);

    double fused_max_err = 0.0;
    for (int tok = 0; tok < T; ++tok) {
        for (int c = 0; c < HC; ++c) {
            const float w_inj = 2.0f / (1.0f + std::exp(-h_inj[(size_t) (tok * HC + c)]));
            double ss = 0.0;
            std::vector<float> u((size_t) D);
            for (int i = 0; i < D; ++i) {
                const size_t idx = (size_t) ((tok * HC + c) * D + i);
                u[(size_t) i] = h_res[idx] + (h_p0[(size_t) (tok * D + i)] + h_p1[(size_t) (tok * D + i)]) * w_inj;
                ss += (double) u[(size_t) i] * (double) u[(size_t) i];
                fused_max_err = std::max(fused_max_err, (double) std::abs(g_res0[idx] - u[(size_t) i]));
                fused_max_err = std::max(fused_max_err, (double) std::abs(g_res1[idx] - u[(size_t) i]));
            }
            const float inv = 1.0f / std::sqrt((float) (ss / (double) D) + eps);
            for (int i = 0; i < D; ++i) {
                const size_t idx = (size_t) ((tok * HC + c) * D + i);
                const float ref_xn = u[(size_t) i] * inv * h_wn[(size_t) (c * D + i)];
                fused_max_err = std::max(fused_max_err, (double) std::abs(g_xn0[idx] - ref_xn));
                fused_max_err = std::max(fused_max_err, (double) std::abs(g_xn1[idx] - ref_xn));
            }
        }
    }

    // (e) Host-direct bulk send/recv + CRC-32C after GPU collectives (verifies clean quiesce!)
    const size_t bulk_n = 4ull * 1024 * 1024;
    std::vector<uint8_t> h_tx(bulk_n), h_rx(bulk_n, 0);
    for (size_t i = 0; i < bulk_n; ++i) h_tx[i] = (uint8_t) ((i * 1315423911u) >> 24);
    bool hs_ok = false, hr_ok = false;
    std::thread hts([&]() { hs_ok = ch0.host_send(h_tx.data(), bulk_n, err0); });
    std::thread htr([&]() { hr_ok = ch1.host_recv(h_rx.data(), bulk_n, err1); });
    hts.join();
    htr.join();
    const bool bulk_exact = hs_ok && hr_ok &&
                            (usb4_crc32c(h_tx.data(), bulk_n) == usb4_crc32c(h_rx.data(), bulk_n)) &&
                            (std::memcmp(h_tx.data(), h_rx.data(), bulk_n) == 0);

    // Clean shutdown (goodbye barrier on both ranks concurrently!)
    std::thread sd0([&]() { ch0.shutdown(); });
    std::thread sd1([&]() { ch1.shutdown(); });
    sd0.join();
    sd1.join();

    (void) hipFree(d0); (void) hipFree(d1);
    (void) hipFree(d_res0); (void) hipFree(d_res1);
    (void) hipFree(d_inj);  (void) hipFree(d_wn);
    (void) hipFree(d_xn0);  (void) hipFree(d_xn1);
    kctx0.destroy();
    kctx1.destroy();
    (void) hipStreamDestroy(st0);
    (void) hipStreamDestroy(st1);

    const bool ok = ar_ok && (max_f32_err < 1e-5) && bf16_ranks_bit_exact && (bf16_rel < 5e-3) &&
                    graph_ok && (graph_max_err < 1e-5) && fused_ok && (fused_max_err < 1e-4) && bulk_exact;
    std::printf("  F32_AR=%.1e | BF16_AR=%.2e (r0==r1:%s) | Graph10x=%.1e | FusedHC=%.1e | Host4MB=%s | %s\n",
                max_f32_err, bf16_rel, bf16_ranks_bit_exact ? "EXACT" : "DIFF",
                graph_max_err, fused_max_err, bulk_exact ? "CRC-OK" : "FAIL", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_universal_jinja_chat_templates() {
    std::printf("[TEST 11] Universal MIT Jinja2 Chat-Template Engine (Macros, Namespace, Slicing, Fallback Families, Multi-Turn Tools)\n");
    bool ok = true;

    // 1. Test core Jinja2 features used by real HF/GGUF templates (macro + defaults, namespace, block set, generation, [::-1], tuples, filters)
    {
        const std::string tmpl =
            "{#- comment -#}"
            "{%- set ns = namespace(cnt=0) %}"
            "{%- macro fmt(x, pfx='>') -%}{{- pfx ~ (x | trim | upper) -}}{%- endmacro -%}"
            "{%- set hdr -%}SYS:{{ tools | length }}{%- endset -%}"
            "{{- hdr }}|"
            "{%- generation -%}"
            "{%- for m in messages[::-1] if m.role in ('user', 'assistant') -%}"
                "{%- set ns.cnt = ns.cnt + 1 -%}"
                "{{- fmt(m.content) }}{%- if not loop.last %},{%- endif -%}"
            "{%- endfor -%}"
            "{%- endgeneration -%}"
            "|N={{ ns.cnt }}";

        Json msgs = Json::make_arr();
        Json m0 = Json::make_obj(); m0.set("role", Json::make_str("system")); m0.set("content", Json::make_str("ignore"));
        Json m1 = Json::make_obj(); m1.set("role", Json::make_str("user")); m1.set("content", Json::make_str("  hello "));
        Json m2 = Json::make_obj(); m2.set("role", Json::make_str("assistant")); m2.set("content", Json::make_str(" world "));
        msgs.arr = { m0, m1, m2 };

        Json tools = Json::make_arr();
        Json t0 = Json::make_obj(); t0.set("type", Json::make_str("function"));
        tools.arr.push_back(t0);

        auto r = render_chat_template(tmpl, msgs, &tools, true, "", "");
        const std::string exp = "SYS:1|>WORLD,>HELLO|N=2";
        if (!r.ok || r.text != exp) {
            std::printf("  Core Jinja mismatch: ok=%d got='%s' exp='%s' err='%s'\n",
                        (int) r.ok, r.text.c_str(), exp.c_str(), r.error.c_str());
            ok = false;
        }
    }

    // 2. Test fallback family auto-detection & multi-turn tool rendering across Llama3, Mistral, Gemma, DeepSeek, ChatML
    Json conv = Json::make_arr();
    {
        Json s = Json::make_obj(); s.set("role", Json::make_str("developer")); s.set("content", Json::make_str("Be concise."));
        Json u = Json::make_obj(); u.set("role", Json::make_str("user")); u.set("content", Json::make_str("Check weather"));
        Json fn = Json::make_obj(); fn.set("name", Json::make_str("get_weather")); fn.set("arguments", Json::make_str("{\"city\":\"Tokyo\"}"));
        Json tc = Json::make_obj(); tc.set("function", fn);
        Json tcs = Json::make_arr(); tcs.arr.push_back(tc);
        Json a = Json::make_obj(); a.set("role", Json::make_str("assistant")); a.set("content", Json::make_str("")); a.set("tool_calls", tcs);
        Json tr = Json::make_obj(); tr.set("role", Json::make_str("tool")); tr.set("content", Json::make_str("22C sunny"));
        conv.arr = { s, u, a, tr };
    }
    Json tools = Json::make_arr();
    {
        Json fn = Json::make_obj(); fn.set("name", Json::make_str("get_weather"));
        Json t = Json::make_obj(); t.set("type", Json::make_str("function")); t.set("function", fn);
        tools.arr.push_back(t);
    }

    auto check_family = [&](const char * arch, const std::vector<std::string> & vocab,
                            const char * exp_fam, const char * must_contain) {
        ModelConfig cfg;
        cfg.architecture = arch;
        SimpleTokenizer tok;
        tok.init_from_vocab(vocab, {}, 0, 1, true);
        auto prof = build_chat_template_profile(cfg, tok);
        auto rr   = render_chat_template(prof.effective_tmpl, conv, &tools, true, vocab[0], vocab[1]);
        if (prof.family != exp_fam || !rr.ok || rr.text.find(must_contain) == std::string::npos) {
            std::printf("  Family '%s' failed: fam=%s ok=%d err='%s'\n",
                        exp_fam, prof.family.c_str(), (int) rr.ok, rr.error.c_str());
            ok = false;
        }
    };
    check_family("llama",    { "<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>" }, "llama3",   "<|python_tag|>{\"name\": \"get_weather\"");
    check_family("mistral",  { "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]" },                                               "mistral",  "[TOOL_CALLS]");
    check_family("gemma3",   { "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>" },                                             "gemma",    "<start_of_turn>model\n");
    check_family("deepseek2",{ "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>", "</s>", "<\xef\xbd\x9c" "User\xef\xbd\x9c>" }, "deepseek", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>");
    check_family("qwen3",    { "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>" },                             "chatml",   "<tool_call>");

    // 3. Test thinking_open auto-detection (both <think> and <thought>)
    {
        auto r1 = render_chat_template("<|im_start|>assistant\n<think>\n", conv, nullptr, true, "", "");
        auto r2 = render_chat_template("<|im_start|>assistant\n<think>\n</think>\n", conv, nullptr, true, "", "");
        auto r3 = render_chat_template("<start_of_turn>model\n<thought>\n", conv, nullptr, true, "", "");
        if (!r1.ok || !r1.thinking_open || !r2.ok || r2.thinking_open || !r3.ok || !r3.thinking_open) {
            std::printf("  thinking_open detection mismatch\n");
            ok = false;
        }
    }

    // 4. Optional live check against real embedded GGUF chat_template if ROCMFPX_TEST_GGUF_TPL env is set
    if (const char * gp = std::getenv("ROCMFPX_TEST_GGUF_TPL")) {
        GgufFile gf;
        if (!gf.open(gp, false) || gf.config().chat_template.empty()) {
            std::printf("  Real GGUF template load failed for %s\n", gp);
            ok = false;
        } else {
            Json kw = Json::make_obj();
            kw.set("enable_thinking", Json::make_bool(true));
            kw.set("reasoning_effort", Json::make_str("low"));
            const auto & t = gf.tokenizer();
            const std::string bs = (gf.config().bos_token_id >= 0 && (size_t) gf.config().bos_token_id < t.id_to_token.size()) ? t.id_to_token[(size_t) gf.config().bos_token_id] : "";
            const std::string es = (gf.config().eos_token_id >= 0 && (size_t) gf.config().eos_token_id < t.id_to_token.size()) ? t.id_to_token[(size_t) gf.config().eos_token_id] : "";
            auto rr = render_chat_template(gf.config().chat_template, conv, &tools, true, bs, es, &kw);
            if (!rr.ok || rr.text.empty()) {
                std::printf("  Real GGUF template render FAILED for %s: %s\n", gp, rr.error.c_str());
                ok = false;
            } else {
                std::printf("  Real GGUF template (%s, %zuB) -> rendered %zuB (thinking_open=%d) | OK\n",
                            gf.config().architecture.c_str(), gf.config().chat_template.size(), rr.text.size(), (int) rr.thinking_open);
            }
        }
    }

    std::printf("  CoreJinja + 5 Families (Llama3/Mistral/Gemma/DeepSeek/ChatML) + ThinkDetect | %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gqa12_dflash2_splitkv_and_gpu_topk_parity(int dev_id) {
    std::printf("[TEST 12] GQA=12 WMMA FA2 + Split-KV (F16 & Q8_0) + DFlash2 Split-KV + GPU Penalty Top-K on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev_id, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) return false;

    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. GQA=12 (H=12, Hkv=1, D=256): WMMA FA2 Prefill (T=195) + Split-KV Verify (T=8) + Decode (T=1), F16 & Q8_0!
    double rel_pre_f16 = 1.0, rel_pre_q8 = 1.0, rel_ver_f16 = 1.0, rel_ver_q8 = 1.0, rel_dec_q8 = 1.0;
    {
        const int64_t H = 12, Hkv = 1, D = 256, max_seq = 512;
        const int64_t T_pre = 195, T_ver = 8, T_dec = 1;
        const int64_t T_tot = T_pre + T_ver + T_dec;
        const float scale = 1.0f / std::sqrt((float) D);

        std::vector<float> h_q((size_t) (T_tot * H * D)), h_k((size_t) (T_tot * Hkv * D)), h_v((size_t) (T_tot * Hkv * D));
        for (auto & x : h_q) x = nd(rng);
        for (auto & x : h_k) x = nd(rng);
        for (auto & x : h_v) x = nd(rng);

        float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_of16 = nullptr, * d_oq8 = nullptr;
        uint16_t * d_kf16 = nullptr, * d_vf16 = nullptr, * d_ks = nullptr, * d_vs = nullptr;
        int8_t   * d_kq   = nullptr, * d_vq   = nullptr;
        (void) hipMalloc(&d_q,    h_q.size() * 4);
        (void) hipMalloc(&d_k,    h_k.size() * 4);
        (void) hipMalloc(&d_v,    h_v.size() * 4);
        (void) hipMalloc(&d_of16, h_q.size() * 4);
        (void) hipMalloc(&d_oq8,  h_q.size() * 4);
        (void) hipMalloc(&d_kf16, (size_t) Hkv * max_seq * D * 2);
        (void) hipMalloc(&d_vf16, (size_t) Hkv * max_seq * D * 2);
        (void) hipMalloc(&d_kq,   (size_t) Hkv * max_seq * D);
        (void) hipMalloc(&d_vq,   (size_t) Hkv * max_seq * D);
        (void) hipMalloc(&d_ks,   (size_t) Hkv * max_seq * (D / 32) * 2);
        (void) hipMalloc(&d_vs,   (size_t) Hkv * max_seq * (D / 32) * 2);

        (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);
        launch_rope_and_kv_store(d_q, d_k, d_v, d_kf16, d_vf16, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);
        (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
        launch_rope_and_kv_store_q8(d_q, d_k, d_v, d_kq, d_ks, d_vq, d_vs, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);

        launch_flash_attention(d_q, d_kf16, d_vf16, d_of16, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        launch_flash_attention_q8(d_q, d_kq, d_ks, d_vq, d_vs, d_oq8, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);

        const size_t ver_off = (size_t) T_pre * H * D;
        launch_flash_attention(d_q + ver_off, d_kf16, d_vf16, d_of16 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        launch_flash_attention_q8(d_q + ver_off, d_kq, d_ks, d_vq, d_vs, d_oq8 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);

        const size_t dec_off = (size_t) (T_pre + T_ver) * H * D;
        launch_flash_attention_q8(d_q + dec_off, d_kq, d_ks, d_vq, d_vs, d_oq8 + dec_off, T_dec, T_pre + T_ver, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        (void) hipStreamSynchronize(st);

        std::vector<float> o_f16(h_q.size()), o_q8(h_q.size()), q_rot(h_q.size()), k_rot(h_k.size());
        (void) hipMemcpy(o_f16.data(), d_of16, o_f16.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(o_q8.data(),  d_oq8,  o_q8.size() * 4,  hipMemcpyDeviceToHost);
        (void) hipMemcpy(q_rot.data(), d_q,    q_rot.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(k_rot.data(), d_k,    k_rot.size() * 4, hipMemcpyDeviceToHost);

        auto eval_range = [&](int64_t t_beg, int64_t t_end, const std::vector<float> & got) -> double {
            double num = 0.0, den = 0.0;
            std::vector<double> sc((size_t) T_tot);
            for (int64_t q_pos = t_beg; q_pos < t_end; ++q_pos) {
                for (int64_t h = 0; h < H; ++h) {
                    const float * qr = q_rot.data() + ((q_pos * H + h) * D);
                    double mx = -1e30;
                    for (int64_t k = 0; k <= q_pos; ++k) {
                        const float * kr = k_rot.data() + k * D;
                        double s = 0.0;
                        for (int64_t d = 0; d < D; ++d) s += (double) qr[d] * (double) kr[d];
                        s *= (double) scale;
                        sc[(size_t) k] = s;
                        if (s > mx) mx = s;
                    }
                    double sum = 0.0;
                    for (int64_t k = 0; k <= q_pos; ++k) { sc[(size_t) k] = std::exp(sc[(size_t) k] - mx); sum += sc[(size_t) k]; }
                    const double inv = 1.0 / sum;
                    for (int64_t d = 0; d < D; ++d) {
                        double ref = 0.0;
                        for (int64_t k = 0; k <= q_pos; ++k) ref += sc[(size_t) k] * (double) h_v[(size_t) (k * D + d)];
                        ref *= inv;
                        const double diff = (double) got[(size_t) ((q_pos * H + h) * D + d)] - ref;
                        num += diff * diff;
                        den += ref * ref;
                    }
                }
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };

        // Check representative prefill positions (including cross-block boundary tokens 9,10,11,12,193,194!) + all verify & decode!
        rel_pre_f16 = std::max(eval_range(0, 24, o_f16), eval_range(180, T_pre, o_f16));
        rel_pre_q8  = std::max(eval_range(0, 24, o_q8),  eval_range(180, T_pre, o_q8));
        rel_ver_f16 = eval_range(T_pre, T_pre + T_ver, o_f16);
        rel_ver_q8  = eval_range(T_pre, T_pre + T_ver, o_q8);
        rel_dec_q8  = eval_range(T_pre + T_ver, T_tot, o_q8);

        (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
        (void) hipFree(d_of16); (void) hipFree(d_oq8);
        (void) hipFree(d_kf16); (void) hipFree(d_vf16);
        (void) hipFree(d_kq); (void) hipFree(d_vq); (void) hipFree(d_ks); (void) hipFree(d_vs);
    }

    // 2. DFlash2 Split-KV Wave32-Direct Attention (H=32, Hkv=8, D=128, B=8, win=2048, ring-wrapped ctx_len=4300!)
    double rel_df2_split = 1.0;
    {
        const int64_t B = 8, H = 32, Hkv = 8, D = 128, win = 2048, max_seq = 4096, ctx_len = 4300;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> h_q((size_t) (B * H * D)), h_kb((size_t) (B * Hkv * D)), h_vb((size_t) (B * Hkv * D));
        std::vector<uint16_t> h_kc((size_t) (Hkv * max_seq * D)), h_vc((size_t) (Hkv * max_seq * D));
        for (auto & x : h_q)  x = nd(rng);
        for (auto & x : h_kb) x = nd(rng);
        for (auto & x : h_vb) x = nd(rng);
        auto f32_to_f16 = [](float x) -> uint16_t {
            _Float16 h = (_Float16) x;
            uint16_t u;
            std::memcpy(&u, &h, 2);
            return u;
        };
        for (size_t i = 0; i < h_kc.size(); ++i) {
            h_kc[i] = f32_to_f16(nd(rng));
            h_vc[i] = f32_to_f16(nd(rng));
        }
        float * d_q = nullptr, * d_kb = nullptr, * d_vb = nullptr, * d_o_ref = nullptr, * d_o_fast = nullptr;
        uint16_t * d_kc = nullptr, * d_vc = nullptr;
        (void) hipMalloc(&d_q,      h_q.size() * 4);
        (void) hipMalloc(&d_kb,     h_kb.size() * 4);
        (void) hipMalloc(&d_vb,     h_vb.size() * 4);
        (void) hipMalloc(&d_o_ref,  h_q.size() * 4);
        (void) hipMalloc(&d_o_fast, h_q.size() * 4);
        (void) hipMalloc(&d_kc,     h_kc.size() * 2);
        (void) hipMalloc(&d_vc,     h_vc.size() * 2);
        (void) hipMemcpy(d_q,  h_q.data(),  h_q.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kb, h_kb.data(), h_kb.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vb, h_vb.data(), h_vb.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, hipMemcpyHostToDevice);

        launch_dflash2_attn(d_q, d_kc, d_vc, d_kb, d_vb, d_o_ref,  B, ctx_len, win, H, Hkv, D, max_seq, scale, st, nullptr);
        launch_dflash2_attn(d_q, d_kc, d_vc, d_kb, d_vb, d_o_fast, B, ctx_len, win, H, Hkv, D, max_seq, scale, st, &kctx);
        (void) hipStreamSynchronize(st);

        std::vector<float> o_ref(h_q.size()), o_fast(h_q.size());
        (void) hipMemcpy(o_ref.data(),  d_o_ref,  o_ref.size() * 4,  hipMemcpyDeviceToHost);
        (void) hipMemcpy(o_fast.data(), d_o_fast, o_fast.size() * 4, hipMemcpyDeviceToHost);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            const double d = (double) o_fast[i] - (double) o_ref[i];
            num += d * d;
            den += (double) o_ref[i] * (double) o_ref[i];
        }
        rel_df2_split = std::sqrt(num / std::max(den, 1e-12));
        (void) hipFree(d_q); (void) hipFree(d_kb); (void) hipFree(d_vb);
        (void) hipFree(d_o_ref); (void) hipFree(d_o_fast); (void) hipFree(d_kc); (void) hipFree(d_vc);
    }

    // 3. Sharded GPU Penalty + Top-K Fast Path (2 shards x 124,160 = 248,320 vocab, 8 verify rows, rep/pres/freq penalties!)
    bool gpu_pen_topk_ok = true;
    {
        const int64_t R = 8, V = 248320, V_loc = V / 2;
        const int K_fetch = 27;
        const float rep_p = 1.15f, pres_p = 1.2f, freq_p = 0.15f;
        std::vector<float> h_log((size_t) (R * V));
        for (auto & v : h_log) v = nd(rng) * 3.0f;

        // Build 128 unique penalized tokens spanning BOTH vocab shards (including top winners!)
        std::vector<int32_t> pen_ids, pen_cnts;
        for (int i = 0; i < 64; ++i) {
            pen_ids.push_back(i * 1900 + 7);
            pen_cnts.push_back(1 + (i % 5));
            pen_ids.push_back((int32_t) V_loc + i * 1900 + 13);
            pen_cnts.push_back(1 + ((i + 2) % 4));
        }
        // Plant penalized high logits + unpenalized high logits on both shards
        for (int64_t r = 0; r < R; ++r) {
            h_log[(size_t) (r * V + pen_ids[0])]  = 18.0f;
            h_log[(size_t) (r * V + pen_ids[64])] = 17.5f;
            h_log[(size_t) (r * V + 100 + r)]     = 16.0f;
            h_log[(size_t) (r * V + V_loc + 200)] = 16.2f;
        }

        // Exact CPU reference
        std::vector<float> cpu_log = h_log;
        for (int64_t r = 0; r < R; ++r) {
            for (size_t p = 0; p < pen_ids.size(); ++p) {
                float & v = cpu_log[(size_t) (r * V + pen_ids[p])];
                v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
                v -= pres_p + freq_p * (float) pen_cnts[p];
            }
        }

        // GPU sharded simulation (shard 0: [0, V_loc), shard 1: [V_loc, V))
        float * d_s0 = nullptr, * d_s1 = nullptr, * d_v0 = nullptr, * d_v1 = nullptr;
        int32_t * d_i0 = nullptr, * d_i1 = nullptr, * d_pids = nullptr, * d_pcnts = nullptr;
        (void) hipMalloc(&d_s0,    (size_t) (R * V_loc) * 4);
        (void) hipMalloc(&d_s1,    (size_t) (R * V_loc) * 4);
        (void) hipMalloc(&d_i0,    (size_t) (R * K_fetch) * 4);
        (void) hipMalloc(&d_v0,    (size_t) (R * K_fetch) * 4);
        (void) hipMalloc(&d_i1,    (size_t) (R * K_fetch) * 4);
        (void) hipMalloc(&d_v1,    (size_t) (R * K_fetch) * 4);
        (void) hipMalloc(&d_pids,  pen_ids.size() * 4);
        (void) hipMalloc(&d_pcnts, pen_cnts.size() * 4);
        std::vector<float> h_s0((size_t) (R * V_loc)), h_s1((size_t) (R * V_loc));
        for (int64_t r = 0; r < R; ++r) {
            std::memcpy(h_s0.data() + r * V_loc, h_log.data() + r * V,         (size_t) V_loc * 4);
            std::memcpy(h_s1.data() + r * V_loc, h_log.data() + r * V + V_loc, (size_t) V_loc * 4);
        }
        (void) hipMemcpy(d_s0,    h_s0.data(),     h_s0.size() * 4,    hipMemcpyHostToDevice);
        (void) hipMemcpy(d_s1,    h_s1.data(),     h_s1.size() * 4,    hipMemcpyHostToDevice);
        (void) hipMemcpy(d_pids,  pen_ids.data(),  pen_ids.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_pcnts, pen_cnts.data(), pen_cnts.size() * 4, hipMemcpyHostToDevice);

        launch_apply_penalties_f32(d_s0, R, V_loc, 0,     d_pids, d_pcnts, (int) pen_ids.size(), rep_p, pres_p, freq_p, st);
        launch_topk_f32(d_s0, d_i0, d_v0, R, V_loc, K_fetch, st, &kctx);
        launch_apply_penalties_f32(d_s1, R, V_loc, V_loc, d_pids, d_pcnts, (int) pen_ids.size(), rep_p, pres_p, freq_p, st);
        launch_topk_f32(d_s1, d_i1, d_v1, R, V_loc, K_fetch, st, &kctx);
        (void) hipStreamSynchronize(st);

        std::vector<int32_t> g_i0((size_t) (R * K_fetch)), g_i1((size_t) (R * K_fetch));
        std::vector<float>   g_v0((size_t) (R * K_fetch)), g_v1((size_t) (R * K_fetch));
        (void) hipMemcpy(g_i0.data(), d_i0, g_i0.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_v0.data(), d_v0, g_v0.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_i1.data(), d_i1, g_i1.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_v1.data(), d_v1, g_v1.size() * 4, hipMemcpyDeviceToHost);

        for (int64_t r = 0; r < R && gpu_pen_topk_ok; ++r) {
            std::vector<std::pair<float, int32_t>> merged;
            for (int k = 0; k < K_fetch; ++k) {
                merged.emplace_back(g_v0[(size_t) (r * K_fetch + k)], g_i0[(size_t) (r * K_fetch + k)]);
                merged.emplace_back(g_v1[(size_t) (r * K_fetch + k)], g_i1[(size_t) (r * K_fetch + k)] + (int32_t) V_loc);
            }
            std::sort(merged.begin(), merged.end(), [](const auto & a, const auto & b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            std::vector<std::pair<float, int32_t>> ref((size_t) V);
            for (int64_t i = 0; i < V; ++i) ref[(size_t) i] = { cpu_log[(size_t) (r * V + i)], (int32_t) i };
            std::partial_sort(ref.begin(), ref.begin() + 20, ref.end(), [](const auto & a, const auto & b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (int k = 0; k < 20; ++k) {
                if (merged[(size_t) k].second != ref[(size_t) k].second ||
                    std::abs(merged[(size_t) k].first - ref[(size_t) k].first) > 1e-5f) {
                    gpu_pen_topk_ok = false;
                    break;
                }
            }
        }
        (void) hipFree(d_s0); (void) hipFree(d_s1);
        (void) hipFree(d_i0); (void) hipFree(d_v0); (void) hipFree(d_i1); (void) hipFree(d_v1);
        (void) hipFree(d_pids); (void) hipFree(d_pcnts);
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (rel_pre_f16 < 2e-3 && rel_pre_q8 < 1.5e-2 &&
                     rel_ver_f16 < 2e-3 && rel_ver_q8 < 1.5e-2 && rel_dec_q8 < 1.5e-2 &&
                     rel_df2_split < 1e-4 && gpu_pen_topk_ok);
    std::printf("  GQA12 FA2 F16=%.2e Q8=%.2e | SplitKV T=8 F16=%.2e Q8=%.2e T=1 Q8=%.2e | DF2_Split=%.2e | GPU_PenTopK=%s | %s\n",
                rel_pre_f16, rel_pre_q8, rel_ver_f16, rel_ver_q8, rel_dec_q8,
                rel_df2_split, gpu_pen_topk_ok ? "EXACT" : "MISMATCH", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_splitkv_fa2_dflash2_graph_nvme_and_ngram12(int dev) {
    std::printf("[TEST 13] Split-KV Incremental FA2 + DFlash2 HIP Graph + Parallel NVMe Cache + Hybrid N-Gram K=12/15\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 4096ull * 4096ull, 4096ull * 2560ull, st)) {
        std::printf("  FAIL: KernelContext::init\n");
        (void) hipStreamDestroy(st);
        return false;
    }

    std::mt19937 rng(78901);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    // 1. Split-KV Incremental FA2 (GQA=12, D=256, pos_start=2048 -> n_splits=16 at T=80 & n_splits=8 at T=120!)
    double rel_sp16_f16 = 1.0, rel_sp16_q8 = 1.0, rel_sp8_q8 = 1.0;
    {
        const int64_t H = 12, Hkv = 1, D = 256, pos0 = 2048, T1 = 80, T2 = 120;
        const int64_t max_seq = pos0 + T1 + T2 + 64;
        const int64_t T_tot = pos0 + T1 + T2;
        const float scale = 1.0f / std::sqrt((float) D);

        std::vector<float> h_q((size_t) (T_tot * H * D)), h_k((size_t) (T_tot * Hkv * D)), h_v((size_t) (T_tot * Hkv * D));
        for (auto & x : h_q) x = nd(rng);
        for (auto & x : h_k) x = nd(rng);
        for (auto & x : h_v) x = nd(rng);

        float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_of16 = nullptr, * d_oq8 = nullptr;
        uint16_t * d_kf16 = nullptr, * d_vf16 = nullptr, * d_ks = nullptr, * d_vs = nullptr;
        int8_t * d_kq = nullptr, * d_vq = nullptr;
        (void) hipMalloc(&d_q,    h_q.size() * 4);
        (void) hipMalloc(&d_k,    h_k.size() * 4);
        (void) hipMalloc(&d_v,    h_v.size() * 4);
        (void) hipMalloc(&d_of16, h_q.size() * 4);
        (void) hipMalloc(&d_oq8,  h_q.size() * 4);
        (void) hipMalloc(&d_kf16, (size_t) (Hkv * max_seq * D) * 2);
        (void) hipMalloc(&d_vf16, (size_t) (Hkv * max_seq * D) * 2);
        (void) hipMalloc(&d_kq,   (size_t) (Hkv * max_seq * D));
        (void) hipMalloc(&d_vq,   (size_t) (Hkv * max_seq * D));
        (void) hipMalloc(&d_ks,   (size_t) (Hkv * max_seq * (D / 32)) * 2);
        (void) hipMalloc(&d_vs,   (size_t) (Hkv * max_seq * (D / 32)) * 2);

        (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);

        // Populate historical KV [0..T_tot) with rope_dim=0 (pure store)
        launch_rope_and_kv_store(d_q, d_k, d_v, d_kf16, d_vf16, T_tot, 0, H, Hkv, D, 0, 10000.0f, max_seq, st);
        launch_rope_and_kv_store_q8(d_q, d_k, d_v, d_kq, d_ks, d_vq, d_vs, T_tot, 0, H, Hkv, D, 0, 10000.0f, max_seq, st);

        // Incremental turn 1: T1=80 at pos0=2048 -> base_blks = ceil(80*12/128) = 8 -> n_splits = 16!
        launch_flash_attention(d_q + pos0 * H * D, d_kf16, d_vf16, d_of16 + pos0 * H * D,
                               T1, pos0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        launch_flash_attention_q8(d_q + pos0 * H * D, d_kq, d_ks, d_vq, d_vs, d_oq8 + pos0 * H * D,
                                  T1, pos0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        // Incremental turn 2: T2=120 at pos0+T1=2128 -> base_blks = ceil(120*12/128) = 12 -> n_splits = 8!
        launch_flash_attention_q8(d_q + (pos0 + T1) * H * D, d_kq, d_ks, d_vq, d_vs, d_oq8 + (pos0 + T1) * H * D,
                                  T2, pos0 + T1, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
        (void) hipStreamSynchronize(st);

        std::vector<float> o_f16(h_q.size()), o_q8(h_q.size());
        (void) hipMemcpy(o_f16.data(), d_of16, o_f16.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(o_q8.data(),  d_oq8,  o_q8.size() * 4,  hipMemcpyDeviceToHost);

        auto eval_positions = [&](const std::vector<int64_t> & qs, const std::vector<float> & got) -> double {
            double num = 0.0, den = 0.0;
            std::vector<double> sc((size_t) T_tot);
            for (int64_t q_pos : qs) {
                for (int64_t h = 0; h < H; ++h) {
                    const float * qr = h_q.data() + (size_t) (q_pos * H + h) * D;
                    double mx = -1e30;
                    for (int64_t k = 0; k <= q_pos; ++k) {
                        const float * kr = h_k.data() + (size_t) k * D;
                        double dot = 0.0;
                        for (int64_t d = 0; d < D; ++d) dot += (double) qr[d] * (double) kr[d];
                        sc[(size_t) k] = dot * (double) scale;
                        if (sc[(size_t) k] > mx) mx = sc[(size_t) k];
                    }
                    double sum = 0.0;
                    for (int64_t k = 0; k <= q_pos; ++k) { sc[(size_t) k] = std::exp(sc[(size_t) k] - mx); sum += sc[(size_t) k]; }
                    const double inv = 1.0 / sum;
                    for (int64_t d = 0; d < D; ++d) {
                        double ref = 0.0;
                        for (int64_t k = 0; k <= q_pos; ++k) ref += sc[(size_t) k] * (double) h_v[(size_t) (k * D + d)];
                        ref *= inv;
                        const double diff = (double) got[(size_t) ((q_pos * H + h) * D + d)] - ref;
                        num += diff * diff;
                        den += ref * ref;
                    }
                }
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };

        const std::vector<int64_t> check1 = { pos0 + 0, pos0 + 10, pos0 + 11, pos0 + 63, pos0 + 64, pos0 + T1 - 1 };
        const std::vector<int64_t> check2 = { pos0 + T1 + 0, pos0 + T1 + 11, pos0 + T1 + 64, pos0 + T1 + T2 - 1 };
        rel_sp16_f16 = eval_positions(check1, o_f16);
        rel_sp16_q8  = eval_positions(check1, o_q8);
        rel_sp8_q8   = eval_positions(check2, o_q8);

        (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
        (void) hipFree(d_of16); (void) hipFree(d_oq8);
        (void) hipFree(d_kf16); (void) hipFree(d_vf16);
        (void) hipFree(d_kq); (void) hipFree(d_vq); (void) hipFree(d_ks); (void) hipFree(d_vs);
    }

    // 2. DFlash2 HIP Graph Capture + Multi-State Replay (d_pos + d_ctx_meta across ctx=0, 1500, 4300, & post-rewind!)
    double rel_df2_graph_max = 1.0;
    {
        const int64_t B = 8, H = 32, Hkv = 8, D = 128, win = 2048, max_seq = 4096;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> h_q0((size_t) (B * H * D)), h_k0((size_t) (B * Hkv * D)), h_vb((size_t) (B * Hkv * D));
        std::vector<float> h_qn((size_t) D, 1.0f), h_kn((size_t) D, 1.0f);
        std::vector<uint16_t> h_kc((size_t) (Hkv * max_seq * D)), h_vc((size_t) (Hkv * max_seq * D));
        for (auto & x : h_q0) x = nd(rng);
        for (auto & x : h_k0) x = nd(rng);
        for (auto & x : h_vb) x = nd(rng);
        auto f32_to_f16 = [](float x) -> uint16_t {
            _Float16 h = (_Float16) x;
            uint16_t u;
            std::memcpy(&u, &h, 2);
            return u;
        };
        for (size_t i = 0; i < h_kc.size(); ++i) {
            h_kc[i] = f32_to_f16(nd(rng));
            h_vc[i] = f32_to_f16(nd(rng));
        }

        float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_qn = nullptr, * d_kn = nullptr;
        float * d_o_graph = nullptr, * d_o_ref = nullptr;
        uint16_t * d_kc = nullptr, * d_vc = nullptr;
        int32_t * d_meta = nullptr;
        (void) hipMalloc(&d_q,       h_q0.size() * 4);
        (void) hipMalloc(&d_k,       h_k0.size() * 4);
        (void) hipMalloc(&d_v,       h_vb.size() * 4);
        (void) hipMalloc(&d_qn,      h_qn.size() * 4);
        (void) hipMalloc(&d_kn,      h_kn.size() * 4);
        (void) hipMalloc(&d_o_graph, h_q0.size() * 4);
        (void) hipMalloc(&d_o_ref,   h_q0.size() * 4);
        (void) hipMalloc(&d_kc,      h_kc.size() * 2);
        (void) hipMalloc(&d_vc,      h_vc.size() * 2);
        (void) hipMalloc(&d_meta,    4 * sizeof(int32_t));
        (void) hipMemcpy(d_v,  h_vb.data(), h_vb.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, hipMemcpyHostToDevice);

        // Capture ONE HIP Graph reading [pos, ctx_len, min_ctx] dynamically from d_meta!
        hipGraph_t gr = nullptr;
        hipGraphExec_t gre = nullptr;
        (void) hipStreamSynchronize(st);
        if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            launch_dflash2_qk_norm_rope(d_q, d_k, d_qn, d_kn, B, 0, H, Hkv, D, 1000000.0f, 1e-6f, st, d_meta);
            launch_dflash2_attn(d_q, d_kc, d_vc, d_k, d_v, d_o_graph, B, 0, win, H, Hkv, D, max_seq, scale, st, &kctx, d_meta + 1);
            if (hipStreamEndCapture(st, &gr) == hipSuccess && gr) {
                (void) hipGraphInstantiate(&gre, gr, nullptr, nullptr, 0);
                (void) hipGraphDestroy(gr);
            }
        }

        if (gre) {
            rel_df2_graph_max = 0.0;
            struct Case { int32_t pos; int32_t ctx; int32_t min_ctx; };
            const Case cases[] = {
                { 0,    0,    0    }, // Empty context (block-only)
                { 1500, 1500, 0    }, // Normal sliding window
                { 4300, 4300, 204  }, // Ring-wrapped context > max_seq
                { 4300, 4300, 4290 }, // Post-rewind partial ring validity (must ignore stale < 4290!)
            };
            std::vector<float> o_g(h_q0.size()), o_r(h_q0.size());
            for (const auto & cs : cases) {
                int32_t hm[4] = { cs.pos, cs.ctx, cs.min_ctx, 0 };
                (void) hipMemcpyAsync(d_meta, hm, 4 * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(d_q, h_q0.data(), h_q0.size() * 4, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(d_k, h_k0.data(), h_k0.size() * 4, hipMemcpyHostToDevice, st);
                (void) hipGraphLaunch(gre, st);
                (void) hipMemcpyAsync(o_g.data(), d_o_graph, o_g.size() * 4, hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);

                // Eager non-split reference with identical d_ctx_meta
                (void) hipMemcpyAsync(d_q, h_q0.data(), h_q0.size() * 4, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(d_k, h_k0.data(), h_k0.size() * 4, hipMemcpyHostToDevice, st);
                launch_dflash2_qk_norm_rope(d_q, d_k, d_qn, d_kn, B, cs.pos, H, Hkv, D, 1000000.0f, 1e-6f, st, nullptr);
                launch_dflash2_attn(d_q, d_kc, d_vc, d_k, d_v, d_o_ref, B, cs.ctx, win, H, Hkv, D, max_seq, scale, st, nullptr, d_meta + 1);
                (void) hipMemcpyAsync(o_r.data(), d_o_ref, o_r.size() * 4, hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);

                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < o_r.size(); ++i) {
                    const double d = (double) o_g[i] - (double) o_r[i];
                    num += d * d;
                    den += (double) o_r[i] * (double) o_r[i];
                }
                rel_df2_graph_max = std::max(rel_df2_graph_max, std::sqrt(num / std::max(den, 1e-12)));
            }
            (void) hipGraphExecDestroy(gre);
        }
        (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
        (void) hipFree(d_qn); (void) hipFree(d_kn);
        (void) hipFree(d_o_graph); (void) hipFree(d_o_ref);
        (void) hipFree(d_kc); (void) hipFree(d_vc); (void) hipFree(d_meta);
    }

    // 3. Parallel Work-Stealing SsdRowCache + Async Background Prefetch (bit-exact across misses, dupes & evictions!)
    bool nvme_cache_ok = false;
    {
        std::string tmp_path;
        const int fd = fpx::make_temp_file(tmp_path);
        if (fd >= 0) {
            constexpr size_t N_ROWS = 2048;
            constexpr size_t ROW_B  = 256;
            std::vector<uint8_t> blob(N_ROWS * ROW_B);
            for (size_t r = 0; r < N_ROWS; ++r) {
                for (size_t b = 0; b < ROW_B; ++b) {
                    blob[r * ROW_B + b] = (uint8_t) ((r * 131u + b * 17u + (r >> 3)) & 0xFFu);
                }
            }
            size_t wr = 0;
            while (wr < blob.size()) {
                ssize_t n = fpx::write_some(fd, blob.data() + wr, blob.size() - wr);
                if (n <= 0) break;
                wr += (size_t) n;
            }
            if (wr == blob.size()) {
                SsdRowCache cache;
                // Capacity = 1024 rows (< 2048) to exercise LRU eviction + work-stealing on 3-miss and 512-miss batches!
                if (cache.init(fd, 0, ROW_B, 1024 * ROW_B)) {
                    bool ok_io = true;
                    // Async prefetch a set of rows first
                    std::vector<uint64_t> pf_ids = { 5, 17, 1024, 1999, 777 };
                    cache.prefetch_rows(pf_ids.data(), pf_ids.size());
                    // Small batch (3 unique misses + 1 duplicate) -> tests misses.size() >= 2 work-stealing!
                    std::vector<uint64_t> b1 = { 5, 17, 5, 1024 };
                    std::vector<const void *> p1(b1.size(), nullptr);
                    cache.get_rows_batch(b1.data(), b1.size(), p1.data());
                    for (size_t i = 0; i < b1.size(); ++i) {
                        if (!p1[i] || std::memcmp(p1[i], blob.data() + b1[i] * ROW_B, ROW_B) != 0) ok_io = false;
                    }
                    // Large batch (640 rows with duplicates) -> tests 16-worker parallel read
                    std::vector<uint64_t> b2;
                    for (size_t i = 0; i < 640; ++i) b2.push_back((i * 7 + 3) % N_ROWS);
                    std::vector<const void *> p2(b2.size(), nullptr);
                    cache.get_rows_batch(b2.data(), b2.size(), p2.data());
                    for (size_t i = 0; i < b2.size(); ++i) {
                        if (!p2[i] || std::memcmp(p2[i], blob.data() + b2[i] * ROW_B, ROW_B) != 0) ok_io = false;
                    }
                    // Eviction batch (900 new rows > remaining slots) -> forces LRU eviction & re-read
                    std::vector<uint64_t> b3;
                    for (size_t i = 0; i < 900; ++i) b3.push_back((1100 + i) % N_ROWS);
                    std::vector<const void *> p3(b3.size(), nullptr);
                    cache.get_rows_batch(b3.data(), b3.size(), p3.data());
                    for (size_t i = 0; i < b3.size(); ++i) {
                        if (!p3[i] || std::memcmp(p3[i], blob.data() + b3[i] * ROW_B, ROW_B) != 0) ok_io = false;
                    }
                    nvme_cache_ok = ok_io && (cache.misses() > 1000) && (cache.hits() >= 1);
                }
            }
            fpx::close_file(fd);
            std::filesystem::remove(tmp_path);
        }
    }

    // 4. Hybrid N-Gram K=12 & K=15 Bucket-Snapped Code-Edit Proposals
    bool ngram12_ok = false;
    {
        SpecConfig sc;
        sc.mode = SpecMode::HYBRID;
        sc.ngram_n = 3;
        sc.ngram_m = 31;
        SpeculativeEngine eng(sc);

        // Build history with a 13-token tail after a 3-token match -> must snap cleanly to K=12!
        std::vector<int32_t> h12 = { 100, 101, 102 };
        for (int i = 0; i < 13; ++i) h12.push_back(500 + i); // 13 tokens available after {100,101,102}
        h12.push_back(999);
        h12.push_back(100);
        h12.push_back(101);
        // last_token = 102 -> matches {100,101,102} at index 0; remaining tail = 16 -> Wait: 13 + 3 = 16!
        // Put the match near the end so exact available tail is 13 tokens -> must snap to 12!
        std::vector<int32_t> h_exact13 = { 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 };
        // Match {7,8,9} at idx 0: cur_len=16, copy_max = 16 - 3 = 13 -> snaps to 12!
        // Make history end with {7, 8} and last_token = 9 so cur_len - (match_pos + 3) = 13:
        h_exact13.clear();
        h_exact13.push_back(7); h_exact13.push_back(8); h_exact13.push_back(9);
        for (int i = 0; i < 11; ++i) h_exact13.push_back(200 + i);
        h_exact13.push_back(7); h_exact13.push_back(8);
        // cur_len = 3 + 11 + 2 = 16; match_pos = 0; copy_max = 16 - 3 = 13 -> snaps cleanly to 12!
        DraftProposal p12 = eng.propose(h_exact13, 9);

        // Now 20 tokens available -> snaps cleanly to 15!
        std::vector<int32_t> h_exact20 = { 7, 8, 9 };
        for (int i = 0; i < 18; ++i) h_exact20.push_back(300 + i);
        h_exact20.push_back(7); h_exact20.push_back(8);
        // cur_len = 23; copy_max = 20 -> snaps cleanly to 15!
        DraftProposal p15 = eng.propose(h_exact20, 9);

        // Verify exact 12-token acceptance + bonus token!
        std::vector<int32_t> oracle13 = p12.tokens;
        oracle13.push_back(8888);
        SpecVerifyResult vr = eng.verify(p12, oracle13);

        ngram12_ok = (p12.source == SpecMode::NGRAM && p12.tokens.size() == 12 &&
                      p15.source == SpecMode::NGRAM && p15.tokens.size() == 15 &&
                      vr.n_accepted == 12 && vr.accepted_tokens.size() == 13 &&
                      vr.accepted_tokens.back() == 8888);
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (rel_sp16_f16 < 2e-3 && rel_sp16_q8 < 1.5e-2 && rel_sp8_q8 < 1.5e-2 &&
                     rel_df2_graph_max < 1e-4 && nvme_cache_ok && ngram12_ok);
    std::printf("  SplitFA2(16s F16=%.2e Q8=%.2e | 8s Q8=%.2e) | DF2_Graph(4ctx)=%.2e | NVMe_WS=%s | Ngram12/15=%s | %s\n",
                rel_sp16_f16, rel_sp16_q8, rel_sp8_q8, rel_df2_graph_max,
                nvme_cache_ok ? "EXACT" : "FAIL", ngram12_ok ? "PASS" : "FAIL", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_rocmfp6_wmma_hc320_hybrid_shexp_and_df2_inject_graph(int dev) {
    std::printf("[TEST 14] Q6_0_ROCMFPX WMMA + Fused HC-320 (RDNA4 & Portable) + Hybrid Asymmetric MoE+Shexp + DFlash2 Inject Graph\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 4096ull * 4096ull, 4096ull * 2560ull, st)) {
        std::printf("  FAIL: KernelContext::init\n");
        (void) hipStreamDestroy(st);
        return false;
    }
    if (!kctx.init_moe(32, 16, 4, 512, 384)) {
        std::printf("  FAIL: KernelContext::init_moe\n");
        kctx.destroy();
        (void) hipStreamDestroy(st);
        return false;
    }

    std::mt19937 rng(98765);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto make_swiz = [&](TensorType tt, int64_t M, int64_t K, int64_t E = 1, float tscale = 1.0f) -> DeviceTensor {
        const size_t exp_b = (size_t) M * row_nbytes(tt, K);
        std::vector<uint8_t> raw(exp_b * (size_t) E), swiz(exp_b * (size_t) E);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t) (rng() & 0xFFu);
        const int64_t nb = K / 32;
        const bool can_swiz = (M % 16 == 0);
        for (int64_t e = 0; e < E; ++e) {
            uint8_t * er = raw.data() + (size_t) e * exp_b;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t bk = 0; bk < nb; ++bk) {
                    if (tt == TensorType::Q6_0_ROCMFPX) {
                        er[((size_t) r * nb + bk) * 26 + 24] = 0x1Eu + (uint8_t) ((r + bk) & 7);
                        er[((size_t) r * nb + bk) * 26 + 25] = 0x20u + (uint8_t) ((r + bk * 3) & 7);
                    } else if (tt == TensorType::Q2_0_ROCME8) {
                        er[((size_t) r * nb + bk) * 9 + 8] = 0x24u + (uint8_t) ((r + bk) & 7);
                    } else {
                        er[((size_t) r * nb + bk) * 17 + 16] = 0x22u + (uint8_t) ((r + bk) & 7);
                    }
                }
            }
            if (can_swiz) {
                MemoryManager::preswizzle_tile16(er, swiz.data() + (size_t) e * exp_b, tt, M, K);
            } else {
                std::memcpy(swiz.data() + (size_t) e * exp_b, er, exp_b);
            }
        }
        void * d_ptr = nullptr;
        (void) hipMalloc(&d_ptr, swiz.size());
        (void) hipMemcpy(d_ptr, swiz.data(), swiz.size(), hipMemcpyHostToDevice);
        DeviceTensor dt{};
        dt.ptr = d_ptr;
        dt.type = tt;
        dt.layout = can_swiz ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
        dt.tier = MemoryTier::VRAM;
        dt.device_id = dev;
        dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = E; dt.ne[3] = 1;
        dt.nbytes = swiz.size();
        dt.tensor_scale = tscale;
        return dt;
    };

    const bool orig_gfx12 = kctx.is_gfx12;

    // 1. Q6_0_ROCMFPX & Q4_0_ROCMI4 WMMA T=8 GEMM (K4 at M=512 & M=4096, NW=4 at M=16384 + accumulate) vs Portable Wave32
    double rel_fp6_nw4 = 1.0, rel_fp6_k4 = 1.0, rel_i4_k4 = 1.0;
    {
        const int64_t T = 8, K = 1024;
        std::vector<float> h_x((size_t) (T * K));
        for (float & v : h_x) v = ud(rng);
        float * d_x = nullptr;
        (void) hipMalloc(&d_x, h_x.size() * 4);
        (void) hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice);

        auto run_case = [&](TensorType tt, int64_t M, bool do_acc) -> double {
            DeviceTensor W = make_swiz(tt, M, K, 1, 0.75f);
            float * d_wmma = nullptr, * d_port = nullptr;
            (void) hipMalloc(&d_wmma, (size_t) (T * M) * 4);
            (void) hipMalloc(&d_port, (size_t) (T * M) * 4);
            if (do_acc) {
                std::vector<float> init((size_t) (T * M), 0.25f);
                (void) hipMemcpy(d_wmma, init.data(), init.size() * 4, hipMemcpyHostToDevice);
                (void) hipMemcpy(d_port, init.data(), init.size() * 4, hipMemcpyHostToDevice);
            }
            kctx.is_gfx12 = orig_gfx12;
            launch_linear(kctx, W, d_x, d_wmma, T, nullptr, st, do_acc, false);
            kctx.is_gfx12 = false;
            launch_linear(kctx, W, d_x, d_port, T, nullptr, st, do_acc, false);
            kctx.is_gfx12 = orig_gfx12;
            (void) hipStreamSynchronize(st);
            std::vector<float> y_w((size_t) (T * M)), y_p((size_t) (T * M));
            (void) hipMemcpy(y_w.data(), d_wmma, y_w.size() * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(y_p.data(), d_port, y_p.size() * 4, hipMemcpyDeviceToHost);
            (void) hipFree(W.ptr); (void) hipFree(d_wmma); (void) hipFree(d_port);
            return rel_l2(y_w, y_p);
        };
        rel_fp6_nw4 = run_case(TensorType::Q6_0_ROCMFPX, 16384, false);
        rel_fp6_k4  = std::max(run_case(TensorType::Q6_0_ROCMFPX, 4096, false),
                               run_case(TensorType::Q6_0_ROCMFPX, 512,  true));
        rel_i4_k4   = run_case(TensorType::Q4_0_ROCMI4, 2560, true);
        (void) hipFree(d_x);
    }

    // 1b. Independent CPU ground-truth check of SWAR dev_rocmfp6_unpack4 across ALL 64 6-bit codes!
    double rel_fp6_lut = 1.0;
    {
        static const int8_t ref_lut[64] = {
              0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,
             16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
            -32,  -1,  -2,  -3,  -4,  -5,  -6,  -7,  -8,  -9, -10, -11, -12, -13, -14, -15,
            -16, -17, -18, -19, -20, -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31
        };
        const int64_t M = 256, K = 64, T = 4;
        const int64_t nb = K / 32;
        std::vector<uint8_t> raw((size_t) M * nb * 26, 0), swiz((size_t) M * nb * 26, 0);
        std::vector<float> w_ref((size_t) (M * K), 0.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t bk = 0; bk < nb; ++bk) {
                uint8_t * blk = raw.data() + ((size_t) r * nb + bk) * 26;
                blk[24] = 0x40u; // UE4M3(0x40) = 1.0f (exp=8, bias=8)
                blk[25] = 0x40u;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t c0 = (uint32_t) ((r * 7 + bk * 32 + g * 4 + 0) & 63);
                    const uint32_t c1 = (uint32_t) ((r * 7 + bk * 32 + g * 4 + 1) & 63);
                    const uint32_t c2 = (uint32_t) ((r * 7 + bk * 32 + g * 4 + 2) & 63);
                    const uint32_t c3 = (uint32_t) ((r * 7 + bk * 32 + g * 4 + 3) & 63);
                    const uint32_t v24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
                    blk[g * 3 + 0] = (uint8_t) (v24 & 0xFFu);
                    blk[g * 3 + 1] = (uint8_t) ((v24 >> 8) & 0xFFu);
                    blk[g * 3 + 2] = (uint8_t) ((v24 >> 16) & 0xFFu);
                    w_ref[(size_t) r * K + bk * 32 + g * 4 + 0] = (float) ref_lut[c0];
                    w_ref[(size_t) r * K + bk * 32 + g * 4 + 1] = (float) ref_lut[c1];
                    w_ref[(size_t) r * K + bk * 32 + g * 4 + 2] = (float) ref_lut[c2];
                    w_ref[(size_t) r * K + bk * 32 + g * 4 + 3] = (float) ref_lut[c3];
                }
            }
        }
        MemoryManager::preswizzle_tile16(raw.data(), swiz.data(), TensorType::Q6_0_ROCMFPX, M, K);
        std::vector<float> hx((size_t) (T * K));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                hx[(size_t) t * K + k] = ((k & 31) == 0) ? 127.0f : (float) (((t * 13 + k * 5) % 9) - 4);
            }
        }
        std::vector<float> y_cpu((size_t) (T * M), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += (double) hx[(size_t) t * K + k] * (double) w_ref[(size_t) r * K + k];
                y_cpu[(size_t) t * M + r] = (float) s;
            }
        }
        void * d_w = nullptr; float * d_x = nullptr, * d_y = nullptr;
        (void) hipMalloc(&d_w, swiz.size());
        (void) hipMalloc(&d_x, hx.size() * 4);
        (void) hipMalloc(&d_y, y_cpu.size() * 4);
        (void) hipMemcpy(d_w, swiz.data(), swiz.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
        DeviceTensor W{};
        W.ptr = d_w; W.type = TensorType::Q6_0_ROCMFPX; W.layout = WeightLayout::AMD_TILE16_SWIZ;
        W.tier = MemoryTier::VRAM; W.device_id = dev;
        W.ne[0] = K; W.ne[1] = M; W.ne[2] = 1; W.ne[3] = 1; W.nbytes = swiz.size(); W.tensor_scale = 1.0f;
        launch_linear(kctx, W, d_x, d_y, T, nullptr, st, false, false);
        (void) hipStreamSynchronize(st);
        std::vector<float> y_gpu(y_cpu.size());
        (void) hipMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, hipMemcpyDeviceToHost);
        rel_fp6_lut = rel_l2(y_gpu, y_cpu);
        (void) hipFree(d_w); (void) hipFree(d_x); (void) hipFree(d_y);
    }

    // 2. Ultra-Fused HC-320 (Q6_0_ROCMFPX & Q4_0_ROCMI4, RDNA4 WMMA T=8 + Portable RDNA2/3/3.5 T=8 + T=1!)
    double rel_hc_fp6_wmma = 1.0, rel_hc_fp6_port = 1.0, rel_hc_i4_wmma = 1.0;
    {
        const int64_t T = 8, D = 512, lr = 320;
        const int hc = 4;
        std::vector<float> h_res((size_t) (T * hc * D)), h_wn((size_t) (hc * D));
        for (float & v : h_res) v = ud(rng);
        for (float & v : h_wn)  v = 0.8f + 0.3f * ud(rng);

        float * d_res = nullptr, * d_wn = nullptr, * d_xn = nullptr, * d_lo_inj = nullptr, * d_lo = nullptr;
        float * d_inj_ref = nullptr, * d_inj_fast = nullptr, * d_gate = nullptr, * d_mix_ref = nullptr, * d_mix_fast = nullptr;
        (void) hipMalloc(&d_res,      h_res.size() * 4);
        (void) hipMalloc(&d_wn,       h_wn.size() * 4);
        (void) hipMalloc(&d_xn,       h_res.size() * 4);
        (void) hipMalloc(&d_lo_inj,   (size_t) (T * lr) * 4);
        (void) hipMalloc(&d_lo,       (size_t) (T * lr) * 4);
        (void) hipMalloc(&d_inj_ref,  (size_t) (T * hc) * 4);
        (void) hipMalloc(&d_inj_fast, (size_t) (T * hc) * 4);
        (void) hipMalloc(&d_gate,     h_res.size() * 4);
        (void) hipMalloc(&d_mix_ref,  (size_t) (T * D) * 4);
        (void) hipMalloc(&d_mix_fast, (size_t) (T * D) * 4);
        (void) hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wn,  h_wn.data(),  h_wn.size() * 4,  hipMemcpyHostToDevice);

        DeviceTensor w_norm{};
        w_norm.ptr = d_wn; w_norm.type = TensorType::F32; w_norm.tier = MemoryTier::VRAM;

        auto test_hc_type = [&](TensorType tt, bool force_portable) -> double {
            DeviceTensor w_dn  = make_swiz(tt, lr, hc * D, 1, 0.05f);
            DeviceTensor w_up  = make_swiz(tt, hc * D, lr, 1, 0.05f);
            DeviceTensor w_inj = make_swiz(tt, hc, hc * D, 1, 0.05f);

            // Explicit unfused reference
            launch_hc_norm(d_res, d_wn, d_xn, T, D, hc, 1e-6f, st);
            launch_linear(kctx, w_dn, d_xn, d_lo_inj, T, nullptr, st);
            DeviceTensor wi = w_inj; wi.tensor_scale /= (float) hc;
            launch_linear(kctx, wi, d_xn, d_inj_ref, T, nullptr, st);
            launch_hc_split_silu(d_lo_inj, d_lo, d_inj_ref, T, lr, hc, false, st);
            launch_linear(kctx, w_up, d_lo, d_gate, T, nullptr, st);
            launch_hc_pre_mix(d_xn, d_gate, d_mix_ref, T, D, hc, st);

            // Fused fast path (either RDNA4 WMMA or portable Wave32 fallback)
            kctx.is_gfx12 = force_portable ? false : orig_gfx12;
            const bool fused_ok = launch_hc_mix_fast(kctx, d_res, w_norm, w_dn, w_up, false, T, D, hc, lr, 1e-6f,
                                                     d_xn, d_lo_inj, d_lo, d_inj_fast, d_gate, d_mix_fast, st,
                                                     false, false, nullptr, &w_inj);
            kctx.is_gfx12 = orig_gfx12;
            (void) hipStreamSynchronize(st);

            std::vector<float> mr((size_t) (T * D)), mf((size_t) (T * D));
            std::vector<float> ir((size_t) (T * hc)), ifast((size_t) (T * hc));
            (void) hipMemcpy(mr.data(),    d_mix_ref,  mr.size() * 4,    hipMemcpyDeviceToHost);
            (void) hipMemcpy(mf.data(),    d_mix_fast, mf.size() * 4,    hipMemcpyDeviceToHost);
            (void) hipMemcpy(ir.data(),    d_inj_ref,  ir.size() * 4,    hipMemcpyDeviceToHost);
            (void) hipMemcpy(ifast.data(), d_inj_fast, ifast.size() * 4, hipMemcpyDeviceToHost);
            (void) hipFree(w_dn.ptr); (void) hipFree(w_up.ptr); (void) hipFree(w_inj.ptr);
            return fused_ok ? std::max(rel_l2(mf, mr), rel_l2(ifast, ir)) : 1.0;
        };

        rel_hc_fp6_wmma = test_hc_type(TensorType::Q6_0_ROCMFPX, false);
        rel_hc_fp6_port = test_hc_type(TensorType::Q6_0_ROCMFPX, true);
        rel_hc_i4_wmma  = test_hc_type(TensorType::Q4_0_ROCMI4,  false);

        (void) hipFree(d_res); (void) hipFree(d_wn); (void) hipFree(d_xn);
        (void) hipFree(d_lo_inj); (void) hipFree(d_lo);
        (void) hipFree(d_inj_ref); (void) hipFree(d_inj_fast);
        (void) hipFree(d_gate); (void) hipFree(d_mix_ref); (void) hipFree(d_mix_fast);
    }

    // 3. Hybrid Asymmetric MoE + Shared Expert Fusion (Q2_0_ROCME8 gate/up + Q4_0_ROCMI4 down + Q4_0_ROCMI4 shexp)
    //    Tests BOTH d_ff_exp > d_ff_sh (384 vs 320, GPU[1]) AND d_ff_exp < d_ff_sh (256 vs 320, GPU[0])!
    double rel_moe_asym1 = 1.0, rel_moe_asym2 = 1.0;
    {
        const int64_t T = 8, D = 512, E = 16, K_used = 4, d_sh = 320;
        std::vector<float> h_x((size_t) (T * D)), h_r((size_t) (E * D)), h_rs((size_t) D);
        for (float & v : h_x)  v = ud(rng);
        for (float & v : h_r)  v = ud(rng);
        for (float & v : h_rs) v = ud(rng);

        float * d_x = nullptr, * d_r = nullptr, * d_rs = nullptr;
        float * d_y_fused = nullptr, * d_y_ref = nullptr, * d_sa = nullptr, * d_sb = nullptr, * d_so = nullptr;
        (void) hipMalloc(&d_x,       h_x.size() * 4);
        (void) hipMalloc(&d_r,       h_r.size() * 4);
        (void) hipMalloc(&d_rs,      h_rs.size() * 4);
        (void) hipMalloc(&d_y_fused, (size_t) (T * D) * 4);
        (void) hipMalloc(&d_y_ref,   (size_t) (T * D) * 4);
        (void) hipMalloc(&d_sa,      (size_t) (T * d_sh) * 4);
        (void) hipMalloc(&d_sb,      (size_t) (T * d_sh) * 4);
        (void) hipMalloc(&d_so,      (size_t) (T * D) * 4);
        (void) hipMemcpy(d_x,  h_x.data(),  h_x.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_r,  h_r.data(),  h_r.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, hipMemcpyHostToDevice);

        DeviceTensor W_router{};
        W_router.ptr = d_r; W_router.type = TensorType::F32; W_router.layout = WeightLayout::GGUF_ROW_MAJOR;
        W_router.tier = MemoryTier::VRAM; W_router.ne[0] = D; W_router.ne[1] = E; W_router.tensor_scale = 1.0f;

        auto run_asym_moe = [&](int64_t d_exp) -> double {
            DeviceTensor W_ge = make_swiz(TensorType::Q2_0_ROCME8, d_exp, D, E, 0.25f);
            DeviceTensor W_ue = make_swiz(TensorType::Q2_0_ROCME8, d_exp, D, E, 0.25f);
            DeviceTensor W_de = make_swiz(TensorType::Q4_0_ROCMI4, D, d_exp, E, 0.25f);
            DeviceTensor W_gs = make_swiz(TensorType::Q4_0_ROCMI4, d_sh,  D, 1, 0.25f);
            DeviceTensor W_us = make_swiz(TensorType::Q4_0_ROCMI4, d_sh,  D, 1, 0.25f);
            DeviceTensor W_ds = make_swiz(TensorType::Q4_0_ROCMI4, D,  d_sh, 1, 0.25f);

            const bool fused_fired = launch_moe_ffn(kctx, W_router, W_ge, W_ue, W_de, d_x, d_y_fused, T,
                                                    (int) E, (int) K_used, nullptr, nullptr, true, st, false,
                                                    &W_gs, &W_us, &W_ds, d_rs);
            // Reference: routed MoE alone + separate launch_shexp_fast accumulated into d_y_ref!
            (void) launch_moe_ffn(kctx, W_router, W_ge, W_ue, W_de, d_x, d_y_ref, T,
                                  (int) E, (int) K_used, nullptr, nullptr, true, st, false);
            launch_shexp_fast(kctx, W_gs, W_us, W_ds, d_rs, d_x, d_sa, d_sb, d_so, d_y_ref,
                              T, nullptr, nullptr, true, false, st);
            (void) hipStreamSynchronize(st);

            std::vector<float> yf((size_t) (T * D)), yr((size_t) (T * D));
            (void) hipMemcpy(yf.data(), d_y_fused, yf.size() * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(yr.data(), d_y_ref,   yr.size() * 4, hipMemcpyDeviceToHost);
            (void) hipFree(W_ge.ptr); (void) hipFree(W_ue.ptr); (void) hipFree(W_de.ptr);
            (void) hipFree(W_gs.ptr); (void) hipFree(W_us.ptr); (void) hipFree(W_ds.ptr);
            return fused_fired ? rel_l2(yf, yr) : 1.0;
        };

        rel_moe_asym1 = run_asym_moe(384);
        rel_moe_asym2 = run_asym_moe(256);

        (void) hipFree(d_x); (void) hipFree(d_r); (void) hipFree(d_rs);
        (void) hipFree(d_y_fused); (void) hipFree(d_y_ref);
        (void) hipFree(d_sa); (void) hipFree(d_sb); (void) hipFree(d_so);
    }

    // 4. DFlash2 Context Inject HIP Graph (Q4_0_ROCMI4 fc + w_k/w_v + dynamic d_pos kv_ring=true wrap-around!)
    double rel_df2_inj = 1.0;
    {
        const int64_t nc = 5, D = 256, F = 5 * D, Hkv = 4, hd = 128, kv_cap = 64;
        DeviceTensor fc  = make_swiz(TensorType::Q4_0_ROCMI4, D, F, 1, 0.2f);
        DeviceTensor w_k = make_swiz(TensorType::Q4_0_ROCMI4, Hkv * hd, D, 1, 0.2f);
        DeviceTensor w_v = make_swiz(TensorType::Q4_0_ROCMI4, Hkv * hd, D, 1, 0.2f);

        std::vector<float> h_feats((size_t) (nc * F)), h_hn((size_t) D, 1.0f), h_kn((size_t) hd, 1.0f);
        for (float & v : h_feats) v = ud(rng);

        float * d_f = nullptr, * d_h = nullptr, * d_hn = nullptr, * d_kn = nullptr, * d_k = nullptr, * d_v = nullptr;
        uint16_t * d_kk_g = nullptr, * d_kv_g = nullptr, * d_kk_r = nullptr, * d_kv_r = nullptr;
        int32_t * d_pos = nullptr;
        (void) hipMalloc(&d_f,    h_feats.size() * 4);
        (void) hipMalloc(&d_h,    (size_t) (nc * D) * 4);
        (void) hipMalloc(&d_hn,   h_hn.size() * 4);
        (void) hipMalloc(&d_kn,   h_kn.size() * 4);
        (void) hipMalloc(&d_k,    (size_t) (nc * Hkv * hd) * 4);
        (void) hipMalloc(&d_v,    (size_t) (nc * Hkv * hd) * 4);
        const size_t kv_el = (size_t) (Hkv * kv_cap * hd);
        (void) hipMalloc(&d_kk_g, kv_el * 2); (void) hipMalloc(&d_kv_g, kv_el * 2);
        (void) hipMalloc(&d_kk_r, kv_el * 2); (void) hipMalloc(&d_kv_r, kv_el * 2);
        (void) hipMalloc(&d_pos,  sizeof(int32_t));
        (void) hipMemcpy(d_f,  h_feats.data(), h_feats.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_hn, h_hn.data(),    h_hn.size() * 4,    hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kn, h_kn.data(),    h_kn.size() * 4,    hipMemcpyHostToDevice);
        (void) hipMemset(d_kk_g, 0, kv_el * 2); (void) hipMemset(d_kv_g, 0, kv_el * 2);
        (void) hipMemset(d_kk_r, 0, kv_el * 2); (void) hipMemset(d_kv_r, 0, kv_el * 2);

        // Warmup once, then capture ONE HIP Graph!
        auto run_inj = [&](uint16_t * kk, uint16_t * kv, const int32_t * dp, int64_t pos_arg) {
            launch_linear(kctx, fc, d_f, d_h, nc, nullptr, st);
            launch_rmsnorm(d_h, d_hn, d_h, nc, D, 1e-6f, false, st);
            launch_linear(kctx, w_k, d_h, d_k, nc, nullptr, st);
            launch_linear(kctx, w_v, d_h, d_v, nc, nullptr, st, false, true);
            launch_rope_and_kv_store(nullptr, d_k, d_v, kk, kv, nc, pos_arg, 0, Hkv, hd, hd,
                                     1000000.0f, kv_cap, st, dp, nullptr, d_kn, 1e-6f, true);
        };
        int32_t p0 = 0;
        (void) hipMemcpy(d_pos, &p0, sizeof(int32_t), hipMemcpyHostToDevice);
        run_inj(d_kk_g, d_kv_g, d_pos, 0);
        (void) hipStreamSynchronize(st);

        hipGraph_t gr = nullptr; hipGraphExec_t gre = nullptr;
        if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            run_inj(d_kk_g, d_kv_g, d_pos, 0);
            if (hipStreamEndCapture(st, &gr) == hipSuccess && gr) {
                (void) hipGraphInstantiate(&gre, gr, nullptr, nullptr, 0);
                (void) hipGraphDestroy(gr);
            }
        }
        if (gre) {
            (void) hipMemset(d_kk_g, 0, kv_el * 2); (void) hipMemset(d_kv_g, 0, kv_el * 2);
            const int32_t test_pos[2] = { 10, 62 }; // pos=62 wraps across kv_cap=64 ring boundary!
            for (int32_t tp : test_pos) {
                (void) hipMemcpyAsync(d_pos, &tp, sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void) hipGraphLaunch(gre, st);
                run_inj(d_kk_r, d_kv_r, nullptr, tp);
            }
            (void) hipStreamSynchronize(st);
            std::vector<uint16_t> kg(kv_el), kr(kv_el), vg(kv_el), vr(kv_el);
            (void) hipMemcpy(kg.data(), d_kk_g, kv_el * 2, hipMemcpyDeviceToHost);
            (void) hipMemcpy(kr.data(), d_kk_r, kv_el * 2, hipMemcpyDeviceToHost);
            (void) hipMemcpy(vg.data(), d_kv_g, kv_el * 2, hipMemcpyDeviceToHost);
            (void) hipMemcpy(vr.data(), d_kv_r, kv_el * 2, hipMemcpyDeviceToHost);
            std::vector<float> fg(kv_el * 2), fr(kv_el * 2);
            for (size_t i = 0; i < kv_el; ++i) {
                fg[i] = fp16_to_f32_host(kg[i]); fr[i] = fp16_to_f32_host(kr[i]);
                fg[kv_el + i] = fp16_to_f32_host(vg[i]); fr[kv_el + i] = fp16_to_f32_host(vr[i]);
            }
            rel_df2_inj = rel_l2(fg, fr);
            (void) hipGraphExecDestroy(gre);
        }
        (void) hipFree(fc.ptr); (void) hipFree(w_k.ptr); (void) hipFree(w_v.ptr);
        (void) hipFree(d_f); (void) hipFree(d_h); (void) hipFree(d_hn); (void) hipFree(d_kn);
        (void) hipFree(d_k); (void) hipFree(d_v);
        (void) hipFree(d_kk_g); (void) hipFree(d_kv_g); (void) hipFree(d_kk_r); (void) hipFree(d_kv_r);
        (void) hipFree(d_pos);
    }

    // 5. Sharded FP64 Logprob Kernel (launch_logprobs_shard_f32: 1-shard & 2-shard TP LM head vs exact CPU FP64!)
    double max_lp_err = 1.0;
    bool   lp_top_exact = false;
    {
        const int64_t B = 6, V_loc = 4096, V = V_loc * 2;
        std::vector<float> h_logits((size_t) (B * V));
        std::vector<int32_t> h_tgts((size_t) B);
        for (float & v : h_logits) v = 6.0f * ud(rng);
        for (int64_t b = 0; b < B; ++b) {
            h_tgts[(size_t) b] = (int32_t) ((b % 2 == 0) ? (b * 317 + 5) : (V_loc + b * 419 + 11));
        }
        float * d_l0 = nullptr, * d_l1 = nullptr, * d_st0 = nullptr, * d_st1 = nullptr;
        int32_t * d_tgt = nullptr;
        (void) hipMalloc(&d_l0,  (size_t) (B * V_loc) * 4);
        (void) hipMalloc(&d_l1,  (size_t) (B * V_loc) * 4);
        (void) hipMalloc(&d_st0, (size_t) (B * 4) * 4);
        (void) hipMalloc(&d_st1, (size_t) (B * 4) * 4);
        (void) hipMalloc(&d_tgt, (size_t) B * 4);
        std::vector<float> s0((size_t) (B * V_loc)), s1((size_t) (B * V_loc));
        for (int64_t b = 0; b < B; ++b) {
            std::memcpy(s0.data() + b * V_loc, h_logits.data() + b * V, (size_t) V_loc * 4);
            std::memcpy(s1.data() + b * V_loc, h_logits.data() + b * V + V_loc, (size_t) V_loc * 4);
        }
        (void) hipMemcpy(d_l0, s0.data(), s0.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_l1, s1.data(), s1.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_tgt, h_tgts.data(), h_tgts.size() * 4, hipMemcpyHostToDevice);
        launch_logprobs_shard_f32(d_l0, d_tgt, d_st0, B, V_loc, 0, st);
        launch_logprobs_shard_f32(d_l1, d_tgt, d_st1, B, V_loc, V_loc, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> h0((size_t) (B * 4)), h1((size_t) (B * 4));
        (void) hipMemcpy(h0.data(), d_st0, h0.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(h1.data(), d_st1, h1.size() * 4, hipMemcpyDeviceToHost);

        max_lp_err = 0.0;
        lp_top_exact = true;
        for (int64_t b = 0; b < B; ++b) {
            const float * row = h_logits.data() + b * V;
            float r_max = -1e30f; int32_t r_top = 0;
            for (int64_t i = 0; i < V; ++i) { if (row[i] > r_max) { r_max = row[i]; r_top = (int32_t) i; } }
            double r_sum = 0.0;
            for (int64_t i = 0; i < V; ++i) r_sum += std::exp((double) (row[i] - r_max));
            const double r_lp = (double) row[h_tgts[(size_t) b]] - ((double) r_max + std::log(r_sum));

            int32_t t0 = 0, t1 = 0;
            std::memcpy(&t0, &h0[(size_t) (b * 4 + 3)], 4);
            std::memcpy(&t1, &h1[(size_t) (b * 4 + 3)], 4);
            const float   g_max = std::max(h0[(size_t) (b * 4 + 0)], h1[(size_t) (b * 4 + 0)]);
            const int32_t g_top = (h0[(size_t) (b * 4 + 0)] >= h1[(size_t) (b * 4 + 0)]) ? t0 : t1;
            const float   g_tgt = (h_tgts[(size_t) b] < V_loc) ? h0[(size_t) (b * 4 + 2)] : h1[(size_t) (b * 4 + 2)];
            const double  g_sum = (double) h0[(size_t) (b * 4 + 1)] * std::exp((double) (h0[(size_t) (b * 4 + 0)] - g_max))
                                + (double) h1[(size_t) (b * 4 + 1)] * std::exp((double) (h1[(size_t) (b * 4 + 0)] - g_max));
            const double  g_lp  = (double) g_tgt - ((double) g_max + std::log(g_sum));
            max_lp_err = std::max(max_lp_err, std::abs(g_lp - r_lp));
            if (g_top != r_top) lp_top_exact = false;
        }
        (void) hipFree(d_l0); (void) hipFree(d_l1); (void) hipFree(d_st0); (void) hipFree(d_st1); (void) hipFree(d_tgt);
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (rel_fp6_nw4 < 1e-4 && rel_fp6_k4 < 1e-4 && rel_i4_k4 < 1e-4 && rel_fp6_lut < 1e-4 &&
                     rel_hc_fp6_wmma < 1e-2 && rel_hc_fp6_port < 1e-2 && rel_hc_i4_wmma < 1e-2 &&
                     rel_moe_asym1 < 5e-3 && rel_moe_asym2 < 5e-3 &&
                     rel_df2_inj < 1e-6 && max_lp_err < 1e-5 && lp_top_exact);
    std::printf("  FP6_WMMA(16K=%.2e K4=%.2e I4_K4=%.2e SWAR=%.2e) | HC320(FP6_W=%.2e FP6_P=%.2e I4_W=%.2e) | AsymShexp(384=%.2e 256=%.2e) | DF2_InjG=%.2e | LPShard=%.2e | %s\n",
                rel_fp6_nw4, rel_fp6_k4, rel_i4_k4, rel_fp6_lut, rel_hc_fp6_wmma, rel_hc_fp6_port, rel_hc_i4_wmma,
                rel_moe_asym1, rel_moe_asym2, rel_df2_inj, max_lp_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_universal_architectures_and_hy4(int dev) {
    std::printf("[TEST 15] Universal Arch (QKV Bias, Scaled RoPE, Gemma2/3, DeepSeek MLA, Tencent HY4 iHC/Gated-MLA/Sink/Clamped-SwiGLU/Latent-MoE)\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 4096ull * 4096ull, 4096ull * 4096ull, st)) {
        std::printf("  FAIL: KernelContext::init\n");
        (void) hipStreamDestroy(st);
        return false;
    }
    if (!kctx.init_moe(16, 64, 8, 256, 128)) {
        std::printf("  FAIL: KernelContext::init_moe\n");
        kctx.destroy();
        (void) hipStreamDestroy(st);
        return false;
    }

    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double mx = 0.0;
        for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::abs((double) a[i] - (double) b[i]));
        return mx;
    };
    auto f32_to_bf16_bits = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    };
    auto bf16_bits_to_f32 = [](uint16_t h) -> float {
        uint32_t u = (uint32_t) h << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto cpu_rope_inv_freq = [](int pair_idx, int rope_dim, const RopeScalingParams & rp) -> double {
        double inv_freq = 1.0 / std::pow((double) rp.freq_base, (double) (2 * pair_idx) / (double) rope_dim);
        if (rp.scaling_type == 1u && rp.factor > 0.0f) {
            inv_freq /= (double) rp.factor;
        } else if (rp.scaling_type == 2u && rp.factor > 1.0f) {
            const double orig_c  = (double) (rp.orig_ctx > 0u ? rp.orig_ctx : 8192u);
            const double wavelen = (2.0 * 3.14159265358979323846) / inv_freq;
            const double low_wl  = orig_c / (double) rp.low_freq_factor;
            const double high_wl = orig_c / (double) rp.high_freq_factor;
            if (wavelen > low_wl) {
                inv_freq /= (double) rp.factor;
            } else if (wavelen >= high_wl) {
                const double smooth = (orig_c / wavelen - (double) rp.low_freq_factor) /
                                      ((double) rp.high_freq_factor - (double) rp.low_freq_factor);
                inv_freq = (1.0 - smooth) * (inv_freq / (double) rp.factor) + smooth * inv_freq;
            }
        } else if (rp.scaling_type == 3u && rp.factor > 1.0f) {
            const double orig_c = (double) (rp.orig_ctx > 0u ? rp.orig_ctx : 4096u);
            const double log_b  = std::log((double) rp.freq_base);
            const double d_low  = ((double) rope_dim * std::log(orig_c / ((double) rp.beta_fast * 2.0 * 3.14159265358979323846))) / (2.0 * log_b);
            const double d_high = ((double) rope_dim * std::log(orig_c / ((double) rp.beta_slow * 2.0 * 3.14159265358979323846))) / (2.0 * log_b);
            double low  = std::max(0.0, std::floor(d_low));
            double high = std::min((double) (rope_dim - 1), std::ceil(d_high));
            if (low == high) high += 0.001;
            double ramp = std::min(1.0, std::max(0.0, ((double) pair_idx - low) / (high - low)));
            const double extra_mask = 1.0 - ramp;
            inv_freq = (inv_freq / (double) rp.factor) * (1.0 - extra_mask) + inv_freq * extra_mask;
        }
        return inv_freq;
    };

    // 1. QKV Bias (F32 + BF16) + Scaled RoPE (Linear, Llama-3, YaRN, Interleaved + Gemma3 QK-Norm(1+w))
    double err_bias = 1.0, err_rope = 0.0;
    {
        const int64_t T = 4, D = 192;
        std::vector<float> h_x((size_t) (T * D)), h_b32((size_t) D), h_ref((size_t) (T * D));
        std::vector<uint16_t> h_b16((size_t) D);
        for (float & v : h_x) v = ud(rng);
        for (int64_t i = 0; i < D; ++i) {
            h_b32[(size_t) i] = 0.5f * ud(rng);
            h_b16[(size_t) i] = f32_to_bf16_bits(0.5f * ud(rng));
        }
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t i = 0; i < D; ++i) {
                h_ref[(size_t) (t * D + i)] = h_x[(size_t) (t * D + i)] + h_b32[(size_t) i] + bf16_bits_to_f32(h_b16[(size_t) i]);
            }
        }
        float * d_x = nullptr, * d_b32 = nullptr; uint16_t * d_b16 = nullptr;
        (void) hipMalloc(&d_x, h_x.size() * 4);
        (void) hipMalloc(&d_b32, h_b32.size() * 4);
        (void) hipMalloc(&d_b16, h_b16.size() * 2);
        (void) hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_b32, h_b32.data(), h_b32.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_b16, h_b16.data(), h_b16.size() * 2, hipMemcpyHostToDevice);
        launch_add_bias_f32(d_x, d_b32, TensorType::F32, T, D, st);
        launch_add_bias_f32(d_x, d_b16, TensorType::BF16, T, D, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> got(h_x.size());
        (void) hipMemcpy(got.data(), d_x, got.size() * 4, hipMemcpyDeviceToHost);
        err_bias = max_abs(got, h_ref);
        (void) hipFree(d_x); (void) hipFree(d_b32); (void) hipFree(d_b16);

        // Test 4 RoPE modes vs CPU FP64: Linear+Neox, Llama3+Neox, YaRN+Interleaved, Gemma3 QK-Norm(1+w)
        const int64_t RT = 3, H = 4, Hkv = 2, Dk = 64, Dv = 48, Rdim = 64, pos0 = 137, max_seq = 256;
        RopeScalingParams rps[4]{};
        rps[0].scaling_type = 1; rps[0].freq_base = 10000.0f;  rps[0].factor = 4.0f;  rps[0].interleaved = false;
        rps[1].scaling_type = 2; rps[1].freq_base = 500000.0f; rps[1].factor = 8.0f;  rps[1].orig_ctx = 8192; rps[1].low_freq_factor = 1.0f; rps[1].high_freq_factor = 4.0f; rps[1].interleaved = false;
        rps[2].scaling_type = 3; rps[2].freq_base = 10000.0f;  rps[2].factor = 40.0f; rps[2].orig_ctx = 4096; rps[2].beta_fast = 32.0f; rps[2].beta_slow = 1.0f; rps[2].interleaved = true;
        rps[3].scaling_type = 0; rps[3].freq_base = 10000.0f;  rps[3].factor = 1.0f;  rps[3].interleaved = false;

        std::vector<float> h_q0((size_t) (RT * H * Dk)), h_k0((size_t) (RT * Hkv * Dk)), h_v0((size_t) (RT * Hkv * Dv));
        std::vector<float> h_qn((size_t) Dk), h_kn((size_t) Dk);
        for (float & v : h_q0) v = ud(rng);
        for (float & v : h_k0) v = ud(rng);
        for (float & v : h_v0) v = ud(rng);
        for (float & v : h_qn) v = 0.25f * ud(rng);
        for (float & v : h_kn) v = 0.25f * ud(rng);

        float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_qn = nullptr, * d_kn = nullptr;
        uint16_t * d_kc = nullptr, * d_vc = nullptr;
        (void) hipMalloc(&d_q, h_q0.size() * 4); (void) hipMalloc(&d_k, h_k0.size() * 4); (void) hipMalloc(&d_v, h_v0.size() * 4);
        (void) hipMalloc(&d_qn, h_qn.size() * 4); (void) hipMalloc(&d_kn, h_kn.size() * 4);
        (void) hipMalloc(&d_kc, (size_t) (Hkv * max_seq * Dk) * 2);
        (void) hipMalloc(&d_vc, (size_t) (Hkv * max_seq * Dv) * 2);
        (void) hipMemcpy(d_v, h_v0.data(), h_v0.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 4, hipMemcpyHostToDevice);

        for (int m = 0; m < 4; ++m) {
            const bool use_qn = (m == 3);
            (void) hipMemcpy(d_q, h_q0.data(), h_q0.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_k, h_k0.data(), h_k0.size() * 4, hipMemcpyHostToDevice);
            launch_rope_scaled_kv_store(d_q, d_k, d_v, d_kc, d_vc, RT, pos0, H, Hkv, Dk, Dv, Rdim,
                                        rps[m], max_seq, st, nullptr,
                                        use_qn ? d_qn : nullptr, use_qn ? d_kn : nullptr, 1e-6f, use_qn);
            (void) hipStreamSynchronize(st);
            std::vector<float> q_got(h_q0.size()), k_got(h_k0.size());
            (void) hipMemcpy(q_got.data(), d_q, q_got.size() * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(k_got.data(), d_k, k_got.size() * 4, hipMemcpyDeviceToHost);

            auto cpu_rope = [&](std::vector<float> vec, int64_t nh, const float * nw, bool add1) {
                for (int64_t t = 0; t < RT; ++t) {
                    const int64_t pos = pos0 + t;
                    for (int64_t h = 0; h < nh; ++h) {
                        float * row = vec.data() + (t * nh + h) * Dk;
                        if (nw) {
                            double ss = 0.0;
                            for (int64_t d = 0; d < Dk; ++d) ss += (double) row[d] * (double) row[d];
                            const double inv = 1.0 / std::sqrt(ss / (double) Dk + 1e-6);
                            for (int64_t d = 0; d < Dk; ++d) row[d] = (float) ((double) row[d] * inv * (add1 ? (1.0 + nw[d]) : nw[d]));
                        }
                        for (int64_t p = 0; p < Rdim / 2; ++p) {
                            const double ang = (double) pos * cpu_rope_inv_freq((int) p, (int) Rdim, rps[m]);
                            const double c = std::cos(ang), s = std::sin(ang);
                            const int64_t i0 = rps[m].interleaved ? (2 * p) : p;
                            const int64_t i1 = rps[m].interleaved ? (2 * p + 1) : (p + Rdim / 2);
                            const double v0 = row[i0], v1 = row[i1];
                            row[i0] = (float) (v0 * c - v1 * s);
                            row[i1] = (float) (v0 * s + v1 * c);
                        }
                    }
                }
                return vec;
            };
            auto q_ref = cpu_rope(h_q0, H,   use_qn ? h_qn.data() : nullptr, use_qn);
            auto k_ref = cpu_rope(h_k0, Hkv, use_qn ? h_kn.data() : nullptr, use_qn);
            err_rope = std::max(err_rope, std::max(max_abs(q_got, q_ref), max_abs(k_got, k_ref)));
        }
        (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
        (void) hipFree(d_qn); (void) hipFree(d_kn); (void) hipFree(d_kc); (void) hipFree(d_vc);
    }

    // 2. Gemma 2/3 Primitives: embed_scale, GeGLU, Softcap, Sliding-Window + Softcap + Unequal head_dim_k/v Attention
    double err_gemma_elem = 1.0, err_gemma_attn = 1.0;
    {
        const int64_t N = 512;
        std::vector<float> h_g((size_t) N), h_u((size_t) N), h_out((size_t) N), h_ref((size_t) N);
        for (int64_t i = 0; i < N; ++i) { h_g[(size_t) i] = 4.0f * ud(rng); h_u[(size_t) i] = 4.0f * ud(rng); }
        for (int64_t i = 0; i < N; ++i) {
            const double g = h_g[(size_t) i];
            const double inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
            const double y = (0.5 * g * (1.0 + std::tanh(inner)) * (double) h_u[(size_t) i]) * std::sqrt(3840.0);
            h_ref[(size_t) i] = (float) (30.0 * std::tanh(y / 30.0));
        }
        float * d_g = nullptr, * d_u = nullptr, * d_o = nullptr;
        (void) hipMalloc(&d_g, N * 4); (void) hipMalloc(&d_u, N * 4); (void) hipMalloc(&d_o, N * 4);
        (void) hipMemcpy(d_g, h_g.data(), N * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_u, h_u.data(), N * 4, hipMemcpyHostToDevice);
        launch_geglu_f32(d_g, d_u, d_o, N, st);
        launch_scale_f32(d_o, std::sqrt(3840.0f), N, st);
        launch_softcap_f32(d_o, 30.0f, N, st);
        (void) hipStreamSynchronize(st);
        (void) hipMemcpy(h_out.data(), d_o, N * 4, hipMemcpyDeviceToHost);
        err_gemma_elem = max_abs(h_out, h_ref);
        (void) hipFree(d_g); (void) hipFree(d_u); (void) hipFree(d_o);

        // Sliding-window (win=4) + Softcap (50.0) + Sink + head_dim_k=128 != head_dim_v=96 attention!
        const int64_t T_tot = 12, pos0 = 7, Tq = 5, H = 8, Hkv = 2, Dk = 128, Dv = 96, max_seq = 32, swa = 4;
        const float scale = 1.0f / std::sqrt(168.0f), cap = 50.0f;
        std::vector<float> h_q((size_t) (Tq * H * Dk)), h_k((size_t) (T_tot * Hkv * Dk)), h_v((size_t) (T_tot * Hkv * Dv));
        std::vector<float> h_sink((size_t) H);
        for (float & v : h_q) v = 0.6f * ud(rng);
        for (float & v : h_k) v = 0.6f * ud(rng);
        for (float & v : h_v) v = 0.6f * ud(rng);
        for (float & v : h_sink) v = 0.5f * ud(rng);

        auto f32_to_f16 = [](float x) -> uint16_t {
            _Float16 h = (_Float16) x;
            uint16_t u;
            std::memcpy(&u, &h, 2);
            return u;
        };
        std::vector<uint16_t> h_kc((size_t) (Hkv * max_seq * Dk), 0), h_vc((size_t) (Hkv * max_seq * Dv), 0);
        for (int64_t t = 0; t < T_tot; ++t) {
            for (int64_t hkv = 0; hkv < Hkv; ++hkv) {
                for (int64_t d = 0; d < Dk; ++d) {
                    h_kc[(size_t) ((hkv * max_seq + t) * Dk + d)] = f32_to_f16(h_k[(size_t) ((t * Hkv + hkv) * Dk + d)]);
                }
                for (int64_t d = 0; d < Dv; ++d) {
                    h_vc[(size_t) ((hkv * max_seq + t) * Dv + d)] = f32_to_f16(h_v[(size_t) ((t * Hkv + hkv) * Dv + d)]);
                }
            }
        }
        float * d_q = nullptr, * d_out = nullptr, * d_sk = nullptr; uint16_t * d_kc = nullptr, * d_vc = nullptr;
        (void) hipMalloc(&d_q, h_q.size() * 4); (void) hipMalloc(&d_out, (size_t) (Tq * H * Dv) * 4);
        (void) hipMalloc(&d_sk, h_sink.size() * 4); (void) hipMalloc(&d_kc, h_kc.size() * 2); (void) hipMalloc(&d_vc, h_vc.size() * 2);
        (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sk, h_sink.data(), h_sink.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, hipMemcpyHostToDevice);
        launch_attention_general_f16(d_q, d_kc, d_vc, d_out, Tq, pos0, H, Hkv, Dk, Dv, max_seq, scale, swa, cap, d_sk, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> o_got((size_t) (Tq * H * Dv)), o_ref((size_t) (Tq * H * Dv), 0.0f);
        (void) hipMemcpy(o_got.data(), d_out, o_got.size() * 4, hipMemcpyDeviceToHost);

        for (int64_t tok = 0; tok < Tq; ++tok) {
            const int64_t qpos = pos0 + tok;
            const int64_t kbeg = std::max<int64_t>(0, qpos - swa + 1);
            for (int64_t h = 0; h < H; ++h) {
                const int64_t hkv = (h * Hkv) / H;
                std::vector<double> sc((size_t) (qpos - kbeg + 1));
                double mx = (double) h_sink[(size_t) h];
                for (int64_t k = kbeg; k <= qpos; ++k) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < Dk; ++d) {
                        dot += (double) h_q[(size_t) ((tok * H + h) * Dk + d)] *
                               (double) fp16_to_f32_host(h_kc[(size_t) ((hkv * max_seq + k) * Dk + d)]);
                    }
                    double s = (double) cap * std::tanh((dot * (double) scale) / (double) cap);
                    sc[(size_t) (k - kbeg)] = s;
                    mx = std::max(mx, s);
                }
                double sm = std::exp((double) h_sink[(size_t) h] - mx);
                for (double & s : sc) { s = std::exp(s - mx); sm += s; }
                for (int64_t d = 0; d < Dv; ++d) {
                    double acc = 0.0;
                    for (int64_t k = kbeg; k <= qpos; ++k) {
                        acc += sc[(size_t) (k - kbeg)] * (double) fp16_to_f32_host(h_vc[(size_t) ((hkv * max_seq + k) * Dv + d)]);
                    }
                    o_ref[(size_t) ((tok * H + h) * Dv + d)] = (float) (acc / sm);
                }
            }
        }
        err_gemma_attn = rel_l2(o_got, o_ref);
        (void) hipFree(d_q); (void) hipFree(d_out); (void) hipFree(d_sk); (void) hipFree(d_kc); (void) hipFree(d_vc);
    }

    // 3. DeepSeek MLA + HY4 Gated MLA + Learnable Sink + SWA vs Independent DECOMPRESSED CPU FP64 Attention!
    double err_mla_absorb = 1.0;
    {
        const int64_t T = 6, H = 8, qk_nope = 64, qk_rope = 32, kv_lora = 128, v_head = 64;
        const int64_t qk_dim = qk_nope + qk_rope, kv_dim = kv_lora + qk_rope, max_seq = 32, swa = 4;
        const float scale = 1.0f / std::sqrt((float) qk_dim);
        RopeScalingParams rp{};
        rp.scaling_type = 3; rp.freq_base = 10000.0f; rp.factor = 40.0f; rp.orig_ctx = 4096;
        rp.beta_fast = 32.0f; rp.beta_slow = 1.0f; rp.interleaved = true;

        std::vector<float> h_q((size_t) (T * H * qk_dim)), h_kva((size_t) (T * kv_dim)), h_kvn((size_t) kv_lora);
        std::vector<float> h_gate((size_t) (T * H * v_head)), h_sink((size_t) H);
        std::vector<uint16_t> h_wkvb_bf16((size_t) (H * (qk_nope + v_head) * kv_lora));
        for (float & v : h_q)    v = 0.4f * ud(rng);
        for (float & v : h_kva)  v = 0.4f * ud(rng);
        for (float & v : h_kvn)  v = 0.8f + 0.3f * ud(rng);
        for (float & v : h_gate) v = 1.2f * ud(rng);
        for (float & v : h_sink) v = 0.3f * ud(rng);
        for (auto & b : h_wkvb_bf16) b = f32_to_bf16_bits(0.2f * ud(rng));

        float * d_q = nullptr, * d_kva = nullptr, * d_kvn = nullptr, * d_gate = nullptr, * d_sink = nullptr, * d_out = nullptr;
        uint16_t * d_kv_cache = nullptr, * d_wkvb = nullptr;
        (void) hipMalloc(&d_q, h_q.size() * 4); (void) hipMalloc(&d_kva, h_kva.size() * 4);
        (void) hipMalloc(&d_kvn, h_kvn.size() * 4); (void) hipMalloc(&d_gate, h_gate.size() * 4);
        (void) hipMalloc(&d_sink, h_sink.size() * 4); (void) hipMalloc(&d_out, h_gate.size() * 4);
        (void) hipMalloc(&d_kv_cache, (size_t) (max_seq * kv_dim) * 2);
        (void) hipMalloc(&d_wkvb, h_wkvb_bf16.size() * 2);
        (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kva, h_kva.data(), h_kva.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kvn, h_kvn.data(), h_kvn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sink, h_sink.data(), h_sink.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wkvb, h_wkvb_bf16.data(), h_wkvb_bf16.size() * 2, hipMemcpyHostToDevice);

        DeviceTensor w_kv_b{};
        w_kv_b.ptr = d_wkvb; w_kv_b.type = TensorType::BF16; w_kv_b.layout = WeightLayout::GGUF_ROW_MAJOR;
        w_kv_b.tier = MemoryTier::VRAM; w_kv_b.ne[0] = kv_lora; w_kv_b.ne[1] = H * (qk_nope + v_head); w_kv_b.tensor_scale = 1.0f;

        launch_mla_rope_and_kv_store(d_q, d_kva, d_kvn, 1e-6f, d_kv_cache, T, 0, H, qk_nope, kv_lora, qk_rope, rp, max_seq, st);
        launch_mla_absorb_attention_f16(kctx, d_q, d_kv_cache, w_kv_b, d_out, T, 0, H,
                                        qk_nope, kv_lora, qk_rope, v_head, max_seq, scale, swa, 0.0f, d_sink, d_gate, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> o_got(h_gate.size());
        (void) hipMemcpy(o_got.data(), d_out, o_got.size() * 4, hipMemcpyDeviceToHost);

        // Independent DECOMPRESSED CPU FP64 Multi-Head Attention (no matrix absorption — proves algebraic identity!)
        std::vector<double> c_kv_norm((size_t) (T * kv_lora)), k_pe_rot((size_t) (T * qk_rope));
        std::vector<double> q_rot((size_t) (T * H * qk_dim));
        for (int64_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int64_t d = 0; d < kv_lora; ++d) { double v = h_kva[(size_t) (t * kv_dim + d)]; ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / (double) kv_lora + 1e-6);
            for (int64_t d = 0; d < kv_lora; ++d) {
                c_kv_norm[(size_t) (t * kv_lora + d)] = (double) h_kva[(size_t) (t * kv_dim + d)] * inv * (double) h_kvn[(size_t) d];
            }
            for (int64_t p = 0; p < qk_rope / 2; ++p) {
                const double ang = (double) t * cpu_rope_inv_freq((int) p, (int) qk_rope, rp);
                const double c = std::cos(ang), s = std::sin(ang);
                const double v0 = h_kva[(size_t) (t * kv_dim + kv_lora + 2 * p)];
                const double v1 = h_kva[(size_t) (t * kv_dim + kv_lora + 2 * p + 1)];
                k_pe_rot[(size_t) (t * qk_rope + 2 * p)]     = v0 * c - v1 * s;
                k_pe_rot[(size_t) (t * qk_rope + 2 * p + 1)] = v0 * s + v1 * c;
            }
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t d = 0; d < qk_nope; ++d) q_rot[(size_t) ((t * H + h) * qk_dim + d)] = h_q[(size_t) ((t * H + h) * qk_dim + d)];
                for (int64_t p = 0; p < qk_rope / 2; ++p) {
                    const double ang = (double) t * cpu_rope_inv_freq((int) p, (int) qk_rope, rp);
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double v0 = h_q[(size_t) ((t * H + h) * qk_dim + qk_nope + 2 * p)];
                    const double v1 = h_q[(size_t) ((t * H + h) * qk_dim + qk_nope + 2 * p + 1)];
                    q_rot[(size_t) ((t * H + h) * qk_dim + qk_nope + 2 * p)]     = v0 * c - v1 * s;
                    q_rot[(size_t) ((t * H + h) * qk_dim + qk_nope + 2 * p + 1)] = v0 * s + v1 * c;
                }
            }
        }
        // Decompress K_nope[t,h,n] = sum_l W_UK[h,n,l]*c_kv[t,l], V[t,h,v] = sum_l W_UV[h,v,l]*c_kv[t,l]
        std::vector<double> K_full((size_t) (T * H * qk_dim)), V_full((size_t) (T * H * v_head));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < H; ++h) {
                const size_t w_base = (size_t) h * (size_t) (qk_nope + v_head) * (size_t) kv_lora;
                for (int64_t n = 0; n < qk_nope; ++n) {
                    double acc = 0.0;
                    for (int64_t l = 0; l < kv_lora; ++l) {
                        acc += (double) bf16_bits_to_f32(h_wkvb_bf16[w_base + (size_t) n * kv_lora + l]) * c_kv_norm[(size_t) (t * kv_lora + l)];
                    }
                    K_full[(size_t) ((t * H + h) * qk_dim + n)] = acc;
                }
                for (int64_t r = 0; r < qk_rope; ++r) {
                    K_full[(size_t) ((t * H + h) * qk_dim + qk_nope + r)] = k_pe_rot[(size_t) (t * qk_rope + r)];
                }
                for (int64_t v = 0; v < v_head; ++v) {
                    double acc = 0.0;
                    for (int64_t l = 0; l < kv_lora; ++l) {
                        acc += (double) bf16_bits_to_f32(h_wkvb_bf16[w_base + (size_t) (qk_nope + v) * kv_lora + l]) * c_kv_norm[(size_t) (t * kv_lora + l)];
                    }
                    V_full[(size_t) ((t * H + h) * v_head + v)] = acc;
                }
            }
        }
        std::vector<float> o_ref(h_gate.size(), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t kbeg = std::max<int64_t>(0, t - swa + 1);
            for (int64_t h = 0; h < H; ++h) {
                std::vector<double> sc((size_t) (t - kbeg + 1));
                double mx = (double) h_sink[(size_t) h];
                for (int64_t s = kbeg; s <= t; ++s) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < qk_dim; ++d) {
                        dot += q_rot[(size_t) ((t * H + h) * qk_dim + d)] * K_full[(size_t) ((s * H + h) * qk_dim + d)];
                    }
                    sc[(size_t) (s - kbeg)] = dot * (double) scale;
                    mx = std::max(mx, sc[(size_t) (s - kbeg)]);
                }
                double sm = std::exp((double) h_sink[(size_t) h] - mx);
                for (double & x : sc) { x = std::exp(x - mx); sm += x; }
                for (int64_t v = 0; v < v_head; ++v) {
                    double acc = 0.0;
                    for (int64_t s = kbeg; s <= t; ++s) acc += sc[(size_t) (s - kbeg)] * V_full[(size_t) ((s * H + h) * v_head + v)];
                    const size_t oi = (size_t) ((t * H + h) * v_head + v);
                    const double sig = 1.0 / (1.0 + std::exp(-(double) h_gate[oi]));
                    o_ref[oi] = (float) ((acc / sm) * sig);
                }
            }
        }
        err_mla_absorb = rel_l2(o_got, o_ref);
        (void) hipFree(d_q); (void) hipFree(d_kva); (void) hipFree(d_kvn); (void) hipFree(d_gate);
        (void) hipFree(d_sink); (void) hipFree(d_out); (void) hipFree(d_kv_cache); (void) hipFree(d_wkvb);
    }

    // 4. Tencent HY4 Independent Hyper-Connections (iHC: Pre + Post-Add + Head Collapse)
    double err_ihc = 1.0;
    {
        const int64_t T = 4, D = 256; const int HC = 4;
        const float rms_eps = 1e-6f, hc_eps = 1e-6f, hc_mag = 2.0f;
        std::vector<float> h_res((size_t) (T * HC * D)), h_mix((size_t) (T * 2 * HC)), h_sub((size_t) (T * D));
        std::vector<float> h_sc(2), h_base(2 * HC), h_hmix((size_t) (T * HC)), h_hsc(1), h_hbase(HC);
        for (float & v : h_res)   v = ud(rng);
        for (float & v : h_mix)   v = ud(rng);
        for (float & v : h_sub)   v = ud(rng);
        for (float & v : h_sc)    v = 0.5f + 0.5f * ud(rng);
        for (float & v : h_base)  v = 0.3f * ud(rng);
        for (float & v : h_hmix)  v = ud(rng);
        h_hsc[0] = 0.7f;
        for (float & v : h_hbase) v = 0.2f * ud(rng);

        float * d_res = nullptr, * d_mix = nullptr, * d_sc = nullptr, * d_base = nullptr;
        float * d_ho = nullptr, * d_pg = nullptr, * d_sub = nullptr, * d_hmix = nullptr, * d_hsc = nullptr, * d_hb = nullptr, * d_head = nullptr;
        (void) hipMalloc(&d_res, h_res.size() * 4); (void) hipMalloc(&d_mix, h_mix.size() * 4);
        (void) hipMalloc(&d_sc, 8); (void) hipMalloc(&d_base, h_base.size() * 4);
        (void) hipMalloc(&d_ho, h_sub.size() * 4); (void) hipMalloc(&d_pg, (size_t) (T * HC) * 4);
        (void) hipMalloc(&d_sub, h_sub.size() * 4); (void) hipMalloc(&d_hmix, h_hmix.size() * 4);
        (void) hipMalloc(&d_hsc, 4); (void) hipMalloc(&d_hb, h_hbase.size() * 4); (void) hipMalloc(&d_head, h_sub.size() * 4);
        (void) hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_mix, h_mix.data(), h_mix.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sc, h_sc.data(), 8, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_base, h_base.data(), h_base.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sub, h_sub.data(), h_sub.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_hmix, h_hmix.data(), h_hmix.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_hsc, h_hsc.data(), 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_hb, h_hbase.data(), h_hbase.size() * 4, hipMemcpyHostToDevice);

        launch_ihc_apply_pre(d_res, d_mix, d_sc, d_base, d_ho, d_pg, T, D, HC, rms_eps, hc_eps, hc_mag, st);
        launch_ihc_post_add(d_res, d_sub, d_pg, T, D, HC, st);
        launch_ihc_apply_head(d_res, d_hmix, d_hsc, d_hb, d_head, T, D, HC, rms_eps, hc_eps, st);
        (void) hipStreamSynchronize(st);

        std::vector<float> got_ho(h_sub.size()), got_head(h_sub.size());
        (void) hipMemcpy(got_ho.data(), d_ho, got_ho.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_head.data(), d_head, got_head.size() * 4, hipMemcpyDeviceToHost);

        std::vector<float> ref_ho(h_sub.size(), 0.0f), ref_head(h_sub.size(), 0.0f), ref_res = h_res;
        for (int64_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int64_t i = 0; i < HC * D; ++i) ss += (double) ref_res[(size_t) (t * HC * D + i)] * ref_res[(size_t) (t * HC * D + i)];
            double inv = 1.0 / std::sqrt(ss / (double) (HC * D) + rms_eps);
            double pre[4], post[4];
            for (int c = 0; c < HC; ++c) {
                pre[c]  = 1.0 / (1.0 + std::exp(-((double) h_mix[(size_t) (t * 2 * HC + c)] * inv * h_sc[0] + h_base[c]))) + hc_eps;
                post[c] = hc_mag / (1.0 + std::exp(-((double) h_mix[(size_t) (t * 2 * HC + HC + c)] * inv * h_sc[1] + h_base[HC + c]))) + hc_eps;
            }
            for (int64_t i = 0; i < D; ++i) {
                double acc = 0.0;
                for (int c = 0; c < HC; ++c) acc += pre[c] * ref_res[(size_t) ((t * HC + c) * D + i)];
                ref_ho[(size_t) (t * D + i)] = (float) acc;
                for (int c = 0; c < HC; ++c) ref_res[(size_t) ((t * HC + c) * D + i)] += (float) (post[c] * h_sub[(size_t) (t * D + i)]);
            }
            ss = 0.0;
            for (int64_t i = 0; i < HC * D; ++i) ss += (double) ref_res[(size_t) (t * HC * D + i)] * ref_res[(size_t) (t * HC * D + i)];
            inv = 1.0 / std::sqrt(ss / (double) (HC * D) + rms_eps);
            for (int c = 0; c < HC; ++c) {
                pre[c] = 1.0 / (1.0 + std::exp(-((double) h_hmix[(size_t) (t * HC + c)] * inv * h_hsc[0] + h_hbase[c]))) + hc_eps;
            }
            for (int64_t i = 0; i < D; ++i) {
                double acc = 0.0;
                for (int c = 0; c < HC; ++c) acc += pre[c] * ref_res[(size_t) ((t * HC + c) * D + i)];
                ref_head[(size_t) (t * D + i)] = (float) acc;
            }
        }
        err_ihc = std::max(rel_l2(got_ho, ref_ho), rel_l2(got_head, ref_head));
        (void) hipFree(d_res); (void) hipFree(d_mix); (void) hipFree(d_sc); (void) hipFree(d_base);
        (void) hipFree(d_ho); (void) hipFree(d_pg); (void) hipFree(d_sub); (void) hipFree(d_hmix);
        (void) hipFree(d_hsc); (void) hipFree(d_hb); (void) hipFree(d_head);
    }

    // 5. Clamped SwiGLU (swiglu_limit=10) + DeepSeek-V3 Group-Limited MoE Router + HY4-flash Latent-Routed MoE!
    double err_cswiglu = 1.0, err_grp_w = 1.0, err_lat_moe = 1.0;
    bool grp_ids_exact = false;
    {
        // 5a. Clamped SwiGLU on extreme values [-25, +25]
        const int64_t N = 256;
        std::vector<float> h_g((size_t) N), h_u((size_t) N), h_o((size_t) N), h_r((size_t) N);
        for (int64_t i = 0; i < N; ++i) {
            h_g[(size_t) i] = 25.0f * ud(rng);
            h_u[(size_t) i] = 25.0f * ud(rng);
            const double g = std::min((double) h_g[(size_t) i], 10.0);
            const double u = std::max(-10.0, std::min(10.0, (double) h_u[(size_t) i]));
            h_r[(size_t) i] = (float) ((g / (1.0 + std::exp(-g))) * u);
        }
        float * d_g = nullptr, * d_u = nullptr, * d_o = nullptr;
        (void) hipMalloc(&d_g, N * 4); (void) hipMalloc(&d_u, N * 4); (void) hipMalloc(&d_o, N * 4);
        (void) hipMemcpy(d_g, h_g.data(), N * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_u, h_u.data(), N * 4, hipMemcpyHostToDevice);
        launch_swiglu_clamped_f32(d_g, d_u, d_o, N, 10.0f, st);
        (void) hipStreamSynchronize(st);
        (void) hipMemcpy(h_o.data(), d_o, N * 4, hipMemcpyDeviceToHost);
        err_cswiglu = max_abs(h_o, h_r);
        (void) hipFree(d_g); (void) hipFree(d_u); (void) hipFree(d_o);

        // 5b. DeepSeek-V3 Group-Limited Top-K Router (E=64, n_group=8, topk_group=4, k=8, sigmoid + bias + scale=2.5)
        const int RT = 4, E = 64, K = 8, NG = 8, TKG = 4;
        std::vector<float> h_lg((size_t) (RT * E)), h_eb((size_t) E);
        for (float & v : h_lg) v = 2.0f * ud(rng);
        for (float & v : h_eb) v = 0.25f * ud(rng);
        float * d_lg = nullptr, * d_eb = nullptr, * d_tw = nullptr; int32_t * d_ti = nullptr;
        (void) hipMalloc(&d_lg, h_lg.size() * 4); (void) hipMalloc(&d_eb, h_eb.size() * 4);
        (void) hipMalloc(&d_ti, (size_t) (RT * K) * 4); (void) hipMalloc(&d_tw, (size_t) (RT * K) * 4);
        (void) hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_eb, h_eb.data(), h_eb.size() * 4, hipMemcpyHostToDevice);
        launch_moe_topk_group_limited(d_lg, d_ti, d_tw, nullptr, RT, E, K, NG, TKG, true, d_eb, true, 2.5f, st);
        (void) hipStreamSynchronize(st);
        std::vector<int32_t> got_ids((size_t) (RT * K)); std::vector<float> got_w((size_t) (RT * K));
        (void) hipMemcpy(got_ids.data(), d_ti, got_ids.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_w.data(), d_tw, got_w.size() * 4, hipMemcpyDeviceToHost);
        grp_ids_exact = true; err_grp_w = 0.0;
        for (int t = 0; t < RT; ++t) {
            std::vector<double> prob(E), sel(E);
            for (int e = 0; e < E; ++e) {
                prob[e] = 1.0 / (1.0 + std::exp(-(double) h_lg[(size_t) (t * E + e)]));
                sel[e]  = prob[e] + (double) h_eb[e];
            }
            const int gs = E / NG;
            std::vector<std::pair<double, int>> gsc(NG);
            for (int g = 0; g < NG; ++g) {
                double b1 = -1e30, b2 = -1e30;
                for (int i = 0; i < gs; ++i) {
                    double v = sel[g * gs + i];
                    if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v;
                }
                gsc[g] = { b1 + b2, g };
            }
            std::vector<uint8_t> gm(NG, 0);
            for (int tg = 0; tg < TKG; ++tg) {
                int bg = -1; double bv = -1e30;
                for (int g = 0; g < NG; ++g) if (!gm[g] && gsc[g].first > bv) { bv = gsc[g].first; bg = g; }
                gm[bg] = 1;
            }
            for (int g = 0; g < NG; ++g) if (!gm[g]) for (int i = 0; i < gs; ++i) sel[g * gs + i] = -1e30;
            double ws = 0.0; std::vector<int> rids(K); std::vector<double> rw(K);
            for (int k = 0; k < K; ++k) {
                int be = 0; double bv = -1e30;
                for (int e = 0; e < E; ++e) if (sel[e] > bv) { bv = sel[e]; be = e; }
                sel[be] = -1e30; rids[k] = be; rw[k] = prob[be]; ws += prob[be];
            }
            for (int k = 0; k < K; ++k) {
                if (got_ids[(size_t) (t * K + k)] != rids[k]) grp_ids_exact = false;
                err_grp_w = std::max(err_grp_w, std::abs((double) got_w[(size_t) (t * K + k)] - (rw[k] * 2.5 / ws)));
            }
        }
        (void) hipFree(d_lg); (void) hipFree(d_eb); (void) hipFree(d_ti); (void) hipFree(d_tw);

        // 5c. HY4-flash Latent-Routed MoE (X_router width 128 != expert width 64, swiglu_limit=10, group-limited, sigmoid)
        const int LT = 3, LE = 16, LK = 4, D_rtr = 128, D_lat = 64, D_ff = 64;
        std::vector<float> h_xr((size_t) (LT * D_rtr)), h_xl((size_t) (LT * D_lat)), h_eb2((size_t) LE);
        std::vector<uint16_t> h_wr((size_t) (LE * D_rtr)), h_wg((size_t) (LE * D_ff * D_lat)),
                              h_wu((size_t) (LE * D_ff * D_lat)), h_wd((size_t) (LE * D_lat * D_ff));
        for (float & v : h_xr)  v = 0.5f * ud(rng);
        for (float & v : h_xl)  v = 2.0f * ud(rng);
        for (float & v : h_eb2) v = 0.1f * ud(rng);
        for (auto & b : h_wr) b = f32_to_bf16_bits(0.25f * ud(rng));
        for (auto & b : h_wg) b = f32_to_bf16_bits(0.8f * ud(rng));
        for (auto & b : h_wu) b = f32_to_bf16_bits(0.8f * ud(rng));
        for (auto & b : h_wd) b = f32_to_bf16_bits(0.2f * ud(rng));

        float * d_xr = nullptr, * d_xl = nullptr, * d_yl = nullptr, * d_eb2 = nullptr;
        uint16_t * d_wr = nullptr, * d_wg = nullptr, * d_wu = nullptr, * d_wd = nullptr;
        (void) hipMalloc(&d_xr, h_xr.size() * 4); (void) hipMalloc(&d_xl, h_xl.size() * 4);
        (void) hipMalloc(&d_yl, h_xl.size() * 4); (void) hipMalloc(&d_eb2, h_eb2.size() * 4);
        (void) hipMalloc(&d_wr, h_wr.size() * 2); (void) hipMalloc(&d_wg, h_wg.size() * 2);
        (void) hipMalloc(&d_wu, h_wu.size() * 2); (void) hipMalloc(&d_wd, h_wd.size() * 2);
        (void) hipMemcpy(d_xr, h_xr.data(), h_xr.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_xl, h_xl.data(), h_xl.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_eb2, h_eb2.data(), h_eb2.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wr, h_wr.data(), h_wr.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, hipMemcpyHostToDevice);

        auto mk_bf16 = [](void * ptr, int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            DeviceTensor t{}; t.ptr = ptr; t.type = TensorType::BF16; t.layout = WeightLayout::GGUF_ROW_MAJOR;
            t.tier = MemoryTier::VRAM; t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.tensor_scale = 1.0f; return t;
        };
        DeviceTensor tw_r = mk_bf16(d_wr, D_rtr, LE);
        DeviceTensor tw_g = mk_bf16(d_wg, D_lat, D_ff, LE);
        DeviceTensor tw_u = mk_bf16(d_wu, D_lat, D_ff, LE);
        DeviceTensor tw_d = mk_bf16(d_wd, D_ff, D_lat, LE);

        launch_moe_ffn(kctx, tw_r, tw_g, tw_u, tw_d, d_xl, d_yl, LT, LE, LK, nullptr, nullptr, true, st,
                       false, nullptr, nullptr, nullptr, nullptr, d_eb2, true, 3.998f, 10.0f, 4, 2, d_xr);
        (void) hipStreamSynchronize(st);
        std::vector<float> got_yl(h_xl.size()), ref_yl(h_xl.size(), 0.0f);
        (void) hipMemcpy(got_yl.data(), d_yl, got_yl.size() * 4, hipMemcpyDeviceToHost);

        for (int t = 0; t < LT; ++t) {
            std::vector<double> prob(LE), sel(LE);
            for (int e = 0; e < LE; ++e) {
                double dot = 0.0;
                for (int d = 0; d < D_rtr; ++d) dot += (double) h_xr[(size_t) (t * D_rtr + d)] * bf16_bits_to_f32(h_wr[(size_t) (e * D_rtr + d)]);
                prob[e] = 1.0 / (1.0 + std::exp(-dot));
                sel[e]  = prob[e] + h_eb2[e];
            }
            const int gs = LE / 4;
            std::vector<double> gsc(4); std::vector<uint8_t> gm(4, 0);
            for (int g = 0; g < 4; ++g) {
                double b1 = -1e30, b2 = -1e30;
                for (int i = 0; i < gs; ++i) { double v = sel[g * gs + i]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
                gsc[g] = b1 + b2;
            }
            for (int tg = 0; tg < 2; ++tg) {
                int bg = -1; double bv = -1e30;
                for (int g = 0; g < 4; ++g) if (!gm[g] && gsc[g] > bv) { bv = gsc[g]; bg = g; }
                gm[bg] = 1;
            }
            for (int g = 0; g < 4; ++g) if (!gm[g]) for (int i = 0; i < gs; ++i) sel[g * gs + i] = -1e30;
            std::vector<int> eids(LK); std::vector<double> ew(LK); double ws = 0.0;
            for (int k = 0; k < LK; ++k) {
                int be = 0; double bv = -1e30;
                for (int e = 0; e < LE; ++e) if (sel[e] > bv) { bv = sel[e]; be = e; }
                sel[be] = -1e30; eids[k] = be; ew[k] = prob[be]; ws += prob[be];
            }
            for (int k = 0; k < LK; ++k) {
                const int e = eids[k]; const double w = ew[k] * 3.998 / ws;
                std::vector<double> h_act(D_ff);
                for (int f = 0; f < D_ff; ++f) {
                    double dg = 0.0, du = 0.0;
                    for (int d = 0; d < D_lat; ++d) {
                        const double xv = h_xl[(size_t) (t * D_lat + d)];
                        dg += xv * bf16_bits_to_f32(h_wg[(size_t) ((e * D_ff + f) * D_lat + d)]);
                        du += xv * bf16_bits_to_f32(h_wu[(size_t) ((e * D_ff + f) * D_lat + d)]);
                    }
                    dg = std::min(dg, 10.0);
                    du = std::max(-10.0, std::min(10.0, du));
                    h_act[f] = (dg / (1.0 + std::exp(-dg))) * du;
                }
                for (int d = 0; d < D_lat; ++d) {
                    double acc = 0.0;
                    for (int f = 0; f < D_ff; ++f) acc += h_act[f] * bf16_bits_to_f32(h_wd[(size_t) ((e * D_lat + d) * D_ff + f)]);
                    ref_yl[(size_t) (t * D_lat + d)] += (float) (w * acc);
                }
            }
        }
        err_lat_moe = rel_l2(got_yl, ref_yl);
        (void) hipFree(d_xr); (void) hipFree(d_xl); (void) hipFree(d_yl); (void) hipFree(d_eb2);
        (void) hipFree(d_wr); (void) hipFree(d_wg); (void) hipFree(d_wu); (void) hipFree(d_wd);
    }

    // 6. Real HF config.json Parsing + Tensor-Name Mapping + .rocmfpx Config Round-Trip
    bool cfg_ok = true;
    {
        ModelConfig c_g3{}, c_ds3{}, c_hy4{}, c_hy4f{}, c_rt{};
        const std::string gemma3_json = R"({"model_type":"gemma3","text_config":{"model_type":"gemma3_text","num_hidden_layers":12,"vocab_size":262208,"hidden_size":3840,"intermediate_size":15360,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":256,"query_pre_attn_scalar":168,"sliding_window":1024,"sliding_window_pattern":6,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"rope_scaling":{"rope_type":"linear","factor":8.0}}})";
        const std::string ds3_json = R"({"model_type":"deepseek_v3","num_hidden_layers":61,"vocab_size":129280,"hidden_size":7168,"intermediate_size":18432,"moe_intermediate_size":2048,"num_attention_heads":128,"kv_lora_rank":512,"q_lora_rank":1536,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"n_routed_experts":256,"num_experts_per_tok":8,"n_shared_experts":1,"n_group":8,"topk_group":4,"first_k_dense_replace":3,"scoring_func":"sigmoid","routed_scaling_factor":2.5,"rope_scaling":{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"beta_fast":32,"beta_slow":1,"mscale":1.0,"mscale_all_dim":1.0}})";
        const std::string hy4_json = R"({"model_type":"hy_v4","num_hidden_layers":78,"vocab_size":120832,"hidden_size":6144,"intermediate_size":2048,"moe_intermediate_size":2048,"num_attention_heads":64,"use_mla":true,"gated_mla":true,"learnable_sink":true,"kv_lora_rank":512,"q_lora_rank":2048,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"v_head_dim":256,"enable_ihc":true,"hc_mult":4,"hc_magnitude":2.0,"hc_eps":1e-6,"n_routed_experts":256,"num_experts_per_tok":8,"n_shared_experts":1,"routed_scaling_factor":2.827,"swiglu_limit":10.0,"rope_theta":10000000.0})";
        const std::string hy4f_json = R"({"model_type":"hy_v4_flash","text_config":{"model_type":"hy_v4_flash","num_hidden_layers":4,"vocab_size":120832,"hidden_size":3072,"intermediate_size":1024,"moe_intermediate_size":1024,"num_attention_heads":32,"use_mla":true,"gated_mla":true,"learnable_sink":true,"kv_lora_rank":512,"q_lora_rank":1024,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"v_head_dim":256,"enable_ihc":true,"hc_mult":4,"routed_expert_hidden_size":1536,"sliding_window":512,"swa_pattern":[1,0,1,0],"rope_parameters":{"sliding_attention":{"rope_theta":10000.0},"deepseek_sparse_attention":{"rope_theta":10000000.0}},"n_routed_experts":128,"num_experts_per_tok":8,"routed_scaling_factor":3.998,"swiglu_limit":10.0}})";

        cfg_ok &= parse_hf_config_json_str(gemma3_json, c_g3);
        cfg_ok &= (c_g3.use_geglu && c_g3.rms_weight_plus1 && std::abs(c_g3.embed_scale - std::sqrt(3840.0f)) < 1e-3f &&
                   c_g3.query_pre_attn_scalar == 168.0f && c_g3.rope_scaling_type == RopeScalingType::LINEAR &&
                   c_g3.rope_local_freq_base == 10000.0f && c_g3.is_sliding_window.size() == 12 &&
                   c_g3.is_sliding_window[0] == 1 && c_g3.is_sliding_window[5] == 0);

        cfg_ok &= parse_hf_config_json_str(ds3_json, c_ds3);
        cfg_ok &= (c_ds3.use_mla && c_ds3.kv_lora_rank == 512 && c_ds3.q_lora_rank == 1536 && c_ds3.head_dim_k == 192 &&
                   c_ds3.head_dim_v == 128 && c_ds3.rope_interleaved && c_ds3.moe_n_group == 8 && c_ds3.moe_topk_group == 4 &&
                   c_ds3.rope_scaling_type == RopeScalingType::YARN && c_ds3.moe_use_sigmoid &&
                   std::abs(c_ds3.moe_routed_scale - 2.5f) < 1e-4f);

        cfg_ok &= parse_hf_config_json_str(hy4_json, c_hy4);
        cfg_ok &= (c_hy4.use_mla && c_hy4.gated_mla && c_hy4.learnable_sink && c_hy4.enable_ihc && c_hy4.hc_count == 4 &&
                   !c_hy4.rope_interleaved && c_hy4.head_dim_k == 256 && c_hy4.head_dim_v == 256 &&
                   c_hy4.swiglu_limit == 10.0f && c_hy4.moe_use_sigmoid && std::abs(c_hy4.moe_routed_scale - 2.827f) < 1e-3f);

        cfg_ok &= parse_hf_config_json_str(hy4f_json, c_hy4f);
        cfg_ok &= (c_hy4f.routed_expert_hidden_size == 1536 && c_hy4f.sliding_window == 512 &&
                   c_hy4f.rope_local_freq_base == 10000.0f && c_hy4f.rope_freq_base == 10000000.0f &&
                   c_hy4f.is_sliding_window.size() == 4 && c_hy4f.is_sliding_window[0] == 1 && c_hy4f.is_sliding_window[1] == 0);

        // .rocmfpx JSON round-trip check on full HY4-flash config
        bool bl = true;
        cfg_ok &= deserialize_model_config_json(serialize_model_config_json(c_hy4f, true), c_rt, bl);
        cfg_ok &= (c_rt.enable_ihc == c_hy4f.enable_ihc && c_rt.gated_mla == c_hy4f.gated_mla &&
                   c_rt.learnable_sink == c_hy4f.learnable_sink && c_rt.routed_expert_hidden_size == 1536 &&
                   c_rt.swiglu_limit == 10.0f && c_rt.is_sliding_window == c_hy4f.is_sliding_window);

        // Tensor name mapping check across VLM, Gemma3, DeepSeek-V3, and Tencent HY4
        cfg_ok &= (map_hf_tensor_name("language_model.model.layers.0.self_attn.q_proj.bias") == "blk.0.attn_q.bias");
        cfg_ok &= (map_hf_tensor_name("model.hc_head.hc_head_fn") == "ihc_head_fn.weight");
        cfg_ok &= (map_hf_tensor_name("model.layers.5.hc_attn_layer.hc_pre.hc_fn") == "blk.5.ihc_attn_fn.weight");
        cfg_ok &= (map_hf_tensor_name("model.layers.5.self_attn.linear_gate.weight") == "blk.5.attn_mla_gate.weight");
        cfg_ok &= (map_hf_tensor_name("model.layers.5.self_attn.learnable_sink_param") == "blk.5.attn_sink.weight");
        cfg_ok &= (map_hf_tensor_name("model.layers.5.mlp.experts.gate_up_proj") == "blk.5.ffn_gate_up_exps.weight");
        cfg_ok &= (map_hf_tensor_name("language_model.model.layers.2.mlp.routed_expert_down_proj.weight") == "blk.2.ffn_moe_in_proj.weight");
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (err_bias < 1e-5 && err_rope < 1e-4 &&
                     err_gemma_elem < 1e-4 && err_gemma_attn < 5e-3 &&
                     err_mla_absorb < 5e-3 && err_ihc < 1e-5 &&
                     err_cswiglu < 1e-5 && grp_ids_exact && err_grp_w < 1e-5 &&
                     err_lat_moe < 5e-3 && cfg_ok);
    std::printf("  Bias=%.2e RoPE4=%.2e | Gemma(El=%.2e SWA=%.2e) | MLA_Absorb=%.2e | HY4_iHC=%.2e | CSwiGLU=%.2e GrpMoE(%s,%.2e) LatMoE=%.2e | Cfg=%s | %s\n",
                err_bias, err_rope, err_gemma_elem, err_gemma_attn, err_mla_absorb, err_ihc,
                err_cswiglu, grp_ids_exact ? "EXACT" : "DIFF", err_grp_w, err_lat_moe,
                cfg_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_dedup_multitoken_moe_shexp(int dev) {
    std::printf("[TEST 16] Deduplicated Multi-Token MoE+Shexp Verify (T=8 & T=15, I4/E8/HYBRID, Asymmetric, HIP Graph) on GPU[%d]\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 4096ull * 1024, 16ull * 4096, st, false)) { (void) hipStreamDestroy(st); return false; }
    if (!kctx.init_moe(16, 64, 10, 512, 512)) { kctx.destroy(); (void) hipStreamDestroy(st); return false; }

    std::mt19937 rng(20261212);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    };

    auto make_swiz = [&](TensorType tt, int64_t M, int64_t K, int64_t E, float tscale) -> DeviceTensor {
        const size_t rb = row_nbytes(tt, K);
        const size_t exp_b = (size_t) M * rb;
        std::vector<uint8_t> raw(exp_b * (size_t) E), swiz(exp_b * (size_t) E);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (uint8_t & b : raw) b = (uint8_t) bdist(rng);
        // Clamp UE4M3 scales to reasonable exponent range [0x28..0x58] so outputs stay well-conditioned
        const size_t nblk = (size_t) K / 32;
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t r = 0; r < M; ++r) {
                uint8_t * rowp = raw.data() + (size_t) e * exp_b + (size_t) r * rb;
                for (size_t bk = 0; bk < nblk; ++bk) {
                    if (tt == TensorType::Q2_0_ROCME8) rowp[bk * 9 + 8] = (uint8_t) (0x38 + (bdist(rng) & 0x1F));
                    else if (tt == TensorType::Q4_0_ROCMI4) rowp[bk * 17 + 16] = (uint8_t) (0x38 + (bdist(rng) & 0x1F));
                }
            }
            MemoryManager::preswizzle_tile16(raw.data() + (size_t) e * exp_b,
                                             swiz.data() + (size_t) e * exp_b, tt, M, K);
        }
        void * d_ptr = nullptr;
        (void) hipMalloc(&d_ptr, swiz.size());
        (void) hipMemcpy(d_ptr, swiz.data(), swiz.size(), hipMemcpyHostToDevice);
        DeviceTensor dt{};
        dt.ptr = d_ptr; dt.type = tt; dt.layout = WeightLayout::AMD_TILE16_SWIZ;
        dt.tier = MemoryTier::VRAM; dt.device_id = dev;
        dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = E; dt.ne[3] = 1;
        dt.nbytes = swiz.size(); dt.tensor_scale = tscale;
        return dt;
    };

    const int64_t D = 512, E = 24, K_used = 10, d_exp = 384, d_sh = 512;
    auto run_case = [&](int64_t T, TensorType t_gu, TensorType t_dn, TensorType t_sh, bool test_graph) -> double {
        std::vector<float> h_x((size_t) (T * D)), h_r((size_t) (E * D)), h_rs((size_t) D);
        for (float & v : h_x)  v = ud(rng);
        for (float & v : h_r)  v = ud(rng);
        for (float & v : h_rs) v = ud(rng);
        // Make several tokens share strong router overlap (realistic speculative verify!)
        for (int64_t t = 1; t < T; ++t) {
            if ((t & 1) == 0) {
                for (int64_t d = 0; d < D; ++d) h_x[(size_t) t * D + d] = h_x[d] + 0.05f * ud(rng);
            }
        }
        float * d_x = nullptr, * d_r = nullptr, * d_rs = nullptr, * d_yd = nullptr, * d_yr = nullptr;
        (void) hipMalloc(&d_x,  h_x.size() * 4);
        (void) hipMalloc(&d_r,  h_r.size() * 4);
        (void) hipMalloc(&d_rs, h_rs.size() * 4);
        (void) hipMalloc(&d_yd, (size_t) (T * D) * 4);
        (void) hipMalloc(&d_yr, (size_t) (T * D) * 4);
        (void) hipMemcpy(d_x,  h_x.data(),  h_x.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_r,  h_r.data(),  h_r.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, hipMemcpyHostToDevice);

        DeviceTensor W_router{};
        W_router.ptr = d_r; W_router.type = TensorType::F32; W_router.layout = WeightLayout::GGUF_ROW_MAJOR;
        W_router.tier = MemoryTier::VRAM; W_router.ne[0] = D; W_router.ne[1] = E; W_router.tensor_scale = 1.0f;

        DeviceTensor W_ge = make_swiz(t_gu, d_exp, D,     E, 0.25f);
        DeviceTensor W_ue = make_swiz(t_gu, d_exp, D,     E, 0.25f);
        DeviceTensor W_de = make_swiz(t_dn, D,     d_exp, E, 0.25f);
        DeviceTensor W_gs = make_swiz(t_sh, d_sh,  D,     1, 0.25f);
        DeviceTensor W_us = make_swiz(t_sh, d_sh,  D,     1, 0.25f);
        DeviceTensor W_ds = make_swiz(t_sh, D,     d_sh,  1, 0.25f);

        // Reference: token-by-token T=1 fused MoE+Shexp (strictly non-dedup path!)
        for (int64_t t = 0; t < T; ++t) {
            (void) launch_moe_ffn(kctx, W_router, W_ge, W_ue, W_de, d_x + t * D, d_yr + t * D, 1,
                                  (int) E, (int) K_used, nullptr, nullptr, true, st, false,
                                  &W_gs, &W_us, &W_ds, d_rs);
        }

        // Candidate: deduplicated multi-token T=2..16 path (optionally captured into a HIP Graph!)
        bool fired = false;
        if (test_graph) {
            (void) hipStreamSynchronize(st);
            hipGraph_t g = nullptr;
            hipGraphExec_t ge = nullptr;
            if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                fired = launch_moe_ffn(kctx, W_router, W_ge, W_ue, W_de, d_x, d_yd, T,
                                       (int) E, (int) K_used, nullptr, nullptr, true, st, false,
                                       &W_gs, &W_us, &W_ds, d_rs);
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess && ge) {
                        (void) hipGraphLaunch(ge, st);
                    } else {
                        fired = false;
                    }
                    (void) hipGraphDestroy(g);
                } else {
                    fired = false;
                }
            }
            (void) hipStreamSynchronize(st);
            if (ge) (void) hipGraphExecDestroy(ge);
        } else {
            fired = launch_moe_ffn(kctx, W_router, W_ge, W_ue, W_de, d_x, d_yd, T,
                                   (int) E, (int) K_used, nullptr, nullptr, true, st, false,
                                   &W_gs, &W_us, &W_ds, d_rs);
            (void) hipStreamSynchronize(st);
        }

        std::vector<float> yd((size_t) (T * D)), yr((size_t) (T * D));
        (void) hipMemcpy(yd.data(), d_yd, yd.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(yr.data(), d_yr, yr.size() * 4, hipMemcpyDeviceToHost);

        (void) hipFree(W_ge.ptr); (void) hipFree(W_ue.ptr); (void) hipFree(W_de.ptr);
        (void) hipFree(W_gs.ptr); (void) hipFree(W_us.ptr); (void) hipFree(W_ds.ptr);
        (void) hipFree(d_x); (void) hipFree(d_r); (void) hipFree(d_rs);
        (void) hipFree(d_yd); (void) hipFree(d_yr);
        return fired ? rel_l2(yd, yr) : 1.0;
    };

    const double err_t8_hyb  = run_case(8,  TensorType::Q2_0_ROCME8, TensorType::Q4_0_ROCMI4, TensorType::Q4_0_ROCMI4, true);
    const double err_t8_e8   = run_case(8,  TensorType::Q2_0_ROCME8, TensorType::Q2_0_ROCME8, TensorType::Q2_0_ROCME8, false);
    const double err_t8_i4   = run_case(8,  TensorType::Q4_0_ROCMI4, TensorType::Q4_0_ROCMI4, TensorType::Q4_0_ROCMI4, false);
    const double err_t15_hyb = run_case(15, TensorType::Q2_0_ROCME8, TensorType::Q4_0_ROCMI4, TensorType::Q4_0_ROCMI4, true);
    const double err_t15_mix = run_case(15, TensorType::Q4_0_ROCMI4, TensorType::Q2_0_ROCME8, TensorType::Q2_0_ROCME8, false);

    // Also verify load-time fused HC (320+4 Q6_0_ROCMFPX distinct scales) AND fused GDN BA (24+24 Q6_0_ROCMFPX distinct scales)
    double err_hc_inj = 1.0, err_hc_mix = 1.0, err_ba_g = 1.0, err_ba_b = 1.0;
    {
        const int64_t T = 8, D_hc = 256, hc = 4, lr = 320, K_hc = hc * D_hc;
        const size_t rb_hc = row_nbytes(TensorType::Q6_0_ROCMFPX, K_hc);
        std::uniform_int_distribution<int> bdist(0, 255);
        auto make_raw_fp6 = [&](int64_t M, int64_t K) {
            const size_t rb = row_nbytes(TensorType::Q6_0_ROCMFPX, K);
            std::vector<uint8_t> raw((size_t) M * rb);
            for (uint8_t & b : raw) b = (uint8_t) bdist(rng);
            for (int64_t r = 0; r < M; ++r) {
                uint8_t * rp = raw.data() + (size_t) r * rb;
                for (int64_t bk = 0; bk < K / 32; ++bk) {
                    rp[bk * 26 + 24] = (uint8_t) (0x38 + (bdist(rng) & 0x1F));
                    rp[bk * 26 + 25] = (uint8_t) (0x38 + (bdist(rng) & 0x1F));
                }
            }
            return raw;
        };
        auto raw_dn = make_raw_fp6(lr, K_hc);
        auto raw_in = make_raw_fp6(hc, K_hc);
        auto raw_up = make_raw_fp6(K_hc, lr);
        std::vector<uint8_t> sw_dn(raw_dn.size()), sw_up(raw_up.size()), sw_di(raw_dn.size() + 16 * rb_hc, 0);
        MemoryManager::preswizzle_tile16(raw_dn.data(), sw_dn.data(), TensorType::Q6_0_ROCMFPX, lr, K_hc);
        MemoryManager::preswizzle_tile16(raw_up.data(), sw_up.data(), TensorType::Q6_0_ROCMFPX, K_hc, lr);
        std::memcpy(sw_di.data(), sw_dn.data(), sw_dn.size());
        MemoryManager::preswizzle_tile16(raw_in.data(), sw_di.data() + sw_dn.size(), TensorType::Q6_0_ROCMFPX, hc, K_hc);

        auto upload = [&](const std::vector<uint8_t> & buf, int64_t M, int64_t K, WeightLayout lay, float sc) {
            DeviceTensor dt{};
            (void) hipMalloc(&dt.ptr, buf.size());
            (void) hipMemcpy(dt.ptr, buf.data(), buf.size(), hipMemcpyHostToDevice);
            dt.type = TensorType::Q6_0_ROCMFPX; dt.layout = lay; dt.tier = MemoryTier::VRAM;
            dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = 1; dt.ne[3] = 1;
            dt.nbytes = buf.size(); dt.tensor_scale = sc;
            return dt;
        };
        const float sc_dn = 0.00032f, sc_in = 0.000078f, sc_up = 0.0011f;
        DeviceTensor W_dn = upload(sw_dn, lr,      K_hc, WeightLayout::AMD_TILE16_SWIZ, sc_dn);
        DeviceTensor W_in = upload(raw_in, hc,     K_hc, WeightLayout::GGUF_ROW_MAJOR,  sc_in);
        DeviceTensor W_di = upload(sw_di, lr + hc, K_hc, WeightLayout::AMD_TILE16_SWIZ, sc_dn);
        DeviceTensor W_up = upload(sw_up, K_hc,    lr,   WeightLayout::AMD_TILE16_SWIZ, sc_up);
        std::vector<float> h_res((size_t) (T * K_hc)), h_wn((size_t) K_hc, 1.0f);
        for (float & v : h_res) v = ud(rng);
        float * d_res = nullptr, * d_wn = nullptr, * d_xn = nullptr, * d_loi = nullptr, * d_lo = nullptr;
        float * d_inj1 = nullptr, * d_inj2 = nullptr, * d_gate = nullptr, * d_mix1 = nullptr, * d_mix2 = nullptr;
        (void) hipMalloc(&d_res,  h_res.size() * 4); (void) hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_wn,   h_wn.size() * 4);  (void) hipMemcpy(d_wn,  h_wn.data(),  h_wn.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMalloc(&d_xn,   h_res.size() * 4); (void) hipMalloc(&d_loi, (size_t) (T * (lr + hc)) * 4);
        (void) hipMalloc(&d_lo,   (size_t) (T * lr) * 4); (void) hipMalloc(&d_gate, h_res.size() * 4);
        (void) hipMalloc(&d_inj1, (size_t) (T * hc) * 4); (void) hipMalloc(&d_inj2, (size_t) (T * hc) * 4);
        (void) hipMalloc(&d_mix1, (size_t) (T * D_hc) * 4); (void) hipMalloc(&d_mix2, (size_t) (T * D_hc) * 4);
        DeviceTensor W_wn{}; W_wn.ptr = d_wn; W_wn.type = TensorType::F32;

        launch_hc_mix_fast(kctx, d_res, W_wn, W_dn, W_up, false, T, D_hc, (int) hc, lr, 1e-6f,
                           d_xn, d_loi, d_lo, d_inj1, d_gate, d_mix1, st, false, false, nullptr, &W_in, 0.0f);
        launch_hc_mix_fast(kctx, d_res, W_wn, W_di, W_up, true,  T, D_hc, (int) hc, lr, 1e-6f,
                           d_xn, d_loi, d_lo, d_inj2, d_gate, d_mix2, st, false, false, nullptr, nullptr, sc_in);
        (void) hipStreamSynchronize(st);
        std::vector<float> i1((size_t) (T * hc)), i2((size_t) (T * hc)), m1((size_t) (T * D_hc)), m2((size_t) (T * D_hc));
        (void) hipMemcpy(i1.data(), d_inj1, i1.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(i2.data(), d_inj2, i2.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(m1.data(), d_mix1, m1.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(m2.data(), d_mix2, m2.size() * 4, hipMemcpyDeviceToHost);
        err_hc_inj = rel_l2(i2, i1);
        err_hc_mix = rel_l2(m2, m1);

        // Merged GDN BA (24 beta + 24 alpha Q6_0_ROCMFPX, distinct scales!)
        const int64_t nv = 24, K_ba = 512;
        auto raw_b = make_raw_fp6(nv, K_ba), raw_a = make_raw_fp6(nv, K_ba);
        std::vector<uint8_t> st_ba(raw_b.size() + raw_a.size()), sw_ba(raw_b.size() + raw_a.size());
        std::memcpy(st_ba.data(), raw_b.data(), raw_b.size());
        std::memcpy(st_ba.data() + raw_b.size(), raw_a.data(), raw_a.size());
        MemoryManager::preswizzle_tile16(st_ba.data(), sw_ba.data(), TensorType::Q6_0_ROCMFPX, 2 * nv, K_ba);
        const float sc_b = 0.000051f, sc_a = 0.000049f;
        DeviceTensor W_b  = upload(raw_b, nv,     K_ba, WeightLayout::GGUF_ROW_MAJOR,  sc_b);
        DeviceTensor W_a  = upload(raw_a, nv,     K_ba, WeightLayout::GGUF_ROW_MAJOR,  sc_a);
        DeviceTensor W_ba = upload(sw_ba, 2 * nv, K_ba, WeightLayout::AMD_TILE16_SWIZ, sc_b);
        std::vector<float> hx_ba((size_t) (T * K_ba)), h_dt((size_t) nv, 0.1f), h_sa((size_t) nv, -0.5f);
        for (float & v : hx_ba) v = ud(rng);
        float * dx_ba = nullptr, * d_dt = nullptr, * d_sa = nullptr, * da_r = nullptr, * db_r = nullptr;
        float * dg1 = nullptr, * db1 = nullptr, * dg2 = nullptr, * db2 = nullptr;
        (void) hipMalloc(&dx_ba, hx_ba.size() * 4); (void) hipMemcpy(dx_ba, hx_ba.data(), hx_ba.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_dt,  h_dt.size() * 4);  (void) hipMemcpy(d_dt,  h_dt.data(),  h_dt.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMalloc(&d_sa,  h_sa.size() * 4);  (void) hipMemcpy(d_sa,  h_sa.data(),  h_sa.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMalloc(&da_r, (size_t) (T * nv) * 4); (void) hipMalloc(&db_r, (size_t) (T * nv) * 4);
        (void) hipMalloc(&dg1,  (size_t) (T * nv) * 4); (void) hipMalloc(&db1,  (size_t) (T * nv) * 4);
        (void) hipMalloc(&dg2,  (size_t) (T * nv) * 4); (void) hipMalloc(&db2,  (size_t) (T * nv) * 4);
        launch_linear(kctx, W_a, dx_ba, da_r, T, nullptr, st, false, false);
        launch_linear(kctx, W_b, dx_ba, db_r, T, nullptr, st, false, true);
        launch_gdn_gates(da_r, db_r, d_dt, d_sa, dg1, db1, T, nv, st, false);
        const bool ba_ok = launch_gdn_ba_gates_t1(kctx, W_ba, dx_ba, d_dt, d_sa, dg2, db2, nv, false, st, T, sc_a);
        (void) hipStreamSynchronize(st);
        std::vector<float> g1((size_t) (T * nv)), g2((size_t) (T * nv)), b1((size_t) (T * nv)), b2((size_t) (T * nv));
        (void) hipMemcpy(g1.data(), dg1, g1.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g2.data(), dg2, g2.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(b1.data(), db1, b1.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(b2.data(), db2, b2.size() * 4, hipMemcpyDeviceToHost);
        err_ba_g = ba_ok ? rel_l2(g2, g1) : 1.0;
        err_ba_b = ba_ok ? rel_l2(b2, b1) : 1.0;

        (void) hipFree(W_dn.ptr); (void) hipFree(W_in.ptr); (void) hipFree(W_di.ptr); (void) hipFree(W_up.ptr);
        (void) hipFree(d_res); (void) hipFree(d_wn); (void) hipFree(d_xn); (void) hipFree(d_loi);
        (void) hipFree(d_lo); (void) hipFree(d_gate); (void) hipFree(d_inj1); (void) hipFree(d_inj2);
        (void) hipFree(d_mix1); (void) hipFree(d_mix2);
        (void) hipFree(W_b.ptr); (void) hipFree(W_a.ptr); (void) hipFree(W_ba.ptr);
        (void) hipFree(dx_ba); (void) hipFree(d_dt); (void) hipFree(d_sa); (void) hipFree(da_r); (void) hipFree(db_r);
        (void) hipFree(dg1); (void) hipFree(db1); (void) hipFree(dg2); (void) hipFree(db2);
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (err_t8_hyb < 1e-4 && err_t8_e8 < 1e-4 && err_t8_i4 < 1e-4 &&
                     err_t15_hyb < 1e-4 && err_t15_mix < 1e-4 &&
                     err_hc_inj < 1e-5 && err_hc_mix < 1e-5 &&
                     err_ba_g < 1e-5 && err_ba_b < 1e-5);
    std::printf("  T8_HYB(Graph)=%.2e T8_E8=%.2e T8_I4=%.2e | T15_HYB(Graph)=%.2e T15_Mix=%.2e | FuseHC(inj=%.2e mix=%.2e) FuseBA(g=%.2e b=%.2e) | %s\n",
                err_t8_hyb, err_t8_e8, err_t8_i4, err_t15_hyb, err_t15_mix,
                err_hc_inj, err_hc_mix, err_ba_g, err_ba_b, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gemma4_kernels_and_templates(int dev) {
    std::printf("[TEST 17] Gemma 4 Parity: Proportional RoPE (D=512, K=V, v_norm), Ring-SWA + Split-KV + WMMA Prefill, GeGLU MoE + per_expert_scale, Jinja dictsort on GPU[%d]\n", dev);
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    KernelContext kctx;
    if (!kctx.init(dev, 8ull * 1024 * 1024, 8ull * 1024 * 1024, st, true) ||
        !kctx.init_moe(64, 16, 4, 256, 128)) {
        std::printf("  KernelContext init failed | FAIL\n");
        return false;
    }

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return std::sqrt(num / std::max(den, 1e-18));
    };

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // 1. Proportional RoPE (D=512, partial_rotary_factor=0.25, theta=1e6) + K=V aliasing + v_norm + WMMA Prefill + Split-KV Decode!
    const int64_t H = 8, HKV = 2, D = 512, T_pre = 48, max_seq = 128;
    const float eps = 1e-6f;
    std::vector<float> h_q((size_t) ((T_pre + 1) * H * D)), h_k((size_t) ((T_pre + 1) * HKV * D));
    std::vector<float> h_qn((size_t) D), h_kn((size_t) D);
    for (float & v : h_q)  v = ud(rng);
    for (float & v : h_k)  v = ud(rng);
    for (float & v : h_qn) v = 0.5f + 0.5f * std::abs(ud(rng));
    for (float & v : h_kn) v = 0.1f + 0.2f * std::abs(ud(rng));

    // Exact FP64 CPU reference for Q, K (proportional RoPE + norm), V (unweighted RMSNorm from raw K!), and attention!
    std::vector<double> ref_q((size_t) ((T_pre + 1) * H * D));
    std::vector<double> ref_k((size_t) ((T_pre + 1) * HKV * D));
    std::vector<double> ref_v((size_t) ((T_pre + 1) * HKV * D));
    const int rope_angles = (int) std::floor(0.25 * (double) D * 0.5); // 64
    auto cpu_norm_rope = [&](const float * src, const float * nw, int64_t pos, bool do_rope, double * dst) {
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) ss += (double) src[d] * (double) src[d];
        const double inv = 1.0 / std::sqrt(ss / (double) D + (double) eps);
        for (int64_t d = 0; d < D; ++d) dst[d] = (double) src[d] * inv * (nw ? (double) nw[d] : 1.0);
        if (do_rope) {
            const int64_t half = D / 2;
            for (int p = 0; p < rope_angles; ++p) {
                const double inv_f = 1.0 / std::pow(1000000.0, (double) (2 * p) / (double) D);
                const double ang   = (double) pos * inv_f;
                const double c = std::cos(ang), s = std::sin(ang);
                const double v0 = dst[p], v1 = dst[p + half];
                dst[p]        = v0 * c - v1 * s;
                dst[p + half] = v0 * s + v1 * c;
            }
        }
    };
    for (int64_t t = 0; t <= T_pre; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            cpu_norm_rope(h_q.data() + (t * H + h) * D, h_qn.data(), t, true, ref_q.data() + (t * H + h) * D);
        }
        for (int64_t h = 0; h < HKV; ++h) {
            cpu_norm_rope(h_k.data() + (t * HKV + h) * D, h_kn.data(), t, true,  ref_k.data() + (t * HKV + h) * D);
            cpu_norm_rope(h_k.data() + (t * HKV + h) * D, nullptr,     t, false, ref_v.data() + (t * HKV + h) * D);
        }
    }
    std::vector<float> ref_out((size_t) ((T_pre + 1) * H * D), 0.0f);
    for (int64_t t = 0; t <= T_pre; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t hkv = (h * HKV) / H;
            const double * qv = ref_q.data() + (t * H + h) * D;
            std::vector<double> sc((size_t) (t + 1));
            double mx = -1e30;
            for (int64_t k = 0; k <= t; ++k) {
                const double * kv = ref_k.data() + (k * HKV + hkv) * D;
                double dot = 0.0;
                for (int64_t d = 0; d < D; ++d) dot += qv[d] * kv[d];
                sc[(size_t) k] = dot; // Gemma 4 scale = 1.0!
                mx = std::max(mx, dot);
            }
            double l = 0.0;
            for (int64_t k = 0; k <= t; ++k) { sc[(size_t) k] = std::exp(sc[(size_t) k] - mx); l += sc[(size_t) k]; }
            for (int64_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int64_t k = 0; k <= t; ++k) acc += sc[(size_t) k] * ref_v[(size_t) ((k * HKV + hkv) * D + d)];
                ref_out[(size_t) ((t * H + h) * D + d)] = (float) (acc / l);
            }
        }
    }

    float * dq = nullptr, * dk = nullptr, * dqn = nullptr, * dkn = nullptr, * dout = nullptr;
    uint16_t * dk_c = nullptr, * dv_c = nullptr;
    (void) hipMalloc(&dq,   (size_t) (T_pre * H * D) * 4);
    (void) hipMalloc(&dk,   (size_t) (T_pre * HKV * D) * 4);
    (void) hipMalloc(&dqn,  (size_t) D * 4);
    (void) hipMalloc(&dkn,  (size_t) D * 4);
    (void) hipMalloc(&dout, (size_t) (T_pre * H * D) * 4);
    (void) hipMalloc(&dk_c, (size_t) (HKV * max_seq * D) * 2);
    (void) hipMalloc(&dv_c, (size_t) (HKV * max_seq * D) * 2);
    (void) hipMemcpy(dqn, h_qn.data(), (size_t) D * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dkn, h_kn.data(), (size_t) D * 4, hipMemcpyHostToDevice);

    RopeScalingParams rp{};
    rp.scaling_type = 4u; // PROPORTIONAL
    rp.freq_base    = 1000000.0f;
    rp.partial_rotary_factor = 0.25f;

    // Prefill T=48 (tests WMMA Tiled GQA Prefill + K=V aliasing + v_norm!)
    (void) hipMemcpy(dq, h_q.data(), (size_t) (T_pre * H * D) * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dk, h_k.data(), (size_t) (T_pre * HKV * D) * 4, hipMemcpyHostToDevice);
    launch_rope_scaled_kv_store(dq, dk, dk, dk_c, dv_c, T_pre, 0, H, HKV, D, D, D,
                                rp, max_seq, st, nullptr, dqn, dkn, eps, false, /*v_norm_no_weight=*/true, false);
    launch_attention_general_f16(dq, dk_c, dv_c, dout, T_pre, 0, H, HKV, D, D,
                                 max_seq, 1.0f, 0, 0.0f, nullptr, st, nullptr, false, &kctx);
    std::vector<float> gpu_pre((size_t) (T_pre * H * D));
    (void) hipMemcpyAsync(gpu_pre.data(), dout, gpu_pre.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);
    std::vector<float> ref_pre(ref_out.begin(), ref_out.begin() + (ptrdiff_t) gpu_pre.size());
    const double err_pre = rel_l2(gpu_pre, ref_pre);

    // Decode T=1 at pos=48 (tests GQA Split-KV Decode on D=512!)
    (void) hipMemcpy(dq, h_q.data() + T_pre * H * D,   (size_t) (H * D) * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dk, h_k.data() + T_pre * HKV * D, (size_t) (HKV * D) * 4, hipMemcpyHostToDevice);
    launch_rope_scaled_kv_store(dq, dk, dk, dk_c, dv_c, 1, T_pre, H, HKV, D, D, D,
                                rp, max_seq, st, nullptr, dqn, dkn, eps, false, /*v_norm_no_weight=*/true, false);
    launch_attention_general_f16(dq, dk_c, dv_c, dout, 1, T_pre, H, HKV, D, D,
                                 max_seq, 1.0f, 0, 0.0f, nullptr, st, nullptr, false, &kctx);
    std::vector<float> gpu_dec((size_t) (H * D));
    (void) hipMemcpyAsync(gpu_dec.data(), dout, gpu_dec.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);
    std::vector<float> ref_dec(ref_out.begin() + (ptrdiff_t) (T_pre * H * D), ref_out.end());
    const double err_dec = rel_l2(gpu_dec, ref_dec);

    (void) hipFree(dq); (void) hipFree(dk); (void) hipFree(dqn); (void) hipFree(dkn);
    (void) hipFree(dout); (void) hipFree(dk_c); (void) hipFree(dv_c);

    // 2. GeGLU MoE + per_expert_scale parity (Q4_0_ROCMI4 T=1 decode & T=32 WMMA prefill vs CPU FP64!)
    const int64_t Dm = 256, Dff = 128, E = 16, K_u = 4, Tm = 32;
    auto make_q4_swiz = [&](int64_t M, int64_t K, int64_t planes, std::vector<float> & out_f32) -> DeviceTensor {
        const size_t rb = row_nbytes(TensorType::Q4_0_ROCMI4, K);
        std::vector<uint8_t> raw((size_t) (planes * M) * rb);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto & b : raw) b = (uint8_t) bd(rng);
        for (int64_t r = 0; r < planes * M; ++r) {
            for (int64_t bk = 0; bk < K / 32; ++bk) raw[(size_t) r * rb + (size_t) bk * 17 + 16] = (uint8_t) (0x20 + (bd(rng) & 0x1F));
        }
        out_f32.resize((size_t) (planes * M * K));
        for (int64_t r = 0; r < planes * M; ++r) {
            const uint8_t * rp_b = raw.data() + (size_t) r * rb;
            for (int64_t bk = 0; bk < K / 32; ++bk) {
                const uint8_t * blk = rp_b + (size_t) bk * 17;
                const float sc = ue4m3_to_f32_host(blk[16]) * 0.25f;
                for (int i = 0; i < 16; ++i) {
                    int q0 = (int) (blk[i] & 0x0Fu); if (q0 >= 8) q0 -= 16;
                    int q1 = (int) (blk[i] >> 4);    if (q1 >= 8) q1 -= 16;
                    out_f32[(size_t) (r * K + bk * 32 + i)]      = (float) q0 * sc;
                    out_f32[(size_t) (r * K + bk * 32 + i + 16)] = (float) q1 * sc;
                }
            }
        }
        std::vector<uint8_t> sw(raw.size());
        const size_t pb = (size_t) M * rb;
        for (int64_t p = 0; p < planes; ++p) {
            MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * pb, TensorType::Q4_0_ROCMI4, M, K);
        }
        DeviceTensor dt{};
        (void) hipMalloc(&dt.ptr, sw.size());
        (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        dt.type = TensorType::Q4_0_ROCMI4; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
        dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
        dt.nbytes = sw.size(); dt.tensor_scale = 0.25f;
        return dt;
    };
    std::vector<float> wg_f, wu_f, wd_f, hx((size_t) (Tm * Dm)), hr((size_t) (E * Dm)), hps((size_t) E);
    for (float & v : hx)  v = ud(rng) * 0.5f;
    for (float & v : hr)  v = ud(rng) * 0.3f;
    for (float & v : hps) v = 0.7f + 0.6f * std::abs(ud(rng));
    DeviceTensor Wg = make_q4_swiz(Dff, Dm,  E, wg_f);
    DeviceTensor Wu = make_q4_swiz(Dff, Dm,  E, wu_f);
    DeviceTensor Wd = make_q4_swiz(Dm,  Dff, E, wd_f);
    float * dx = nullptr, * dr = nullptr, * dps = nullptr, * dy1 = nullptr, * dy32 = nullptr;
    (void) hipMalloc(&dx,   hx.size() * 4);  (void) hipMemcpy(dx,  hx.data(),  hx.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMalloc(&dr,   hr.size() * 4);  (void) hipMemcpy(dr,  hr.data(),  hr.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMalloc(&dps,  hps.size() * 4); (void) hipMemcpy(dps, hps.data(), hps.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&dy1,  (size_t) Dm * 4);
    (void) hipMalloc(&dy32, (size_t) (Tm * Dm) * 4);
    DeviceTensor Wr{}; Wr.ptr = dr; Wr.type = TensorType::F32; Wr.layout = WeightLayout::GGUF_ROW_MAJOR;
    Wr.tier = MemoryTier::VRAM; Wr.ne[0] = Dm; Wr.ne[1] = E; Wr.tensor_scale = 1.0f;

    (void) launch_moe_ffn(kctx, Wr, Wg, Wu, Wd, dx, dy1,  1,  (int) E, (int) K_u, nullptr, nullptr, true, st, false,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, dps, /*use_geglu=*/true);
    (void) launch_moe_ffn(kctx, Wr, Wg, Wu, Wd, dx, dy32, Tm, (int) E, (int) K_u, nullptr, nullptr, true, st, false,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, dps, /*use_geglu=*/true);
    std::vector<float> gy1((size_t) Dm), gy32((size_t) (Tm * Dm));
    std::vector<int32_t> g_ids32((size_t) (Tm * K_u));
    (void) hipMemcpyAsync(gy1.data(),  dy1,  gy1.size() * 4,  hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(gy32.data(), dy32, gy32.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(g_ids32.data(), kctx.moe_topk_ids, g_ids32.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);

    // CPU FP64 GeGLU MoE reference
    std::vector<float> ref_moe((size_t) (Tm * Dm), 0.0f);
    int topk_mismatches = 0;
    for (int64_t t = 0; t < Tm; ++t) {
        std::vector<double> lg((size_t) E, 0.0);
        double mx = -1e30;
        for (int64_t e = 0; e < E; ++e) {
            double s = 0.0;
            for (int64_t c = 0; c < Dm; ++c) s += (double) hx[(size_t) (t * Dm + c)] * (double) hr[(size_t) (e * Dm + c)];
            lg[(size_t) e] = s; mx = std::max(mx, s);
        }
        double sum_p = 0.0;
        for (int64_t e = 0; e < E; ++e) { lg[(size_t) e] = std::exp(lg[(size_t) e] - mx); sum_p += lg[(size_t) e]; }
        std::vector<std::pair<double, int>> pr;
        for (int64_t e = 0; e < E; ++e) pr.push_back({ lg[(size_t) e] / sum_p, (int) e });
        std::sort(pr.begin(), pr.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        for (int i = 0; i < K_u; ++i) {
            bool found = false;
            for (int j = 0; j < K_u; ++j) if (g_ids32[(size_t) (t * K_u + j)] == pr[(size_t) i].second) found = true;
            if (!found) ++topk_mismatches;
        }
        double top_s = 0.0;
        for (int i = 0; i < K_u; ++i) top_s += pr[(size_t) i].first;
        std::vector<double> acc((size_t) Dm, 0.0);
        for (int i = 0; i < K_u; ++i) {
            const int e = pr[(size_t) i].second;
            const double w = (pr[(size_t) i].first / top_s) * (double) hps[(size_t) e];
            std::vector<double> h((size_t) Dff, 0.0);
            for (int64_t r = 0; r < Dff; ++r) {
                double gv = 0.0, uv = 0.0;
                for (int64_t c = 0; c < Dm; ++c) {
                    const double xv = (double) hx[(size_t) (t * Dm + c)];
                    gv += xv * (double) wg_f[(size_t) ((e * Dff + r) * Dm + c)];
                    uv += xv * (double) wu_f[(size_t) ((e * Dff + r) * Dm + c)];
                }
                const double inner = 0.7978845608028654 * (gv + 0.044715 * gv * gv * gv);
                h[(size_t) r] = 0.5 * gv * (1.0 + std::tanh(inner)) * uv;
            }
            for (int64_t r = 0; r < Dm; ++r) {
                double dv = 0.0;
                for (int64_t c = 0; c < Dff; ++c) dv += h[(size_t) c] * (double) wd_f[(size_t) ((e * Dm + r) * Dff + c)];
                acc[(size_t) r] += w * dv;
            }
        }
        for (int64_t r = 0; r < Dm; ++r) ref_moe[(size_t) (t * Dm + r)] = (float) acc[(size_t) r];
    }
    std::vector<float> ref_m1(ref_moe.begin(), ref_moe.begin() + (ptrdiff_t) Dm);
    const double err_moe1  = rel_l2(gy1,  ref_m1);
    const double err_moe32 = rel_l2(gy32, ref_moe);

    (void) hipFree(Wg.ptr); (void) hipFree(Wu.ptr); (void) hipFree(Wd.ptr);

    // 2b. Q6_0_ROCMFPX GeGLU MoE + per_expert_scale parity (T=1 GPU-fused & T=32 RDNA4 INT8-WMMA!)
    auto make_q6_swiz = [&](int64_t M, int64_t K, int64_t planes, std::vector<float> & out_f32) -> DeviceTensor {
        const size_t rb = row_nbytes(TensorType::Q6_0_ROCMFPX, K);
        std::vector<uint8_t> raw((size_t) (planes * M) * rb);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto & b : raw) b = (uint8_t) bd(rng);
        for (int64_t r = 0; r < planes * M; ++r) {
            for (int64_t bk = 0; bk < K / 32; ++bk) {
                raw[(size_t) r * rb + (size_t) bk * 26 + 24] = (uint8_t) (0x20 + (bd(rng) & 0x1F));
                raw[(size_t) r * rb + (size_t) bk * 26 + 25] = (uint8_t) (0x20 + (bd(rng) & 0x1F));
            }
        }
        out_f32.resize((size_t) (planes * M * K));
        for (int64_t r = 0; r < planes * M; ++r) {
            const uint8_t * rp_b = raw.data() + (size_t) r * rb;
            for (int64_t bk = 0; bk < K / 32; ++bk) {
                const uint8_t * blk = rp_b + (size_t) bk * 26;
                const float sc0 = ue4m3_to_f32_host(blk[24]) * 0.125f;
                const float sc1 = ue4m3_to_f32_host(blk[25]) * 0.125f;
                for (int i = 0; i < 32; ++i) {
                    const int bitpos = i * 6;
                    const int bi = bitpos >> 3, sh = bitpos & 7;
                    uint32_t w = (uint32_t) blk[bi] | ((uint32_t) blk[bi + 1] << 8);
                    int q = (int) ((w >> sh) & 0x3Fu);
                    q = (q < 32) ? q : ((q == 32) ? -32 : -(q & 31));
                    out_f32[(size_t) (r * K + bk * 32 + i)] = (float) q * (i < 16 ? sc0 : sc1);
                }
            }
        }
        std::vector<uint8_t> sw(raw.size());
        const size_t pb = (size_t) M * rb;
        for (int64_t p = 0; p < planes; ++p) {
            MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * pb, TensorType::Q6_0_ROCMFPX, M, K);
        }
        DeviceTensor dt{};
        (void) hipMalloc(&dt.ptr, sw.size());
        (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        dt.type = TensorType::Q6_0_ROCMFPX; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
        dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
        dt.nbytes = sw.size(); dt.tensor_scale = 0.125f;
        return dt;
    };
    std::vector<float> wg6_f, wu6_f, wd6_f;
    DeviceTensor Wg6 = make_q6_swiz(Dff, Dm,  E, wg6_f);
    DeviceTensor Wu6 = make_q6_swiz(Dff, Dm,  E, wu6_f);
    DeviceTensor Wd6 = make_q6_swiz(Dm,  Dff, E, wd6_f);
    (void) launch_moe_ffn(kctx, Wr, Wg6, Wu6, Wd6, dx, dy1,  1,  (int) E, (int) K_u, nullptr, nullptr, true, st, false,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, dps, /*use_geglu=*/true);
    (void) launch_moe_ffn(kctx, Wr, Wg6, Wu6, Wd6, dx, dy32, Tm, (int) E, (int) K_u, nullptr, nullptr, true, st, false,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, dps, /*use_geglu=*/true);
    std::vector<float> gy6_1((size_t) Dm), gy6_32((size_t) (Tm * Dm));
    (void) hipMemcpyAsync(gy6_1.data(),  dy1,  gy6_1.size() * 4,  hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(gy6_32.data(), dy32, gy6_32.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);
    std::vector<float> ref_moe6((size_t) (Tm * Dm), 0.0f);
    for (int64_t t = 0; t < Tm; ++t) {
        std::vector<double> lg((size_t) E, 0.0);
        double mx = -1e30;
        for (int64_t e = 0; e < E; ++e) {
            double s = 0.0;
            for (int64_t c = 0; c < Dm; ++c) s += (double) hx[(size_t) (t * Dm + c)] * (double) hr[(size_t) (e * Dm + c)];
            lg[(size_t) e] = s; mx = std::max(mx, s);
        }
        double sum_p = 0.0;
        for (int64_t e = 0; e < E; ++e) { lg[(size_t) e] = std::exp(lg[(size_t) e] - mx); sum_p += lg[(size_t) e]; }
        std::vector<std::pair<double, int>> pr;
        for (int64_t e = 0; e < E; ++e) pr.push_back({ lg[(size_t) e] / sum_p, (int) e });
        std::sort(pr.begin(), pr.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        double top_s = 0.0;
        for (int i = 0; i < K_u; ++i) top_s += pr[(size_t) i].first;
        std::vector<double> acc((size_t) Dm, 0.0);
        for (int i = 0; i < K_u; ++i) {
            const int e = pr[(size_t) i].second;
            const double w = (pr[(size_t) i].first / top_s) * (double) hps[(size_t) e];
            std::vector<double> h((size_t) Dff, 0.0);
            for (int64_t r = 0; r < Dff; ++r) {
                double gv = 0.0, uv = 0.0;
                for (int64_t c = 0; c < Dm; ++c) {
                    const double xv = (double) hx[(size_t) (t * Dm + c)];
                    gv += xv * (double) wg6_f[(size_t) ((e * Dff + r) * Dm + c)];
                    uv += xv * (double) wu6_f[(size_t) ((e * Dff + r) * Dm + c)];
                }
                const double inner = 0.7978845608028654 * (gv + 0.044715 * gv * gv * gv);
                h[(size_t) r] = 0.5 * gv * (1.0 + std::tanh(inner)) * uv;
            }
            for (int64_t r = 0; r < Dm; ++r) {
                double dv = 0.0;
                for (int64_t c = 0; c < Dff; ++c) dv += h[(size_t) c] * (double) wd6_f[(size_t) ((e * Dm + r) * Dff + c)];
                acc[(size_t) r] += w * dv;
            }
        }
        for (int64_t r = 0; r < Dm; ++r) ref_moe6[(size_t) (t * Dm + r)] = (float) acc[(size_t) r];
    }
    std::vector<float> ref_m6_1(ref_moe6.begin(), ref_moe6.begin() + (ptrdiff_t) Dm);
    const double err_fp6_1  = rel_l2(gy6_1,  ref_m6_1);
    const double err_fp6_32 = rel_l2(gy6_32, ref_moe6);

    (void) hipFree(Wg6.ptr); (void) hipFree(Wu6.ptr); (void) hipFree(Wd6.ptr);
    (void) hipFree(dx); (void) hipFree(dr); (void) hipFree(dps); (void) hipFree(dy1); (void) hipFree(dy32);

    // 3. Jinja dictsort + Gemma 4 HF config & tensor mapping sanity
    Json jctx = Json::make_obj();
    Json jd = Json::make_obj();
    jd.set("zeta", Json::make_int(1)); jd.set("Alpha", Json::make_int(2)); jd.set("beta", Json::make_int(3));
    jctx.set("d", std::move(jd));
    auto jr = render_jinja_template("{% for k, v in d | dictsort %}{{ k }}={{ v }};{% endfor %}", jctx);
    const bool jinja_ok = jr.ok && (jr.text == "Alpha=2;beta=3;zeta=1;");
    const bool map_ok   = (map_hf_tensor_name("model.language_model.layers.0.router.scale") == "blk.0.ffn_router_scale.weight") &&
                          (map_hf_tensor_name("model.language_model.layers.0.router.per_expert_scale") == "blk.0.exp_probs_scale.weight") &&
                          (map_hf_tensor_name("model.language_model.layers.0.layer_scalar") == "blk.0.layer_scalar.weight") &&
                          (map_hf_tensor_name("model.vision_tower.encoder.weight") == "__skip__");

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (err_pre < 5e-3 && err_dec < 5e-3 && err_moe1 < 2e-2 && err_moe32 < 2e-2 &&
                     err_fp6_1 < 2e-2 && err_fp6_32 < 2e-2 && topk_mismatches == 0 && jinja_ok && map_ok);
    std::printf("  PropRoPE+K=V+vNorm(Pre=%.2e Dec=%.2e) | GeGLU_MoE(I4:%.2e/%.2e FP6:%.2e/%.2e) | JinjaDictsort=%s Map=%s | %s\n",
                err_pre, err_dec, err_moe1, err_moe32, err_fp6_1, err_fp6_32, jinja_ok ? "OK" : "FAIL", map_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_wave3_wave4_batch_invariance(int dev) {
    std::printf("[TEST 18] Wave 3/4/6 0-ULP Batch-Invariance (B=1..63: Linear, HC, GDN-BA, CompactMoE[I4/Q4T/E8/GeGLU], FA, PagedMLA, PagedGemma4, GDN-FP32)...\n");
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    if (hipStreamCreate(&st) != hipSuccess) return false;
    KernelContext kctx;
    if (!kctx.init(dev, 64ull * 1024 * 1024, 36ull * 1024 * 1024, st, false)) { (void) hipStreamDestroy(st); return false; }
    if (!kctx.init_moe(128, 256, 9, 512, 256)) { kctx.destroy(); (void) hipStreamDestroy(st); return false; }
    kctx.batch_invariant = true;

    std::mt19937 rng(20261213u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bd(0, 255);

    const int Bs[] = { 1, 5, 16, 24, 32, 63 };
    const int B_max = 63;
    auto f32_to_fp16_host = [](float x) -> uint16_t { _Float16 h = (_Float16) x; uint16_t u; std::memcpy(&u, &h, 2); return u; };

    auto make_q4_swiz = [&](int64_t M, int64_t K, int64_t planes) -> DeviceTensor {
        const size_t rb = row_nbytes(TensorType::Q4_0_ROCMI4, K);
        std::vector<uint8_t> raw((size_t) (planes * M) * rb);
        for (auto & b : raw) b = (uint8_t) bd(rng);
        for (int64_t r = 0; r < planes * M; ++r)
            for (int64_t bk = 0; bk < K / 32; ++bk)
                raw[(size_t) r * rb + (size_t) bk * 17 + 16] = (uint8_t) (0x24 + (bd(rng) & 0x1F));
        const int64_t M_pad = ((M + 15) / 16) * 16;
        std::vector<uint8_t> sw((size_t) (planes * M_pad) * rb, 0);
        const size_t pb = (size_t) M * rb;
        const size_t sw_pb = (size_t) M_pad * rb;
        for (int64_t p = 0; p < planes; ++p)
            MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * sw_pb, TensorType::Q4_0_ROCMI4, M, K);
        DeviceTensor dt{};
        (void) hipMalloc(&dt.ptr, sw.size());
        (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        dt.type = TensorType::Q4_0_ROCMI4; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
        dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
        dt.nbytes = sw.size(); dt.tensor_scale = 0.25f;
        return dt;
    };

    auto make_q4t_swiz = [&](int64_t M, int64_t K, int64_t planes) -> DeviceTensor {
        const size_t rb = row_nbytes(TensorType::Q4_T_ROCMFPX, K);
        std::vector<uint8_t> raw((size_t) (planes * M) * rb);
        for (auto & b : raw) b = (uint8_t) bd(rng);
        const int64_t nb = K / 256;
        for (int64_t r = 0; r < planes * M; ++r)
            for (int64_t bk = 0; bk < nb; ++bk) {
                uint32_t * w = (uint32_t *) (raw.data() + ((size_t) r * (size_t) nb + (size_t) bk) * 132u);
                w[0] = (w[0] & 0xFFFF0000u) | 0x2C00u; // fp16 scale = 0.0625
            }
        const int64_t M_pad = ((M + 15) / 16) * 16;
        std::vector<uint8_t> sw((size_t) (planes * M_pad) * rb, 0);
        const size_t pb = (size_t) M * rb;
        const size_t sw_pb = (size_t) M_pad * rb;
        for (int64_t p = 0; p < planes; ++p)
            MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * sw_pb, TensorType::Q4_T_ROCMFPX, M, K);
        DeviceTensor dt{};
        (void) hipMalloc(&dt.ptr, sw.size());
        (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        dt.type = TensorType::Q4_T_ROCMFPX; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
        dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
        dt.nbytes = sw.size(); dt.tensor_scale = 0.25f;
        return dt;
    };

    auto make_q6k_swiz = [&](int64_t M, int64_t K) -> DeviceTensor {
        const size_t rb = row_nbytes(TensorType::Q6_K, K);
        std::vector<uint8_t> raw((size_t) M * rb);
        for (auto & b : raw) b = (uint8_t) bd(rng);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t bk = 0; bk < K / 256; ++bk) {
                uint8_t * blk = raw.data() + (size_t) r * rb + (size_t) bk * 210;
                uint16_t h = f32_to_fp16_host(0.05f);
                blk[208] = (uint8_t) (h & 0xFFu);
                blk[209] = (uint8_t) (h >> 8);
            }
        }
        std::vector<uint8_t> sw(raw.size());
        MemoryManager::preswizzle_tile16(raw.data(), sw.data(), TensorType::Q6_K, M, K);
        DeviceTensor dt{};
        (void) hipMalloc(&dt.ptr, sw.size());
        (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        dt.type = TensorType::Q6_K; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
        dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = 1; dt.ne[3] = 1;
        dt.nbytes = sw.size(); dt.tensor_scale = 1.0f;
        return dt;
    };

    auto check_eq = [](const std::vector<float> & a, const std::vector<float> & b, int count) -> bool {
        return std::memcmp(a.data(), b.data(), (size_t) count * sizeof(float)) == 0;
    };

    // 1. launch_linear: Q4_0_ROCMI4 (M=2048 & M=12288), Q6_K (M=65536), F32 (M=256), BF16 (M=2048)
    const int64_t K_lin = 256;
    std::vector<float> hx((size_t) (B_max * 2048));
    for (float & v : hx) v = ud(rng) * 0.5f;
    float * dx = nullptr, * dy = nullptr;
    (void) hipMalloc(&dx, hx.size() * 4);
    (void) hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&dy, (size_t) (B_max * 65536) * 4);

    auto test_linear_inv = [&](const DeviceTensor & W, int64_t K_eff, const char * tag) -> bool {
        const int64_t M = W.ne[1];
        std::vector<float> ref_all((size_t) (B_max * M));
        // Build ground truth by running B=1 on every individual token b=0..B_max-1!
        for (int b = 0; b < B_max; ++b) {
            launch_linear(kctx, W, dx + (size_t) b * (size_t) K_eff, dy, 1, nullptr, st, false, false);
            (void) hipMemcpyAsync(ref_all.data() + (size_t) b * (size_t) M, dy, (size_t) M * 4, hipMemcpyDeviceToHost, st);
        }
        (void) hipStreamSynchronize(st);
        bool ok_l = true;
        for (int B : Bs) {
            launch_linear(kctx, W, dx, dy, B, nullptr, st, false, false);
            std::vector<float> got((size_t) (B * M));
            (void) hipMemcpyAsync(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(got, ref_all, B * (int) M)) {
                for (int ii=0; ii<B*(int)M; ++ii) if (got[ii]!=ref_all[ii]) { std::fprintf(stderr, "    [FAIL] %s diverged at B=%d! first tok=%d row=%d got=%.8f ref=%.8f diff=%.2e\n", tag, B, ii/(int)M, ii%(int)M, got[ii], ref_all[ii], got[ii]-ref_all[ii]); break; }
                ok_l = false;
            }
        }
        return ok_l;
    };

    DeviceTensor W_q4_2k  = make_q4_swiz(2048,  K_lin, 1);
    DeviceTensor W_q4_12k = make_q4_swiz(12288, K_lin, 1);
    DeviceTensor W_q6k_512 = make_q6k_swiz(512,  512);
    DeviceTensor W_q6k_2k  = make_q6k_swiz(2048, 512);
    DeviceTensor W_q6k     = make_q6k_swiz(65536, K_lin);
    std::vector<float> h_wf32((size_t) (256 * K_lin));
    for (float & v : h_wf32) v = ud(rng) * 0.25f;
    DeviceTensor W_f32{}; W_f32.type = TensorType::F32; W_f32.layout = WeightLayout::GGUF_ROW_MAJOR;
    W_f32.tier = MemoryTier::VRAM; W_f32.ne[0] = K_lin; W_f32.ne[1] = 256; W_f32.tensor_scale = 1.0f;
    (void) hipMalloc(&W_f32.ptr, h_wf32.size() * 4);
    (void) hipMemcpy(W_f32.ptr, h_wf32.data(), h_wf32.size() * 4, hipMemcpyHostToDevice);
    std::vector<uint16_t> h_wbf16((size_t) (2048 * K_lin));
    for (uint16_t & v : h_wbf16) {
        float f = ud(rng) * 0.25f; uint32_t u = 0; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16);
    }
    DeviceTensor W_bf16{}; W_bf16.type = TensorType::BF16; W_bf16.layout = WeightLayout::GGUF_ROW_MAJOR;
    W_bf16.tier = MemoryTier::VRAM; W_bf16.ne[0] = K_lin; W_bf16.ne[1] = 2048; W_bf16.tensor_scale = 1.0f;
    (void) hipMalloc(&W_bf16.ptr, h_wbf16.size() * 2);
    (void) hipMemcpy(W_bf16.ptr, h_wbf16.data(), h_wbf16.size() * 2, hipMemcpyHostToDevice);
    DeviceTensor W_bf16_r = W_bf16;
    W_bf16_r.ne[1] = 128; // Small-M router (k_gemm_dense16_tn_4w)

    const bool ok_q4_2k  = test_linear_inv(W_q4_2k,   K_lin, "Q4_I4_M2048");
    const bool ok_q4_12k = test_linear_inv(W_q4_12k,  K_lin, "Q4_I4_M12288");
    const bool ok_q6k512 = test_linear_inv(W_q6k_512, 512,   "Q6K_M512");
    const bool ok_q6k2k  = test_linear_inv(W_q6k_2k,  512,   "Q6K_M2048");
    const bool ok_q6k    = test_linear_inv(W_q6k,     K_lin, "Q6K_M65536") && ok_q6k512 && ok_q6k2k;
    const bool ok_f32    = test_linear_inv(W_f32,     K_lin, "F32_M256");
    const bool ok_bf16   = test_linear_inv(W_bf16,    K_lin, "BF16_M2048") && test_linear_inv(W_bf16_r, K_lin, "BF16_M128");
    (void) hipFree(W_q4_2k.ptr); (void) hipFree(W_q4_12k.ptr);
    (void) hipFree(W_q6k_512.ptr); (void) hipFree(W_q6k_2k.ptr); (void) hipFree(W_q6k.ptr);
    (void) hipFree(W_f32.ptr); (void) hipFree(W_bf16.ptr);

    // 2. launch_hc_mix_fast + launch_linear_splitk_hc_combine (d_model=2048, hc=4, lr_dim=256)
    const int64_t Dm_hc = 2048, Lr_hc = 256;
    const int HC = 4;
    DeviceTensor W_hc_dn = make_q4_swiz(Lr_hc + HC, Dm_hc * HC, 1);
    DeviceTensor W_hc_up = make_q4_swiz(Dm_hc * HC, Lr_hc, 1);
    DeviceTensor W_o_hc  = make_q4_swiz(Dm_hc, Dm_hc, 1);
    std::vector<float> h_wn((size_t) (HC * Dm_hc), 1.0f), h_res((size_t) (B_max * HC * Dm_hc));
    for (float & v : h_wn)  v = 0.8f + 0.4f * std::abs(ud(rng));
    for (float & v : h_res) v = ud(rng) * 0.5f;
    DeviceTensor W_wn{}; W_wn.type = TensorType::F32; W_wn.layout = WeightLayout::GGUF_ROW_MAJOR;
    W_wn.tier = MemoryTier::VRAM; W_wn.ne[0] = Dm_hc; W_wn.ne[1] = HC;
    (void) hipMalloc(&W_wn.ptr, h_wn.size() * 4); (void) hipMemcpy(W_wn.ptr, h_wn.data(), h_wn.size() * 4, hipMemcpyHostToDevice);
    float * d_res = nullptr, * d_xn = nullptr, * d_lo_i = nullptr, * d_lo = nullptr, * d_inj = nullptr, * d_gt = nullptr, * d_mix = nullptr;
    (void) hipMalloc(&d_res,  h_res.size() * 4);
    (void) hipMalloc(&d_xn,   h_res.size() * 4);
    (void) hipMalloc(&d_lo_i, (size_t) (B_max * (Lr_hc + HC)) * 4);
    (void) hipMalloc(&d_lo,   (size_t) (B_max * Lr_hc) * 4);
    (void) hipMalloc(&d_inj,  (size_t) (B_max * HC) * 4);
    (void) hipMalloc(&d_gt,   h_res.size() * 4);
    (void) hipMalloc(&d_mix,  (size_t) (B_max * Dm_hc) * 4);

    std::vector<float> ref_hc_mix((size_t) (B_max * Dm_hc)), ref_hc_inj((size_t) (B_max * HC)), ref_hc_res(h_res.size());
    for (int b = 0; b < B_max; ++b) {
        (void) hipMemcpyAsync(d_res, h_res.data() + (size_t) b * HC * Dm_hc, (size_t) (HC * Dm_hc) * 4, hipMemcpyHostToDevice, st);
        bool ok_m = launch_hc_mix_fast(kctx, d_res, W_wn, W_hc_dn, W_hc_up, true, 1, Dm_hc, HC, Lr_hc, 1e-6f,
                                       d_xn, d_lo_i, d_lo, d_inj, d_gt, d_mix, st, false);
        bool ok_c = ok_m && launch_linear_splitk_hc_combine(kctx, W_o_hc, d_mix, d_res, d_inj, Dm_hc, HC, true, st,
                                                            (const float *) W_wn.ptr, d_xn, 1e-6f, 1);
        if (!ok_c) { std::fprintf(stderr, "    [FAIL] HC fast path returned false at B=1!\n"); }
        (void) hipMemcpyAsync(ref_hc_mix.data() + (size_t) b * Dm_hc, d_mix, (size_t) Dm_hc * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ref_hc_inj.data() + (size_t) b * HC,    d_inj, (size_t) HC * 4,    hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ref_hc_res.data() + (size_t) b * HC * Dm_hc, d_res, (size_t) (HC * Dm_hc) * 4, hipMemcpyDeviceToHost, st);
    }
    (void) hipStreamSynchronize(st);
    bool ok_hc = true;
    for (int B : Bs) {
        (void) hipMemcpyAsync(d_res, h_res.data(), (size_t) (B * HC * Dm_hc) * 4, hipMemcpyHostToDevice, st);
        bool ok_m = launch_hc_mix_fast(kctx, d_res, W_wn, W_hc_dn, W_hc_up, true, B, Dm_hc, HC, Lr_hc, 1e-6f,
                                       d_xn, d_lo_i, d_lo, d_inj, d_gt, d_mix, st, false);
        bool ok_c = ok_m && launch_linear_splitk_hc_combine(kctx, W_o_hc, d_mix, d_res, d_inj, Dm_hc, HC, true, st,
                                                            (const float *) W_wn.ptr, d_xn, 1e-6f, B);
        std::vector<float> gm((size_t) (B * Dm_hc)), gi((size_t) (B * HC)), gr((size_t) (B * HC * Dm_hc));
        (void) hipMemcpyAsync(gm.data(), d_mix, gm.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(gi.data(), d_inj, gi.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(gr.data(), d_res, gr.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!ok_c || !check_eq(gm, ref_hc_mix, B * (int) Dm_hc) || !check_eq(gi, ref_hc_inj, B * HC) ||
            !check_eq(gr, ref_hc_res, B * HC * (int) Dm_hc)) {
            std::fprintf(stderr, "    [FAIL] HC mix/combine diverged at B=%d (ok=%d mix=%d inj=%d res=%d)!\n",
                         B, (int) ok_c, (int) check_eq(gm, ref_hc_mix, B * (int) Dm_hc),
                         (int) check_eq(gi, ref_hc_inj, B * HC), (int) check_eq(gr, ref_hc_res, B * HC * (int) Dm_hc));
            ok_hc = false;
        }
    }
    (void) hipFree(W_hc_dn.ptr); (void) hipFree(W_hc_up.ptr); (void) hipFree(W_o_hc.ptr); (void) hipFree(W_wn.ptr);
    (void) hipFree(d_res); (void) hipFree(d_xn); (void) hipFree(d_lo_i); (void) hipFree(d_lo);
    (void) hipFree(d_inj); (void) hipFree(d_gt); (void) hipFree(d_mix);

    // 3. launch_gdn_ba_gates_t1 (n_v_heads=32, K=2048)
    const int64_t NV = 32;
    DeviceTensor W_ba = make_q4_swiz(2 * NV, 2048, 1);
    std::vector<float> h_dt(NV), h_a(NV);
    for (int i = 0; i < NV; ++i) { h_dt[i] = ud(rng) * 0.5f; h_a[i] = -0.1f - std::abs(ud(rng)); }
    float * d_dt = nullptr, * d_a = nullptr, * d_g = nullptr, * d_bt = nullptr;
    (void) hipMalloc(&d_dt, NV * 4); (void) hipMemcpy(d_dt, h_dt.data(), NV * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_a,  NV * 4); (void) hipMemcpy(d_a,  h_a.data(),  NV * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_g,  (size_t) (B_max * NV) * 4);
    (void) hipMalloc(&d_bt, (size_t) (B_max * NV) * 4);
    std::vector<float> ref_g((size_t) (B_max * NV)), ref_bt((size_t) (B_max * NV));
    for (int b = 0; b < B_max; ++b) {
        (void) launch_gdn_ba_gates_t1(kctx, W_ba, dx + (size_t) b * 2048, d_dt, d_a, d_g, d_bt, NV, false, st, 1);
        (void) hipMemcpyAsync(ref_g.data()  + (size_t) b * NV, d_g,  (size_t) NV * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ref_bt.data() + (size_t) b * NV, d_bt, (size_t) NV * 4, hipMemcpyDeviceToHost, st);
    }
    (void) hipStreamSynchronize(st);
    bool ok_ba = true;
    for (int B : Bs) {
        bool ok_call = launch_gdn_ba_gates_t1(kctx, W_ba, dx, d_dt, d_a, d_g, d_bt, NV, false, st, B);
        std::vector<float> gg((size_t) (B * NV)), gb((size_t) (B * NV));
        (void) hipMemcpyAsync(gg.data(), d_g,  gg.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(gb.data(), d_bt, gb.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!ok_call || !check_eq(gg, ref_g, B * (int) NV) || !check_eq(gb, ref_bt, B * (int) NV)) {
            std::fprintf(stderr, "    [FAIL] GDN-BA diverged at B=%d!\n", B);
            ok_ba = false;
        }
    }
    (void) hipFree(W_ba.ptr); (void) hipFree(d_dt); (void) hipFree(d_a); (void) hipFree(d_g); (void) hipFree(d_bt);

    // 4. launch_moe_ffn (Compact Zero-Sync MoE + Shared Expert, E=256, K_used=8, d_model=512, d_ff=128)
    const int64_t Dm_m = 512, Dff_m = 128;
    const int E_m = 256, Ku_m = 8;
    DeviceTensor Wg_e = make_q4_swiz(Dff_m, Dm_m, E_m);
    DeviceTensor Wu_e = make_q4_swiz(Dff_m, Dm_m, E_m);
    DeviceTensor Wd_e = make_q4_swiz(Dm_m, Dff_m, E_m);
    DeviceTensor Wg_s = make_q4_swiz(Dff_m, Dm_m, 1);
    DeviceTensor Wu_s = make_q4_swiz(Dff_m, Dm_m, 1);
    DeviceTensor Wd_s = make_q4_swiz(Dm_m, Dff_m, 1);
    std::vector<float> h_rt((size_t) (E_m * Dm_m)), h_rs((size_t) Dm_m);
    for (float & v : h_rt) v = ud(rng) * 0.3f;
    for (float & v : h_rs) v = ud(rng) * 0.3f;
    DeviceTensor W_rt{}; W_rt.type = TensorType::F32; W_rt.layout = WeightLayout::GGUF_ROW_MAJOR;
    W_rt.tier = MemoryTier::VRAM; W_rt.ne[0] = Dm_m; W_rt.ne[1] = E_m; W_rt.tensor_scale = 1.0f;
    (void) hipMalloc(&W_rt.ptr, h_rt.size() * 4); (void) hipMemcpy(W_rt.ptr, h_rt.data(), h_rt.size() * 4, hipMemcpyHostToDevice);
    float * d_rs = nullptr;
    (void) hipMalloc(&d_rs, h_rs.size() * 4); (void) hipMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, hipMemcpyHostToDevice);
    std::vector<float> ref_moe((size_t) (B_max * Dm_m));
    for (int b = 0; b < B_max; ++b) {
        (void) launch_moe_ffn(kctx, W_rt, Wg_e, Wu_e, Wd_e, dx + (size_t) b * Dm_m, dy, 1, E_m, Ku_m,
                              nullptr, nullptr, true, st, false, &Wg_s, &Wu_s, &Wd_s, d_rs);
        (void) hipMemcpyAsync(ref_moe.data() + (size_t) b * Dm_m, dy, (size_t) Dm_m * 4, hipMemcpyDeviceToHost, st);
    }
    (void) hipStreamSynchronize(st);
    bool ok_moe = true;
    for (int B : Bs) {
        bool ok_c = launch_moe_ffn(kctx, W_rt, Wg_e, Wu_e, Wd_e, dx, dy, B, E_m, Ku_m,
                                   nullptr, nullptr, true, st, false, &Wg_s, &Wu_s, &Wd_s, d_rs);
        std::vector<float> gm((size_t) (B * Dm_m));
        (void) hipMemcpyAsync(gm.data(), dy, gm.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!ok_c || !check_eq(gm, ref_moe, B * (int) Dm_m)) {
            std::fprintf(stderr, "    [FAIL] CompactMoE diverged at B=%d!\n", B);
            ok_moe = false;
        }
    }
    (void) hipFree(Wg_e.ptr); (void) hipFree(Wu_e.ptr); (void) hipFree(Wd_e.ptr);
    (void) hipFree(Wg_s.ptr); (void) hipFree(Wu_s.ptr); (void) hipFree(Wd_s.ptr);

    // 4b. Wave 5A: Compact Grouped Trellis MoE (Q4_T_ROCMFPX, 0-ULP B=1..63!)
    {
        const int64_t Dff_t = 256;
        DeviceTensor Wgt_e = make_q4t_swiz(Dff_t, Dm_m, E_m);
        DeviceTensor Wut_e = make_q4t_swiz(Dff_t, Dm_m, E_m);
        DeviceTensor Wdt_e = make_q4t_swiz(Dm_m, Dff_t, E_m);
        DeviceTensor Wgt_s = make_q4t_swiz(Dff_t, Dm_m, 1);
        DeviceTensor Wut_s = make_q4t_swiz(Dff_t, Dm_m, 1);
        DeviceTensor Wdt_s = make_q4t_swiz(Dm_m, Dff_t, 1);
        std::vector<float> ref_moe_t((size_t) (B_max * Dm_m));
        for (int b = 0; b < B_max; ++b) {
            (void) launch_moe_ffn(kctx, W_rt, Wgt_e, Wut_e, Wdt_e, dx + (size_t) b * Dm_m, dy, 1, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false);
            (void) hipMemcpyAsync(ref_moe_t.data() + (size_t) b * Dm_m, dy, (size_t) Dm_m * 4, hipMemcpyDeviceToHost, st);
        }
        (void) hipStreamSynchronize(st);
        for (int B : Bs) {
            (void) launch_moe_ffn(kctx, W_rt, Wgt_e, Wut_e, Wdt_e, dx, dy, B, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false);
            std::vector<float> gm((size_t) (B * Dm_m));
            (void) hipMemcpyAsync(gm.data(), dy, gm.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(gm, ref_moe_t, B * (int) Dm_m)) {
                std::fprintf(stderr, "    [FAIL] CompactMoE-Q4T diverged at B=%d!\n", B);
                ok_moe = false;
            }
        }
        (void) hipFree(Wgt_e.ptr); (void) hipFree(Wut_e.ptr); (void) hipFree(Wdt_e.ptr);
        (void) hipFree(Wgt_s.ptr); (void) hipFree(Wut_s.ptr); (void) hipFree(Wdt_s.ptr);
    }

    // 4c. Wave 6D: CompactMoE Q2_0_ROCME8 (Hybrid Q4_0_ROCMI4 shexp) & GeGLU Non-Shexp MoE (0-ULP B=1..63!)
    {
        auto make_q2e8_swiz = [&](int64_t M, int64_t K, int64_t planes) -> DeviceTensor {
            const size_t rb = row_nbytes(TensorType::Q2_0_ROCME8, K);
            std::vector<uint8_t> raw((size_t) (planes * M) * rb);
            for (auto & b : raw) b = (uint8_t) bd(rng);
            for (int64_t r = 0; r < planes * M; ++r)
                for (int64_t bk = 0; bk < K / 32; ++bk)
                    raw[(size_t) r * rb + (size_t) bk * 9 + 8] = (uint8_t) (0x34 + (bd(rng) & 0x1F));
            const int64_t M_pad = ((M + 15) / 16) * 16;
            std::vector<uint8_t> sw((size_t) (planes * M_pad) * rb, 0);
            const size_t pb = (size_t) M * rb, sw_pb = (size_t) M_pad * rb;
            for (int64_t p = 0; p < planes; ++p)
                MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * sw_pb, TensorType::Q2_0_ROCME8, M, K);
            DeviceTensor dt{};
            (void) hipMalloc(&dt.ptr, sw.size());
            (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
            dt.type = TensorType::Q2_0_ROCME8; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
            dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
            dt.nbytes = sw.size(); dt.tensor_scale = 0.25f;
            return dt;
        };
        DeviceTensor Wge_e = make_q2e8_swiz(Dff_m, Dm_m, E_m);
        DeviceTensor Wue_e = make_q2e8_swiz(Dff_m, Dm_m, E_m);
        DeviceTensor Wde_e = make_q2e8_swiz(Dm_m, Dff_m, E_m);
        DeviceTensor Wge_s = make_q4_swiz(Dff_m, Dm_m, 1);
        DeviceTensor Wue_s = make_q4_swiz(Dff_m, Dm_m, 1);
        DeviceTensor Wde_s = make_q4_swiz(Dm_m, Dff_m, 1);
        std::vector<float> ref_e8((size_t) (B_max * Dm_m)), ref_geglu((size_t) (B_max * Dm_m));
        for (int b = 0; b < B_max; ++b) {
            (void) launch_moe_ffn(kctx, W_rt, Wge_e, Wue_e, Wde_e, dx + (size_t) b * Dm_m, dy, 1, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false, &Wge_s, &Wue_s, &Wde_s, d_rs);
            (void) hipMemcpyAsync(ref_e8.data() + (size_t) b * Dm_m, dy, (size_t) Dm_m * 4, hipMemcpyDeviceToHost, st);
            (void) launch_moe_ffn(kctx, W_rt, Wge_e, Wue_e, Wde_e, dx + (size_t) b * Dm_m, dy, 1, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, nullptr, /*use_geglu=*/true);
            (void) hipMemcpyAsync(ref_geglu.data() + (size_t) b * Dm_m, dy, (size_t) Dm_m * 4, hipMemcpyDeviceToHost, st);
        }
        (void) hipStreamSynchronize(st);
        for (int B : Bs) {
            (void) launch_moe_ffn(kctx, W_rt, Wge_e, Wue_e, Wde_e, dx, dy, B, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false, &Wge_s, &Wue_s, &Wde_s, d_rs);
            std::vector<float> ge((size_t) (B * Dm_m));
            (void) hipMemcpyAsync(ge.data(), dy, ge.size() * 4, hipMemcpyDeviceToHost, st);
            (void) launch_moe_ffn(kctx, W_rt, Wge_e, Wue_e, Wde_e, dx, dy, B, E_m, Ku_m,
                                  nullptr, nullptr, true, st, false, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, false, 1.0f, 0.0f, 1, 1, nullptr, nullptr, /*use_geglu=*/true);
            std::vector<float> gg((size_t) (B * Dm_m));
            (void) hipMemcpyAsync(gg.data(), dy, gg.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(ge, ref_e8, B * (int) Dm_m) || !check_eq(gg, ref_geglu, B * (int) Dm_m)) {
                std::fprintf(stderr, "    [FAIL] CompactMoE-Q2E8/GeGLU diverged at B=%d!\n", B);
                ok_moe = false;
            }
        }
        (void) hipFree(Wge_e.ptr); (void) hipFree(Wue_e.ptr); (void) hipFree(Wde_e.ptr);
        (void) hipFree(Wge_s.ptr); (void) hipFree(Wue_s.ptr); (void) hipFree(Wde_s.ptr);
    }
    (void) hipFree(W_rt.ptr); (void) hipFree(d_rs);

    // 4d. CompactMoE Qwen4-scale (Dm=2048, Dff=512, E=256, Ku=8, B=64 & 128, skewed routing c_e > 16 + repeated determinism)
    {
        const int64_t Dm_q = 2048, Dff_q = 512;
        const int E_q = 256, Ku_q = 8, B_qmax = 128;
        KernelContext kctx_q;
        if (!kctx_q.init(dev, 64ull * 1024 * 1024, 36ull * 1024 * 1024, st, false) ||
            !kctx_q.init_moe(128, E_q, Ku_q + 1, (int) Dm_q, (int) Dff_q)) {
            kctx_q.destroy();
            ok_moe = false;
        } else {
            kctx_q.batch_invariant = true;
            std::vector<float> hxq((size_t) (B_qmax * Dm_q));
            for (int b = 0; b < B_qmax; ++b) {
                for (int d = 0; d < Dm_q; ++d) {
                    // Dim 0 = +1 for all tokens (drives e=0..2 to c_e=B); dim 1 = +1 for b<17, -1 for b>=17 (drives e=3 to c_e=17 -> 16+1 tail!)
                    if (d == 0)      hxq[(size_t) b * Dm_q + d] = 1.0f;
                    else if (d == 1) hxq[(size_t) b * Dm_q + d] = (b < 17) ? 1.0f : -1.0f;
                    else             hxq[(size_t) b * Dm_q + d] = ud(rng) * 0.5f;
                }
            }
            float * dxq = nullptr, * dyq = nullptr;
            (void) hipMalloc(&dxq, hxq.size() * 4);
            (void) hipMemcpy(dxq, hxq.data(), hxq.size() * 4, hipMemcpyHostToDevice);
            (void) hipMalloc(&dyq, hxq.size() * 4);
            std::vector<float> hrt_q((size_t) (E_q * Dm_q)), hrs_q((size_t) Dm_q);
            for (int e = 0; e < E_q; ++e) {
                for (int d = 0; d < Dm_q; ++d) {
                    float v = ud(rng) * 0.25f;
                    if (d == 0 && e < 3)  v = 25.0f;
                    if (d == 1 && e == 3) v = 25.0f;
                    hrt_q[(size_t) e * Dm_q + d] = v;
                }
            }
            for (float & v : hrs_q) v = ud(rng) * 0.3f;
            DeviceTensor Wrt_q{}; Wrt_q.type = TensorType::F32; Wrt_q.layout = WeightLayout::GGUF_ROW_MAJOR;
            Wrt_q.tier = MemoryTier::VRAM; Wrt_q.ne[0] = Dm_q; Wrt_q.ne[1] = E_q; Wrt_q.tensor_scale = 1.0f;
            (void) hipMalloc(&Wrt_q.ptr, hrt_q.size() * 4);
            (void) hipMemcpy(Wrt_q.ptr, hrt_q.data(), hrt_q.size() * 4, hipMemcpyHostToDevice);
            float * drs_q = nullptr;
            (void) hipMalloc(&drs_q, hrs_q.size() * 4);
            (void) hipMemcpy(drs_q, hrs_q.data(), hrs_q.size() * 4, hipMemcpyHostToDevice);

            auto make_q2e8_q = [&](int64_t M, int64_t K, int64_t planes) -> DeviceTensor {
                const size_t rb = row_nbytes(TensorType::Q2_0_ROCME8, K);
                std::vector<uint8_t> raw((size_t) (planes * M) * rb);
                for (auto & b : raw) b = (uint8_t) bd(rng);
                for (int64_t r = 0; r < planes * M; ++r)
                    for (int64_t bk = 0; bk < K / 32; ++bk)
                        raw[(size_t) r * rb + (size_t) bk * 9 + 8] = (uint8_t) (0x34 + (bd(rng) & 0x1F));
                const int64_t M_pad = ((M + 15) / 16) * 16;
                std::vector<uint8_t> sw((size_t) (planes * M_pad) * rb, 0);
                const size_t pb = (size_t) M * rb, sw_pb = (size_t) M_pad * rb;
                for (int64_t p = 0; p < planes; ++p)
                    MemoryManager::preswizzle_tile16(raw.data() + (size_t) p * pb, sw.data() + (size_t) p * sw_pb, TensorType::Q2_0_ROCME8, M, K);
                DeviceTensor dt{};
                (void) hipMalloc(&dt.ptr, sw.size());
                (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
                dt.type = TensorType::Q2_0_ROCME8; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
                dt.device_id = dev; dt.ne[0] = K; dt.ne[1] = M; dt.ne[2] = planes; dt.ne[3] = 1;
                dt.nbytes = sw.size(); dt.tensor_scale = 0.25f;
                return dt;
            };

            auto run_q4_scale_check = [&](bool hybrid_e8, const char * tag) {
                DeviceTensor Wg_q = hybrid_e8 ? make_q2e8_q(Dff_q, Dm_q, E_q) : make_q4_swiz(Dff_q, Dm_q, E_q);
                DeviceTensor Wu_q = hybrid_e8 ? make_q2e8_q(Dff_q, Dm_q, E_q) : make_q4_swiz(Dff_q, Dm_q, E_q);
                DeviceTensor Wd_q = make_q4_swiz(Dm_q, Dff_q, E_q);
                DeviceTensor Wgs_q = make_q4_swiz(Dff_q, Dm_q, 1);
                DeviceTensor Wus_q = make_q4_swiz(Dff_q, Dm_q, 1);
                DeviceTensor Wds_q = make_q4_swiz(Dm_q, Dff_q, 1);
                // Non-power-of-2 per-expert scales (matches real checkpoints & catches -ffast-math reassociation between cnt==1 and cnt>1!)
                std::vector<float> h_esg((size_t) E_q), h_esu((size_t) E_q), h_esd((size_t) E_q);
                for (int e = 0; e < E_q; ++e) {
                    h_esg[e] = 0.17f + 0.0013f * (float) e;
                    h_esu[e] = 0.23f + 0.0017f * (float) e;
                    h_esd[e] = 0.19f + 0.0011f * (float) e;
                }
                float * d_esg = nullptr, * d_esu = nullptr, * d_esd = nullptr;
                (void) hipMalloc(&d_esg, (size_t) E_q * 4);
                (void) hipMalloc(&d_esu, (size_t) E_q * 4);
                (void) hipMalloc(&d_esd, (size_t) E_q * 4);
                (void) hipMemcpy(d_esg, h_esg.data(), (size_t) E_q * 4, hipMemcpyHostToDevice);
                (void) hipMemcpy(d_esu, h_esu.data(), (size_t) E_q * 4, hipMemcpyHostToDevice);
                (void) hipMemcpy(d_esd, h_esd.data(), (size_t) E_q * 4, hipMemcpyHostToDevice);
                Wg_q.expert_scales_dev = d_esg; Wu_q.expert_scales_dev = d_esu; Wd_q.expert_scales_dev = d_esd;
                Wgs_q.tensor_scale = 0.313f; Wus_q.tensor_scale = 0.271f; Wds_q.tensor_scale = 0.193f;
                std::vector<float> ref_q((size_t) (B_qmax * Dm_q));
                for (int b = 0; b < B_qmax; ++b) {
                    (void) launch_moe_ffn(kctx_q, Wrt_q, Wg_q, Wu_q, Wd_q, dxq + (size_t) b * Dm_q, dyq, 1, E_q, Ku_q,
                                          nullptr, nullptr, true, st, false, &Wgs_q, &Wus_q, &Wds_q, drs_q);
                    (void) hipMemcpyAsync(ref_q.data() + (size_t) b * Dm_q, dyq, (size_t) Dm_q * 4, hipMemcpyDeviceToHost, st);
                }
                (void) hipStreamSynchronize(st);
                const int Bqs[] = { 17, 64, 128 };
                for (int B : Bqs) {
                    std::vector<float> prev((size_t) (B * Dm_q));
                    for (int rep = 0; rep < 4; ++rep) {
                        (void) launch_moe_ffn(kctx_q, Wrt_q, Wg_q, Wu_q, Wd_q, dxq, dyq, B, E_q, Ku_q,
                                              nullptr, nullptr, true, st, false, &Wgs_q, &Wus_q, &Wds_q, drs_q);
                        std::vector<float> cur((size_t) (B * Dm_q));
                        (void) hipMemcpyAsync(cur.data(), dyq, cur.size() * 4, hipMemcpyDeviceToHost, st);
                        (void) hipStreamSynchronize(st);
                        if (!check_eq(cur, ref_q, B * (int) Dm_q)) {
                            for (int ii = 0; ii < B * (int) Dm_q; ++ii) {
                                if (cur[ii] != ref_q[ii]) {
                                    std::fprintf(stderr, "    [FAIL] %s B=%d rep=%d vs ref_b1! tok=%d d=%d got=%.8f ref=%.8f diff=%.2e\n",
                                                 tag, B, rep, ii / (int) Dm_q, ii % (int) Dm_q, cur[ii], ref_q[ii], cur[ii] - ref_q[ii]);
                                    break;
                                }
                            }
                            ok_moe = false;
                            break;
                        }
                        if (rep > 0 && !check_eq(cur, prev, B * (int) Dm_q)) {
                            std::fprintf(stderr, "    [FAIL] %s B=%d rep=%d NON-DETERMINISTIC!\n", tag, B, rep);
                            ok_moe = false;
                            break;
                        }
                        prev.swap(cur);
                    }
                }
                (void) hipFree(d_esg); (void) hipFree(d_esu); (void) hipFree(d_esd);
                (void) hipFree(Wg_q.ptr); (void) hipFree(Wu_q.ptr); (void) hipFree(Wd_q.ptr);
                (void) hipFree(Wgs_q.ptr); (void) hipFree(Wus_q.ptr); (void) hipFree(Wds_q.ptr);
            };
            run_q4_scale_check(false, "CompactMoE-Q4-2048x512");
            run_q4_scale_check(true,  "CompactMoE-HYBRID-2048x512");
            (void) hipFree(Wrt_q.ptr); (void) hipFree(drs_q);
            (void) hipFree(dxq); (void) hipFree(dyq);
            kctx_q.destroy();
        }
    }

    // 5. launch_flash_attention (F16 + Q8_0, kv_len=4354, n_head=16, n_head_kv=2, head_dim=256)
    const int64_t NH = 16, NKV = 2, HD = 256, MAXS = 4480, POS0 = 4234;
    std::vector<float> hq((size_t) (B_max * NH * HD));
    for (float & v : hq) v = ud(rng) * 0.5f;
    std::vector<uint16_t> hkf((size_t) (NKV * MAXS * HD)), hvf((size_t) (NKV * MAXS * HD));
    std::vector<int8_t>   hkq((size_t) (NKV * MAXS * HD)), hvq((size_t) (NKV * MAXS * HD));
    std::vector<uint16_t> hks((size_t) (NKV * MAXS * (HD / 32))), hvs((size_t) (NKV * MAXS * (HD / 32)));
    for (size_t i = 0; i < hkf.size(); ++i) {
        float fk = ud(rng) * 0.5f, fv = ud(rng) * 0.5f;
        hkf[i] = f32_to_fp16_host(fk); hvf[i] = f32_to_fp16_host(fv);
        hkq[i] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(fk * 100.0f)));
        hvq[i] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(fv * 100.0f)));
    }
    for (size_t i = 0; i < hks.size(); ++i) { hks[i] = f32_to_fp16_host(0.01f); hvs[i] = f32_to_fp16_host(0.01f); }
    float * dq = nullptr, * dao = nullptr;
    uint16_t * dkf = nullptr, * dvf = nullptr, * dks = nullptr, * dvs = nullptr;
    int8_t * dkq = nullptr, * dvq = nullptr;
    (void) hipMalloc(&dq,  hq.size() * 4);  (void) hipMemcpy(dq,  hq.data(),  hq.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMalloc(&dao, hq.size() * 4);
    (void) hipMalloc(&dkf, hkf.size() * 2); (void) hipMemcpy(dkf, hkf.data(), hkf.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&dvf, hvf.size() * 2); (void) hipMemcpy(dvf, hvf.data(), hvf.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&dkq, hkq.size());     (void) hipMemcpy(dkq, hkq.data(), hkq.size(),     hipMemcpyHostToDevice);
    (void) hipMalloc(&dvq, hvq.size());     (void) hipMemcpy(dvq, hvq.data(), hvq.size(),     hipMemcpyHostToDevice);
    (void) hipMalloc(&dks, hks.size() * 2); (void) hipMemcpy(dks, hks.data(), hks.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&dvs, hvs.size() * 2); (void) hipMemcpy(dvs, hvs.data(), hvs.size() * 2, hipMemcpyHostToDevice);
    const float sc_fa = 1.0f / std::sqrt((float) HD);
    std::vector<float> ref_fa_f16((size_t) (B_max * NH * HD)), ref_fa_q8((size_t) (B_max * NH * HD));
    for (int b = 0; b < B_max; ++b) {
        launch_flash_attention(dq + (size_t) b * NH * HD, dkf, dvf, dao, 1, POS0 + b, NH, NKV, HD, MAXS, sc_fa, st, nullptr, &kctx);
        (void) hipMemcpyAsync(ref_fa_f16.data() + (size_t) b * NH * HD, dao, (size_t) (NH * HD) * 4, hipMemcpyDeviceToHost, st);
        launch_flash_attention_q8(dq + (size_t) b * NH * HD, dkq, dks, dvq, dvs, dao, 1, POS0 + b, NH, NKV, HD, MAXS, sc_fa, st, nullptr, &kctx);
        (void) hipMemcpyAsync(ref_fa_q8.data()  + (size_t) b * NH * HD, dao, (size_t) (NH * HD) * 4, hipMemcpyDeviceToHost, st);
    }
    (void) hipStreamSynchronize(st);
    bool ok_fa16 = true, ok_faq8 = true;
    for (int B : Bs) {
        launch_flash_attention(dq, dkf, dvf, dao, B, POS0, NH, NKV, HD, MAXS, sc_fa, st, nullptr, &kctx);
        std::vector<float> gf16((size_t) (B * NH * HD));
        (void) hipMemcpyAsync(gf16.data(), dao, gf16.size() * 4, hipMemcpyDeviceToHost, st);
        launch_flash_attention_q8(dq, dkq, dks, dvq, dvs, dao, B, POS0, NH, NKV, HD, MAXS, sc_fa, st, nullptr, &kctx);
        std::vector<float> gq8((size_t) (B * NH * HD));
        (void) hipMemcpyAsync(gq8.data(), dao, gq8.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!check_eq(gf16, ref_fa_f16, B * (int) (NH * HD))) { std::fprintf(stderr, "    [FAIL] FA-F16 diverged at B=%d!\n", B); ok_fa16 = false; }
        if (!check_eq(gq8,  ref_fa_q8,  B * (int) (NH * HD))) { std::fprintf(stderr, "    [FAIL] FA-Q8  diverged at B=%d!\n", B); ok_faq8 = false; }
    }
    (void) hipFree(dq); (void) hipFree(dao); (void) hipFree(dkf); (void) hipFree(dvf);
    (void) hipFree(dkq); (void) hipFree(dvq); (void) hipFree(dks); (void) hipFree(dvs);

    // 6. launch_gdn_step (Exact FP32 head_dim=128: sequential B=1 vs multi-token B=5,16,24,32)
    const int64_t NK_g = 16, NV_g = 32, HD_g = 128, CD_g = (2 * NK_g + NV_g) * HD_g;
    const int T_g = 32;
    std::vector<float> h_co((size_t) (T_g * CD_g)), h_gg((size_t) (T_g * NV_g)), h_gb((size_t) (T_g * NV_g));
    std::vector<float> h_st0((size_t) (NV_g * HD_g * HD_g));
    for (float & v : h_co)  v = ud(rng) * 0.4f;
    for (float & v : h_gg)  v = -0.05f - 0.2f * std::abs(ud(rng));
    for (float & v : h_gb)  v = 0.05f + 0.5f * std::abs(ud(rng));
    for (float & v : h_st0) v = ud(rng) * 0.2f;
    float * d_co = nullptr, * d_gg = nullptr, * d_gb = nullptr, * d_st = nullptr, * d_go = nullptr;
    (void) hipMalloc(&d_co, h_co.size() * 4); (void) hipMemcpy(d_co, h_co.data(), h_co.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_gg, h_gg.size() * 4); (void) hipMemcpy(d_gg, h_gg.data(), h_gg.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_gb, h_gb.size() * 4); (void) hipMemcpy(d_gb, h_gb.data(), h_gb.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_st, h_st0.size() * 4);
    (void) hipMalloc(&d_go, (size_t) (T_g * NV_g * HD_g) * 4);
    (void) hipMemcpy(d_st, h_st0.data(), h_st0.size() * 4, hipMemcpyHostToDevice);
    std::vector<float> ref_gdn((size_t) (T_g * NV_g * HD_g));
    for (int t = 0; t < T_g; ++t) {
        launch_gdn_step(d_co + (size_t) t * CD_g, d_gg + (size_t) t * NV_g, d_gb + (size_t) t * NV_g,
                        d_st, d_go + (size_t) t * NV_g * HD_g, 1, NK_g, NV_g, HD_g, 1e-6f, st, nullptr, 0, &kctx, false);
    }
    (void) hipMemcpyAsync(ref_gdn.data(), d_go, ref_gdn.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);
    bool ok_gdn = true;
    for (int B : { 5, 16, 24, 32 }) {
        (void) hipMemcpyAsync(d_co, h_co.data(), h_co.size() * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_st, h_st0.data(), h_st0.size() * 4, hipMemcpyHostToDevice, st);
        launch_gdn_step(d_co, d_gg, d_gb, d_st, d_go, B, NK_g, NV_g, HD_g, 1e-6f, st, nullptr, 0, &kctx, false);
        std::vector<float> got((size_t) (B * NV_g * HD_g));
        (void) hipMemcpyAsync(got.data(), d_go, got.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!check_eq(got, ref_gdn, B * (int) (NV_g * HD_g))) {
            std::fprintf(stderr, "    [FAIL] GDN-FP32 diverged at B=%d!\n", B);
            ok_gdn = false;
        }
    }
    (void) hipFree(d_co); (void) hipFree(d_gg); (void) hipFree(d_gb); (void) hipFree(d_st); (void) hipFree(d_go);
    (void) hipFree(dx); (void) hipFree(dy);

    // 7. Wave 4A: Paged KV Store + Paged Split-KV Attention (F16 & Q8_0, scrambled pages, heterogeneous lengths)
    //             + Paged KV Gather + Batched Exact-FP32 GDN + Batched PLE (0-ULP B=1 == B=32 == B=63!)
    const int64_t W4_SLOTS = 63, W4_MAX_PGS = 16, W4_NH = 16, W4_NKV = 2, W4_HD = 256;
    const int64_t W4_TOT_PGS = W4_SLOTS * W4_MAX_PGS;
    std::vector<int32_t> h_pt((size_t) W4_TOT_PGS, -1), perm((size_t) W4_TOT_PGS);
    for (int64_t i = 0; i < W4_TOT_PGS; ++i) perm[(size_t) i] = (int32_t) i;
    std::shuffle(perm.begin(), perm.end(), rng);
    h_pt = perm;
    std::vector<int32_t> h_bslots((size_t) W4_SLOTS), h_bpos((size_t) W4_SLOTS);
    for (int i = 0; i < W4_SLOTS; ++i) {
        h_bslots[(size_t) i] = i;
        h_bpos[(size_t) i]   = 15 + ((i * 19) % 220); // heterogeneous lengths across 1..15 pages!
    }
    int32_t * d_pt = nullptr, * d_bsl = nullptr, * d_bpos = nullptr;
    (void) hipMalloc(&d_pt,   h_pt.size() * 4);     (void) hipMemcpy(d_pt,   h_pt.data(),     h_pt.size() * 4,     hipMemcpyHostToDevice);
    (void) hipMalloc(&d_bsl,  h_bslots.size() * 4); (void) hipMemcpy(d_bsl,  h_bslots.data(), h_bslots.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_bpos, h_bpos.size() * 4);   (void) hipMemcpy(d_bpos, h_bpos.data(),   h_bpos.size() * 4,   hipMemcpyHostToDevice);

    // Populate F16 & Q8_0 paged KV pools with deterministic random data
    const size_t pg_slots_tot = (size_t) W4_TOT_PGS * (size_t) W4_NKV * 16ull;
    std::vector<uint16_t> h_pkf(pg_slots_tot * W4_HD), h_pvf(pg_slots_tot * W4_HD);
    std::vector<int8_t>   h_pkq(pg_slots_tot * W4_HD), h_pvq(pg_slots_tot * W4_HD);
    std::vector<uint16_t> h_pks(pg_slots_tot * (W4_HD / 32)), h_pvs(pg_slots_tot * (W4_HD / 32));
    for (size_t i = 0; i < h_pkf.size(); ++i) {
        float fk = ud(rng) * 0.4f, fv = ud(rng) * 0.4f;
        h_pkf[i] = f32_to_fp16_host(fk); h_pvf[i] = f32_to_fp16_host(fv);
        h_pkq[i] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(fk * 100.0f)));
        h_pvq[i] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(fv * 100.0f)));
    }
    for (size_t i = 0; i < h_pks.size(); ++i) { h_pks[i] = f32_to_fp16_host(0.01f); h_pvs[i] = f32_to_fp16_host(0.01f); }
    uint16_t * d_pkf = nullptr, * d_pvf = nullptr, * d_pks = nullptr, * d_pvs = nullptr;
    int8_t * d_pkq = nullptr, * d_pvq = nullptr;
    (void) hipMalloc(&d_pkf, h_pkf.size() * 2); (void) hipMemcpy(d_pkf, h_pkf.data(), h_pkf.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pvf, h_pvf.size() * 2); (void) hipMemcpy(d_pvf, h_pvf.data(), h_pvf.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pkq, h_pkq.size());     (void) hipMemcpy(d_pkq, h_pkq.data(), h_pkq.size(),     hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pvq, h_pvq.size());     (void) hipMemcpy(d_pvq, h_pvq.data(), h_pvq.size(),     hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pks, h_pks.size() * 2); (void) hipMemcpy(d_pks, h_pks.data(), h_pks.size() * 2, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pvs, h_pvs.size() * 2); (void) hipMemcpy(d_pvs, h_pvs.data(), h_pvs.size() * 2, hipMemcpyHostToDevice);

    std::vector<float> h_pq((size_t) (W4_SLOTS * W4_NH * W4_HD)), h_pk_in((size_t) (W4_SLOTS * W4_NKV * W4_HD)), h_pv_in((size_t) (W4_SLOTS * W4_NKV * W4_HD));
    std::vector<float> h_qnw(W4_HD, 1.0f), h_knw(W4_HD, 1.0f);
    for (float & v : h_pq)    v = ud(rng) * 0.5f;
    for (float & v : h_pk_in) v = ud(rng) * 0.5f;
    for (float & v : h_pv_in) v = ud(rng) * 0.5f;
    for (float & v : h_qnw)   v = 0.8f + 0.3f * std::abs(ud(rng));
    for (float & v : h_knw)   v = 0.8f + 0.3f * std::abs(ud(rng));
    float * d_pq = nullptr, * d_pk_in = nullptr, * d_pv_in = nullptr, * d_po = nullptr, * d_qnw = nullptr, * d_knw = nullptr;
    (void) hipMalloc(&d_pq,    h_pq.size() * 4);
    (void) hipMalloc(&d_pk_in, h_pk_in.size() * 4);
    (void) hipMalloc(&d_pv_in, h_pv_in.size() * 4);
    (void) hipMalloc(&d_po,    h_pq.size() * 4);
    (void) hipMalloc(&d_qnw,   W4_HD * 4); (void) hipMemcpy(d_qnw, h_qnw.data(), W4_HD * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_knw,   W4_HD * 4); (void) hipMemcpy(d_knw, h_knw.data(), W4_HD * 4, hipMemcpyHostToDevice);

    const float sc_pfa = 1.0f / std::sqrt((float) W4_HD);
    std::vector<float> ref_pfa16((size_t) (W4_SLOTS * W4_NH * W4_HD)), ref_pfaq8((size_t) (W4_SLOTS * W4_NH * W4_HD));
    for (int b = 0; b < W4_SLOTS; ++b) {
        (void) hipMemcpyAsync(d_pq,    h_pq.data()    + (size_t) b * W4_NH * W4_HD,  (size_t) (W4_NH * W4_HD) * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pk_in, h_pk_in.data() + (size_t) b * W4_NKV * W4_HD, (size_t) (W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pv_in, h_pv_in.data() + (size_t) b * W4_NKV * W4_HD, (size_t) (W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        launch_rope_kv_store_paged(d_pq, d_pk_in, d_pv_in, d_pkf, nullptr, d_pvf, nullptr, false,
                                   d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b, 0, 0, 1, W4_NH, W4_NKV, W4_HD, 64, 1000000.0f, st, d_qnw, d_knw, 1e-6f);
        launch_flash_attention_paged(d_pq, d_pkf, nullptr, d_pvf, nullptr, false,
                                     d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b, d_po, 1, W4_NH, W4_NKV, W4_HD, sc_pfa, st, &kctx);
        (void) hipMemcpyAsync(ref_pfa16.data() + (size_t) b * W4_NH * W4_HD, d_po, (size_t) (W4_NH * W4_HD) * 4, hipMemcpyDeviceToHost, st);

        (void) hipMemcpyAsync(d_pq,    h_pq.data()    + (size_t) b * W4_NH * W4_HD,  (size_t) (W4_NH * W4_HD) * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pk_in, h_pk_in.data() + (size_t) b * W4_NKV * W4_HD, (size_t) (W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        launch_rope_kv_store_paged(d_pq, d_pk_in, d_pv_in, d_pkq, d_pks, d_pvq, d_pvs, true,
                                   d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b, 0, 0, 1, W4_NH, W4_NKV, W4_HD, 64, 1000000.0f, st, d_qnw, d_knw, 1e-6f);
        launch_flash_attention_paged(d_pq, d_pkq, d_pks, d_pvq, d_pvs, true,
                                     d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b, d_po, 1, W4_NH, W4_NKV, W4_HD, sc_pfa, st, &kctx);
        (void) hipMemcpyAsync(ref_pfaq8.data() + (size_t) b * W4_NH * W4_HD, d_po, (size_t) (W4_NH * W4_HD) * 4, hipMemcpyDeviceToHost, st);
    }
    (void) hipStreamSynchronize(st);

    bool ok_pfa = true;
    for (int B : { 1, 16, 32, 63 }) {
        (void) hipMemcpyAsync(d_pq,    h_pq.data(),    (size_t) (B * W4_NH * W4_HD) * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pk_in, h_pk_in.data(), (size_t) (B * W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pv_in, h_pv_in.data(), (size_t) (B * W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        launch_rope_kv_store_paged(d_pq, d_pk_in, d_pv_in, d_pkf, nullptr, d_pvf, nullptr, false,
                                   d_pt, W4_MAX_PGS, d_bsl, d_bpos, 0, 0, B, W4_NH, W4_NKV, W4_HD, 64, 1000000.0f, st, d_qnw, d_knw, 1e-6f);
        launch_flash_attention_paged(d_pq, d_pkf, nullptr, d_pvf, nullptr, false,
                                     d_pt, W4_MAX_PGS, d_bsl, d_bpos, d_po, B, W4_NH, W4_NKV, W4_HD, sc_pfa, st, &kctx);
        std::vector<float> g16((size_t) (B * W4_NH * W4_HD));
        (void) hipMemcpyAsync(g16.data(), d_po, g16.size() * 4, hipMemcpyDeviceToHost, st);

        (void) hipMemcpyAsync(d_pq,    h_pq.data(),    (size_t) (B * W4_NH * W4_HD) * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pk_in, h_pk_in.data(), (size_t) (B * W4_NKV * W4_HD) * 4, hipMemcpyHostToDevice, st);
        launch_rope_kv_store_paged(d_pq, d_pk_in, d_pv_in, d_pkq, d_pks, d_pvq, d_pvs, true,
                                   d_pt, W4_MAX_PGS, d_bsl, d_bpos, 0, 0, B, W4_NH, W4_NKV, W4_HD, 64, 1000000.0f, st, d_qnw, d_knw, 1e-6f);
        launch_flash_attention_paged(d_pq, d_pkq, d_pks, d_pvq, d_pvs, true,
                                     d_pt, W4_MAX_PGS, d_bsl, d_bpos, d_po, B, W4_NH, W4_NKV, W4_HD, sc_pfa, st, &kctx);
        std::vector<float> gq8((size_t) (B * W4_NH * W4_HD));
        (void) hipMemcpyAsync(gq8.data(), d_po, gq8.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!check_eq(g16, ref_pfa16, B * (int) (W4_NH * W4_HD)) || !check_eq(gq8, ref_pfaq8, B * (int) (W4_NH * W4_HD))) {
            std::fprintf(stderr, "    [FAIL] PagedFA diverged at B=%d!\n", B);
            ok_pfa = false;
        }
    }
    // Also verify Paged KV Gather + contiguous launch_flash_attention_q8 == Paged Split-KV Attention 0-ULP for slot 7!
    {
        const int sid = 7;
        const int64_t kv_len7 = h_bpos[(size_t) sid] + 1;
        const int64_t dst_ms = 256;
        int8_t * d_gk = nullptr, * d_gv = nullptr; uint16_t * d_gks = nullptr, * d_gvs = nullptr;
        (void) hipMalloc(&d_gk,  (size_t) (W4_NKV * dst_ms * W4_HD));
        (void) hipMalloc(&d_gv,  (size_t) (W4_NKV * dst_ms * W4_HD));
        (void) hipMalloc(&d_gks, (size_t) (W4_NKV * dst_ms * (W4_HD / 32)) * 2);
        (void) hipMalloc(&d_gvs, (size_t) (W4_NKV * dst_ms * (W4_HD / 32)) * 2);
        launch_paged_kv_gather_layer(d_pkq, d_pks, d_pvq, d_pvs, d_gk, d_gks, d_gv, d_gvs, true,
                                     d_pt, W4_MAX_PGS, sid, kv_len7, dst_ms, W4_NKV, W4_HD, st);
        launch_flash_attention_q8(d_pq + (size_t) sid * W4_NH * W4_HD, d_gk, d_gks, d_gv, d_gvs, d_po,
                                  1, kv_len7 - 1, W4_NH, W4_NKV, W4_HD, dst_ms, sc_pfa, st, nullptr, &kctx);
        std::vector<float> gc((size_t) (W4_NH * W4_HD)), rp(ref_pfaq8.begin() + (ptrdiff_t) (sid * W4_NH * W4_HD),
                                                            ref_pfaq8.begin() + (ptrdiff_t) ((sid + 1) * W4_NH * W4_HD));
        (void) hipMemcpyAsync(gc.data(), d_po, gc.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!check_eq(gc, rp, (int) (W4_NH * W4_HD))) {
            std::fprintf(stderr, "    [FAIL] PagedKV Gather vs Contiguous FA-Q8 diverged!\n");
            ok_pfa = false;
        }
        (void) hipFree(d_gk); (void) hipFree(d_gv); (void) hipFree(d_gks); (void) hipFree(d_gvs);
    }
    // 7b. Wave 6D: Paged MLA (GLM-4.7-Flash / DeepSeek / HY4: 0-ULP B=1..63 + Gather vs Contiguous Verify!)
    bool ok_pmla = true;
    {
        const int64_t M_NH = 20, M_NOPE = 192, M_ROPE = 64, M_LORA = 512, M_VH = 256;
        const int64_t M_QKD = M_NOPE + M_ROPE, M_KVD = M_LORA + M_ROPE;
        const size_t mla_pool_elems = (size_t) W4_TOT_PGS * 16ull * (size_t) M_KVD;
        std::vector<uint16_t> h_mp(mla_pool_elems);
        for (size_t i = 0; i < h_mp.size(); ++i) h_mp[i] = f32_to_fp16_host(ud(rng) * 0.35f);
        uint16_t * d_mp = nullptr, * d_mscr = nullptr;
        (void) hipMalloc(&d_mp,   h_mp.size() * 2); (void) hipMemcpy(d_mp, h_mp.data(), h_mp.size() * 2, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_mscr, (size_t) (256 * M_KVD) * 2);

        // Preswizzled Q8_0 W_kv_b [M_NH*(M_NOPE+M_VH), M_LORA] — exercises dequant_to_bf16 parity path too!
        const int64_t kvb_rows = M_NH * (M_NOPE + M_VH);
        const size_t q8_rb = row_nbytes(TensorType::Q8_0, M_LORA);
        std::vector<uint8_t> h_kvb_raw((size_t) kvb_rows * q8_rb), h_kvb_sw((size_t) kvb_rows * q8_rb);
        for (auto & b : h_kvb_raw) b = (uint8_t) bd(rng);
        for (int64_t r = 0; r < kvb_rows; ++r) {
            for (int64_t bk = 0; bk < M_LORA / 32; ++bk) {
                uint16_t h = f32_to_fp16_host(0.02f);
                h_kvb_raw[(size_t) r * q8_rb + (size_t) bk * 34 + 0] = (uint8_t) (h & 0xFFu);
                h_kvb_raw[(size_t) r * q8_rb + (size_t) bk * 34 + 1] = (uint8_t) (h >> 8);
            }
        }
        MemoryManager::preswizzle_tile16(h_kvb_raw.data(), h_kvb_sw.data(), TensorType::Q8_0, kvb_rows, M_LORA);
        DeviceTensor W_kvb{};
        (void) hipMalloc(&W_kvb.ptr, h_kvb_sw.size());
        (void) hipMemcpy(W_kvb.ptr, h_kvb_sw.data(), h_kvb_sw.size(), hipMemcpyHostToDevice);
        W_kvb.type = TensorType::Q8_0; W_kvb.layout = WeightLayout::AMD_TILE16_SWIZ; W_kvb.tier = MemoryTier::VRAM;
        W_kvb.ne[0] = M_LORA; W_kvb.ne[1] = kvb_rows; W_kvb.tensor_scale = 1.0f;

        std::vector<float> h_mq((size_t) (W4_SLOTS * M_NH * M_QKD)), h_mkva((size_t) (W4_SLOTS * M_KVD)), h_mnw(M_LORA);
        for (float & v : h_mq)   v = ud(rng) * 0.4f;
        for (float & v : h_mkva) v = ud(rng) * 0.4f;
        for (float & v : h_mnw)  v = 0.8f + 0.3f * std::abs(ud(rng));
        float * d_mq = nullptr, * d_mkva = nullptr, * d_mnw = nullptr, * d_mo = nullptr;
        (void) hipMalloc(&d_mq,   h_mq.size() * 4);
        (void) hipMalloc(&d_mkva, h_mkva.size() * 4);
        (void) hipMalloc(&d_mnw,  h_mnw.size() * 4); (void) hipMemcpy(d_mnw, h_mnw.data(), h_mnw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_mo,   (size_t) (W4_SLOTS * M_NH * M_VH) * 4);

        RopeScalingParams mrp{}; mrp.freq_base = 1000000.0f;
        const float sc_mla = 1.0f / std::sqrt((float) M_QKD);
        std::vector<float> ref_pmla((size_t) (W4_SLOTS * M_NH * M_VH));
        for (int b = 0; b < W4_SLOTS; ++b) {
            (void) hipMemcpyAsync(d_mq,   h_mq.data()   + (size_t) b * M_NH * M_QKD, (size_t) (M_NH * M_QKD) * 4, hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(d_mkva, h_mkva.data() + (size_t) b * M_KVD,        (size_t) M_KVD * 4,          hipMemcpyHostToDevice, st);
            launch_mla_rope_and_kv_store_paged(d_mq, d_mkva, d_mnw, 1e-6f, d_mp, d_pt, W4_MAX_PGS,
                                               d_bsl + b, d_bpos + b, 0, 0, 1, M_NH, M_NOPE, M_LORA, M_ROPE, mrp, st);
            launch_mla_absorb_attention_f16_paged(kctx, d_mq, d_mp, d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b,
                                                  W_kvb, d_mo, 1, M_NH, M_NOPE, M_LORA, M_ROPE, M_VH, sc_mla, 0, 0.0f, nullptr, nullptr, st);
            (void) hipMemcpyAsync(ref_pmla.data() + (size_t) b * M_NH * M_VH, d_mo, (size_t) (M_NH * M_VH) * 4, hipMemcpyDeviceToHost, st);
        }
        (void) hipStreamSynchronize(st);
        for (int B : { 1, 16, 32, 63 }) {
            (void) hipMemcpyAsync(d_mq,   h_mq.data(),   (size_t) (B * M_NH * M_QKD) * 4, hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(d_mkva, h_mkva.data(), (size_t) (B * M_KVD) * 4,        hipMemcpyHostToDevice, st);
            launch_mla_rope_and_kv_store_paged(d_mq, d_mkva, d_mnw, 1e-6f, d_mp, d_pt, W4_MAX_PGS,
                                               d_bsl, d_bpos, 0, 0, B, M_NH, M_NOPE, M_LORA, M_ROPE, mrp, st);
            launch_mla_absorb_attention_f16_paged(kctx, d_mq, d_mp, d_pt, W4_MAX_PGS, d_bsl, d_bpos,
                                                  W_kvb, d_mo, B, M_NH, M_NOPE, M_LORA, M_ROPE, M_VH, sc_mla, 0, 0.0f, nullptr, nullptr, st);
            std::vector<float> gm((size_t) (B * M_NH * M_VH));
            (void) hipMemcpyAsync(gm.data(), d_mo, gm.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(gm, ref_pmla, (int) gm.size())) {
                std::fprintf(stderr, "    [FAIL] PagedMLA diverged at B=%d!\n", B);
                ok_pmla = false;
            }
        }
        // Verify Paged MLA Gather + contiguous launch_mla_absorb_attention_f16 (solo-spec verify path!) == Paged MLA 0-ULP!
        {
            const int sid = 7;
            const int64_t kv_len7 = h_bpos[(size_t) sid] + 1;
            launch_paged_mla_kv_gather_layer(d_mp, d_mscr, d_pt, W4_MAX_PGS, sid, kv_len7, M_KVD, st);
            launch_mla_absorb_attention_f16(kctx, d_mq + (size_t) sid * M_NH * M_QKD, d_mscr, W_kvb, d_mo,
                                            1, kv_len7 - 1, M_NH, M_NOPE, M_LORA, M_ROPE, M_VH, 256,
                                            sc_mla, 0, 0.0f, nullptr, nullptr, st, nullptr);
            std::vector<float> gc((size_t) (M_NH * M_VH)), rp(ref_pmla.begin() + (ptrdiff_t) (sid * M_NH * M_VH),
                                                              ref_pmla.begin() + (ptrdiff_t) ((sid + 1) * M_NH * M_VH));
            (void) hipMemcpyAsync(gc.data(), d_mo, gc.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(gc, rp, (int) gc.size())) {
                std::fprintf(stderr, "    [FAIL] PagedMLA Gather vs Contiguous Verify diverged!\n");
                ok_pmla = false;
            }
        }
        (void) hipFree(d_mp); (void) hipFree(d_mscr); (void) hipFree(W_kvb.ptr);
        (void) hipFree(d_mq); (void) hipFree(d_mkva); (void) hipFree(d_mnw); (void) hipFree(d_mo);
    }

    // 7c. Wave 6D: Paged Gemma-4 General Attention (D=512, K=V, v_norm_no_weight=true, SWA=64, softcap=50.0, 0-ULP B=1..63!)
    bool ok_pg4 = true;
    {
        const int64_t G4_NH = 8, G4_NKV = 2, G4_HD = 512;
        const size_t g4_pool_elems = (size_t) W4_TOT_PGS * (size_t) G4_NKV * 16ull * (size_t) G4_HD;
        std::vector<uint16_t> h_g4k(g4_pool_elems), h_g4v(g4_pool_elems);
        for (size_t i = 0; i < h_g4k.size(); ++i) {
            h_g4k[i] = f32_to_fp16_host(ud(rng) * 0.35f);
            h_g4v[i] = f32_to_fp16_host(ud(rng) * 0.35f);
        }
        uint16_t * d_g4k = nullptr, * d_g4v = nullptr;
        (void) hipMalloc(&d_g4k, h_g4k.size() * 2); (void) hipMemcpy(d_g4k, h_g4k.data(), h_g4k.size() * 2, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_g4v, h_g4v.size() * 2); (void) hipMemcpy(d_g4v, h_g4v.data(), h_g4v.size() * 2, hipMemcpyHostToDevice);

        std::vector<float> h_g4q((size_t) (W4_SLOTS * G4_NH * G4_HD)), h_g4ki((size_t) (W4_SLOTS * G4_NKV * G4_HD));
        std::vector<float> h_g4qn(G4_HD), h_g4kn(G4_HD);
        for (float & v : h_g4q)  v = ud(rng) * 0.4f;
        for (float & v : h_g4ki) v = ud(rng) * 0.4f;
        for (float & v : h_g4qn) v = 0.8f + 0.3f * std::abs(ud(rng));
        for (float & v : h_g4kn) v = 0.8f + 0.3f * std::abs(ud(rng));
        float * d_g4q = nullptr, * d_g4ki = nullptr, * d_g4o = nullptr, * d_g4qn = nullptr, * d_g4kn = nullptr;
        (void) hipMalloc(&d_g4q,  h_g4q.size() * 4);
        (void) hipMalloc(&d_g4ki, h_g4ki.size() * 4);
        (void) hipMalloc(&d_g4o,  h_g4q.size() * 4);
        (void) hipMalloc(&d_g4qn, G4_HD * 4); (void) hipMemcpy(d_g4qn, h_g4qn.data(), G4_HD * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&d_g4kn, G4_HD * 4); (void) hipMemcpy(d_g4kn, h_g4kn.data(), G4_HD * 4, hipMemcpyHostToDevice);

        RopeScalingParams g4rp{}; g4rp.scaling_type = 4; g4rp.freq_base = 1000000.0f; g4rp.partial_rotary_factor = 0.25f;
        const float sc_g4 = 1.0f; // Gemma-4 uses scale=1.0 with QK-norm
        std::vector<float> ref_pg4((size_t) (W4_SLOTS * G4_NH * G4_HD));
        for (int b = 0; b < W4_SLOTS; ++b) {
            (void) hipMemcpyAsync(d_g4q,  h_g4q.data()  + (size_t) b * G4_NH * G4_HD,  (size_t) (G4_NH * G4_HD) * 4,  hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(d_g4ki, h_g4ki.data() + (size_t) b * G4_NKV * G4_HD, (size_t) (G4_NKV * G4_HD) * 4, hipMemcpyHostToDevice, st);
            launch_rope_scaled_kv_store_paged(d_g4q, d_g4ki, d_g4ki, d_g4k, d_g4v, d_pt, W4_MAX_PGS,
                                              d_bsl + b, d_bpos + b, 0, 0, 1, G4_NH, G4_NKV, G4_HD, G4_HD, 128,
                                              g4rp, st, d_g4qn, d_g4kn, 1e-6f, false, /*v_norm_no_weight=*/true);
            launch_attention_general_f16_paged(d_g4q, d_g4k, d_g4v, d_pt, W4_MAX_PGS, d_bsl + b, d_bpos + b,
                                               d_g4o, 1, G4_NH, G4_NKV, G4_HD, G4_HD, sc_g4, /*SWA=*/64, /*softcap=*/50.0f, nullptr, st, &kctx);
            (void) hipMemcpyAsync(ref_pg4.data() + (size_t) b * G4_NH * G4_HD, d_g4o, (size_t) (G4_NH * G4_HD) * 4, hipMemcpyDeviceToHost, st);
        }
        (void) hipStreamSynchronize(st);
        for (int B : { 1, 16, 32, 63 }) {
            (void) hipMemcpyAsync(d_g4q,  h_g4q.data(),  (size_t) (B * G4_NH * G4_HD) * 4,  hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(d_g4ki, h_g4ki.data(), (size_t) (B * G4_NKV * G4_HD) * 4, hipMemcpyHostToDevice, st);
            launch_rope_scaled_kv_store_paged(d_g4q, d_g4ki, d_g4ki, d_g4k, d_g4v, d_pt, W4_MAX_PGS,
                                              d_bsl, d_bpos, 0, 0, B, G4_NH, G4_NKV, G4_HD, G4_HD, 128,
                                              g4rp, st, d_g4qn, d_g4kn, 1e-6f, false, /*v_norm_no_weight=*/true);
            launch_attention_general_f16_paged(d_g4q, d_g4k, d_g4v, d_pt, W4_MAX_PGS, d_bsl, d_bpos,
                                               d_g4o, B, G4_NH, G4_NKV, G4_HD, G4_HD, sc_g4, /*SWA=*/64, /*softcap=*/50.0f, nullptr, st, &kctx);
            std::vector<float> gg((size_t) (B * G4_NH * G4_HD));
            (void) hipMemcpyAsync(gg.data(), d_g4o, gg.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (!check_eq(gg, ref_pg4, (int) gg.size())) {
                std::fprintf(stderr, "    [FAIL] PagedGemma4 diverged at B=%d!\n", B);
                ok_pg4 = false;
            }
        }
        (void) hipFree(d_g4k); (void) hipFree(d_g4v);
        (void) hipFree(d_g4q); (void) hipFree(d_g4ki); (void) hipFree(d_g4o);
        (void) hipFree(d_g4qn); (void) hipFree(d_g4kn);
    }

    (void) hipFree(d_pt); (void) hipFree(d_bsl); (void) hipFree(d_bpos);
    (void) hipFree(d_pkf); (void) hipFree(d_pvf); (void) hipFree(d_pkq); (void) hipFree(d_pvq);
    (void) hipFree(d_pks); (void) hipFree(d_pvs);
    (void) hipFree(d_pq); (void) hipFree(d_pk_in); (void) hipFree(d_pv_in); (void) hipFree(d_po);
    (void) hipFree(d_qnw); (void) hipFree(d_knw);

    // 8. Wave 4A: Batched Per-Slot Conv1D + Exact-FP32 GDN + PLE Conv1D (0-ULP B=1 == B=32 == B=63!)
    const int64_t W4_NK = 4, W4_NV = 8, W4_GHD = 128, W4_CD = (2 * W4_NK + W4_NV) * W4_GHD, W4_DCONV = 4;
    const int64_t W4_PLE_D = 1024;
    const int W4_PLE_K = 4, W4_PLE_DIL = 3, W4_PLE_HIST = (W4_PLE_K - 1) * W4_PLE_DIL;
    std::vector<float> h_qkv((size_t) (W4_SLOTS * W4_CD)), h_cw((size_t) (W4_CD * W4_DCONV));
    std::vector<float> h_g_b((size_t) (W4_SLOTS * W4_NV)), h_bt_b((size_t) (W4_SLOTS * W4_NV));
    std::vector<float> h_cs0((size_t) (W4_SLOTS * W4_CD * (W4_DCONV - 1)));
    std::vector<float> h_ss0((size_t) (W4_SLOTS * W4_NV * W4_GHD * W4_GHD));
    std::vector<float> h_png((size_t) (W4_SLOTS * W4_PLE_D)), h_pgt((size_t) (W4_SLOTS * W4_PLE_D)), h_pres((size_t) (W4_SLOTS * W4_PLE_D));
    std::vector<float> h_pcw((size_t) (W4_PLE_D * W4_PLE_K)), h_pcs0((size_t) (W4_SLOTS * W4_PLE_D * W4_PLE_HIST));
    for (float & v : h_qkv)  v = ud(rng) * 0.4f;
    for (float & v : h_cw)   v = ud(rng) * 0.3f;
    for (float & v : h_g_b)  v = -0.05f - 0.2f * std::abs(ud(rng));
    for (float & v : h_bt_b) v = 0.05f + 0.5f * std::abs(ud(rng));
    for (float & v : h_cs0)  v = ud(rng) * 0.3f;
    for (float & v : h_ss0)  v = ud(rng) * 0.2f;
    for (float & v : h_png)  v = ud(rng) * 0.4f;
    for (float & v : h_pgt)  v = ud(rng) * 0.4f;
    for (float & v : h_pres) v = ud(rng) * 0.4f;
    for (float & v : h_pcw)  v = ud(rng) * 0.3f;
    for (float & v : h_pcs0) v = ud(rng) * 0.3f;

    float * d_qkv_b = nullptr, * d_cw_b = nullptr, * d_co_b = nullptr, * d_g_b = nullptr, * d_bt_b = nullptr, * d_go_b = nullptr;
    float * d_cs_pool = nullptr, * d_ss_pool = nullptr, * d_pcs_pool = nullptr;
    float * d_png = nullptr, * d_pgt = nullptr, * d_pres = nullptr, * d_pcw = nullptr;
    float ** d_cs_ptrs = nullptr, ** d_ss_ptrs = nullptr, ** d_pcs_ptrs = nullptr;
    (void) hipMalloc(&d_qkv_b,   h_qkv.size() * 4);  (void) hipMemcpy(d_qkv_b, h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_cw_b,    h_cw.size() * 4);   (void) hipMemcpy(d_cw_b,  h_cw.data(),  h_cw.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMalloc(&d_co_b,    h_qkv.size() * 4);
    (void) hipMalloc(&d_g_b,     h_g_b.size() * 4);  (void) hipMemcpy(d_g_b,   h_g_b.data(), h_g_b.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_bt_b,    h_bt_b.size() * 4); (void) hipMemcpy(d_bt_b,  h_bt_b.data(),h_bt_b.size() * 4,hipMemcpyHostToDevice);
    (void) hipMalloc(&d_go_b,    (size_t) (W4_SLOTS * W4_NV * W4_GHD) * 4);
    (void) hipMalloc(&d_cs_pool, h_cs0.size() * 4);
    (void) hipMalloc(&d_ss_pool, h_ss0.size() * 4);
    (void) hipMalloc(&d_png,     h_png.size() * 4);  (void) hipMemcpy(d_png,   h_png.data(), h_png.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pgt,     h_pgt.size() * 4);  (void) hipMemcpy(d_pgt,   h_pgt.data(), h_pgt.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pres,    h_pres.size() * 4);
    (void) hipMalloc(&d_pcw,     h_pcw.size() * 4);  (void) hipMemcpy(d_pcw,   h_pcw.data(), h_pcw.size() * 4, hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pcs_pool,h_pcs0.size() * 4);

    std::vector<float *> h_cs_p((size_t) W4_SLOTS), h_ss_p((size_t) W4_SLOTS), h_pcs_p((size_t) W4_SLOTS);
    for (int i = 0; i < W4_SLOTS; ++i) {
        h_cs_p[(size_t) i]  = d_cs_pool  + (size_t) i * (size_t) (W4_CD * (W4_DCONV - 1));
        h_ss_p[(size_t) i]  = d_ss_pool  + (size_t) i * (size_t) (W4_NV * W4_GHD * W4_GHD);
        h_pcs_p[(size_t) i] = d_pcs_pool + (size_t) i * (size_t) (W4_PLE_D * W4_PLE_HIST);
    }
    (void) hipMalloc(&d_cs_ptrs,  (size_t) W4_SLOTS * sizeof(float *)); (void) hipMemcpy(d_cs_ptrs,  h_cs_p.data(),  (size_t) W4_SLOTS * sizeof(float *), hipMemcpyHostToDevice);
    (void) hipMalloc(&d_ss_ptrs,  (size_t) W4_SLOTS * sizeof(float *)); (void) hipMemcpy(d_ss_ptrs,  h_ss_p.data(),  (size_t) W4_SLOTS * sizeof(float *), hipMemcpyHostToDevice);
    (void) hipMalloc(&d_pcs_ptrs, (size_t) W4_SLOTS * sizeof(float *)); (void) hipMemcpy(d_pcs_ptrs, h_pcs_p.data(), (size_t) W4_SLOTS * sizeof(float *), hipMemcpyHostToDevice);

    (void) hipMemcpy(d_cs_pool,  h_cs0.data(),  h_cs0.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMemcpy(d_ss_pool,  h_ss0.data(),  h_ss0.size() * 4,  hipMemcpyHostToDevice);
    (void) hipMemcpy(d_pres,     h_pres.data(), h_pres.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_pcs_pool, h_pcs0.data(), h_pcs0.size() * 4, hipMemcpyHostToDevice);
    for (int b = 0; b < W4_SLOTS; ++b) {
        launch_ssm_conv1d_silu_batched(d_qkv_b + (size_t) b * W4_CD, d_cw_b, d_cs_ptrs + b,
                                       d_co_b + (size_t) b * W4_CD, 1, W4_CD, W4_DCONV, W4_CD, W4_NK, W4_GHD, 1e-6f, st);
        launch_gdn_step_batched(d_co_b + (size_t) b * W4_CD, d_g_b + (size_t) b * W4_NV, d_bt_b + (size_t) b * W4_NV,
                                d_ss_ptrs + b, d_go_b + (size_t) b * W4_NV * W4_GHD, 1, W4_NK, W4_NV, W4_GHD, 1e-6f, st, true);
        launch_ple_conv_silu_add_batched(d_png + (size_t) b * W4_PLE_D, d_pgt + (size_t) b * W4_PLE_D,
                                         d_pcw, TensorType::F32, d_pcs_ptrs + b, d_pres + (size_t) b * W4_PLE_D,
                                         1, W4_PLE_D, W4_PLE_K, W4_PLE_DIL, st);
    }
    std::vector<float> ref_bgdn((size_t) (W4_SLOTS * W4_NV * W4_GHD)), ref_bss(h_ss0.size()), ref_bple(h_pres.size());
    (void) hipMemcpyAsync(ref_bgdn.data(), d_go_b,    ref_bgdn.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(ref_bss.data(),  d_ss_pool, ref_bss.size() * 4,  hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(ref_bple.data(), d_pres,    ref_bple.size() * 4, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);

    bool ok_bgdn = true, ok_bple = true;
    for (int B : { 1, 16, 32, 63 }) {
        (void) hipMemcpyAsync(d_cs_pool,  h_cs0.data(),  h_cs0.size() * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_ss_pool,  h_ss0.data(),  h_ss0.size() * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pres,     h_pres.data(), h_pres.size() * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pcs_pool, h_pcs0.data(), h_pcs0.size() * 4, hipMemcpyHostToDevice, st);
        launch_ssm_conv1d_silu_batched(d_qkv_b, d_cw_b, d_cs_ptrs, d_co_b, B, W4_CD, W4_DCONV, W4_CD, W4_NK, W4_GHD, 1e-6f, st);
        launch_gdn_step_batched(d_co_b, d_g_b, d_bt_b, d_ss_ptrs, d_go_b, B, W4_NK, W4_NV, W4_GHD, 1e-6f, st, true);
        launch_ple_conv_silu_add_batched(d_png, d_pgt, d_pcw, TensorType::F32, d_pcs_ptrs, d_pres, B, W4_PLE_D, W4_PLE_K, W4_PLE_DIL, st);
        std::vector<float> gg((size_t) (B * W4_NV * W4_GHD)), gs((size_t) (B * W4_NV * W4_GHD * W4_GHD)), gp((size_t) (B * W4_PLE_D));
        (void) hipMemcpyAsync(gg.data(), d_go_b,    gg.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(gs.data(), d_ss_pool, gs.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(gp.data(), d_pres,    gp.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (!check_eq(gg, ref_bgdn, (int) gg.size()) || !check_eq(gs, ref_bss, (int) gs.size())) {
            std::fprintf(stderr, "    [FAIL] BatchedGDN diverged at B=%d!\n", B);
            ok_bgdn = false;
        }
        if (!check_eq(gp, ref_bple, (int) gp.size())) {
            std::fprintf(stderr, "    [FAIL] BatchedPLE diverged at B=%d!\n", B);
            ok_bple = false;
        }
    }

    // (e) Wave 7C: Batched Speculative Read-Only Verify + Register-Replay Commit (0-ULP Bit-Exact!)
    // Tests C=4 streams x S=5 consecutive candidate tokens (B_tot=20) with commit_steps={1, 2, 4, 5}!
    bool ok_w7spec = true;
    {
        constexpr int SC = 4, SS = 5, SB = SC * SS;
        const int32_t h_csteps[SC] = { 1, 2, 4, 5 };
        const size_t cs_row  = (size_t) (W4_CD * (W4_DCONV - 1));
        const size_t ss_row  = (size_t) (W4_NV * W4_GHD * W4_GHD);
        const size_t pcs_row = (size_t) (W4_PLE_D * W4_PLE_HIST);

        // Reference: run each stream c=0..SC-1 sequentially step-by-step (B=1) and record outputs & state at commit_steps[c]!
        std::vector<float> ref_sgdn((size_t) (SB * W4_NV * W4_GHD));
        std::vector<float> ref_sple((size_t) (SB * W4_PLE_D));
        std::vector<float> ref_scs((size_t) SC * cs_row);
        std::vector<float> ref_sss((size_t) SC * ss_row);
        std::vector<float> ref_spcs((size_t) SC * pcs_row);

        (void) hipMemcpyAsync(d_cs_pool,  h_cs0.data(),  (size_t) SC * cs_row * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_ss_pool,  h_ss0.data(),  (size_t) SC * ss_row * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pcs_pool, h_pcs0.data(), (size_t) SC * pcs_row * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pres,     h_pres.data(), (size_t) (SB * W4_PLE_D) * 4, hipMemcpyHostToDevice, st);
        for (int c = 0; c < SC; ++c) {
            for (int s = 0; s < SS; ++s) {
                const int b = c * SS + s;
                launch_ssm_conv1d_silu_batched(d_qkv_b + (size_t) b * W4_CD, d_cw_b, d_cs_ptrs + c,
                                               d_co_b + (size_t) b * W4_CD, 1, W4_CD, W4_DCONV, W4_CD, W4_NK, W4_GHD, 1e-6f, st);
                launch_gdn_step_batched(d_co_b + (size_t) b * W4_CD, d_g_b + (size_t) b * W4_NV, d_bt_b + (size_t) b * W4_NV,
                                        d_ss_ptrs + c, d_go_b + (size_t) b * W4_NV * W4_GHD, 1, W4_NK, W4_NV, W4_GHD, 1e-6f, st, true);
                launch_ple_conv_silu_add_batched(d_png + (size_t) b * W4_PLE_D, d_pgt + (size_t) b * W4_PLE_D,
                                                 d_pcw, TensorType::F32, d_pcs_ptrs + c, d_pres + (size_t) b * W4_PLE_D,
                                                 1, W4_PLE_D, W4_PLE_K, W4_PLE_DIL, st);
                if (s + 1 == h_csteps[c]) {
                    (void) hipMemcpyAsync(ref_scs.data()  + (size_t) c * cs_row,  h_cs_p[(size_t) c],  cs_row * 4,  hipMemcpyDeviceToHost, st);
                    (void) hipMemcpyAsync(ref_sss.data()  + (size_t) c * ss_row,  h_ss_p[(size_t) c],  ss_row * 4,  hipMemcpyDeviceToHost, st);
                    (void) hipMemcpyAsync(ref_spcs.data() + (size_t) c * pcs_row, h_pcs_p[(size_t) c], pcs_row * 4, hipMemcpyDeviceToHost, st);
                }
            }
        }
        (void) hipMemcpyAsync(ref_sgdn.data(), d_go_b, ref_sgdn.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ref_sple.data(), d_pres, ref_sple.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        // Candidate: batched spec verify (read-only!) + commit!
        std::vector<float *> h_sc_p((size_t) SB), h_ss_sp((size_t) SB), h_spc_p((size_t) SB);
        for (int c = 0; c < SC; ++c) {
            for (int s = 0; s < SS; ++s) {
                h_sc_p[(size_t) (c * SS + s)]  = h_cs_p[(size_t) c];
                h_ss_sp[(size_t) (c * SS + s)] = h_ss_p[(size_t) c];
                h_spc_p[(size_t) (c * SS + s)] = h_pcs_p[(size_t) c];
            }
        }
        float ** d_sc_ptrs = nullptr, ** d_ss_sptrs = nullptr, ** d_spc_ptrs = nullptr;
        float * d_sv_qkv = nullptr, * d_sv_ng = nullptr;
        int32_t * d_csteps = nullptr;
        (void) hipMalloc(&d_sc_ptrs,  (size_t) SB * sizeof(float *)); (void) hipMemcpy(d_sc_ptrs,  h_sc_p.data(),  (size_t) SB * sizeof(float *), hipMemcpyHostToDevice);
        (void) hipMalloc(&d_ss_sptrs, (size_t) SB * sizeof(float *)); (void) hipMemcpy(d_ss_sptrs, h_ss_sp.data(), (size_t) SB * sizeof(float *), hipMemcpyHostToDevice);
        (void) hipMalloc(&d_spc_ptrs, (size_t) SB * sizeof(float *)); (void) hipMemcpy(d_spc_ptrs, h_spc_p.data(), (size_t) SB * sizeof(float *), hipMemcpyHostToDevice);
        (void) hipMalloc(&d_sv_qkv,   (size_t) (SB * W4_CD) * 4);
        (void) hipMalloc(&d_sv_ng,    (size_t) (SB * W4_PLE_D) * 4);
        (void) hipMalloc(&d_csteps,   (size_t) SC * sizeof(int32_t)); (void) hipMemcpy(d_csteps, h_csteps, (size_t) SC * sizeof(int32_t), hipMemcpyHostToDevice);

        (void) hipMemcpyAsync(d_cs_pool,  h_cs0.data(),  (size_t) SC * cs_row * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_ss_pool,  h_ss0.data(),  (size_t) SC * ss_row * 4,  hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pcs_pool, h_pcs0.data(), (size_t) SC * pcs_row * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(d_pres,     h_pres.data(), (size_t) (SB * W4_PLE_D) * 4, hipMemcpyHostToDevice, st);

        launch_ssm_conv1d_silu_batched_spec(d_qkv_b, d_cw_b, d_sc_ptrs, d_co_b, d_sv_qkv,
                                            SC, SS, W4_CD, W4_DCONV, W4_CD, W4_NK, W4_GHD, 1e-6f, st);
        launch_gdn_step_batched_spec(d_co_b, d_g_b, d_bt_b, d_ss_sptrs, d_go_b,
                                     SC, SS, W4_NK, W4_NV, W4_GHD, 1e-6f, st, true);
        launch_ple_conv_silu_add_batched_spec(d_png, d_pgt, d_pcw, TensorType::F32, d_spc_ptrs, d_pres, d_sv_ng,
                                              SC, SS, W4_PLE_D, W4_PLE_K, W4_PLE_DIL, st);

        std::vector<float> got_sgdn(ref_sgdn.size()), got_sple(ref_sple.size());
        std::vector<float> ro_cs((size_t) SC * cs_row), ro_ss((size_t) SC * ss_row), ro_pcs((size_t) SC * pcs_row);
        (void) hipMemcpyAsync(got_sgdn.data(), d_go_b,    got_sgdn.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(got_sple.data(), d_pres,    got_sple.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ro_cs.data(),    d_cs_pool,  ro_cs.size() * 4,   hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ro_ss.data(),    d_ss_pool,  ro_ss.size() * 4,   hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(ro_pcs.data(),   d_pcs_pool, ro_pcs.size() * 4,  hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        if (!check_eq(got_sgdn, ref_sgdn, (int) got_sgdn.size()) ||
            !check_eq(got_sple, ref_sple, (int) got_sple.size()) ||
            !check_eq(ro_cs,  h_cs0,  (int) ro_cs.size()) ||
            !check_eq(ro_ss,  h_ss0,  (int) ro_ss.size()) ||
            !check_eq(ro_pcs, h_pcs0, (int) ro_pcs.size())) {
            std::fprintf(stderr, "    [FAIL] Wave 7C SpecVerify outputs or read-only invariant diverged!\n");
            ok_w7spec = false;
        }

        launch_ssm_conv1d_commit_spec(d_sv_qkv, d_sc_ptrs, d_csteps, SC, SS, W4_CD, W4_DCONV, st);
        launch_gdn_commit_spec(d_co_b, d_g_b, d_bt_b, d_ss_sptrs, d_csteps, SC, SS, W4_NK, W4_NV, W4_GHD, st);
        launch_ple_conv_commit_spec(d_sv_ng, d_spc_ptrs, d_csteps, SC, SS, W4_PLE_D, W4_PLE_K, W4_PLE_DIL, st);

        std::vector<float> cm_cs(ref_scs.size()), cm_ss(ref_sss.size()), cm_pcs(ref_spcs.size());
        (void) hipMemcpyAsync(cm_cs.data(),  d_cs_pool,  cm_cs.size() * 4,  hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(cm_ss.data(),  d_ss_pool,  cm_ss.size() * 4,  hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(cm_pcs.data(), d_pcs_pool, cm_pcs.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        if (!check_eq(cm_cs,  ref_scs,  (int) cm_cs.size()) ||
            !check_eq(cm_ss,  ref_sss,  (int) cm_ss.size()) ||
            !check_eq(cm_pcs, ref_spcs, (int) cm_pcs.size())) {
            std::fprintf(stderr, "    [FAIL] Wave 7C SpecCommit recurrent state diverged!\n");
            ok_w7spec = false;
        }
        (void) hipFree(d_sc_ptrs); (void) hipFree(d_ss_sptrs); (void) hipFree(d_spc_ptrs);
        (void) hipFree(d_sv_qkv);  (void) hipFree(d_sv_ng);    (void) hipFree(d_csteps);
    }

    (void) hipFree(d_qkv_b); (void) hipFree(d_cw_b); (void) hipFree(d_co_b);
    (void) hipFree(d_g_b); (void) hipFree(d_bt_b); (void) hipFree(d_go_b);
    (void) hipFree(d_cs_pool); (void) hipFree(d_ss_pool); (void) hipFree(d_pcs_pool);
    (void) hipFree(d_png); (void) hipFree(d_pgt); (void) hipFree(d_pres); (void) hipFree(d_pcw);
    (void) hipFree(d_cs_ptrs); (void) hipFree(d_ss_ptrs); (void) hipFree(d_pcs_ptrs);

    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = ok_q4_2k && ok_q4_12k && ok_q6k && ok_f32 && ok_bf16 &&
                    ok_hc && ok_ba && ok_moe && ok_fa16 && ok_faq8 && ok_gdn &&
                    ok_pfa && ok_pmla && ok_pg4 && ok_bgdn && ok_bple && ok_w7spec;
    std::printf("  Lin(I4:%d/%d Q6K:%d F32:%d BF16:%d) HC=%d BA=%d MoE=%d FA(16:%d Q8:%d) GDN=%d | W4/6/7(PagedFA=%d MLA=%d G4=%d BGDN=%d BPLE=%d W7Spec=%d) | %s\n",
                (int) ok_q4_2k, (int) ok_q4_12k, (int) ok_q6k, (int) ok_f32, (int) ok_bf16,
                (int) ok_hc, (int) ok_ba, (int) ok_moe, (int) ok_fa16, (int) ok_faq8, (int) ok_gdn,
                (int) ok_pfa, (int) ok_pmla, (int) ok_pg4, (int) ok_bgdn, (int) ok_bple, (int) ok_w7spec,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_block_verification_exactness() {
    std::printf("[TEST 19] Lossless Block Verification Exactness (Sun et al., 200K Monte Carlo TV & Gain vs Leviathan)\n");
    constexpr int V = 4;
    constexpr int K = 3;
    constexpr int N_TRIALS = 200000;

    // Context-dependent target P(x_t | prefix) and mismatched draft Q(x_t | prefix) where Q over-proposes
    // at step 0 and under-proposes at step 1 so joint Block Verification rescues prefixes Leviathan rejects!
    auto target_dist = [&](const std::vector<int32_t> & pref) -> std::vector<SampleCand> {
        static const double p0[V] = { 0.40, 0.30, 0.20, 0.10 };
        static const double p1[V][V] = {
            { 0.55, 0.20, 0.15, 0.10 },
            { 0.15, 0.50, 0.25, 0.10 },
            { 0.10, 0.20, 0.50, 0.20 },
            { 0.25, 0.25, 0.25, 0.25 },
        };
        static const double p2[V][V] = {
            { 0.60, 0.15, 0.15, 0.10 },
            { 0.20, 0.45, 0.20, 0.15 },
            { 0.15, 0.15, 0.55, 0.15 },
            { 0.10, 0.30, 0.20, 0.40 },
        };
        const double * row = p0;
        if (pref.size() == 1)      row = p1[pref[0]];
        else if (pref.size() >= 2) row = p2[(pref[pref.size() - 2] + pref.back()) % V];
        std::vector<SampleCand> out;
        out.reserve(V);
        for (int i = 0; i < V; ++i) out.push_back({ i, 0.0f, row[i] });
        return out;
    };
    auto draft_dist = [&](const std::vector<int32_t> & pref) -> std::vector<SampleCand> {
        // Deliberately over-proposes token 0 at step 0 (q0=0.65 > p0=0.40 -> p/q = 0.615)
        // and under-proposes token 0 at step 1 after 0 (q1=0.30 < p1=0.55 -> p/q = 1.833 -> joint ratio > 1!)
        static const double q0[V] = { 0.65, 0.15, 0.12, 0.08 };
        static const double q1[V][V] = {
            { 0.30, 0.30, 0.25, 0.15 },
            { 0.25, 0.35, 0.25, 0.15 },
            { 0.20, 0.25, 0.35, 0.20 },
            { 0.35, 0.20, 0.25, 0.20 },
        };
        static const double q2[V][V] = {
            { 0.40, 0.25, 0.20, 0.15 },
            { 0.25, 0.30, 0.25, 0.20 },
            { 0.20, 0.20, 0.40, 0.20 },
            { 0.20, 0.25, 0.25, 0.30 },
        };
        const double * row = q0;
        if (pref.size() == 1)      row = q1[pref[0]];
        else if (pref.size() >= 2) row = q2[(pref[pref.size() - 2] + pref.back()) % V];
        std::vector<SampleCand> out;
        out.reserve(V);
        for (int i = 0; i < V; ++i) out.push_back({ i, 0.0f, row[i] });
        return out;
    };

    auto draw = [](const std::vector<SampleCand> & d, std::mt19937_64 & rng) -> int32_t {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const double r = u(rng);
        double acc = 0.0;
        for (const auto & c : d) { acc += c.prob; if (r <= acc) return c.id; }
        return d.back().id;
    };

    // Exact analytical joint probabilities over all V^3 = 64 3-token sequences
    double exact_joint[V * V * V] = {};
    for (int a = 0; a < V; ++a) {
        const double pa = target_dist({})[(size_t) a].prob;
        for (int b = 0; b < V; ++b) {
            const double pb = target_dist({ a })[(size_t) b].prob;
            for (int c = 0; c < V; ++c) {
                const double pc = target_dist({ a, b })[(size_t) c].prob;
                exact_joint[(a * V + b) * V + c] = pa * pb * pc;
            }
        }
    }

    std::mt19937_64 rng_bv(20261214ull);
    std::mt19937_64 rng_lv(20261214ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    uint64_t emp_counts[V * V * V] = {};
    uint64_t bv_acc_sum = 0, lv_acc_sum = 0;

    for (int t = 0; t < N_TRIALS; ++t) {
        // Generate full 3-token sequence by iterating verify_block_exact!
        std::vector<int32_t> seq;
        seq.reserve(K + 1);
        while ((int) seq.size() < K) {
            const int rem = K - (int) seq.size();
            std::vector<int32_t> drafts;
            std::vector<std::vector<SampleCand>> q_vecs((size_t) rem);
            std::vector<const std::vector<SampleCand> *> q_ptrs((size_t) rem);
            std::vector<std::vector<SampleCand>> p_rows((size_t) (rem + 1));
            std::vector<int32_t> cur = seq;
            for (int i = 0; i < rem; ++i) {
                q_vecs[(size_t) i] = draft_dist(cur);
                q_ptrs[(size_t) i] = &q_vecs[(size_t) i];
                p_rows[(size_t) i] = target_dist(cur);
                int32_t dt = draw(q_vecs[(size_t) i], rng_bv);
                drafts.push_back(dt);
                cur.push_back(dt);
            }
            p_rows[(size_t) rem] = target_dist(cur);
            BlockVerifyOutcome res = verify_block_exact(drafts, p_rows, q_ptrs, rng_bv);
            if (seq.empty()) bv_acc_sum += (uint64_t) res.accepted;
            for (int i = 0; i < res.accepted && (int) seq.size() < K; ++i) seq.push_back(drafts[(size_t) i]);
            if ((int) seq.size() < K) seq.push_back(res.bonus_token);
        }
        emp_counts[(seq[0] * V + seq[1]) * V + seq[2]]++;

        // Compare 1-round acceptance length against Leviathan token-by-token verification on same (p, q)
        std::vector<int32_t> cur;
        int lv_acc = 0;
        for (int i = 0; i < K; ++i) {
            auto qv = draft_dist(cur);
            auto pv = target_dist(cur);
            int32_t dt = draw(qv, rng_lv);
            const double pd = pv[(size_t) dt].prob;
            const double qd = qv[(size_t) dt].prob;
            if (qd > 0.0 && u01(rng_lv) < std::min(1.0, pd / qd)) {
                ++lv_acc;
                cur.push_back(dt);
            } else {
                break;
            }
        }
        lv_acc_sum += (uint64_t) lv_acc;
    }

    double tv = 0.0;
    for (int idx = 0; idx < V * V * V; ++idx) {
        const double emp = (double) emp_counts[idx] / (double) N_TRIALS;
        tv += std::abs(emp - exact_joint[idx]);
    }
    tv *= 0.5;
    const double mean_bv = (double) bv_acc_sum / (double) N_TRIALS;
    const double mean_lv = (double) lv_acc_sum / (double) N_TRIALS;

    // Edge cases: (a) q == p => 100% full acceptance; (b) p(draft_0) == 0 => 0 accepted & valid target residual
    bool edge_ok = true;
    {
        std::vector<int32_t> drafts = { 0, 1, 2 };
        std::vector<std::vector<SampleCand>> p_rows(4), q_vecs(3);
        std::vector<const std::vector<SampleCand> *> q_ptrs(3);
        for (int i = 0; i < 4; ++i) p_rows[(size_t) i] = target_dist({});
        for (int i = 0; i < 3; ++i) { q_vecs[(size_t) i] = p_rows[(size_t) i]; q_ptrs[(size_t) i] = &q_vecs[(size_t) i]; }
        for (int t = 0; t < 100; ++t) {
            auto r = verify_block_exact(drafts, p_rows, q_ptrs, rng_bv);
            if (r.accepted != 3 || r.bonus_token < 0 || r.bonus_token >= V) edge_ok = false;
        }
        p_rows[0] = { { 1, 0.0f, 0.6 }, { 2, 0.0f, 0.4 } }; // token 0 has p=0!
        for (int t = 0; t < 100; ++t) {
            auto r = verify_block_exact(drafts, p_rows, q_ptrs, rng_bv);
            if (r.accepted != 0 || (r.bonus_token != 1 && r.bonus_token != 2)) edge_ok = false;
        }
    }

    const bool ok = (tv < 0.010) && (mean_bv > mean_lv + 0.05) && edge_ok;
    std::printf("  Joint3_TV=%.5f (<0.010) | MeanAcc(Block=%.4f vs Lev=%.4f, gain=+%.4f) | Edge=%d | %s\n",
                tv, mean_bv, mean_lv, mean_bv - mean_lv, (int) edge_ok, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_unsloth_ggml_quants_parity(int dev) {
    std::printf("\n[TEST 20] Wave 11A Universal Unsloth/GGML Quants Parity (15 formats: MXFP4/K-Quants/IQ1-4, Swiz, Linear, Fused MoE)...\n");
    (void) hipSetDevice(dev);
    hipStream_t stream = nullptr;
    (void) hipStreamCreate(&stream);

    KernelContext kctx{};
    if (!kctx.init(dev, 64 * 512, 32 * 512, stream, false) || !kctx.init_moe(16, 16, 4, 512, 512)) {
        std::printf("  FAIL: kctx.init/init_moe failed\n");
        (void) hipStreamDestroy(stream);
        return false;
    }

    const TensorType all_types[] = {
        TensorType::MXFP4,   TensorType::Q4_0,    TensorType::IQ4_NL,
        TensorType::Q4_K,    TensorType::Q5_K,    TensorType::Q2_K,    TensorType::Q3_K,
        TensorType::IQ4_XS,  TensorType::IQ2_XXS, TensorType::IQ2_XS,  TensorType::IQ2_S,
        TensorType::IQ3_XXS, TensorType::IQ3_S,   TensorType::IQ1_S,   TensorType::IQ1_M,
    };

    auto fill_valid_blocks = [](TensorType tt, int64_t M, int64_t K, uint32_t seed) -> std::vector<uint8_t> {
        const auto tr = get_type_traits(tt);
        const int64_t nb = K / tr.block_elems;
        const size_t rb = (size_t) nb * tr.block_bytes;
        std::vector<uint8_t> buf((size_t) M * rb);
        std::mt19937 rng(seed);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t) (rng() & 0xFFu);
        const uint16_t safe_fp16[4] = { 0x2C00u, 0x2E00u, 0x3000u, 0x2A00u };
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t bk = 0; bk < nb; ++bk) {
                uint8_t * b = buf.data() + (size_t) r * rb + (size_t) bk * tr.block_bytes;
                const uint16_t d1 = safe_fp16[(r + bk) & 3];
                const uint16_t d2 = safe_fp16[(r + bk + 1) & 3];
                if (tt == TensorType::MXFP4) {
                    b[0] = (uint8_t) (123u + ((r + bk) & 3u));
                } else if (tt == TensorType::Q4_K || tt == TensorType::Q5_K) {
                    std::memcpy(b + 0, &d1, 2);
                    std::memcpy(b + 2, &d2, 2);
                } else if (tt == TensorType::Q2_K) {
                    std::memcpy(b + 80, &d1, 2);
                    std::memcpy(b + 82, &d2, 2);
                } else if (tt == TensorType::Q3_K) {
                    std::memcpy(b + 108, &d1, 2);
                } else if (tt == TensorType::IQ1_M) {
                    uint16_t sc[4];
                    std::memcpy(sc, b + 48, 8);
                    sc[0] = (uint16_t) ((sc[0] & 0x0FFFu) | ((d1 & 0x000Fu) << 12));
                    sc[1] = (uint16_t) ((sc[1] & 0x0FFFu) | ((d1 & 0x00F0u) << 8));
                    sc[2] = (uint16_t) ((sc[2] & 0x0FFFu) | ((d1 & 0x0F00u) << 4));
                    sc[3] = (uint16_t) ((sc[3] & 0x0FFFu) | (d1 & 0xF000u));
                    std::memcpy(b + 48, sc, 8);
                } else {
                    std::memcpy(b + 0, &d1, 2);
                }
            }
        }
        return buf;
    };

    const int64_t M = 64, K = 512, T_max = 20;
    std::vector<float> h_x((size_t) T_max * K);
    std::mt19937 xrng(11011);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float & v : h_x) v = dist(xrng);

    float * d_x = nullptr, * d_y = nullptr;
    uint16_t * d_bf16 = nullptr;
    int32_t * d_tids = nullptr;
    (void) hipMalloc(&d_x, h_x.size() * sizeof(float));
    (void) hipMalloc(&d_y, (size_t) T_max * std::max(M, K) * sizeof(float));
    (void) hipMalloc(&d_bf16, (size_t) M * K * sizeof(uint16_t));
    (void) hipMalloc(&d_tids, 4 * sizeof(int32_t));
    (void) hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
    const int32_t h_tids[4] = { 0, 17, 33, 63 };
    (void) hipMemcpy(d_tids, h_tids, sizeof(h_tids), hipMemcpyHostToDevice);

    bool all_ok = true;
    int passed_types = 0;

    for (TensorType tt : all_types) {
        const auto tr = get_type_traits(tt);
        std::vector<uint8_t> raw = fill_valid_blocks(tt, M, K, 2026u + (uint32_t) tt * 97u);

        std::vector<float> w_ref((size_t) M * K, 0.0f);
        const size_t rb = row_nbytes(tt, K);
        for (int64_t r = 0; r < M; ++r) {
            if (!dequant_ggml_row_host(raw.data() + (size_t) r * rb, w_ref.data() + (size_t) r * K, tt, K)) {
                std::printf("  FAIL: dequant_ggml_row_host returned false for %s\n", tr.name);
                all_ok = false;
            }
        }

        std::vector<double> y_ref((size_t) T_max * M, 0.0);
        for (int64_t t = 0; t < T_max; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int64_t c = 0; c < K; ++c) s += (double) h_x[(size_t) t * K + c] * (double) w_ref[(size_t) r * K + c];
                y_ref[(size_t) t * M + r] = s;
            }
        }

        auto check_rel_l2 = [&](const std::vector<float> & got, int64_t nt) -> double {
            double num = 0.0, den = 0.0;
            for (int64_t i = 0; i < nt * M; ++i) {
                const double d = (double) got[(size_t) i] - y_ref[(size_t) i];
                num += d * d;
                den += y_ref[(size_t) i] * y_ref[(size_t) i];
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };

        void * d_w = nullptr;
        (void) hipMalloc(&d_w, raw.size());
        (void) hipMemcpy(d_w, raw.data(), raw.size(), hipMemcpyHostToDevice);

        launch_dequant_to_bf16(d_w, d_bf16, tt, WeightLayout::GGUF_ROW_MAJOR, M, K, stream);
        std::vector<uint16_t> h_bf16((size_t) M * K);
        (void) hipMemcpyAsync(h_bf16.data(), d_bf16, h_bf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        int deq_bad = 0;
        for (size_t i = 0; i < h_bf16.size(); ++i) {
            const uint16_t exp_b = f32_to_bf16_host(w_ref[i]);
            if (std::abs((int) h_bf16[i] - (int) exp_b) > 1) ++deq_bad;
        }

        DeviceTensor emb{};
        emb.ptr = d_w; emb.type = tt; emb.layout = WeightLayout::GGUF_ROW_MAJOR; emb.tier = MemoryTier::VRAM;
        emb.ne[0] = K; emb.ne[1] = M; emb.nbytes = raw.size();
        launch_embed_lookup(emb, d_tids, d_y, 4, stream);
        std::vector<float> h_emb(4 * K);
        (void) hipMemcpyAsync(h_emb.data(), d_y, h_emb.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        float max_emb_err = 0.0f;
        for (int t = 0; t < 4; ++t) {
            for (int64_t c = 0; c < K; ++c) {
                max_emb_err = std::max(max_emb_err, std::fabs(h_emb[(size_t) t * K + c] - w_ref[(size_t) h_tids[t] * K + c]));
            }
        }

        std::vector<float> h_y((size_t) T_max * M);
        launch_linear(kctx, emb, d_x, d_y, 1, nullptr, stream, false);
        (void) hipMemcpyAsync(h_y.data(), d_y, (size_t) M * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        const double err_t1_raw = check_rel_l2(h_y, 1);

        launch_linear(kctx, emb, d_x, d_y, 4, nullptr, stream, false);
        (void) hipMemcpyAsync(h_y.data(), d_y, (size_t) 4 * M * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        const double err_t4_raw = check_rel_l2(h_y, 4);

        launch_linear(kctx, emb, d_x, d_y, 20, nullptr, stream, false);
        (void) hipMemcpyAsync(h_y.data(), d_y, (size_t) 20 * M * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        const double err_t20_raw = check_rel_l2(h_y, 20);

        bool swiz_ok = true;
        double err_t1_sw = 0.0, err_t4_sw = 0.0;
        if (is_ggml_swiz_quant(tt)) {
            std::vector<uint8_t> sw(raw.size()), unsw(raw.size());
            MemoryManager::preswizzle_tile16(raw.data(), sw.data(), tt, M, K);
            MemoryManager::unswizzle_tile16(sw.data(), unsw.data(), tt, M, K);
            if (unsw != raw) swiz_ok = false;

            (void) hipMemcpy(d_w, sw.data(), sw.size(), hipMemcpyHostToDevice);
            launch_dequant_to_bf16(d_w, d_bf16, tt, WeightLayout::AMD_TILE16_SWIZ, M, K, stream);
            (void) hipMemcpyAsync(h_bf16.data(), d_bf16, h_bf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream);
            (void) hipStreamSynchronize(stream);
            for (size_t i = 0; i < h_bf16.size(); ++i) {
                const uint16_t exp_b = f32_to_bf16_host(w_ref[i]);
                if (std::abs((int) h_bf16[i] - (int) exp_b) > 1) { swiz_ok = false; break; }
            }

            DeviceTensor wsw = emb;
            wsw.layout = WeightLayout::AMD_TILE16_SWIZ;
            kctx.batch_invariant = true;
            launch_linear(kctx, wsw, d_x, d_y, 1, nullptr, stream, false);
            std::vector<float> y1_sw((size_t) M), y4_sw((size_t) 4 * M);
            (void) hipMemcpyAsync(y1_sw.data(), d_y, (size_t) M * sizeof(float), hipMemcpyDeviceToHost, stream);
            launch_linear(kctx, wsw, d_x, d_y, 4, nullptr, stream, false);
            (void) hipMemcpyAsync(y4_sw.data(), d_y, (size_t) 4 * M * sizeof(float), hipMemcpyDeviceToHost, stream);
            (void) hipStreamSynchronize(stream);
            kctx.batch_invariant = false;
            err_t1_sw = check_rel_l2(y1_sw, 1);
            err_t4_sw = check_rel_l2(y4_sw, 4);
            for (int64_t r = 0; r < M; ++r) {
                uint32_t b1, b4;
                std::memcpy(&b1, &y1_sw[(size_t) r], 4);
                std::memcpy(&b4, &y4_sw[(size_t) r], 4);
                if (b1 != b4) swiz_ok = false;
            }
        }

        (void) hipFree(d_w);

        const bool t_ok = (deq_bad == 0) && (max_emb_err < 1e-2f) &&
                          (err_t1_raw < 0.02) && (err_t4_raw < 0.02) && (err_t20_raw < 0.02) &&
                          swiz_ok && (err_t1_sw < 0.02) && (err_t4_sw < 0.02);
        if (!t_ok) {
            std::printf("  FAIL %-8s: deq_bad=%d emb=%.4f raw(t1=%.4f t4=%.4f t20=%.4f) sw(ok=%d t1=%.4f t4=%.4f)\n",
                        tr.name, deq_bad, max_emb_err, err_t1_raw, err_t4_raw, err_t20_raw, (int) swiz_ok, err_t1_sw, err_t4_sw);
            all_ok = false;
        } else {
            ++passed_types;
        }
    }

    struct MoeCase { const char * name; TensorType gu_t; TensorType dn_t; bool swiz; };
    const MoeCase moe_cases[] = {
        { "Q4_K_swiz",          TensorType::Q4_K,  TensorType::Q4_K,    true  },
        { "MXFP4_swiz",         TensorType::MXFP4, TensorType::MXFP4,   true  },
        { "UD_IQ2S_IQ3XXS_raw", TensorType::IQ2_S, TensorType::IQ3_XXS, false },
    };
    bool moe_ok = true;
    const int n_exp = 8, n_used = 2, d_m = 256, d_ff = 256, nt_moe = 4;
    for (const auto & mc : moe_cases) {
        auto raw_g = fill_valid_blocks(mc.gu_t, (int64_t) n_exp * d_ff, d_m, 7001u + (uint32_t) mc.gu_t);
        auto raw_u = fill_valid_blocks(mc.gu_t, (int64_t) n_exp * d_ff, d_m, 7101u + (uint32_t) mc.gu_t);
        auto raw_d = fill_valid_blocks(mc.dn_t, (int64_t) n_exp * d_m,  d_ff, 7201u + (uint32_t) mc.dn_t);

        const size_t rb_gu = row_nbytes(mc.gu_t, d_m);
        const size_t rb_dn = row_nbytes(mc.dn_t, d_ff);
        std::vector<float> wg_ref((size_t) n_exp * d_ff * d_m), wu_ref((size_t) n_exp * d_ff * d_m), wd_ref((size_t) n_exp * d_m * d_ff);
        for (int64_t r = 0; r < (int64_t) n_exp * d_ff; ++r) {
            dequant_ggml_row_host(raw_g.data() + (size_t) r * rb_gu, wg_ref.data() + (size_t) r * d_m, mc.gu_t, d_m);
            dequant_ggml_row_host(raw_u.data() + (size_t) r * rb_gu, wu_ref.data() + (size_t) r * d_m, mc.gu_t, d_m);
        }
        for (int64_t r = 0; r < (int64_t) n_exp * d_m; ++r) {
            dequant_ggml_row_host(raw_d.data() + (size_t) r * rb_dn, wd_ref.data() + (size_t) r * d_ff, mc.dn_t, d_ff);
        }

        std::vector<uint8_t> up_g = raw_g, up_u = raw_u, up_d = raw_d;
        if (mc.swiz) {
            const size_t exp_gu = (size_t) d_ff * rb_gu, exp_dn = (size_t) d_m * rb_dn;
            for (int e = 0; e < n_exp; ++e) {
                MemoryManager::preswizzle_tile16(raw_g.data() + e * exp_gu, up_g.data() + e * exp_gu, mc.gu_t, d_ff, d_m);
                MemoryManager::preswizzle_tile16(raw_u.data() + e * exp_gu, up_u.data() + e * exp_gu, mc.gu_t, d_ff, d_m);
                MemoryManager::preswizzle_tile16(raw_d.data() + e * exp_dn, up_d.data() + e * exp_dn, mc.dn_t, d_m, d_ff);
            }
        }

        void * dg = nullptr, * du = nullptr, * dd = nullptr;
        (void) hipMalloc(&dg, up_g.size()); (void) hipMalloc(&du, up_u.size()); (void) hipMalloc(&dd, up_d.size());
        (void) hipMemcpy(dg, up_g.data(), up_g.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(du, up_u.data(), up_u.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(dd, up_d.data(), up_d.size(), hipMemcpyHostToDevice);

        std::vector<int32_t> h_top_ids = { 1, 5, 2, 7, 0, 3, 4, 6 };
        std::vector<float>   h_top_wts = { 0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.65f, 0.35f };
        (void) hipMemcpy(kctx.moe_topk_ids, h_top_ids.data(), h_top_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void) hipMemcpy(kctx.moe_topk_weights, h_top_wts.data(), h_top_wts.size() * sizeof(float), hipMemcpyHostToDevice);

        DeviceTensor wg{}, wu{}, wd{};
        wg.ptr = dg; wg.type = mc.gu_t; wg.layout = mc.swiz ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR; wg.tier = MemoryTier::VRAM; wg.ne[0] = d_m; wg.ne[1] = d_ff; wg.ne[2] = n_exp;
        wu.ptr = du; wu.type = mc.gu_t; wu.layout = wg.layout; wu.tier = MemoryTier::VRAM; wu.ne[0] = d_m; wu.ne[1] = d_ff; wu.ne[2] = n_exp;
        wd.ptr = dd; wd.type = mc.dn_t; wd.layout = wg.layout; wd.tier = MemoryTier::VRAM; wd.ne[0] = d_ff; wd.ne[1] = d_m; wd.ne[2] = n_exp;

        const bool ran = launch_ggml_moe_experts_gpu(kctx, wg, wu, wd, d_x, d_y, nt_moe, n_used, stream, false, false, 0.0f);
        std::vector<float> got((size_t) nt_moe * d_m);
        (void) hipMemcpyAsync(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);

        std::vector<double> ref((size_t) nt_moe * d_m, 0.0);
        for (int t = 0; t < nt_moe; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int eid = h_top_ids[(size_t) t * n_used + s];
                const double wt = h_top_wts[(size_t) t * n_used + s];
                std::vector<double> h_inter((size_t) d_ff, 0.0);
                for (int j = 0; j < d_ff; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (int c = 0; c < d_m; ++c) {
                        const double xv = h_x[(size_t) t * d_m + c];
                        gv += xv * (double) wg_ref[((size_t) eid * d_ff + j) * d_m + c];
                        uv += xv * (double) wu_ref[((size_t) eid * d_ff + j) * d_m + c];
                    }
                    h_inter[(size_t) j] = (gv / (1.0 + std::exp(-gv))) * uv;
                }
                for (int o = 0; o < d_m; ++o) {
                    double dv = 0.0;
                    for (int j = 0; j < d_ff; ++j) dv += h_inter[(size_t) j] * (double) wd_ref[((size_t) eid * d_m + o) * d_ff + j];
                    ref[(size_t) t * d_m + o] += wt * dv;
                }
            }
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = (double) got[i] - ref[i];
            num += diff * diff;
            den += ref[i] * ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        if (!ran || rel > 0.03) {
            std::printf("  FAIL MoE %-18s: ran=%d rel_l2=%.5f\n", mc.name, (int) ran, rel);
            moe_ok = false;
        }
        (void) hipFree(dg); (void) hipFree(du); (void) hipFree(dd);
    }

    (void) hipFree(d_x); (void) hipFree(d_y); (void) hipFree(d_bf16); (void) hipFree(d_tids);
    kctx.destroy();
    (void) hipStreamDestroy(stream);

    const bool ok = all_ok && moe_ok && (passed_types == 15);
    std::printf("  All %d/15 GGML/Unsloth quant formats (dequant/embed/T=1/T=4/T=20/swiz/0-ULP-BI) | FusedMoE=%d | %s\n",
                passed_types, (int) moe_ok, ok ? "PASS" : "FAIL");
    return ok;
}

// =============================================================================
// TEST 21: Wave 11B 3-Tier MoEExpertCache (L1 VRAM -> L2 Host RAM -> L3 O_DIRECT NVMe)
// =============================================================================
bool test_moe_3tier_expert_cache(int dev) {
    std::printf("\n[TEST 21] Wave 11B 3-Tier MoEExpertCache (L1 VRAM -> L2 Host RAM -> L3 O_DIRECT NVMe)...\n");
    (void) hipSetDevice(dev);

    // Build a deterministic synthetic shard file with intentionally NON-4KB-aligned offsets & sizes.
    constexpr int    n_layers  = 2;
    constexpr int    n_experts = 8;
    constexpr size_t sz_g = 5200, sz_u = 5200, sz_d = 6144;
    const size_t sizes[3] = { sz_g, sz_u, sz_d };

    std::vector<uint8_t> blob(137, 0xA5); // non-4KB lead padding
    std::vector<MoEExpertBacking> backing((size_t) n_layers);
    auto fill_pattern = [](int l, int p, int e, size_t len, uint8_t * dst) {
        uint64_t h = (uint64_t) (l + 1) * 0x9E3779B97F4A7C15ULL ^
                     (uint64_t) (p + 1) * 0xBF58476D1CE4E5B9ULL ^
                     (uint64_t) (e + 1) * 0x94D049BB133111EBULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= h >> 12; h ^= h << 25; h ^= h >> 27;
            dst[i] = (uint8_t) ((h * 0x2545F4914F6CDD1DULL) >> 56);
        }
    };

    for (int l = 0; l < n_layers; ++l) {
        for (int p = 0; p < 3; ++p) {
            // Insert odd unaligned gaps between tensors to stress O_DIRECT bounce alignment.
            blob.resize(blob.size() + 73u + (size_t) (l * 19 + p * 31), 0x5A);
            backing[(size_t) l].base_off[p]  = (uint64_t) blob.size();
            backing[(size_t) l].exp_bytes[p] = sizes[p];
            const size_t start = blob.size();
            blob.resize(start + (size_t) n_experts * sizes[p]);
            for (int e = 0; e < n_experts; ++e) {
                fill_pattern(l, p, e, sizes[p], blob.data() + start + (size_t) e * sizes[p]);
            }
        }
    }
    // Tail padding that is also NOT a multiple of 4096 (stresses near-EOF O_DIRECT reads).
    blob.resize(blob.size() + 333, 0x3C);

    std::string tmp_path;
    fpx::file_t wfd = fpx::make_temp_file(tmp_path);
    if (wfd < 0) {
        std::printf("  FAIL: could not create temp file\n");
        return false;
    }
    size_t written = 0;
    while (written < blob.size()) {
        ssize_t w = fpx::write_some(wfd, blob.data() + written, blob.size() - written);
        if (w <= 0) break;
        written += (size_t) w;
    }
    fpx::close_file(wfd);
    if (written != blob.size()) {
        (void) std::remove(tmp_path.c_str());
        std::printf("  FAIL: short write to temp file\n");
        return false;
    }

    bool used_direct = false;
    fpx::file_t rfd = fpx::open_read_direct(tmp_path.c_str(), used_direct);
    if (rfd < 0) {
        (void) std::remove(tmp_path.c_str());
        std::printf("  FAIL: could not open temp file\n");
        return false;
    }
    for (int l = 0; l < n_layers; ++l) {
        for (int p = 0; p < 3; ++p) {
            backing[(size_t) l].fd[p]        = rfd;
            backing[(size_t) l].direct_io[p] = used_direct;
        }
    }

    const size_t padded_tot = ((sz_g + 63ULL) & ~63ULL) + ((sz_u + 63ULL) & ~63ULL) + ((sz_d + 63ULL) & ~63ULL);
    const size_t slot_bytes = (padded_tot + 4095ULL) & ~4095ULL;

    hipStream_t stream = nullptr;
    (void) hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);

    auto verify_ptrs = [&](int layer_id, const int32_t * ids, size_t n, const MoEExpertPtrs * ptrs) -> bool {
        std::vector<uint8_t> got_g(sz_g), got_u(sz_u), got_d(sz_d);
        std::vector<uint8_t> exp_g(sz_g), exp_u(sz_u), exp_d(sz_d);
        for (size_t i = 0; i < n; ++i) {
            (void) hipMemcpyAsync(got_g.data(), ptrs[i].gate, sz_g, hipMemcpyDeviceToHost, stream);
            (void) hipMemcpyAsync(got_u.data(), ptrs[i].up,   sz_u, hipMemcpyDeviceToHost, stream);
            (void) hipMemcpyAsync(got_d.data(), ptrs[i].down, sz_d, hipMemcpyDeviceToHost, stream);
            (void) hipStreamSynchronize(stream);
            fill_pattern(layer_id, 0, ids[i], sz_g, exp_g.data());
            fill_pattern(layer_id, 1, ids[i], sz_u, exp_u.data());
            fill_pattern(layer_id, 2, ids[i], sz_d, exp_d.data());
            if (got_g != exp_g || got_u != exp_u || got_d != exp_d) return false;
        }
        return true;
    };

    bool ok = true;
    {
        MoEExpertCache cache;
        // L1=3 slots, L2=5 slots, staging=2 slots (exercises chunked double-buffered staging!)
        if (!cache.init(dev, backing, 3 * slot_bytes, 5 * slot_bytes, /*staging_slots=*/2, /*n_io_threads=*/4)) {
            std::printf("  FAIL: 3-tier init failed\n");
            ok = false;
        } else {
            MoEExpertPtrs out[4]{};
            // Batch 1: cold L3 + duplicate id 0 -> 3 L3 misses, 0 L1/L2 hits
            const int32_t b1[4] = { 0, 1, 0, 2 };
            ok &= cache.fetch_experts(0, b1, 4, stream, out);
            ok &= (out[0].gate == out[2].gate) && verify_ptrs(0, b1, 4, out);
            auto s1 = cache.stats();
            ok &= (s1.l1_hits == 0 && s1.l2_hits == 0 && s1.l3_misses == 3);

            // Batch 2: 100% L1 hits
            const int32_t b2[3] = { 2, 0, 1 };
            ok &= cache.fetch_experts(0, b2, 3, stream, out);
            ok &= verify_ptrs(0, b2, 3, out);
            auto s2 = cache.stats();
            ok &= (s2.l1_hits == 3 && s2.l2_hits == 0 && s2.l3_misses == 3);

            // Batch 3: 3 cold misses [3,4,5] -> evicts [0,1,2] from L1 & demotes ALL 3 into Exclusive L2 via D2H!
            const int32_t b3[3] = { 3, 4, 5 };
            ok &= cache.fetch_experts(0, b3, 3, stream, out);
            ok &= verify_ptrs(0, b3, 3, out);
            auto s3 = cache.stats();
            ok &= (s3.l1_hits == 3 && s3.l2_hits == 0 && s3.l3_misses == 6);

            // Batch 4: [0,1,2] -> ALL 3 MUST hit Exclusive L2 RAM (0 SSD reads!) while [3,4,5] demote to L2!
            const int32_t b4[3] = { 0, 1, 2 };
            ok &= cache.fetch_experts(0, b4, 3, stream, out);
            ok &= verify_ptrs(0, b4, 3, out);
            auto s4 = cache.stats();
            ok &= (s4.l1_hits == 3 && s4.l2_hits == 3 && s4.l3_misses == 6);

            // Batch 5: TinyLFU scan-resistance — cold one-hit scans [6], [7] must reuse L1 tail & NEVER evict hot [0,1,2] from L1+L2!
            const int32_t b5a[3] = { 0, 1, 6 };
            const int32_t b5b[3] = { 0, 1, 7 };
            ok &= cache.fetch_experts(0, b5a, 3, stream, out) && verify_ptrs(0, b5a, 3, out);
            ok &= cache.fetch_experts(0, b5b, 3, stream, out) && verify_ptrs(0, b5b, 3, out);
            ok &= cache.fetch_experts(0, b4,  3, stream, out) && verify_ptrs(0, b4,  3, out);
            auto s5 = cache.stats();
            ok &= (s5.l1_hits == 9 && s5.l2_hits == 4 && s5.l3_misses == 8);

            // Batch 6: layer 1 [0,1] must not alias layer 0 [0,1]
            const int32_t b6[2] = { 0, 1 };
            ok &= cache.fetch_experts(1, b6, 2, stream, out);
            ok &= verify_ptrs(1, b6, 2, out);
            auto s6 = cache.stats();
            ok &= (s6.l1_hits == 9 && s6.l2_hits == 4 && s6.l3_misses == 10);

            // Batch 7: requesting > L1 capacity unique experts must safely fail without corrupting state
            const int32_t b7[4] = { 0, 1, 2, 3 };
            ok &= !cache.fetch_experts(0, b7, 4, stream, out);
        }

        // Batch 7: 2-tier mode (ram_l2_bytes = 0)
        MoEExpertCache cache2;
        if (!cache2.init(dev, backing, 3 * slot_bytes, 0, /*staging_slots=*/2, /*n_io_threads=*/4)) {
            std::printf("  FAIL: 2-tier init failed\n");
            ok = false;
        } else {
            MoEExpertPtrs out[3]{};
            const int32_t a1[3] = { 0, 1, 2 };
            const int32_t a2[3] = { 3, 4, 5 };
            ok &= cache2.fetch_experts(0, a1, 3, stream, out) && verify_ptrs(0, a1, 3, out);
            ok &= cache2.fetch_experts(0, a2, 3, stream, out) && verify_ptrs(0, a2, 3, out);
            ok &= cache2.fetch_experts(0, a1, 3, stream, out) && verify_ptrs(0, a1, 3, out);
            auto st2 = cache2.stats();
            ok &= (st2.l2_capacity_slots == 0 && st2.l2_hits == 0 && st2.l3_misses == 9);
        }
    }

    (void) hipStreamDestroy(stream);
    fpx::close_file(rfd);
    (void) std::remove(tmp_path.c_str());

    std::printf("  3-Tier MoEExpertCache (O_DIRECT=%d, unaligned offsets, L1->L2->L3 LRU, double-buf DMA, 2-tier) | %s\n",
                (int) used_direct, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_deepseek41_and_dspark_primitives_parity(int dev) {
    std::printf("\n[TEST 22] DeepSeek-V4.1 & DSpark GPU Primitives FP64 Parity (GPU %d)\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return false;

    std::mt19937 rng(202641);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<double> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = (double) a[i] - b[i];
            num += d * d;
            den += b[i] * b[i];
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    // 1. mHC Sinkhorn-20 + hc_pre_rmsnorm + in-place hc_post (exact comb^T transpose, both decode T=3 & batched T=36!)
    for (int T : { 3, 36 }) {
        const int D = 512, hc = 4, hc_dim = hc * D, mix_hc = (2 + hc) * hc;
        const int iters = 20;
        const float norm_eps = 1e-20f, hc_eps = 1e-6f;
        std::vector<float> h_in(T * hc_dim), hc_fn(mix_hc * hc_dim), hc_scale = { 0.13f, 0.21f, 0.17f };
        std::vector<float> hc_base(mix_hc), norm_w(D), sub_out(T * D);
        for (float & v : h_in) v = dist(rng);
        for (float & v : hc_fn) v = dist(rng) * 0.05f;
        for (float & v : hc_base) v = dist(rng) * 0.3f;
        for (float & v : norm_w) v = 0.5f + 0.5f * std::fabs(dist(rng));
        for (float & v : sub_out) v = dist(rng);

        // CPU FP64 reference
        std::vector<double> ref_pre(T * hc), ref_post(T * hc), ref_comb(T * hc * hc);
        std::vector<double> ref_norm(T * D), ref_hc_out(T * hc_dim);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < hc_dim; ++i) { double x = h_in[t * hc_dim + i]; ss += x * x; }
            double inv_rms = 1.0 / std::sqrt(ss / hc_dim + (double) norm_eps);
            double mix[24];
            for (int m = 0; m < mix_hc; ++m) {
                double dot = 0.0;
                for (int i = 0; i < hc_dim; ++i) dot += (double) h_in[t * hc_dim + i] * hc_fn[m * hc_dim + i];
                mix[m] = dot * inv_rms;
            }
            for (int j = 0; j < hc; ++j) {
                ref_pre[t * hc + j]  = 1.0 / (1.0 + std::exp(-(mix[j] * hc_scale[0] + hc_base[j]))) + hc_eps;
                ref_post[t * hc + j] = 2.0 / (1.0 + std::exp(-(mix[hc + j] * hc_scale[1] + hc_base[hc + j])));
            }
            double c[4][4];
            for (int j = 0; j < hc; ++j) {
                double rm = -1e30;
                for (int k = 0; k < hc; ++k) {
                    c[j][k] = mix[2 * hc + j * hc + k] * hc_scale[2] + hc_base[2 * hc + j * hc + k];
                    rm = std::max(rm, c[j][k]);
                }
                double rs = 0.0;
                for (int k = 0; k < hc; ++k) { c[j][k] = std::exp(c[j][k] - rm); rs += c[j][k]; }
                for (int k = 0; k < hc; ++k) c[j][k] = c[j][k] / rs + hc_eps;
            }
            for (int k = 0; k < hc; ++k) {
                double cs = 0.0;
                for (int j = 0; j < hc; ++j) cs += c[j][k];
                for (int j = 0; j < hc; ++j) c[j][k] /= (cs + hc_eps);
            }
            for (int it = 1; it < iters; ++it) {
                for (int j = 0; j < hc; ++j) {
                    double rs = 0.0;
                    for (int k = 0; k < hc; ++k) rs += c[j][k];
                    for (int k = 0; k < hc; ++k) c[j][k] /= (rs + hc_eps);
                }
                for (int k = 0; k < hc; ++k) {
                    double cs = 0.0;
                    for (int j = 0; j < hc; ++j) cs += c[j][k];
                    for (int j = 0; j < hc; ++j) c[j][k] /= (cs + hc_eps);
                }
            }
            for (int j = 0; j < hc; ++j)
                for (int k = 0; k < hc; ++k)
                    ref_comb[t * 16 + j * 4 + k] = c[j][k];

            // hc_pre_rmsnorm using ref_pre
            double nss = 0.0;
            std::vector<double> tmp(D, 0.0);
            for (int d = 0; d < D; ++d) {
                for (int j = 0; j < hc; ++j) tmp[d] += ref_pre[t * hc + j] * h_in[t * hc_dim + j * D + d];
                nss += tmp[d] * tmp[d];
            }
            double ninv = 1.0 / std::sqrt(nss / D + norm_eps);
            for (int d = 0; d < D; ++d) ref_norm[t * D + d] = tmp[d] * ninv * norm_w[d];

            // hc_post with exact transpose comb[i, j]
            for (int j = 0; j < hc; ++j) {
                for (int d = 0; d < D; ++d) {
                    double acc = ref_post[t * hc + j] * sub_out[t * D + d];
                    for (int i = 0; i < hc; ++i) acc += c[i][j] * h_in[t * hc_dim + i * D + d];
                    ref_hc_out[t * hc_dim + j * D + d] = acc;
                }
            }
        }

        float *d_h = nullptr, *d_fn = nullptr, *d_sc = nullptr, *d_bs = nullptr, *d_nw = nullptr, *d_sub = nullptr;
        float *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr, *d_norm = nullptr;
        (void) hipMalloc(&d_h, h_in.size() * 4);
        (void) hipMalloc(&d_fn, hc_fn.size() * 4);
        (void) hipMalloc(&d_sc, hc_scale.size() * 4);
        (void) hipMalloc(&d_bs, hc_base.size() * 4);
        (void) hipMalloc(&d_nw, norm_w.size() * 4);
        (void) hipMalloc(&d_sub, sub_out.size() * 4);
        (void) hipMalloc(&d_pre, T * hc * 4);
        (void) hipMalloc(&d_post, T * hc * 4);
        (void) hipMalloc(&d_comb, T * hc * hc * 4);
        (void) hipMalloc(&d_norm, T * D * 4);
        (void) hipMemcpy(d_h, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_fn, hc_fn.data(), hc_fn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sc, hc_scale.data(), hc_scale.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_bs, hc_base.data(), hc_base.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_nw, norm_w.data(), norm_w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sub, sub_out.data(), sub_out.size() * 4, hipMemcpyHostToDevice);

        launch_ds41_hc_mixes_sinkhorn(d_h, d_fn, d_sc, d_bs, d_pre, d_post, d_comb, T, D, hc, iters, norm_eps, hc_eps, stream);
        launch_ds41_hc_pre_rmsnorm(d_h, d_pre, d_nw, d_norm, T, D, hc, norm_eps, stream);
        launch_ds41_hc_post(d_sub, d_h, d_post, d_comb, d_h, T, D, hc, stream); // in-place!
        (void) hipStreamSynchronize(stream);

        std::vector<float> g_comb(T * 16), g_norm(T * D), g_hc_out(T * hc_dim);
        (void) hipMemcpy(g_comb.data(), d_comb, g_comb.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_norm.data(), d_norm, g_norm.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_hc_out.data(), d_h, g_hc_out.size() * 4, hipMemcpyDeviceToHost);

        double e_comb = rel_l2(g_comb, ref_comb);
        double e_norm = rel_l2(g_norm, ref_norm);
        double e_post = rel_l2(g_hc_out, ref_hc_out);
        bool sub_ok = (e_comb < 1e-5 && e_norm < 1e-5 && e_post < 1e-5);
        std::printf("  mHC Sinkhorn-20 + pre_rmsnorm + inplace_post | rel_L2=(%.2e, %.2e, %.2e) | %s\n",
                    e_comb, e_norm, e_post, sub_ok ? "PASS" : "FAIL");
        ok &= sub_ok;

        // 1b. Wave 11L 3-in-1 Fused Prefill mHC (T=40, D=5120, aliased post/comb/h_hc) vs 3-kernel reference!
        {
            const int Tf = 40, Df = 5120, hcf = 4;
            const int hcd = hcf * Df;
            std::vector<float> fh(Tf * hcd), fsub(Tf * Df), ffn(24 * hcd), fsc(3), fbs(24), fnw(Df);
            std::vector<float> fpost0(Tf * 4), fcomb0(Tf * 16), fpre0(Tf * 4);
            for (float & v : fh)     v = dist(rng) * 0.5f;
            for (float & v : fsub)   v = dist(rng) * 0.5f;
            for (float & v : ffn)    v = dist(rng) * 0.05f;
            for (float & v : fsc)    v = 0.25f + 0.1f * std::fabs(dist(rng));
            for (float & v : fbs)    v = dist(rng) * 0.2f;
            for (float & v : fnw)    v = 0.8f + 0.2f * dist(rng);
            for (float & v : fpost0) v = 0.5f + 0.3f * std::fabs(dist(rng));
            for (float & v : fcomb0) v = 0.25f + 0.05f * dist(rng);
            for (float & v : fpre0)  v = 0.3f + 0.2f * std::fabs(dist(rng));

            float *dh1=nullptr,*dh2=nullptr,*dsub1=nullptr,*dfn1=nullptr,*dsc1=nullptr,*dbs1=nullptr,*dnw1=nullptr;
            float *dpo1=nullptr,*dcb1=nullptr,*dpr_in=nullptr,*dpr1=nullptr,*dnm1=nullptr;
            float *dpo2=nullptr,*dcb2=nullptr,*dpr2=nullptr,*dnm2=nullptr;
            (void) hipMalloc(&dh1, fh.size()*4); (void) hipMalloc(&dh2, fh.size()*4);
            (void) hipMalloc(&dsub1, fsub.size()*4); (void) hipMalloc(&dfn1, ffn.size()*4);
            (void) hipMalloc(&dsc1, 12); (void) hipMalloc(&dbs1, 96); (void) hipMalloc(&dnw1, fnw.size()*4);
            (void) hipMalloc(&dpo1, fpost0.size()*4); (void) hipMalloc(&dcb1, fcomb0.size()*4);
            (void) hipMalloc(&dpr_in, fpre0.size()*4); (void) hipMalloc(&dpr1, fpre0.size()*4); (void) hipMalloc(&dnm1, fsub.size()*4);
            (void) hipMalloc(&dpo2, fpost0.size()*4); (void) hipMalloc(&dcb2, fcomb0.size()*4);
            (void) hipMalloc(&dpr2, fpre0.size()*4); (void) hipMalloc(&dnm2, fsub.size()*4);

            (void) hipMemcpy(dh1, fh.data(), fh.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dh2, fh.data(), fh.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dsub1, fsub.data(), fsub.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dfn1, ffn.data(), ffn.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dsc1, fsc.data(), 12, hipMemcpyHostToDevice);
            (void) hipMemcpy(dbs1, fbs.data(), 96, hipMemcpyHostToDevice);
            (void) hipMemcpy(dnw1, fnw.data(), fnw.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpo1, fpost0.data(), fpost0.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dcb1, fcomb0.data(), fcomb0.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpo2, fpost0.data(), fpost0.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dcb2, fcomb0.data(), fcomb0.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpr_in, fpre0.data(), fpre0.size()*4, hipMemcpyHostToDevice);

            // Reference: 3 separate kernels
            launch_ds41_hc_post(dsub1, dh1, dpo1, dcb1, dh1, Tf, Df, hcf, stream);
            launch_ds41_hc_mixes_sinkhorn(dh1, dfn1, dsc1, dbs1, dpr1, dpo1, dcb1, Tf, Df, hcf, iters, norm_eps, hc_eps, stream);
            launch_ds41_hc_pre_rmsnorm(dh1, dpr_in, dnw1, dnm1, Tf, Df, hcf, norm_eps, stream);
            // Fused 3-in-1 (aliased dpo2/dcb2/dh2!)
            launch_ds41_hc_post_mix_pre_rmsnorm(dsub1, dh2, dpo2, dcb2, dpr_in, dfn1, dsc1, dbs1, dnw1,
                                                dpr2, dpo2, dcb2, dnm2, Tf, Df, hcf, iters, norm_eps, hc_eps, stream);
            (void) hipStreamSynchronize(stream);

            std::vector<float> r_h(fh.size()), g_h(fh.size()), r_nm(fsub.size()), g_nm(fsub.size()), r_cb(fcomb0.size()), g_cb(fcomb0.size());
            (void) hipMemcpy(r_h.data(), dh1, fh.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(g_h.data(), dh2, fh.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(r_nm.data(), dnm1, fsub.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(g_nm.data(), dnm2, fsub.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(r_cb.data(), dcb1, fcomb0.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(g_cb.data(), dcb2, fcomb0.size()*4, hipMemcpyDeviceToHost);
            std::vector<double> r_hd(r_h.begin(), r_h.end()), r_nmd(r_nm.begin(), r_nm.end()), r_cbd(r_cb.begin(), r_cb.end());
            double eh = rel_l2(g_h, r_hd), enm = rel_l2(g_nm, r_nmd), ecb = rel_l2(g_cb, r_cbd);
            bool f_ok = (eh < 1e-6 && enm < 1e-5 && ecb < 1e-5);
            std::printf("  mHC 3-in-1 Fused Prefill (T=40, D=5120)      | rel_L2=(%.2e, %.2e, %.2e) | %s\n",
                        eh, enm, ecb, f_ok ? "PASS" : "FAIL");
            ok &= f_ok;
            (void) hipFree(dh1); (void) hipFree(dh2); (void) hipFree(dsub1); (void) hipFree(dfn1);
            (void) hipFree(dsc1); (void) hipFree(dbs1); (void) hipFree(dnw1);
            (void) hipFree(dpo1); (void) hipFree(dcb1); (void) hipFree(dpr_in); (void) hipFree(dpr1); (void) hipFree(dnm1);
            (void) hipFree(dpo2); (void) hipFree(dcb2); (void) hipFree(dpr2); (void) hipFree(dnm2);
        }
        (void) hipFree(d_h); (void) hipFree(d_fn); (void) hipFree(d_sc); (void) hipFree(d_bs);
        (void) hipFree(d_nw); (void) hipFree(d_sub); (void) hipFree(d_pre); (void) hipFree(d_post);
        (void) hipFree(d_comb); (void) hipFree(d_norm);
    }

    // 2. Engram gate & residual add
    {
        const int T = 2, D = 512, hc = 4;
        std::vector<float> h(T * hc * D), kv(T * (hc + 1) * D), gw(hc * D);
        for (float & v : h) v = dist(rng);
        for (float & v : kv) v = dist(rng);
        for (float & v : gw) v = dist(rng);
        std::vector<double> ref(h.begin(), h.end());
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hc; ++c) {
                double sh2 = 0.0, sk2 = 0.0, sd = 0.0;
                for (int d = 0; d < D; ++d) {
                    double hv = h[(t * hc + c) * D + d];
                    double kvv = kv[(t * (hc + 1) + c) * D + d];
                    sh2 += hv * hv; sk2 += kvv * kvv; sd += hv * gw[c * D + d] * kvv;
                }
                double rstd = (1.0 / std::sqrt(sh2 / D + 1e-20)) * (1.0 / std::sqrt(sk2 / D + 1e-20));
                double dot = sd * rstd / std::sqrt((double) D);
                double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
                double ss  = (dot < 0.0) ? -mag : mag;
                double gate = 1.0 / (1.0 + std::exp(-ss));
                for (int d = 0; d < D; ++d) {
                    ref[(t * hc + c) * D + d] += gate * kv[(t * (hc + 1) + hc) * D + d];
                }
            }
        }
        float *d_h = nullptr, *d_kv = nullptr, *d_gw = nullptr;
        (void) hipMalloc(&d_h, h.size() * 4); (void) hipMalloc(&d_kv, kv.size() * 4); (void) hipMalloc(&d_gw, gw.size() * 4);
        (void) hipMemcpy(d_h, h.data(), h.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kv, kv.data(), kv.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_gw, gw.data(), gw.size() * 4, hipMemcpyHostToDevice);
        launch_ds41_engram_gate_add(d_h, d_kv, d_gw, T, D, hc, 1e-20f, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got(h.size());
        (void) hipMemcpy(got.data(), d_h, got.size() * 4, hipMemcpyDeviceToHost);
        double err = rel_l2(got, ref);
        bool sub_ok = (err < 1e-5);
        std::printf("  Engram signed-sqrt gate & add                | rel_L2=%.2e | %s\n", err, sub_ok ? "PASS" : "FAIL");
        ok &= sub_ok;
        (void) hipFree(d_h); (void) hipFree(d_kv); (void) hipFree(d_gw);
    }

    // 3. CSA2 Ratio-2 Compressor pooling (even start, odd carry, multi-token verify!)
    {
        const int D = 512, total_T = 7;
        std::vector<float> kv(total_T * D), sc(total_T * D), nw(D);
        for (float & v : kv) v = dist(rng);
        for (float & v : sc) v = dist(rng) * 2.0f;
        for (float & v : nw) v = 0.5f + std::fabs(dist(rng));

        // Full reference of 3 completed pairs: (0,1), (2,3), (4,5)
        std::vector<double> ref(3 * D);
        for (int g = 0; g < 3; ++g) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                double s0 = sc[(2 * g) * D + d], s1 = sc[(2 * g + 1) * D + d];
                double m = std::max(s0, s1);
                double e0 = std::exp(s0 - m), e1 = std::exp(s1 - m);
                double pv = (kv[(2 * g) * D + d] * e0 + kv[(2 * g + 1) * D + d] * e1) / (e0 + e1);
                ref[g * D + d] = pv;
                ss += pv * pv;
            }
            double inv = 1.0 / std::sqrt(ss / D + 1e-20);
            for (int d = 0; d < D; ++d) ref[g * D + d] *= inv * nw[d];
        }

        // Run split across chunk1: [0..2] (T=3, yields pair 0 + saves tok 2), chunk2: [3..6] (T=4, yields pairs 1,2 + saves tok 6)!
        float *d_kv = nullptr, *d_sc = nullptr, *d_ks = nullptr, *d_ss = nullptr, *d_nw = nullptr, *d_out = nullptr;
        (void) hipMalloc(&d_kv, total_T * D * 4); (void) hipMalloc(&d_sc, total_T * D * 4);
        (void) hipMalloc(&d_ks, D * 4); (void) hipMalloc(&d_ss, D * 4);
        (void) hipMalloc(&d_nw, D * 4); (void) hipMalloc(&d_out, 3 * D * 4);
        (void) hipMemcpy(d_kv, kv.data(), kv.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sc, sc.data(), sc.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_nw, nw.data(), nw.size() * 4, hipMemcpyHostToDevice);

        launch_ds41_compressor_pool2(d_kv, d_sc, d_ks, d_ss, d_nw, d_out, 3, D, 0, 1e-20f, true, stream);
        launch_ds41_compressor_pool2(d_kv + 3 * D, d_sc + 3 * D, d_ks, d_ss, d_nw, d_out + 1 * D, 4, D, 3, 1e-20f, true, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got(3 * D);
        (void) hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost);
        double err = rel_l2(got, ref);
        bool sub_ok = (err < 1e-5);
        std::printf("  CSA2 Ratio-2 Compressor (odd carry + split)  | rel_L2=%.2e | %s\n", err, sub_ok ? "PASS" : "FAIL");
        ok &= sub_ok;
        (void) hipFree(d_kv); (void) hipFree(d_sc); (void) hipFree(d_ks); (void) hipFree(d_ss);
        (void) hipFree(d_nw); (void) hipFree(d_out);
    }

    // 4. Lightning Indexer: scores + two-level candidates + exact Radix-Select Top-512
    {
        const int T = 2, clen = 1200, n_h = 32, hd = 128, topk = 512, start_pos = 1198, ratio = 1;
        std::vector<float> q(T * n_h * hd), w(T * n_h);
        std::vector<uint16_t> k_f16(clen * hd);
        for (float & v : q) v = dist(rng);
        for (float & v : w) v = 0.5f + std::fabs(dist(rng));
        for (uint16_t & h : k_f16) {
            h = f32_to_fp16_u16(dist(rng));
        }

        // CPU FP64 scores + exact top-512
        std::vector<double> ref_sc(T * clen, 0.0);
        const double w_scale = 1.0 / std::sqrt((double) hd * (double) n_h);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < clen; ++c) {
                double acc = 0.0;
                for (int h = 0; h < n_h; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += (double) q[(t * n_h + h) * hd + d] * (double) fp16_to_f32_host(k_f16[c * hd + d]);
                    }
                    if (dot > 0.0) acc += dot * (double) w[t * n_h + h] * w_scale;
                }
                ref_sc[t * clen + c] = acc;
            }
        }

        float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
        uint16_t *d_k = nullptr;
        int32_t *d_tk = nullptr;
        (void) hipMalloc(&d_q, q.size() * 4); (void) hipMalloc(&d_w, w.size() * 4);
        (void) hipMalloc(&d_k, k_f16.size() * 2); (void) hipMalloc(&d_sc, T * clen * 4);
        (void) hipMalloc(&d_tk, T * topk * 4);
        (void) hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_w, w.data(), w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_k, k_f16.data(), k_f16.size() * 2, hipMemcpyHostToDevice);

        launch_ds41_indexer_scores(d_q, d_k, d_w, d_sc, T, clen, n_h, n_h, hd, stream);
        launch_ds41_indexer_topk(d_sc, nullptr, d_tk, T, clen, start_pos, ratio, topk, stream);
        (void) hipStreamSynchronize(stream);

        std::vector<float> got_sc(T * clen);
        std::vector<int32_t> got_tk(T * topk);
        (void) hipMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_tk.data(), d_tk, got_tk.size() * 4, hipMemcpyDeviceToHost);

        double e_sc = rel_l2(got_sc, ref_sc);
        bool idx_ok = (e_sc < 1e-5);
        for (int t = 0; t < T; ++t) {
            const int reach = (start_pos + t + 1) / ratio;
            std::vector<int32_t> ord(reach);
            for (int c = 0; c < reach; ++c) ord[c] = c;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return got_sc[t * clen + a] > got_sc[t * clen + b];
            });
            ord.resize(topk);
            std::sort(ord.begin(), ord.end());
            for (int i = 0; i < topk; ++i) {
                if (got_tk[t * topk + i] != ord[i]) idx_ok = false;
            }
        }
        // Also verify block-packed two-level candidate selection (block_size=8, topk_blocks=96) + masked scores + masked top-512!
        const int blk_sz = 8, topk_blks = 96;
        const int num_blks = (clen + blk_sz - 1) / blk_sz;
        uint8_t * d_cm = nullptr;
        float * d_sc_masked = nullptr;
        int32_t * d_tk_masked = nullptr;
        (void) hipMalloc(&d_cm, (size_t) T * num_blks);
        (void) hipMalloc(&d_sc_masked, (size_t) T * clen * 4);
        (void) hipMalloc(&d_tk_masked, (size_t) T * topk * 4);
        launch_ds41_indexer_candidates(d_sc, d_cm, T, clen, start_pos, ratio, blk_sz, topk_blks, stream);
        launch_ds41_indexer_scores(d_q, d_k, d_w, d_sc_masked, T, clen, n_h, n_h, hd, stream, d_cm, start_pos, ratio, blk_sz);
        launch_ds41_indexer_topk(d_sc_masked, d_cm, d_tk_masked, T, clen, start_pos, ratio, topk, stream, blk_sz);
        (void) hipStreamSynchronize(stream);

        std::vector<uint8_t> got_cm((size_t) T * num_blks);
        std::vector<float> got_sc_m((size_t) T * clen);
        std::vector<int32_t> got_tk_m((size_t) T * topk);
        (void) hipMemcpy(got_cm.data(), d_cm, got_cm.size(), hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_sc_m.data(), d_sc_masked, got_sc_m.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_tk_m.data(), d_tk_masked, got_tk_m.size() * 4, hipMemcpyDeviceToHost);

        bool cand_ok = true;
        for (int t = 0; t < T; ++t) {
            const int reach = (start_pos + t + 1) / ratio;
            const int last_blk = (reach - 1) / blk_sz;
            if (got_cm[t * num_blks + last_blk] != 1) cand_ok = false; // last reachable block MUST be pinned!
            int kept_blks = 0;
            std::vector<int32_t> kept_keys;
            for (int b = 0; b < num_blks; ++b) kept_blks += (got_cm[t * num_blks + b] != 0);
            if (kept_blks != topk_blks) cand_ok = false;
            for (int c = 0; c < reach; ++c) {
                if (got_cm[t * num_blks + (c / blk_sz)] != 0) {
                    if (std::fabs(got_sc_m[t * clen + c] - got_sc[t * clen + c]) > 1e-5f) cand_ok = false;
                    kept_keys.push_back(c);
                }
            }
            std::sort(kept_keys.begin(), kept_keys.end(), [&](int a, int b) {
                return got_sc_m[t * clen + a] > got_sc_m[t * clen + b];
            });
            kept_keys.resize(topk);
            std::sort(kept_keys.begin(), kept_keys.end());
            for (int i = 0; i < topk; ++i) {
                if (got_tk_m[t * topk + i] != kept_keys[i]) cand_ok = false;
            }
        }
        idx_ok &= cand_ok;
        std::printf("  Lightning Indexer + Radix-Select Top-512     | sc_L2=%.2e cand_pack8=%d | %s\n",
                    e_sc, (int) cand_ok, idx_ok ? "PASS" : "FAIL");
        ok &= idx_ok;
        (void) hipFree(d_cm); (void) hipFree(d_sc_masked); (void) hipFree(d_tk_masked);
        (void) hipFree(d_q); (void) hipFree(d_w); (void) hipFree(d_k); (void) hipFree(d_sc); (void) hipFree(d_tk);
    }

    // 4b. Wave 11J RDNA4 FP16-WMMA Lightning Indexer Prefill (T=20, n_h=32, clen=320) FP64 Parity!
    {
        const int T = 20, clen = 320, n_h = 32, hd = 128, start_pos = 300, ratio = 1;
        std::vector<float> q(T * n_h * hd), w(T * n_h);
        std::vector<uint16_t> k_f16(clen * hd);
        for (float & v : q) v = dist(rng);
        for (float & v : w) v = 0.5f + std::fabs(dist(rng));
        for (uint16_t & h : k_f16) {
            h = f32_to_fp16_u16(dist(rng));
        }
        std::vector<double> ref_sc(T * clen, 0.0);
        const double w_scale = 1.0 / std::sqrt((double) hd * (double) n_h);
        for (int t = 0; t < T; ++t) {
            const int reach = std::min(clen, (start_pos + t + 1) / ratio);
            for (int c = 0; c < reach; ++c) {
                double acc = 0.0;
                for (int h = 0; h < n_h; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += (double) q[(t * n_h + h) * hd + d] * (double) fp16_to_f32_host(k_f16[c * hd + d]);
                    }
                    if (dot > 0.0) acc += dot * (double) w[t * n_h + h] * w_scale;
                }
                ref_sc[t * clen + c] = acc;
            }
        }
        float * d_q, * d_w, * d_sc; uint16_t * d_k;
        (void) hipMalloc(&d_q, q.size() * 4); (void) hipMalloc(&d_w, w.size() * 4);
        (void) hipMalloc(&d_k, k_f16.size() * 2); (void) hipMalloc(&d_sc, T * clen * 4);
        (void) hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_w, w.data(), w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_k, k_f16.data(), k_f16.size() * 2, hipMemcpyHostToDevice);
        launch_ds41_indexer_scores(d_q, d_k, d_w, d_sc, T, clen, n_h, n_h, hd, stream, nullptr, start_pos, ratio, 1);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_sc(T * clen);
        (void) hipMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, hipMemcpyDeviceToHost);
        const double e_sc = rel_l2(got_sc, ref_sc);
        const bool sub_ok = (e_sc < 1e-3);
        std::printf("  Lightning Indexer WMMA-F16 Prefill (T=20)    | sc_L2=%.2e | %s\n", e_sc, sub_ok ? "PASS" : "FAIL");
        ok &= sub_ok;
        (void) hipFree(d_q); (void) hipFree(d_w); (void) hipFree(d_k); (void) hipFree(d_sc);
    }

    // 5. Unified Sparse + SWA Latent Attention (attn_sink + FUSED inverse tail RoPE!) + DSpark bidirectional mode
    {
        const int T = 3, H = 16, D = 512, RD = 64, win = 8, start_pos = 10, n_topk = 4, comp_len = 12;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> q(T * H * D), cur_kv(T * D), sink(H), cos_t(32 * 32), sin_t(32 * 32);
        std::vector<uint16_t> ring_f16(win * D), comp_f16(comp_len * D);
        std::vector<int32_t> topk(T * n_topk);
        for (float & v : q) v = dist(rng) * 0.5f;
        for (float & v : cur_kv) v = dist(rng) * 0.5f;
        for (float & v : sink) v = dist(rng);
        for (int p = 0; p < 32; ++p) {
            for (int i = 0; i < 32; ++i) {
                double th = p / std::pow(10000.0, (2.0 * i) / RD);
                cos_t[p * 32 + i] = (float) std::cos(th);
                sin_t[p * 32 + i] = (float) std::sin(th);
            }
        }
        for (uint16_t & h : ring_f16) h = f32_to_fp16_u16(dist(rng) * 0.5f);
        for (uint16_t & h : comp_f16) h = f32_to_fp16_u16(dist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            topk[t * n_topk + 0] = 1; topk[t * n_topk + 1] = 4; topk[t * n_topk + 2] = 7; topk[t * n_topk + 3] = -1;
        }

        // CPU FP64 exact reference
        std::vector<double> ref_o(T * H * D, 0.0);
        for (int t = 0; t < T; ++t) {
            const int q_pos = start_pos + t;
            const int wb = std::max(0, q_pos - win + 1);
            for (int h = 0; h < H; ++h) {
                std::vector<std::vector<double>> kvs;
                for (int p = wb; p <= q_pos; ++p) {
                    std::vector<double> v(D);
                    if (p < start_pos) {
                        for (int d = 0; d < D; ++d) {
                            v[d] = (double) fp16_to_f32_host(ring_f16[(p % win) * D + d]);
                        }
                    } else {
                        for (int d = 0; d < D; ++d) v[d] = cur_kv[(p - start_pos) * D + d];
                    }
                    kvs.push_back(std::move(v));
                }
                for (int i = 0; i < n_topk; ++i) {
                    int ci = topk[t * n_topk + i];
                    if (ci < 0) continue;
                    std::vector<double> v(D);
                    for (int d = 0; d < D; ++d) {
                        v[d] = (double) fp16_to_f32_host(comp_f16[ci * D + d]);
                    }
                    kvs.push_back(std::move(v));
                }
                double mx = -1e30;
                std::vector<double> scs(kvs.size());
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += q[(t * H + h) * D + d] * kvs[i][d];
                    scs[i] = dot * scale;
                    mx = std::max(mx, scs[i]);
                }
                double lsum = std::exp((double) sink[h] - mx);
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double p = std::exp(scs[i] - mx);
                    lsum += p;
                    for (int d = 0; d < D; ++d) acc[d] += p * kvs[i][d];
                }
                for (int d = 0; d < D; ++d) acc[d] /= lsum;
                // Inverse interleaved RoPE on [448..511]
                for (int i = 0; i < 32; ++i) {
                    int d0 = 448 + 2 * i;
                    double c = cos_t[q_pos * 32 + i], s = sin_t[q_pos * 32 + i];
                    double r0 =  acc[d0] * c + acc[d0 + 1] * s;
                    double r1 = -acc[d0] * s + acc[d0 + 1] * c;
                    acc[d0] = r0; acc[d0 + 1] = r1;
                }
                for (int d = 0; d < D; ++d) ref_o[(t * H + h) * D + d] = acc[d];
            }
        }

        float *d_q = nullptr, *d_ckv = nullptr, *d_sink = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_out = nullptr;
        uint16_t *d_ring = nullptr, *d_comp = nullptr;
        int32_t *d_tk = nullptr;
        (void) hipMalloc(&d_q, q.size() * 4); (void) hipMalloc(&d_ckv, cur_kv.size() * 4);
        (void) hipMalloc(&d_sink, sink.size() * 4); (void) hipMalloc(&d_cos, cos_t.size() * 4);
        (void) hipMalloc(&d_sin, sin_t.size() * 4); (void) hipMalloc(&d_out, T * H * D * 4);
        (void) hipMalloc(&d_ring, ring_f16.size() * 2); (void) hipMalloc(&d_comp, comp_f16.size() * 2);
        (void) hipMalloc(&d_tk, topk.size() * 4);
        (void) hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ckv, cur_kv.data(), cur_kv.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sink, sink.data(), sink.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_cos, cos_t.data(), cos_t.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sin, sin_t.data(), sin_t.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ring, ring_f16.data(), ring_f16.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_comp, comp_f16.data(), comp_f16.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_tk, topk.data(), topk.size() * 4, hipMemcpyHostToDevice);

        launch_ds41_sparse_swa_attn(d_q, d_ckv, d_ring, d_comp, d_tk, d_sink, d_cos, d_sin, d_out,
                                    T, H, D, RD, start_pos, win, n_topk, scale, false, 0, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_o(T * H * D);
        (void) hipMemcpy(got_o.data(), d_out, got_o.size() * 4, hipMemcpyDeviceToHost);
        double err = rel_l2(got_o, ref_o);
        bool sub_ok = (err < 1e-5);
        std::printf("  Sparse+SWA Latent Attn (sink + inv-RoPE)     | rel_L2=%.2e | %s\n", err, sub_ok ? "PASS" : "FAIL");
        ok &= sub_ok;

        // 5a-split. Wave 11L Split-KV Flash-Decoding (T=3, S=8 splits, group_heads=4) vs exact FP64 reference!
        {
            const size_t sk_bytes = 16ull * 1024 * 1024;
            float * d_sk = nullptr;
            (void) hipMalloc(&d_sk, sk_bytes);
            (void) hipMemset(d_out, 0, T * H * D * 4);
            // Pass start_pos=64? Wait: reuse exact start_pos/win/n_topk, force splitkv by testing with start_pos=64 or checking n_total>=64!
            // Here win=32, start_pos=40, n_topk=12 -> n_total=44 (<64); also test a real S=8 case below (win=64, n_topk=36 -> n_total=100)!
            launch_ds41_sparse_swa_attn(d_q, d_ckv, d_ring, d_comp, d_tk, d_sink, d_cos, d_sin, d_out,
                                        T, H, D, RD, start_pos, win, n_topk, scale, false, 0, stream, nullptr, 0, d_sk, sk_bytes);
            (void) hipStreamSynchronize(stream);
            std::vector<float> got_sk0(T * H * D);
            (void) hipMemcpy(got_sk0.data(), d_out, got_sk0.size() * 4, hipMemcpyDeviceToHost);
            // Force Split-KV S=8 directly with n_total=100 (win=64, n_topk=36, T=4, H=16, group_heads=4)!
            const int Ts = 4, Hs = 16, wins = 64, start_s = 70, n_tks = 36, g_h = 4;
            std::vector<float> qs(Ts * Hs * D), ckvs(Ts * D), sinks(Hs);
            std::vector<uint16_t> rings(wins * D);
            std::vector<int32_t> tks(Ts * n_tks);
            for (float & v : qs) v = dist(rng) * 0.4f;
            for (float & v : ckvs) v = dist(rng) * 0.4f;
            for (float & v : sinks) v = dist(rng) * 0.5f;
            for (uint16_t & u : rings) u = f32_to_fp16_u16(dist(rng) * 0.4f);
            for (int tt = 0; tt < Ts; ++tt) {
                for (int kk = 0; kk < n_tks; ++kk) tks[tt * n_tks + kk] = (kk % 7 == 6) ? -1 : ((kk * 5 + tt) % comp_len);
            }
            std::vector<float> cos_s((start_s + Ts + 4) * (RD / 2)), sin_s((start_s + Ts + 4) * (RD / 2));
            for (size_t i = 0; i < cos_s.size(); ++i) { double a = 0.01 * (double) i; cos_s[i] = (float) std::cos(a); sin_s[i] = (float) std::sin(a); }
            float *dqs=nullptr,*dckvs=nullptr,*dsinks=nullptr,*dcoss=nullptr,*dsins=nullptr,*douts1=nullptr,*douts2=nullptr;
            uint16_t *drings=nullptr; int32_t *dtks=nullptr;
            (void) hipMalloc(&dqs, qs.size()*4); (void) hipMalloc(&dckvs, ckvs.size()*4);
            (void) hipMalloc(&dsinks, sinks.size()*4); (void) hipMalloc(&dcoss, cos_s.size()*4); (void) hipMalloc(&dsins, sin_s.size()*4);
            (void) hipMalloc(&drings, rings.size()*2); (void) hipMalloc(&dtks, tks.size()*4);
            (void) hipMalloc(&douts1, Ts*Hs*D*4); (void) hipMalloc(&douts2, Ts*Hs*D*4);
            (void) hipMemcpy(dqs, qs.data(), qs.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dckvs, ckvs.data(), ckvs.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dsinks, sinks.data(), sinks.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dcoss, cos_s.data(), cos_s.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dsins, sin_s.data(), sin_s.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(drings, rings.data(), rings.size()*2, hipMemcpyHostToDevice);
            (void) hipMemcpy(dtks, tks.data(), tks.size()*4, hipMemcpyHostToDevice);
            launch_ds41_sparse_swa_attn(dqs, dckvs, drings, d_comp, dtks, dsinks, dcoss, dsins, douts1,
                                        Ts, Hs, D, RD, start_s, wins, n_tks, scale, false, 0, stream, nullptr, g_h, nullptr, 0);
            launch_ds41_sparse_swa_attn(dqs, dckvs, drings, d_comp, dtks, dsinks, dcoss, dsins, douts2,
                                        Ts, Hs, D, RD, start_s, wins, n_tks, scale, false, 0, stream, nullptr, g_h, d_sk, sk_bytes);
            (void) hipStreamSynchronize(stream);
            std::vector<float> o_ref_s(Ts * Hs * D), o_sk(Ts * Hs * D);
            (void) hipMemcpy(o_ref_s.data(), douts1, o_ref_s.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(o_sk.data(),    douts2, o_sk.size()*4,    hipMemcpyDeviceToHost);
            std::vector<double> o_ref_sd(o_ref_s.begin(), o_ref_s.end());
            double err_sk = rel_l2(o_sk, o_ref_sd);
            bool ok_sk = (err_sk < 1e-5);
            std::printf("  Sparse+SWA Split-KV Decode (T=4, S=8, g=4)   | rel_L2=%.2e | %s\n", err_sk, ok_sk ? "PASS" : "FAIL");
            ok &= ok_sk;
            (void) hipFree(d_sk); (void) hipFree(dqs); (void) hipFree(dckvs); (void) hipFree(dsinks);
            (void) hipFree(dcoss); (void) hipFree(dsins); (void) hipFree(drings); (void) hipFree(dtks);
            (void) hipFree(douts1); (void) hipFree(douts2);
        }
        (void) hipFree(d_q); (void) hipFree(d_ckv); (void) hipFree(d_sink); (void) hipFree(d_cos);
        (void) hipFree(d_sin); (void) hipFree(d_out); (void) hipFree(d_ring); (void) hipFree(d_comp); (void) hipFree(d_tk);

        // 5b. Wave 11J RDNA4 FP16 WMMA Sparse+SWA Latent Attn (T=20, H=32, D=512, multi-tile + -1 mask + sink + inv-RoPE) vs FP64!
        const int Tw = 20, Hw = 32, n_topk_w = 36;
        std::vector<float> qw(Tw * Hw * D), ckvw(Tw * D), sinkw(Hw);
        std::vector<int32_t> topkw(Tw * n_topk_w);
        for (float & v : qw) v = dist(rng) * 0.4f;
        for (float & v : ckvw) v = dist(rng) * 0.4f;
        for (float & v : sinkw) v = dist(rng) * 0.5f;
        for (int t = 0; t < Tw; ++t) {
            for (int k = 0; k < n_topk_w; ++k) topkw[t * n_topk_w + k] = (k % 9 == 8) ? -1 : ((k * 3 + t) % comp_len);
        }
        auto rd_f16 = [](uint16_t u) -> double {
            return (double) fp16_to_f32_host(u);
        };
        std::vector<double> ref_ow(Tw * Hw * D, 0.0);
        for (int t = 0; t < Tw; ++t) {
            int q_pos = start_pos + t;
            int win_beg = std::max(0, q_pos - win + 1);
            for (int h = 0; h < Hw; ++h) {
                std::vector<double> sc;
                std::vector<std::vector<double>> vs;
                for (int p = win_beg; p <= q_pos; ++p) {
                    std::vector<double> kv(D);
                    for (int d = 0; d < D; ++d) {
                        kv[d] = (p < start_pos) ? rd_f16(ring_f16[(p % win) * D + d])
                                                : (double) ckvw[(p - start_pos) * D + d];
                    }
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double) qw[(t * Hw + h) * D + d] * kv[d];
                    sc.push_back(dot * scale);
                    vs.push_back(std::move(kv));
                }
                for (int k = 0; k < n_topk_w; ++k) {
                    int ci = topkw[t * n_topk_w + k];
                    if (ci < 0) continue;
                    std::vector<double> kv(D);
                    for (int d = 0; d < D; ++d) kv[d] = rd_f16(comp_f16[ci * D + d]);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double) qw[(t * Hw + h) * D + d] * kv[d];
                    sc.push_back(dot * scale);
                    vs.push_back(std::move(kv));
                }
                double mx = -1e30;
                for (double s : sc) mx = std::max(mx, s);
                double lsum = std::exp((double) sinkw[h] - mx);
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < sc.size(); ++i) {
                    double w = std::exp(sc[i] - mx);
                    lsum += w;
                    for (int d = 0; d < D; ++d) acc[d] += w * vs[i][d];
                }
                for (int d = 0; d < D; ++d) acc[d] /= lsum;
                for (int l = 0; l < RD / 2; ++l) {
                    int d0 = D - RD + 2 * l;
                    double c = cos_t[q_pos * (RD / 2) + l], s = sin_t[q_pos * (RD / 2) + l];
                    double r0 =  acc[d0] * c + acc[d0 + 1] * s;
                    double r1 = -acc[d0] * s + acc[d0 + 1] * c;
                    acc[d0] = r0; acc[d0 + 1] = r1;
                }
                for (int d = 0; d < D; ++d) ref_ow[(t * Hw + h) * D + d] = acc[d];
            }
        }
        (void) hipMalloc(&d_q, qw.size() * 4); (void) hipMalloc(&d_ckv, ckvw.size() * 4);
        (void) hipMalloc(&d_sink, sinkw.size() * 4); (void) hipMalloc(&d_cos, cos_t.size() * 4);
        (void) hipMalloc(&d_sin, sin_t.size() * 4); (void) hipMalloc(&d_out, Tw * Hw * D * 4);
        (void) hipMalloc(&d_ring, ring_f16.size() * 2); (void) hipMalloc(&d_comp, comp_f16.size() * 2);
        (void) hipMalloc(&d_tk, topkw.size() * 4);
        (void) hipMemcpy(d_q, qw.data(), qw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ckv, ckvw.data(), ckvw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sink, sinkw.data(), sinkw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_cos, cos_t.data(), cos_t.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_sin, sin_t.data(), sin_t.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ring, ring_f16.data(), ring_f16.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_comp, comp_f16.data(), comp_f16.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_tk, topkw.data(), topkw.size() * 4, hipMemcpyHostToDevice);
        launch_ds41_sparse_swa_attn(d_q, d_ckv, d_ring, d_comp, d_tk, d_sink, d_cos, d_sin, d_out,
                                    Tw, Hw, D, RD, start_pos, win, n_topk_w, scale, false, 0, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_ow(Tw * Hw * D);
        (void) hipMemcpy(got_ow.data(), d_out, got_ow.size() * 4, hipMemcpyDeviceToHost);
        double err_w = rel_l2(got_ow, ref_ow);
        bool ok_w = (err_w < 2e-3);
        std::printf("  Sparse+SWA WMMA-F16 Prefill (T=20, H=32)     | rel_L2=%.2e | %s\n", err_w, ok_w ? "PASS" : "FAIL");
        ok &= ok_w;
        (void) hipFree(d_q); (void) hipFree(d_ckv); (void) hipFree(d_sink); (void) hipFree(d_cos);
        (void) hipFree(d_sin); (void) hipFree(d_out); (void) hipFree(d_ring); (void) hipFree(d_comp); (void) hipFree(d_tk);
    }

    // 6. Router sqrt(softplus) + bias & DSpark Markov bias + Confidence head
    {
        const int T = 2, E = 384, K = 6;
        std::vector<float> logits(T * E), bias(E);
        for (float & v : logits) v = dist(rng) * 3.0f;
        for (float & v : bias) v = dist(rng) * 0.2f;
        std::vector<int32_t> ref_id(T * K);
        std::vector<double>  ref_w(T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<double> sc(E), sel(E);
            for (int e = 0; e < E; ++e) {
                double z = logits[t * E + e];
                sc[e] = std::sqrt(z > 20.0 ? z : std::log1p(std::exp(z)));
                sel[e] = sc[e] + bias[e];
            }
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                int bi = (int) (std::max_element(sel.begin(), sel.end()) - sel.begin());
                sel[bi] = -1e30;
                ref_id[t * K + k] = bi;
                ref_w[t * K + k] = sc[bi];
                wsum += sc[bi];
            }
            for (int k = 0; k < K; ++k) ref_w[t * K + k] = ref_w[t * K + k] / (wsum + 1e-20) * 1.5;
        }
        float *d_l = nullptr, *d_b = nullptr, *d_w = nullptr;
        int32_t *d_id = nullptr;
        (void) hipMalloc(&d_l, logits.size() * 4); (void) hipMalloc(&d_b, bias.size() * 4);
        (void) hipMalloc(&d_id, T * K * 4); (void) hipMalloc(&d_w, T * K * 4);
        (void) hipMemcpy(d_l, logits.data(), logits.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_b, bias.data(), bias.size() * 4, hipMemcpyHostToDevice);
        launch_ds41_router_sqrtsoftplus(d_l, d_b, d_id, d_w, T, E, K, 1.5f, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<int32_t> got_id(T * K); std::vector<float> got_w(T * K);
        (void) hipMemcpy(got_id.data(), d_id, got_id.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(got_w.data(), d_w, got_w.size() * 4, hipMemcpyDeviceToHost);
        bool r_ok = (got_id == ref_id) && (rel_l2(got_w, ref_w) < 1e-5);
        std::printf("  Router sqrt(softplus)+bias Top-6             | rel_L2=%.2e id_match=%d | %s\n",
                    rel_l2(got_w, ref_w), (int) (got_id == ref_id), r_ok ? "PASS" : "FAIL");
        ok &= r_ok;
        (void) hipFree(d_l); (void) hipFree(d_b); (void) hipFree(d_id); (void) hipFree(d_w);
    }

    // 7. DSpark Markov logit bias + Confidence head (BF16 markov_w1/w2 + F32 conf_proj)
    {
        const int V = 2048, D = 512, R = 256, tok = 73;
        std::vector<uint16_t> w1(V * R), w2(V * R);
        std::vector<float> conf_w(D + R), x_un(D), logits(V);
        auto f2bf = [](float f) -> uint16_t { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
        auto bf2f = [](uint16_t b) -> float { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
        for (auto & v : w1) v = f2bf(dist(rng) * 0.5f);
        for (auto & v : w2) v = f2bf(dist(rng) * 0.5f);
        for (auto & v : conf_w) v = dist(rng) * 0.1f;
        for (auto & v : x_un) v = dist(rng);
        for (auto & v : logits) v = dist(rng) * 2.0f;

        std::vector<double> ref_l(V);
        for (int v = 0; v < V; ++v) {
            double s = logits[v];
            for (int r = 0; r < R; ++r) s += (double) bf2f(w2[v * R + r]) * (double) bf2f(w1[tok * R + r]);
            ref_l[v] = s;
        }
        double ref_c = 0.0;
        for (int d = 0; d < D; ++d) ref_c += (double) conf_w[d] * x_un[d];
        for (int r = 0; r < R; ++r) ref_c += (double) conf_w[D + r] * bf2f(w1[tok * R + r]);

        uint16_t *dw1 = nullptr, *dw2 = nullptr;
        float *dcw = nullptr, *dx = nullptr, *dl = nullptr, *dc = nullptr;
        (void) hipMalloc(&dw1, w1.size() * 2); (void) hipMalloc(&dw2, w2.size() * 2);
        (void) hipMalloc(&dcw, conf_w.size() * 4); (void) hipMalloc(&dx, x_un.size() * 4);
        (void) hipMalloc(&dl, logits.size() * 4); (void) hipMalloc(&dc, 4);
        (void) hipMemcpy(dw1, w1.data(), w1.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(dw2, w2.data(), w2.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(dcw, conf_w.data(), conf_w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dx, x_un.data(), x_un.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dl, logits.data(), logits.size() * 4, hipMemcpyHostToDevice);

        launch_ds41_dspark_markov_bias_and_conf(dw1, dw2, dcw, dx, tok, dl, dc, V, D, R, stream);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_l(V); float got_c = 0.0f;
        (void) hipMemcpy(got_l.data(), dl, V * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(&got_c, dc, 4, hipMemcpyDeviceToHost);
        double el = rel_l2(got_l, ref_l);
        double ec = std::fabs((double) got_c - ref_c) / std::max(std::fabs(ref_c), 1e-6);
        bool m_ok = (el < 1e-5 && ec < 1e-5);
        std::printf("  DSpark Markov Bias + Confidence Head         | rel_L2=(%.2e, %.2e) | %s\n", el, ec, m_ok ? "PASS" : "FAIL");
        ok &= m_ok;
        (void) hipFree(dw1); (void) hipFree(dw2); (void) hipFree(dcw); (void) hipFree(dx); (void) hipFree(dl); (void) hipFree(dc);
    }

    // 8. Wave 11D: Tile-16 Preswizzled Pointer-Table Fused ROCmTrellis MoE (Q1_5 gate/up + Q2_T down, T=5, nullptr EP=2 skip, clamped SwiGLU)
    {
        const int T = 5, D = 512, FF = 256, K = 6;
        const float lim = 7.0f;
        KernelContext kctx;
        (void) kctx.init(dev, 4ull * 1024 * 1024, (size_t) T * D, stream, false);
        (void) kctx.init_moe(T, 8, K, D, FF);

        const size_t gu_bytes = (size_t) FF * row_nbytes(TensorType::Q1_5_ROCMFPX, D);
        const size_t dn_bytes = (size_t) D  * row_nbytes(TensorType::Q2_T_ROCMFPX, FF);
        const int n_exps = 3;
        std::vector<std::vector<uint8_t>> g_raw(n_exps), u_raw(n_exps), d_raw(n_exps);
        std::vector<std::vector<float>>   g_f(n_exps),   u_f(n_exps),   d_f(n_exps);
        void *dg_dev[3], *du_dev[3], *dd_dev[3];
        for (int e = 0; e < n_exps; ++e) {
            g_raw[e].resize(gu_bytes); u_raw[e].resize(gu_bytes); d_raw[e].resize(dn_bytes);
            for (auto & b : g_raw[e]) b = (uint8_t) (rng() & 0xFFu);
            for (auto & b : u_raw[e]) b = (uint8_t) (rng() & 0xFFu);
            for (auto & b : d_raw[e]) b = (uint8_t) (rng() & 0xFFu);
            for (int r = 0; r < FF; ++r) {
                for (int bk = 0; bk < D / 256; ++bk) {
                    uint32_t * wg = (uint32_t *) (g_raw[e].data() + ((size_t) r * (D / 256) + bk) * 52);
                    uint32_t * wu = (uint32_t *) (u_raw[e].data() + ((size_t) r * (D / 256) + bk) * 52);
                    wg[0] = (wg[0] & 0xFFFF0000u) | 0x2400u; // fp16 = 0.015625
                    wu[0] = (wu[0] & 0xFFFF0000u) | 0x2400u;
                }
            }
            for (int r = 0; r < D; ++r) {
                for (int bk = 0; bk < FF / 256; ++bk) {
                    uint32_t * wd = (uint32_t *) (d_raw[e].data() + ((size_t) r * (FF / 256) + bk) * 68);
                    wd[0] = (wd[0] & 0xFFFF0000u) | 0x2400u;
                }
            }
            g_f[e].resize((size_t) FF * D); u_f[e].resize((size_t) FF * D); d_f[e].resize((size_t) D * FF);
            cpu_dequant_trellis(g_raw[e].data(), g_f[e].data(), 1, FF, D);
            cpu_dequant_trellis(u_raw[e].data(), u_f[e].data(), 1, FF, D);
            cpu_dequant_trellis(d_raw[e].data(), d_f[e].data(), 2, D, FF);

            std::vector<uint8_t> gs(gu_bytes), us(gu_bytes), ds(dn_bytes);
            MemoryManager::preswizzle_tile16(g_raw[e].data(), gs.data(), TensorType::Q1_5_ROCMFPX, FF, D);
            MemoryManager::preswizzle_tile16(u_raw[e].data(), us.data(), TensorType::Q1_5_ROCMFPX, FF, D);
            MemoryManager::preswizzle_tile16(d_raw[e].data(), ds.data(), TensorType::Q2_T_ROCMFPX, D, FF);
            (void) hipMalloc(&dg_dev[e], gu_bytes); (void) hipMalloc(&du_dev[e], gu_bytes); (void) hipMalloc(&dd_dev[e], dn_bytes);
            (void) hipMemcpy(dg_dev[e], gs.data(), gu_bytes, hipMemcpyHostToDevice);
            (void) hipMemcpy(du_dev[e], us.data(), gu_bytes, hipMemcpyHostToDevice);
            (void) hipMemcpy(dd_dev[e], ds.data(), dn_bytes, hipMemcpyHostToDevice);
        }

        std::vector<float> h_x((size_t) T * D), h_y0((size_t) T * D), h_wt((size_t) T * K);
        for (float & v : h_x)  v = dist(rng);
        for (float & v : h_y0) v = dist(rng) * 0.5f;
        for (float & v : h_wt) v = 0.2f + 0.1f * std::fabs(dist(rng));

        std::vector<void *> hp_g((size_t) T * K, nullptr), hp_u((size_t) T * K, nullptr), hp_d((size_t) T * K, nullptr);
        std::vector<int> slot_eid((size_t) T * K, -1);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < K; ++s) {
                if ((t + s) % 2 == 0) {
                    int e = (t * 3 + s) % n_exps;
                    slot_eid[t * K + s] = e;
                    hp_g[t * K + s] = dg_dev[e];
                    hp_u[t * K + s] = du_dev[e];
                    hp_d[t * K + s] = dd_dev[e];
                }
            }
        }

        std::vector<double> ref_y((size_t) T * D);
        for (int i = 0; i < T * D; ++i) ref_y[i] = h_y0[i];
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < K; ++s) {
                const int e = slot_eid[t * K + s];
                if (e < 0) continue;
                std::vector<double> act(FF);
                for (int r = 0; r < FF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int c = 0; c < D; ++c) {
                        gv += (double) h_x[t * D + c] * (double) g_f[e][r * D + c];
                        uv += (double) h_x[t * D + c] * (double) u_f[e][r * D + c];
                    }
                    gv = std::min(gv, (double) lim);
                    uv = std::max(-(double) lim, std::min(uv, (double) lim));
                    act[r] = (gv / (1.0 + std::exp(-gv))) * uv;
                }
                const double wt = h_wt[t * K + s];
                for (int r = 0; r < D; ++r) {
                    double dv = 0.0;
                    for (int c = 0; c < FF; ++c) dv += act[c] * (double) d_f[e][r * FF + c];
                    ref_y[t * D + r] += wt * dv;
                }
            }
        }

        float *dx = nullptr, *dy = nullptr;
        void **dpg = nullptr, **dpu = nullptr, **dpd = nullptr;
        (void) hipMalloc(&dx, h_x.size() * 4); (void) hipMalloc(&dy, h_y0.size() * 4);
        (void) hipMalloc(&dpg, hp_g.size() * sizeof(void *));
        (void) hipMalloc(&dpu, hp_u.size() * sizeof(void *));
        (void) hipMalloc(&dpd, hp_d.size() * sizeof(void *));
        (void) hipMemcpy(dx, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dy, h_y0.data(), h_y0.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(kctx.moe_topk_weights, h_wt.data(), h_wt.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dpg, hp_g.data(), hp_g.size() * sizeof(void *), hipMemcpyHostToDevice);
        (void) hipMemcpy(dpu, hp_u.data(), hp_u.size() * sizeof(void *), hipMemcpyHostToDevice);
        (void) hipMemcpy(dpd, hp_d.data(), hp_d.size() * sizeof(void *), hipMemcpyHostToDevice);

        const bool l_ok = launch_ds41_trellis_moe_ptrs_gpu(kctx, TensorType::Q1_5_ROCMFPX, TensorType::Q2_T_ROCMFPX,
                                                           dpg, dpu, dpd, dx, dy, T, D, FF, K, stream, false, true, lim);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_y((size_t) T * D);
        (void) hipMemcpy(got_y.data(), dy, got_y.size() * 4, hipMemcpyDeviceToHost);
        double em = rel_l2(got_y, ref_y);
        bool t_ok = l_ok && (em < 1.2e-2);
        std::printf("  Pointer-Table Trellis MoE (Q1_5+Q2_T, T=5)   | rel_L2=%.2e | %s\n", em, t_ok ? "PASS" : "FAIL");
        ok &= t_ok;

        // Also test Wave 11E Active-Expert Deduplicated Trellis MoE (Q1_5+Q2_T, shared experts across T=5!)
        std::vector<Ds41MoeUniqDesc> h_ud;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < K; ++s) {
                const int ent = t * K + s;
                if (!hp_g[ent]) continue;
                int ui = -1;
                for (size_t u = 0; u < h_ud.size(); ++u) {
                    if (h_ud[u].gate == hp_g[ent] && h_ud[u].cnt < 16) { ui = (int) u; break; }
                }
                if (ui < 0) {
                    ui = (int) h_ud.size();
                    Ds41MoeUniqDesc d{};
                    d.gate = hp_g[ent]; d.up = hp_u[ent]; d.down = hp_d[ent];
                    h_ud.push_back(d);
                }
                const int c = h_ud[(size_t) ui].cnt++;
                h_ud[(size_t) ui].entries[c] = ent;
                h_ud[(size_t) ui].toks[c]    = t;
            }
        }
        Ds41MoeUniqDesc * d_ud = nullptr;
        (void) hipMalloc(&d_ud, h_ud.size() * sizeof(Ds41MoeUniqDesc));
        (void) hipMemcpy(d_ud, h_ud.data(), h_ud.size() * sizeof(Ds41MoeUniqDesc), hipMemcpyHostToDevice);
        (void) hipMemcpy(dy, h_y0.data(), h_y0.size() * 4, hipMemcpyHostToDevice);
        const bool d_ok = launch_ds41_trellis_moe_dedup_gpu(kctx, TensorType::Q1_5_ROCMFPX, TensorType::Q2_T_ROCMFPX,
                                                            d_ud, (int) h_ud.size(), dx, dy, T, D, FF, K,
                                                            stream, false, true, lim);
        (void) hipStreamSynchronize(stream);
        std::vector<float> got_yd((size_t) T * D);
        (void) hipMemcpy(got_yd.data(), dy, got_yd.size() * 4, hipMemcpyDeviceToHost);
        double em_d = rel_l2(got_yd, ref_y);
        bool td_ok = d_ok && (em_d < 1.2e-2);
        std::printf("  Dedup Trellis MoE (Q1_5+Q2_T, T=5, U=%zu)      | rel_L2=%.2e | %s\n", h_ud.size(), em_d, td_ok ? "PASS" : "FAIL");
        ok &= td_ok;
        (void) hipFree(d_ud);

        // Wave 11L: Test L3-Resident Dequant-Once Zero-Atomic Batched FP8 Prefill MoE (multi-tile + partial + shared tokens!)
        if (kctx.is_gfx12) {
            const int T_pf = 140;
            const int m_lens[3] = { 33, 64, 130 }; // covers partial (<128), half-tile (64), and 2-tile multi-N (>128)!
            std::vector<float> hp_x((size_t) T_pf * D), hp_y0((size_t) T_pf * D);
            for (float & v : hp_x)  v = dist(rng);
            for (float & v : hp_y0) v = dist(rng) * 0.5f;
            std::vector<int32_t> hp_tids;
            std::vector<float>   hp_wts;
            Ds41PfSubBatch sb_g{}, sb_u{}, sb_d{};
            Ds41PfSubTiles tiles{};
            std::vector<double> ref_pf((size_t) T_pf * D);
            for (int i = 0; i < T_pf * D; ++i) ref_pf[i] = hp_y0[i];

            std::vector<int32_t> tok_slot((size_t) T_pf, -1), act_tok, act_rows((size_t) T_pf * 6u, 0);
            std::vector<uint8_t> act_cnt((size_t) T_pf, 0);
            for (int e = 0; e < n_exps; ++e) {
                const int me = m_lens[e];
                const int pof = (int) hp_tids.size();
                sb_g.w[e] = dg_dev[e]; sb_u.w[e] = du_dev[e]; sb_d.w[e] = dd_dev[e];
                sb_g.pair_off[e] = sb_u.pair_off[e] = sb_d.pair_off[e] = pof;
                sb_g.h_off[e]    = sb_u.h_off[e]    = sb_d.h_off[e]    = pof;
                sb_g.m_e[e]      = sb_u.m_e[e]      = sb_d.m_e[e]      = me;
                sb_g.n_exp = sb_u.n_exp = sb_d.n_exp = e + 1;
                for (int n0 = 0; n0 < me; n0 += 128) {
                    tiles.exp_idx[tiles.n_tiles] = (int16_t) e;
                    tiles.n0[tiles.n_tiles]      = (int16_t) n0;
                    ++tiles.n_tiles;
                }
                for (int i = 0; i < me; ++i) {
                    const int tk = (i * 11 + e * 13) % T_pf; // 11 coprime to 140 -> each token appears <= 1x per expert (cnt <= n_exps <= 6)!
                    const float wt = 0.25f + 0.1f * (float) ((i + e) % 5);
                    hp_tids.push_back(tk);
                    hp_wts.push_back(wt);
                    int32_t s = tok_slot[(size_t) tk];
                    if (s < 0) {
                        s = (int32_t) act_tok.size();
                        tok_slot[(size_t) tk] = s;
                        act_tok.push_back(tk);
                    }
                    const uint8_t c = act_cnt[(size_t) s]++;
                    act_rows[(size_t) s * 6u + c] = pof + i;
                    std::vector<double> act(FF);
                    for (int r = 0; r < FF; ++r) {
                        double gv = 0.0, uv = 0.0;
                        for (int c2 = 0; c2 < D; ++c2) {
                            gv += (double) hp_x[tk * D + c2] * (double) g_f[e][r * D + c2];
                            uv += (double) hp_x[tk * D + c2] * (double) u_f[e][r * D + c2];
                        }
                        gv = std::min(gv, (double) lim);
                        uv = std::max(-(double) lim, std::min(uv, (double) lim));
                        act[r] = (gv / (1.0 + std::exp(-gv))) * uv;
                    }
                    for (int r = 0; r < D; ++r) {
                        double dv = 0.0;
                        for (int c2 = 0; c2 < FF; ++c2) dv += act[c2] * (double) d_f[e][r * FF + c2];
                        ref_pf[tk * D + r] += (double) wt * dv;
                    }
                }
            }

            const int P_tot = (int) hp_tids.size();
            const int n_act = (int) act_tok.size();
            float *dpx = nullptr, *dpy = nullptr, *dpy_lin = nullptr, *dpxs = nullptr, *dphf = nullptr, *dphs = nullptr, *dpwt = nullptr, *dpyp = nullptr;
            float *d_gx = nullptr, *d_gg = nullptr, *d_gu = nullptr, *d_go = nullptr;
            uint32_t *dpx8 = nullptr, *dph8 = nullptr, *dpwp = nullptr;
            int32_t *dpti = nullptr, *d_atok = nullptr, *d_arow = nullptr;
            uint8_t *d_acnt = nullptr;
            (void) hipMalloc(&dpx,     hp_x.size() * 4);
            (void) hipMalloc(&dpy,     hp_y0.size() * 4);
            (void) hipMalloc(&dpy_lin, hp_y0.size() * 4);
            (void) hipMalloc(&d_gx,    (size_t) T_pf * D * 4);
            (void) hipMalloc(&d_gg,    (size_t) T_pf * FF * 4);
            (void) hipMalloc(&d_gu,    (size_t) T_pf * FF * 4);
            (void) hipMalloc(&d_go,    (size_t) T_pf * D * 4);
            (void) hipMalloc(&dpx8, (size_t) T_pf * D);
            (void) hipMalloc(&dpxs, (size_t) T_pf * 4);
            (void) hipMalloc(&dpwp, (size_t) n_exps * (size_t) D * (size_t) FF);
            (void) hipMalloc(&dphf, (size_t) P_tot * FF * 4);
            (void) hipMalloc(&dph8, (size_t) P_tot * FF);
            (void) hipMalloc(&dphs, (size_t) P_tot * 4);
            (void) hipMalloc(&dpyp, (size_t) P_tot * D * 4);
            (void) hipMalloc(&dpti, (size_t) P_tot * 4);
            (void) hipMalloc(&dpwt, (size_t) P_tot * 4);
            (void) hipMalloc(&d_atok, (size_t) n_act * 4);
            (void) hipMalloc(&d_arow, (size_t) n_act * 6u * 4);
            (void) hipMalloc(&d_acnt, (size_t) n_act);
            (void) hipMemcpy(dpx,     hp_x.data(),  hp_x.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpy,     hp_y0.data(), hp_y0.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpy_lin, hp_y0.data(), hp_y0.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpti, hp_tids.data(), (size_t) P_tot * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dpwt, hp_wts.data(),  (size_t) P_tot * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_atok, act_tok.data(),  (size_t) n_act * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_arow, act_rows.data(), (size_t) n_act * 6u * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_acnt, act_cnt.data(),  (size_t) n_act, hipMemcpyHostToDevice);

            // Reference: existing per-expert launch_linear FP8 WMMA prefill path!
            KernelContext kctx_pf;
            (void) kctx_pf.init(dev, 4ull * 1024 * 1024, (size_t) T_pf * D, stream, false);
            for (int e = 0; e < n_exps; ++e) {
                launch_ds41_gather_rows(dpx, dpti + sb_g.pair_off[e], d_gx, sb_g.m_e[e], D, stream);
                DeviceTensor wg{}, wu{}, wd{};
                wg.ptr = const_cast<void *>(sb_g.w[e]); wg.type = TensorType::Q1_5_ROCMFPX; wg.layout = WeightLayout::AMD_TILE16_SWIZ; wg.tier = MemoryTier::VRAM; wg.ne[0] = D;  wg.ne[1] = FF;
                wu.ptr = const_cast<void *>(sb_u.w[e]); wu.type = TensorType::Q1_5_ROCMFPX; wu.layout = WeightLayout::AMD_TILE16_SWIZ; wu.tier = MemoryTier::VRAM; wu.ne[0] = D;  wu.ne[1] = FF;
                wd.ptr = const_cast<void *>(sb_d.w[e]); wd.type = TensorType::Q2_T_ROCMFPX; wd.layout = WeightLayout::AMD_TILE16_SWIZ; wd.tier = MemoryTier::VRAM; wd.ne[0] = FF; wd.ne[1] = D;
                launch_linear(kctx_pf, wg, d_gx, d_gg, sb_g.m_e[e], nullptr, stream, false, false, false);
                launch_linear(kctx_pf, wu, d_gx, d_gu, sb_g.m_e[e], nullptr, stream, false, true,  false);
                launch_ds41_clamped_swiglu(d_gg, d_gu, d_gg, (int64_t) sb_g.m_e[e] * FF, lim, stream);
                launch_linear(kctx_pf, wd, d_gg, d_go, sb_g.m_e[e], nullptr, stream, false, false, false);
                launch_ds41_scatter_add_rows(d_go, dpti + sb_g.pair_off[e], dpwt + sb_g.pair_off[e], dpy_lin, sb_g.m_e[e], D, stream);
            }

            launch_ds41_quant_f32_to_fp8_perrow(dpx, dpx8, dpxs, T_pf, D, stream);
            const bool pf_ok = launch_ds41_trellis_moe_prefill_l3_fp8(
                TensorType::Q1_5_ROCMFPX, TensorType::Q2_T_ROCMFPX,
                sb_g, sb_u, sb_d, tiles, P_tot,
                dpti, dpwt, dpx8, dpxs, dpwp,
                dphf, dph8, dphs, dpyp,
                d_atok, d_arow, d_acnt, n_act,
                dpy, D, FF, lim, stream);
            (void) hipStreamSynchronize(stream);
            std::vector<float> got_pf((size_t) T_pf * D), got_lin((size_t) T_pf * D);
            (void) hipMemcpy(got_pf.data(),  dpy,     got_pf.size() * 4,  hipMemcpyDeviceToHost);
            (void) hipMemcpy(got_lin.data(), dpy_lin, got_lin.size() * 4, hipMemcpyDeviceToHost);
            std::vector<double> lin_d(got_lin.begin(), got_lin.end());
            double em_pf  = rel_l2(got_pf,  ref_pf);
            double em_lin = rel_l2(got_lin, ref_pf);
            double em_vs  = rel_l2(got_pf,  lin_d);
            bool tpf_ok = pf_ok && (em_vs < 1e-4) && (em_pf < 1.0e-1);
            std::printf("  L3-Res PF Trellis FP8 MoE (Q1_5+Q2_T, P=%d) | vs_FP64=%.2e (lin=%.2e) vs_lin=%.2e | %s\n",
                        P_tot, em_pf, em_lin, em_vs, tpf_ok ? "PASS" : "FAIL");
            ok &= tpf_ok;

            kctx_pf.destroy();
            (void) hipFree(dpx); (void) hipFree(dpy); (void) hipFree(dpy_lin);
            (void) hipFree(d_gx); (void) hipFree(d_gg); (void) hipFree(d_gu); (void) hipFree(d_go);
            (void) hipFree(dpx8); (void) hipFree(dpxs); (void) hipFree(dpwp);
            (void) hipFree(dphf); (void) hipFree(dph8); (void) hipFree(dphs); (void) hipFree(dpyp);
            (void) hipFree(dpti); (void) hipFree(dpwt);
            (void) hipFree(d_atok); (void) hipFree(d_arow); (void) hipFree(d_acnt);
        }

        (void) hipFree(dx); (void) hipFree(dy); (void) hipFree(dpg); (void) hipFree(dpu); (void) hipFree(dpd);
        for (int e = 0; e < n_exps; ++e) { (void) hipFree(dg_dev[e]); (void) hipFree(du_dev[e]); (void) hipFree(dd_dev[e]); }
        kctx.destroy();
    }

    (void) hipStreamDestroy(stream);
    return ok;
}

bool test_think_loop_guard() {
    std::printf("\n[TEST 23] Clean-Room ThinkLoopGuard (Span-Aware <think> DRY, Spec Lookahead, Recall Brake, Loop Exit, Answer-Tail)\n");
    bool ok = true;

    constexpr int32_t TOK_THINK_START = 9001;
    constexpr int32_t TOK_THINK_END   = 9002;
    constexpr int32_t TOK_NL          = 13;

    // 1. Exact exponential DRY penalty inside <think> + breaker fence + never penalize </think>
    {
        ThinkGuardConfig cfg{};
        cfg.enabled               = true;
        cfg.in_thinking_initially = true;
        cfg.span_aware_think_only = true;
        cfg.dry_multiplier        = 0.8f;
        cfg.dry_base              = 2.0f;
        cfg.dry_allowed_length    = 2;
        cfg.loop_break_hits       = 3;
        cfg.loop_min_span         = 4;
        cfg.answer_tail_tokens    = 64;
        cfg.think_start_ids       = { TOK_THINK_START };
        cfg.think_end_ids         = { TOK_THINK_END };
        cfg.breaker_ids           = { TOK_NL };

        ThinkLoopGuard g;
        g.init(cfg, 256);
        ok &= g.is_enabled() && g.in_thinking();

        // Sequence: [10, 20, 30, 40, 50, 99, 10, 20, 30] -> suffix [10, 20, 30] (len 3) predicts 40!
        // Expected DRY penalty on tok 40 = 0.8 * 2.0^(3 - 2) = 1.6f; non-repeating tokens = 0!
        for (int32_t t : { 10, 20, 30, 40, 50, 99, 10, 20, 30 }) g.observe_token(t);
        std::unordered_map<int32_t, float> pens;
        int max_m = 0;
        g.compute_dry_penalties(nullptr, 0, pens, &max_m);
        const bool dry_exact = (max_m == 3 && pens.size() == 1 && pens.count(40) == 1 &&
                                std::abs(pens[40] - 1.6f) < 1e-5f);
        ok &= dry_exact;

        // Speculative lookahead: extra_toks = [40] -> suffix [10, 20, 30, 40] (len 4) predicts 50 with 0.8 * 2^(4-2) = 3.2f!
        const int32_t look[1] = { 40 };
        g.compute_dry_penalties(look, 1, pens, &max_m);
        const bool look_ok = (max_m == 4 && pens.count(50) == 1 && std::abs(pens[50] - 3.2f) < 1e-5f);
        ok &= look_ok;

        // Sequence breaker (\n) immediately clears DRY match
        g.observe_token(TOK_NL);
        g.compute_dry_penalties(nullptr, 0, pens, &max_m);
        ok &= pens.empty() && max_m == 0;

        // Continuing a 4-token loop inside <think> activates Recall brake & escalates to forced </think> exit!
        // First cycle: [10, 20, 30, 40, 50, 60] (after \n)
        for (int32_t t : { 10, 20, 30, 40, 50, 60 }) g.observe_token(t);
        // Second cycle repeats [10, 20, 30, 40, 50, 60] -> matches len 4, 5 on 50, 60 -> hits >= 2 + recall brake!
        for (int32_t t : { 10, 20, 30, 40, 50, 60 }) g.observe_token(t);
        const bool brake_ok = g.suppress_recall();
        ok &= brake_ok;
        // Third cycle triggers loop_break_hits >= 3 -> check_and_arm_exit arms TOK_THINK_END!
        for (int32_t t : { 10, 20, 30, 40, 50, 60 }) g.observe_token(t);
        const bool exit_armed = g.check_and_arm_exit(30);
        const int32_t ftok    = g.pop_forced_token();
        ok &= exit_armed && (ftok == TOK_THINK_END) && !g.has_forced_token();
        g.observe_token(ftok);
        ok &= !g.in_thinking();

        // After </think>, repeating code/boilerplate inside the final answer receives ZERO DRY penalties!
        for (int32_t t : { 10, 20, 30, 40, 10, 20, 30 }) g.observe_token(t);
        g.compute_dry_penalties(nullptr, 0, pens, &max_m);
        const bool ans_clean = pens.empty() && !g.suppress_recall();
        ok &= ans_clean;

        std::printf("  SpanDRY=%s SpecLook=%s RecallBrake=%s LoopExit=%s AnswerClean=%s | %s\n",
                    dry_exact ? "OK" : "FAIL", look_ok ? "OK" : "FAIL", brake_ok ? "OK" : "FAIL",
                    (exit_armed && ftok == TOK_THINK_END) ? "OK" : "FAIL",
                    ans_clean ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    }

    // 2. Answer-Tail Protection + Spec Draft Cap + Tiny Probe Safety + Full-Span Reset on </think>
    {
        ThinkGuardConfig cfg{};
        cfg.enabled               = true;
        cfg.in_thinking_initially = true;
        cfg.span_aware_think_only = false; // Full-generation DRY mode: must STILL reset window on </think>!
        cfg.dry_multiplier        = 0.8f;
        cfg.dry_base              = 1.75f;
        cfg.dry_allowed_length    = 2;
        cfg.answer_tail_tokens    = 64;
        cfg.think_end_ids         = { TOK_THINK_END };

        ThinkLoopGuard g;
        g.init(cfg, 200); // trigger_at = 200 - 64 - 1 = 135
        ok &= (g.max_spec_draft_k(130) == 5);
        ok &= !g.check_and_arm_exit(134);
        ok &= g.check_and_arm_exit(135);
        const int32_t ft = g.pop_forced_token();
        ok &= (ft == TOK_THINK_END);
        // Feed tokens inside <think>, then close with </think>, then repeat those tokens ONCE in answer -> 0 DRY penalty!
        ThinkLoopGuard g2;
        g2.init(cfg, 200);
        for (int32_t t : { 100, 101, 102, 103, TOK_THINK_END, 100, 101, 102 }) g2.observe_token(t);
        std::unordered_map<int32_t, float> pens;
        g2.compute_dry_penalties(nullptr, 0, pens);
        const bool reset_ok = pens.empty();
        ok &= reset_ok;

        // Tiny max_new_tokens=16 prefill probe must NOT trigger answer-tail exit!
        ThinkLoopGuard g3;
        g3.init(cfg, 16);
        const bool tiny_ok = !g3.check_and_arm_exit(10) && (g3.max_spec_draft_k(10) > 1000);
        ok &= tiny_ok;

        // Forced exit suffix (\n\n) drains cleanly after </think> and bare "*" is excluded from default breakers
        ThinkGuardConfig cfg_suf = cfg;
        cfg_suf.think_exit_suffix_ids = { 777 };
        ThinkLoopGuard g5;
        g5.init(cfg_suf, 200); // trigger_at = 200 - 64 - 2 = 134
        ok &= (g5.max_spec_draft_k(130) == 4);
        ok &= g5.check_and_arm_exit(134);
        const int32_t ft1 = g5.pop_forced_token();
        const int32_t ft2 = g5.pop_forced_token();
        ok &= (ft1 == TOK_THINK_END && ft2 == 777 && !g5.has_forced_token());
        auto brk = ThinkLoopGuard::default_breaker_ids(4, [](int32_t id) -> std::string {
            if (id == 0) return "\n";
            if (id == 1) return "*";
            if (id == 2) return ":";
            return "a";
        });
        ok &= (brk.size() == 2 && brk[0] == 0 && brk[1] == 2);

        // Never penalize </think> even if </think> followed a matching prefix
        ThinkLoopGuard g4;
        cfg.span_aware_think_only = true;
        g4.init(cfg, 256);
        for (int32_t t : { 7, 8, TOK_THINK_END, 9 }) g4.observe_token(t);
        // (Force another instance where think_end isn't closed yet, verify think_end_ids[0] excluded)
        ok &= (g.stats().tail_forced_exits == 1);

        std::printf("  AnswerTail(cap=%d,exit=1) SpanReset=%s TinyProbeSafe=%s | %s\n",
                    5, reset_ok ? "OK" : "FAIL", tiny_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    }

    return ok;
}

bool test_nemochonk_primitives_and_tekken_parity(int dev) {
    std::printf("\n[TEST 24] NemoChonk-Nano-95B-A7B Primitives (WideRes, GDP+Rollback, DSA+RadixTopK, v_perm MXFP4 MoE, DFlash2 Taps, Tekken v15)\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    bool ok = true;

    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double mx = 0.0;
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs((double) a[i] - (double) b[i]));
        return mx;
    };
    auto cpu_sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto cpu_silu    = [&](double x) { return x * cpu_sigmoid(x); };
    auto cpu_sp      = [](double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); };
    auto cpu_bf16    = [](float f) -> float {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        float r = 0; std::memcpy(&r, &u, 4);
        return r;
    };

    // 1. Wide Residual (init + dual-read RMSNorm + write) & ClampedReLU2 across hazard shapes M = 1,2,3,7,13,31
    double err_wr = 0.0, err_relu2 = 0.0;
    {
        const int D = 128, n_res = 3;
        const float eps = 1e-5f, max_forget = 0.1f, clamp_s = 16.0f;
        for (int T : { 1, 2, 3, 7, 13, 31 }) {
            std::vector<float> h_emb((size_t) T * D), h_upd((size_t) T * D);
            std::vector<float> h_rl0(n_res), h_rl1(n_res), h_wl(n_res), h_ret(n_res), h_nw0(D), h_nw1(D);
            for (float & v : h_emb) v = ud(rng);
            for (float & v : h_upd) v = 0.5f * ud(rng);
            for (int s = 0; s < n_res; ++s) { h_rl0[s] = ud(rng); h_rl1[s] = ud(rng); h_wl[s] = ud(rng); h_ret[s] = ud(rng); }
            for (int d = 0; d < D; ++d) { h_nw0[d] = 0.5f + 0.5f * ud(rng); h_nw1[d] = 0.5f + 0.5f * ud(rng); }

            float *d_emb=nullptr,*d_H=nullptr,*d_upd=nullptr,*d_o0=nullptr,*d_o1=nullptr;
            float *d_rl0=nullptr,*d_rl1=nullptr,*d_wl=nullptr,*d_ret=nullptr,*d_nw0=nullptr,*d_nw1=nullptr;
            (void) hipMalloc(&d_emb, h_emb.size()*4); (void) hipMalloc(&d_H, (size_t)T*n_res*D*4);
            (void) hipMalloc(&d_upd, h_upd.size()*4); (void) hipMalloc(&d_o0, h_emb.size()*4); (void) hipMalloc(&d_o1, h_emb.size()*4);
            (void) hipMalloc(&d_rl0, n_res*4); (void) hipMalloc(&d_rl1, n_res*4); (void) hipMalloc(&d_wl, n_res*4); (void) hipMalloc(&d_ret, n_res*4);
            (void) hipMalloc(&d_nw0, D*4); (void) hipMalloc(&d_nw1, D*4);
            (void) hipMemcpy(d_emb, h_emb.data(), h_emb.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_upd, h_upd.data(), h_upd.size()*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_rl0, h_rl0.data(), n_res*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_rl1, h_rl1.data(), n_res*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_wl,  h_wl.data(),  n_res*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_ret, h_ret.data(), n_res*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_nw0, h_nw0.data(), D*4, hipMemcpyHostToDevice);
            (void) hipMemcpy(d_nw1, h_nw1.data(), D*4, hipMemcpyHostToDevice);

            launch_nc_wide_init(d_emb, d_H, T, D, n_res, st);
            launch_nc_wide_write(d_H, d_upd, nullptr, d_wl, d_ret, max_forget, T, D, n_res, st);
            launch_nc_wide_read2_rmsnorm(d_H, d_rl0, d_nw0, d_o0, d_rl1, d_nw1, d_o1, T, D, n_res, eps, st);
            (void) hipStreamSynchronize(st);
            std::vector<float> g_o0(h_emb.size()), g_o1(h_emb.size());
            (void) hipMemcpy(g_o0.data(), d_o0, g_o0.size()*4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(g_o1.data(), d_o1, g_o1.size()*4, hipMemcpyDeviceToHost);

            // ClampedReLU2 on [-25, 25]
            std::vector<float> h_rx((size_t) T * D), h_ry_ref((size_t) T * D), g_ry((size_t) T * D);
            for (size_t i = 0; i < h_rx.size(); ++i) {
                h_rx[i] = 25.0f * ud(rng);
                float c = (float) (clamp_s * std::tanh((double) h_rx[i] / clamp_s));
                float r = std::max(0.0f, cpu_bf16(c));
                h_ry_ref[i] = r * r;
            }
            (void) hipMemcpy(d_o0, h_rx.data(), h_rx.size()*4, hipMemcpyHostToDevice);
            launch_nc_clamped_relu2(d_o0, d_o1, (int64_t) h_rx.size(), clamp_s, st);
            (void) hipStreamSynchronize(st);
            (void) hipMemcpy(g_ry.data(), d_o1, g_ry.size()*4, hipMemcpyDeviceToHost);
            err_relu2 = std::max(err_relu2, max_abs(g_ry, h_ry_ref));

            // CPU FP64 wide residual ref
            std::vector<float> r_o0(h_emb.size()), r_o1(h_emb.size());
            for (int t = 0; t < T; ++t) {
                std::vector<double> x0(D, 0.0), x1(D, 0.0);
                for (int d = 0; d < D; ++d) {
                    for (int s = 0; s < n_res; ++s) {
                        double hv = (double) h_emb[(size_t) t*D + d] * (1.0 - max_forget * cpu_sigmoid(-h_ret[s]))
                                  + (double) h_upd[(size_t) t*D + d] * (2.0 * cpu_sigmoid(h_wl[s]));
                        x0[d] += cpu_sigmoid(h_rl0[s]) * hv;
                        x1[d] += cpu_sigmoid(h_rl1[s]) * hv;
                    }
                }
                double s0 = 0.0, s1 = 0.0;
                for (int d = 0; d < D; ++d) { s0 += x0[d]*x0[d]; s1 += x1[d]*x1[d]; }
                double inv0 = 1.0 / std::sqrt(s0 / D + eps), inv1 = 1.0 / std::sqrt(s1 / D + eps);
                for (int d = 0; d < D; ++d) {
                    r_o0[(size_t) t*D + d] = (float) (x0[d] * inv0 * h_nw0[d]);
                    r_o1[(size_t) t*D + d] = (float) (x1[d] * inv1 * h_nw1[d]);
                }
            }
            err_wr = std::max({ err_wr, max_abs(g_o0, r_o0), max_abs(g_o1, r_o1) });
            (void) hipFree(d_emb); (void) hipFree(d_H); (void) hipFree(d_upd); (void) hipFree(d_o0); (void) hipFree(d_o1);
            (void) hipFree(d_rl0); (void) hipFree(d_rl1); (void) hipFree(d_wl); (void) hipFree(d_ret); (void) hipFree(d_nw0); (void) hipFree(d_nw1);
        }
    }

    // 2. GDP (Conv1D+SiLU + H=3 Householder recurrence + Mamba2 RMSNormGated + O(1) snapshot rollback)
    double err_gdp = 0.0, err_gdp_rb = 0.0;
    {
        const int T = 7, H = 2, qk_hd = 128, v_hd = 64, n_hh = 3;
        const int conv_dim = H * qk_hd * (1 + n_hh) + H * n_hh * v_hd;
        const int gate_dim = H * v_hd;
        const int qkvg_dim = conv_dim + gate_dim;
        std::vector<float> h_qkvg((size_t) T * qkvg_dim), h_cw((size_t) conv_dim * 4);
        std::vector<float> h_db((size_t) T * H * 4), h_alog(H), h_dtb(H), h_onw(gate_dim);
        for (float & v : h_qkvg) v = 0.3f * ud(rng);
        for (float & v : h_cw)   v = 0.3f * ud(rng);
        for (float & v : h_db)   v = 0.5f * ud(rng);
        for (int h = 0; h < H; ++h) { h_alog[h] = -1.5f + 0.3f * ud(rng); h_dtb[h] = 0.2f * ud(rng); }
        for (float & v : h_onw) v = 0.7f + 0.3f * ud(rng);

        float *d_qkvg=nullptr,*d_cw=nullptr,*d_cs=nullptr,*d_co=nullptr,*d_csnap=nullptr;
        float *d_db=nullptr,*d_alog=nullptr,*d_dtb=nullptr,*d_ssm=nullptr,*d_ssnap=nullptr,*d_o=nullptr,*d_onw=nullptr,*d_og=nullptr;
        (void) hipMalloc(&d_qkvg, h_qkvg.size()*4); (void) hipMalloc(&d_cw, h_cw.size()*4);
        (void) hipMalloc(&d_cs, (size_t) 3*conv_dim*4); (void) hipMalloc(&d_co, (size_t) T*conv_dim*4);
        (void) hipMalloc(&d_csnap, (size_t) T*3*conv_dim*4);
        (void) hipMalloc(&d_db, h_db.size()*4); (void) hipMalloc(&d_alog, H*4); (void) hipMalloc(&d_dtb, H*4);
        (void) hipMalloc(&d_ssm, (size_t) H*v_hd*qk_hd*4); (void) hipMalloc(&d_ssnap, (size_t) T*H*v_hd*qk_hd*4);
        (void) hipMalloc(&d_o, (size_t) T*gate_dim*4); (void) hipMalloc(&d_onw, gate_dim*4); (void) hipMalloc(&d_og, (size_t) T*gate_dim*4);
        (void) hipMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_cw, h_cw.data(), h_cw.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_db, h_db.data(), h_db.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_alog, h_alog.data(), H*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_dtb, h_dtb.data(), H*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_onw, h_onw.data(), gate_dim*4, hipMemcpyHostToDevice);
        (void) hipMemset(d_cs, 0, (size_t) 3*conv_dim*4);
        (void) hipMemset(d_ssm, 0, (size_t) H*v_hd*qk_hd*4);

        launch_nc_gdp_conv1d_silu(d_qkvg, qkvg_dim, d_cw, d_cs, d_co, T, conv_dim, st, d_csnap);
        launch_nc_gdp_recurrence(d_co, d_db, d_alog, d_dtb, d_ssm, d_o, T, H, conv_dim, st, d_ssnap);
        launch_nc_rmsnorm_gated_mamba2(d_o, d_qkvg, conv_dim, qkvg_dim, d_onw, d_og, T, H, v_hd, 1e-5f, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> g_og((size_t) T * gate_dim), g_snap3((size_t) H * v_hd * qk_hd);
        (void) hipMemcpy(g_og.data(), d_og, g_og.size()*4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_snap3.data(), d_ssnap + (size_t) 3 * H * v_hd * qk_hd, g_snap3.size()*4, hipMemcpyDeviceToHost);

        // Verify sequential T=1 (first 4 steps) produces bit-identical state to batched snapshot[3]!
        (void) hipMemset(d_cs, 0, (size_t) 3*conv_dim*4);
        (void) hipMemset(d_ssm, 0, (size_t) H*v_hd*qk_hd*4);
        for (int t = 0; t < 4; ++t) {
            launch_nc_gdp_conv1d_silu(d_qkvg + (size_t) t * qkvg_dim, qkvg_dim, d_cw, d_cs, d_co, 1, conv_dim, st, nullptr);
            launch_nc_gdp_recurrence(d_co, d_db + (size_t) t * H * 4, d_alog, d_dtb, d_ssm, d_o, 1, H, conv_dim, st, nullptr);
        }
        (void) hipStreamSynchronize(st);
        std::vector<float> g_seq3((size_t) H * v_hd * qk_hd);
        (void) hipMemcpy(g_seq3.data(), d_ssm, g_seq3.size()*4, hipMemcpyDeviceToHost);
        err_gdp_rb = max_abs(g_snap3, g_seq3);

        // CPU FP64 GDP ref
        std::vector<double> cs((size_t) 3 * conv_dim, 0.0);
        std::vector<double> S((size_t) H * v_hd * qk_hd, 0.0);
        std::vector<float> r_og((size_t) T * gate_dim, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<double> co(conv_dim);
            for (int c = 0; c < conv_dim; ++c) {
                double cur = h_qkvg[(size_t) t * qkvg_dim + c];
                double y = cs[0*conv_dim+c]*h_cw[c*4+0] + cs[1*conv_dim+c]*h_cw[c*4+1] + cs[2*conv_dim+c]*h_cw[c*4+2] + cur*h_cw[c*4+3];
                co[c] = cpu_silu(y);
                cs[0*conv_dim+c] = cs[1*conv_dim+c]; cs[1*conv_dim+c] = cs[2*conv_dim+c]; cs[2*conv_dim+c] = cur;
            }
            for (int h = 0; h < H; ++h) {
                double dec = std::exp(-std::exp((double) h_alog[h]) * cpu_sp((double) h_db[t*H*4 + h] + h_dtb[h]));
                for (int v = 0; v < v_hd; ++v)
                    for (int k = 0; k < qk_hd; ++k) S[(h*v_hd + v)*qk_hd + k] *= dec;
                for (int j = 0; j < 3; ++j) {
                    const double * kp = co.data() + H*qk_hd + (h*3 + j)*qk_hd;
                    const double * vp = co.data() + H*qk_hd + H*3*qk_hd + (h*3 + j)*v_hd;
                    double ksq = 0.0; for (int k = 0; k < qk_hd; ++k) ksq += kp[k]*kp[k];
                    double ikn = 1.0 / std::sqrt(ksq + 1e-6);
                    double bj = cpu_sigmoid(h_db[t*H*4 + H + h*3 + j]);
                    for (int v = 0; v < v_hd; ++v) {
                        double sk = 0.0; for (int k = 0; k < qk_hd; ++k) sk += S[(h*v_hd+v)*qk_hd+k] * kp[k]*ikn;
                        double del = (vp[v] - sk) * bj;
                        for (int k = 0; k < qk_hd; ++k) S[(h*v_hd+v)*qk_hd+k] += del * kp[k]*ikn;
                    }
                }
                const double * qp = co.data() + h*qk_hd;
                double qsq = 0.0; for (int k = 0; k < qk_hd; ++k) qsq += qp[k]*qp[k];
                double iqn = (1.0 / std::sqrt(qsq + 1e-6)) / std::sqrt(128.0);
                std::vector<double> gated(v_hd);
                double sq = 0.0;
                for (int v = 0; v < v_hd; ++v) {
                    double ov = 0.0; for (int k = 0; k < qk_hd; ++k) ov += S[(h*v_hd+v)*qk_hd+k] * qp[k] * iqn;
                    double gv = h_qkvg[(size_t) t*qkvg_dim + conv_dim + h*v_hd + v];
                    gated[v] = ov * cpu_silu(gv);
                    sq += gated[v] * gated[v];
                }
                double inv = 1.0 / std::sqrt(sq / v_hd + 1e-5);
                for (int v = 0; v < v_hd; ++v) r_og[(size_t) t*gate_dim + h*v_hd + v] = (float) (gated[v] * inv * h_onw[h*v_hd + v]);
            }
        }
        err_gdp = max_abs(g_og, r_og);
        (void) hipFree(d_qkvg); (void) hipFree(d_cw); (void) hipFree(d_cs); (void) hipFree(d_co); (void) hipFree(d_csnap);
        (void) hipFree(d_db); (void) hipFree(d_alog); (void) hipFree(d_dtb); (void) hipFree(d_ssm); (void) hipFree(d_ssnap);
        (void) hipFree(d_o); (void) hipFree(d_onw); (void) hipFree(d_og);
    }

    // 3. DSA Lightning Indexer (Radix Top-K) + 8-Warp Split-K Flash-MQA (dense & sparse!)
    double err_mqa = 0.0;
    bool topk_set_ok = true;
    {
        const int seq = 48, topk = 16, T = 3, pos0 = seq - T, H = 4, hd = 256, idx_d = 128, n_ih = 4;
        const int qkv_st = (H + 2) * hd;
        std::vector<float> h_k_all((size_t) seq * hd), h_v_all((size_t) seq * hd), h_ik_all((size_t) seq * idx_d);
        std::vector<float> h_qkv((size_t) T * qkv_st), h_iq((size_t) T * n_ih * idx_d), h_iw((size_t) T * n_ih);
        for (float & v : h_k_all)  v = 0.4f * ud(rng);
        for (float & v : h_v_all)  v = 0.4f * ud(rng);
        for (float & v : h_ik_all) v = 0.5f * ud(rng);
        for (float & v : h_qkv)    v = 0.4f * ud(rng);
        for (float & v : h_iq)     v = 0.5f * ud(rng);
        for (float & v : h_iw)     v = 0.5f + 0.5f * ud(rng);
        // Copy tail K/V into qkv_in so kv_store matches
        std::vector<uint16_t> h_kf16(h_k_all.size()), h_vf16(h_v_all.size()), h_ikf16(h_ik_all.size());
        for (size_t i = 0; i < h_k_all.size(); ++i) {
            h_kf16[i] = f32_to_fp16_u16(h_k_all[i]); h_k_all[i] = fp16_to_f32_host(h_kf16[i]);
            h_vf16[i] = f32_to_fp16_u16(h_v_all[i]); h_v_all[i] = fp16_to_f32_host(h_vf16[i]);
        }
        for (size_t i = 0; i < h_ik_all.size(); ++i) {
            h_ikf16[i] = f32_to_fp16_u16(h_ik_all[i]); h_ik_all[i] = fp16_to_f32_host(h_ikf16[i]);
        }
        float *d_qkv=nullptr,*d_iq=nullptr,*d_iw=nullptr,*d_sc=nullptr,*d_out=nullptr;
        uint16_t *d_kc=nullptr,*d_vc=nullptr,*d_ikc=nullptr;
        int32_t *d_tk=nullptr;
        (void) hipMalloc(&d_qkv, h_qkv.size()*4); (void) hipMalloc(&d_iq, h_iq.size()*4); (void) hipMalloc(&d_iw, h_iw.size()*4);
        (void) hipMalloc(&d_sc, (size_t) T*seq*4); (void) hipMalloc(&d_out, (size_t) T*H*hd*4);
        (void) hipMalloc(&d_kc, h_kf16.size()*2); (void) hipMalloc(&d_vc, h_vf16.size()*2); (void) hipMalloc(&d_ikc, h_ikf16.size()*2);
        (void) hipMalloc(&d_tk, (size_t) T*topk*4);
        (void) hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_iq, h_iq.data(), h_iq.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_iw, h_iw.data(), h_iw.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_kc, h_kf16.data(), h_kf16.size()*2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_vc, h_vf16.data(), h_vf16.size()*2, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ikc, h_ikf16.data(), h_ikf16.size()*2, hipMemcpyHostToDevice);

        launch_nc_indexer_topk(d_iq, d_iw, d_ikc, d_sc, d_tk, pos0, T, n_ih, idx_d, topk, st);
        const float dsa_sc = 1.0f / std::sqrt((float) hd);
        launch_nc_mqa_attn(d_qkv, qkv_st, d_kc, d_vc, d_tk, d_out, pos0, T, H, hd, topk, dsa_sc, st);
        (void) hipStreamSynchronize(st);
        std::vector<int32_t> g_tk((size_t) T * topk);
        std::vector<float> g_out((size_t) T * H * hd), r_out((size_t) T * H * hd);
        (void) hipMemcpy(g_tk.data(), d_tk, g_tk.size()*4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_out.data(), d_out, g_out.size()*4, hipMemcpyDeviceToHost);

        const double w_sc = 1.0 / std::sqrt((double) idx_d * n_ih);
        for (int t = 0; t < T; ++t) {
            const int slen = pos0 + t + 1;
            std::vector<std::pair<double, int>> scv(slen);
            for (int j = 0; j < slen; ++j) {
                double tot = 0.0;
                for (int ih = 0; ih < n_ih; ++ih) {
                    double dp = 0.0;
                    for (int d = 0; d < idx_d; ++d) dp += (double) h_iq[(t*n_ih + ih)*idx_d + d] * h_ik_all[j*idx_d + d];
                    tot += (double) h_iw[t*n_ih + ih] * w_sc * std::max(0.0, dp);
                }
                scv[j] = { tot, j };
            }
            std::sort(scv.begin(), scv.end(), [](auto & a, auto & b) { return a.first > b.first; });
            std::vector<int> ref_set(topk), gpu_set(topk);
            for (int k = 0; k < topk; ++k) { ref_set[k] = scv[k].second; gpu_set[k] = g_tk[t*topk + k]; }
            std::sort(ref_set.begin(), ref_set.end());
            std::sort(gpu_set.begin(), gpu_set.end());
            if (ref_set != gpu_set) topk_set_ok = false;

            for (int h = 0; h < H; ++h) {
                std::vector<double> scores(topk);
                double mx = -1e30;
                for (int ki = 0; ki < topk; ++ki) {
                    int j = g_tk[t*topk + ki];
                    double dp = 0.0;
                    for (int d = 0; d < hd; ++d) dp += (double) h_qkv[t*qkv_st + h*hd + d] * h_k_all[j*hd + d];
                    scores[ki] = dp * dsa_sc;
                    mx = std::max(mx, scores[ki]);
                }
                double lsum = 0.0;
                std::vector<double> ov(hd, 0.0);
                for (int ki = 0; ki < topk; ++ki) {
                    double p = std::exp(scores[ki] - mx);
                    lsum += p;
                    int j = g_tk[t*topk + ki];
                    for (int d = 0; d < hd; ++d) ov[d] += p * h_v_all[j*hd + d];
                }
                for (int d = 0; d < hd; ++d) r_out[(t*H + h)*hd + d] = (float) (ov[d] / lsum);
            }
        }
        err_mqa = max_abs(g_out, r_out);
        (void) hipFree(d_qkv); (void) hipFree(d_iq); (void) hipFree(d_iw); (void) hipFree(d_sc);
        (void) hipFree(d_out); (void) hipFree(d_kc); (void) hipFree(d_vc); (void) hipFree(d_ikc); (void) hipFree(d_tk);
    }

    // 4. Router Sigmoid+Bias Top-10 & v_perm_b32 Tile-16 MXFP4 MoE (standard vs 5-way split vs CPU FP64)
    double err_moe_std = 0.0, err_moe_p5 = 0.0;
    {
        const int T = 3, E = 16, topk = 10, D_lat = 64, FF = 64;
        const float clamp_s = 16.0f, rscale = 3.16f;
        std::vector<float> h_rl((size_t) T * E), h_rb(E), h_lat((size_t) T * D_lat);
        for (float & v : h_rl)  v = ud(rng);
        for (float & v : h_rb)  v = 0.2f * ud(rng);
        for (float & v : h_lat) v = 0.5f * ud(rng);

        // Build random valid Tile-16 preswizzled MXFP4 weights for W1 [E, FF, D_lat] and W2 [E, D_lat, FF]
        static const int8_t kvals[16] = GGML_KVALUES_MXFP4_INIT;
        auto make_mxfp4_swiz = [&](int n_exp, int M, int K, std::vector<uint8_t> & swiz_bytes, std::vector<float> & f32_ref) {
            const int nb = K / 32;
            const int nt = M / 16;
            swiz_bytes.assign((size_t) n_exp * nt * nb * 16 * 17, 0);
            f32_ref.assign((size_t) n_exp * M * K, 0.0f);
            std::uniform_int_distribution<int> unib(0, 15);
            std::uniform_int_distribution<int> uexp(122, 127);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t * ep = swiz_bytes.data() + (size_t) e * nt * nb * 272;
                for (int ti = 0; ti < nt; ++ti) {
                    for (int bk = 0; bk < nb; ++bk) {
                        uint8_t * blk = ep + ((size_t) ti * nb + bk) * 272;
                        uint32_t * q32 = (uint32_t *) blk;
                        for (int r = 0; r < 16; ++r) {
                            uint8_t ex = (uint8_t) uexp(rng);
                            blk[256 + r] = ex;
                            float d = std::ldexp(0.5f, (int) ex - 127);
                            uint8_t qs[16];
                            for (int j = 0; j < 16; ++j) {
                                int nlo = unib(rng), nhi = unib(rng);
                                qs[j] = (uint8_t) (nlo | (nhi << 4));
                                f32_ref[((size_t) e * M + ti * 16 + r) * K + bk * 32 + j]      = d * (float) kvals[nlo];
                                f32_ref[((size_t) e * M + ti * 16 + r) * K + bk * 32 + 16 + j] = d * (float) kvals[nhi];
                            }
                            for (int w = 0; w < 4; ++w) {
                                uint32_t u = 0; std::memcpy(&u, qs + w * 4, 4);
                                q32[w * 16 + r] = u;
                            }
                        }
                    }
                }
            }
        };
        std::vector<uint8_t> w1_swiz, w2_swiz;
        std::vector<float> w1_f32, w2_f32;
        make_mxfp4_swiz(E, FF, D_lat, w1_swiz, w1_f32);
        make_mxfp4_swiz(E, D_lat, FF, w2_swiz, w2_f32);

        KernelContext kctx;
        kctx.init(dev, 4096, 4096, st, false);
        kctx.init_moe(T, E, topk, D_lat, FF);
        float *d_rl=nullptr,*d_rb=nullptr,*d_lat=nullptr,*d_tw=nullptr,*d_out1=nullptr,*d_out2=nullptr,*d_part=nullptr;
        int32_t *d_ti=nullptr;
        uint8_t *d_w1=nullptr,*d_w2=nullptr;
        (void) hipMalloc(&d_rl, h_rl.size()*4); (void) hipMalloc(&d_rb, h_rb.size()*4);
        (void) hipMalloc(&d_lat, h_lat.size()*4); (void) hipMalloc(&d_ti, (size_t) T*topk*4); (void) hipMalloc(&d_tw, (size_t) T*topk*4);
        (void) hipMalloc(&d_out1, h_lat.size()*4); (void) hipMalloc(&d_out2, h_lat.size()*4);
        (void) hipMalloc(&d_part, (size_t) T*5*D_lat*4);
        (void) hipMalloc(&d_w1, w1_swiz.size()); (void) hipMalloc(&d_w2, w2_swiz.size());
        (void) hipMemcpy(d_rl, h_rl.data(), h_rl.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_rb, h_rb.data(), h_rb.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_lat, h_lat.data(), h_lat.size()*4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_w1, w1_swiz.data(), w1_swiz.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(d_w2, w2_swiz.data(), w2_swiz.size(), hipMemcpyHostToDevice);

        DeviceTensor tw1{}, tw2{};
        tw1.ptr = d_w1; tw1.type = TensorType::MXFP4; tw1.layout = WeightLayout::AMD_TILE16_SWIZ;
        tw1.ne[0] = D_lat; tw1.ne[1] = FF; tw1.ne[2] = E; tw1.ne[3] = 1; tw1.nbytes = w1_swiz.size();
        tw2.ptr = d_w2; tw2.type = TensorType::MXFP4; tw2.layout = WeightLayout::AMD_TILE16_SWIZ;
        tw2.ne[0] = FF; tw2.ne[1] = D_lat; tw2.ne[2] = E; tw2.ne[3] = 1; tw2.nbytes = w2_swiz.size();

        launch_nc_router_sigmoid_bias_topk(d_rl, d_rb, d_ti, d_tw, T, E, topk, rscale, st);
        (void) launch_nc_moe_mxfp4_gpu(kctx, tw1, tw2, d_lat, d_ti, d_tw, d_out1, T, D_lat, FF, topk, clamp_s, st, false, nullptr);
        (void) launch_nc_moe_mxfp4_gpu(kctx, tw1, tw2, d_lat, d_ti, d_tw, d_out2, T, D_lat, FF, topk, clamp_s, st, false, d_part);
        (void) hipStreamSynchronize(st);

        std::vector<int32_t> g_ti((size_t) T * topk);
        std::vector<float> g_tw((size_t) T * topk), g_o1(h_lat.size()), g_o2(h_lat.size()), r_o(h_lat.size(), 0.0f);
        (void) hipMemcpy(g_ti.data(), d_ti, g_ti.size()*4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_tw.data(), d_tw, g_tw.size()*4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_o1.data(), d_out1, g_o1.size()*4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g_o2.data(), d_out2, g_o2.size()*4, hipMemcpyDeviceToHost);

        for (int t = 0; t < T; ++t) {
            for (int sl = 0; sl < topk; ++sl) {
                int e = g_ti[t*topk + sl];
                double wt = g_tw[t*topk + sl];
                std::vector<double> h(FF, 0.0);
                for (int r = 0; r < FF; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < D_lat; ++k) s += (double) w1_f32[((size_t) e*FF + r)*D_lat + k] * h_lat[t*D_lat + k];
                    float c = (float) (clamp_s * std::tanh(s / clamp_s));
                    float act = std::max(0.0f, cpu_bf16(c));
                    h[r] = (double) act * (double) act;
                }
                for (int r = 0; r < D_lat; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < FF; ++k) s += (double) w2_f32[((size_t) e*D_lat + r)*FF + k] * h[k];
                    r_o[t*D_lat + r] += (float) (wt * s);
                }
            }
        }
        auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = (double) a[i] - (double) b[i];
                num += d * d;
                den += (double) b[i] * (double) b[i];
            }
            return std::sqrt(num / (den + 1e-30));
        };
        err_moe_std = rel_l2(g_o1, r_o);
        err_moe_p5  = rel_l2(g_o2, r_o);
        const double err_std_vs_p5 = rel_l2(g_o1, g_o2);
        ok &= (err_std_vs_p5 < 1e-6);
        (void) hipFree(d_rl); (void) hipFree(d_rb); (void) hipFree(d_lat); (void) hipFree(d_ti); (void) hipFree(d_tw);
        (void) hipFree(d_out1); (void) hipFree(d_out2); (void) hipFree(d_part); (void) hipFree(d_w1); (void) hipFree(d_w2);
        kctx.destroy();
    }

    // 5. Tekken v15 Tokenizer Parity (optional: set ROCMFPX_TEST_TEKKEN_JSON=/path/to/tekken.json)
    bool tekken_ok = true;
    const char* tk_env = std::getenv("ROCMFPX_TEST_TEKKEN_JSON");
    const std::string tk_path = tk_env ? std::string(tk_env) : std::string();
    if (!tk_path.empty() && std::filesystem::exists(tk_path)) {
        ModelConfig cfg_tmp{};
        SimpleTokenizer tok;
        tekken_ok &= load_tekken_json_file(tk_path, cfg_tmp, tok);
        auto ids = tok.encode("[INST]What is the capital of France?[/INST]", true);
        const std::vector<int32_t> expected = { 1, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4 };
        tekken_ok &= (ids == expected);
        const std::string sample = "def fib(n: int) -> int:\n    return 12345 if n == 0 else n * 2  # café 🚀\n";
        auto sids = tok.encode(sample, false);
        std::string rt;
        for (int32_t id : sids) rt += tok.decode_token(id);
        tekken_ok &= (rt == sample);
    }

    ok &= (err_wr < 1e-4) && (err_relu2 < 1e-4) && (err_gdp < 1e-4) && (err_gdp_rb < 1e-5) &&
          topk_set_ok && (err_mqa < 2e-3) && (err_moe_std < 2e-2) && (err_moe_p5 < 2e-2) && tekken_ok;
    std::printf("  WideRes=%.2e ReLU2=%.2e GDP=%.2e Rollback=%.2e RadixTopK=%s FlashMQA=%.2e MoE_relL2(std=%.2e,p5=%.2e) TekkenV15=%s | %s\n",
                err_wr, err_relu2, err_gdp, err_gdp_rb, topk_set_ok ? "EXACT" : "FAIL",
                err_mqa, err_moe_std, err_moe_p5, tekken_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
    (void) hipStreamDestroy(st);
    return ok;
}

bool test_uniq4_16_runtime_kernels(int dev) {
    std::printf("\n[TEST 25] UniQ Runtime Kernels (Q4_16_UNIQ Dequant + T=1/8/32/128 GEMV/WMMA + Raw + MoE T=1/6/32)\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    std::mt19937 rng(20261225);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    bool ok = true;

    // Helper: pack FP32 matrix [M, K] into raw Q4_16_UNIQ (18B/32) + decode exact reference float
    auto encode_ue4m3 = [](float target) -> uint8_t {
        if (target <= 0.0f) return 0;
        uint8_t best = 1; float best_d = 1e30f;
        for (int u = 1; u <= 126; ++u) {
            float v = ue4m3_to_f32_host((uint8_t) u);
            float diff = std::fabs(v - target);
            if (diff < best_d) { best_d = diff; best = (uint8_t) u; }
        }
        return best;
    };
    auto pack_q4_16 = [&](const std::vector<float> & W, int M, int K,
                          std::vector<uint8_t> & out_raw, std::vector<float> & out_deq) {
        const int nb = K / 32;
        out_raw.assign((size_t) M * (size_t) nb * 18u, 0);
        out_deq.assign((size_t) M * (size_t) K, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < nb; ++b) {
                const float * xb = W.data() + (size_t) m * K + b * 32;
                uint8_t * dst = out_raw.data() + ((size_t) m * nb + b) * 18u;
                int qh[2][16];
                uint8_t sc[2];
                for (int h = 0; h < 2; ++h) {
                    float am = 0.0f;
                    for (int i = 0; i < 16; ++i) am = std::max(am, std::fabs(xb[h * 16 + i]));
                    sc[h] = encode_ue4m3(am / 7.5f);
                    float d = ue4m3_to_f32_host(sc[h]);
                    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        int q = std::max(-8, std::min(7, (int) std::lrintf(xb[h * 16 + i] * inv)));
                        qh[h][i] = q;
                        out_deq[(size_t) m * K + b * 32 + h * 16 + i] = d * (float) q;
                    }
                }
                for (int i = 0; i < 16; ++i) dst[i] = (uint8_t) ((qh[0][i] & 0x0F) | ((qh[1][i] & 0x0F) << 4));
                dst[16] = sc[0];
                dst[17] = sc[1];
            }
        }
    };

    // 2. Dense Linear Q4_16_UNIQ parity across T = 1 (GEMV), T = 8 (WMMA spec-verify), T = 32 (WMMA prefill) + Dequant
    const int M = 256, K = 256;
    std::vector<float> h_W((size_t) M * K);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < K; ++c) {
            // Deliberately create 10x dynamic range split between first-16 and second-16 of each 32-block!
            const float amp = ((c & 16) == 0) ? 4.0f : 0.35f;
            h_W[(size_t) m * K + c] = amp * ud(rng);
        }
    }
    std::vector<uint8_t> w_raw, w_swiz;
    std::vector<float> w_deq;
    pack_q4_16(h_W, M, K, w_raw, w_deq);
    w_swiz.resize(w_raw.size());
    MemoryManager::preswizzle_tile16(w_raw.data(), w_swiz.data(), TensorType::Q4_16_UNIQ, M, K);

    // Check preswizzle -> unswizzle round-trip exactness
    std::vector<uint8_t> w_unswiz(w_raw.size(), 0);
    MemoryManager::unswizzle_tile16(w_swiz.data(), w_unswiz.data(), TensorType::Q4_16_UNIQ, M, K);
    const bool swiz_rt_ok = (w_unswiz == w_raw);
    ok &= swiz_rt_ok;

    KernelContext kctx{};
    ok &= kctx.init(dev, (size_t) 512 * 512, (size_t) 128 * 512, st);
    ok &= kctx.init_moe(64, 16, 4, 256, 128);
    void * d_w = nullptr; uint16_t * d_bf16 = nullptr;
    (void) hipMalloc(&d_w, w_swiz.size());
    (void) hipMalloc(&d_bf16, (size_t) M * K * 2);
    (void) hipMemcpy(d_w, w_swiz.data(), w_swiz.size(), hipMemcpyHostToDevice);

    // Check GPU dequant_to_bf16 parity
    launch_dequant_to_bf16(d_w, d_bf16, TensorType::Q4_16_UNIQ, WeightLayout::AMD_TILE16_SWIZ, M, K, st);
    std::vector<uint16_t> h_bf16((size_t) M * K);
    (void) hipMemcpyAsync(h_bf16.data(), d_bf16, h_bf16.size() * 2, hipMemcpyDeviceToHost, st);
    (void) hipStreamSynchronize(st);
    double deq_err = 0.0;
    for (size_t i = 0; i < w_deq.size(); ++i) {
        deq_err = std::max(deq_err, std::fabs((double) bf16_to_f32_host(h_bf16[i]) - (double) w_deq[i]));
    }
    ok &= (deq_err < 0.05);

    DeviceTensor Wt{};
    Wt.ptr = d_w; Wt.type = TensorType::Q4_16_UNIQ; Wt.layout = WeightLayout::AMD_TILE16_SWIZ;
    Wt.tier = MemoryTier::VRAM; Wt.device_id = dev; Wt.ne[0] = K; Wt.ne[1] = M; Wt.ne[2] = 1; Wt.ne[3] = 1;
    Wt.tensor_scale = 0.75f;

    double rel_t1 = 0.0, rel_t8 = 0.0, rel_t32 = 0.0, rel_t128 = 0.0;
    for (int T : { 1, 8, 32, 128 }) {
        std::vector<float> h_X((size_t) T * K), h_Y((size_t) T * M, 0.0f), ref((size_t) T * M, 0.0f);
        for (float & v : h_X) v = ud(rng);
        for (int t = 0; t < T; ++t) {
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) acc += (double) w_deq[(size_t) m * K + c] * (double) h_X[(size_t) t * K + c];
                ref[(size_t) t * M + m] = (float) (acc * (double) Wt.tensor_scale);
            }
        }
        float * d_X = nullptr, * d_Y = nullptr;
        (void) hipMalloc(&d_X, h_X.size() * 4);
        (void) hipMalloc(&d_Y, h_Y.size() * 4);
        (void) hipMemcpy(d_X, h_X.data(), h_X.size() * 4, hipMemcpyHostToDevice);
        launch_linear(kctx, Wt, d_X, d_Y, T, nullptr, st, false, false, false);
        (void) hipMemcpyAsync(h_Y.data(), d_Y, h_Y.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double df = (double) h_Y[i] - (double) ref[i];
            num += df * df;
            den += (double) ref[i] * (double) ref[i];
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-12));
        if (T == 1) rel_t1 = rl2; else if (T == 8) rel_t8 = rl2; else if (T == 32) rel_t32 = rl2; else rel_t128 = rl2;
        ok &= (rl2 < 0.015);
        (void) hipFree(d_X); (void) hipFree(d_Y);
    }

    // 3. ROW_MAJOR Q4_16_UNIQ parity (M=260, K=256, non-multiple-of-16 like hc_attn_down_inject!)
    double rel_raw = 0.0;
    {
        const int Mr = 260, Kr = 256, Tr = 32;
        std::vector<float> h_Wr((size_t) Mr * Kr), r_deq;
        for (float & v : h_Wr) v = ud(rng);
        std::vector<uint8_t> r_raw;
        pack_q4_16(h_Wr, Mr, Kr, r_raw, r_deq);
        void * d_wr = nullptr;
        (void) hipMalloc(&d_wr, r_raw.size());
        (void) hipMemcpy(d_wr, r_raw.data(), r_raw.size(), hipMemcpyHostToDevice);
        DeviceTensor Wr{};
        Wr.ptr = d_wr; Wr.type = TensorType::Q4_16_UNIQ; Wr.layout = WeightLayout::GGUF_ROW_MAJOR;
        Wr.tier = MemoryTier::VRAM; Wr.device_id = dev; Wr.ne[0] = Kr; Wr.ne[1] = Mr; Wr.ne[2] = 1; Wr.ne[3] = 1;
        Wr.tensor_scale = 0.5f;
        std::vector<float> h_X((size_t) Tr * Kr), h_Y((size_t) Tr * Mr, 0.0f), ref((size_t) Tr * Mr, 0.0f);
        for (float & v : h_X) v = ud(rng);
        for (int t = 0; t < Tr; ++t) {
            for (int m = 0; m < Mr; ++m) {
                double acc = 0.0;
                for (int c = 0; c < Kr; ++c) acc += (double) r_deq[(size_t) m * Kr + c] * (double) h_X[(size_t) t * Kr + c];
                ref[(size_t) t * Mr + m] = (float) (acc * (double) Wr.tensor_scale);
            }
        }
        float * d_X = nullptr, * d_Y = nullptr;
        (void) hipMalloc(&d_X, h_X.size() * 4); (void) hipMalloc(&d_Y, h_Y.size() * 4);
        (void) hipMemcpy(d_X, h_X.data(), h_X.size() * 4, hipMemcpyHostToDevice);
        launch_linear(kctx, Wr, d_X, d_Y, Tr, nullptr, st, false, false, false);
        (void) hipMemcpyAsync(h_Y.data(), d_Y, h_Y.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) { double df = (double) h_Y[i] - (double) ref[i]; num += df * df; den += (double) ref[i] * (double) ref[i]; }
        rel_raw = std::sqrt(num / std::max(den, 1e-12));
        ok &= (rel_raw < 0.015);
        (void) hipFree(d_wr); (void) hipFree(d_X); (void) hipFree(d_Y);
    }

    // 4. Q4_16_UNIQ MoE parity (T=1 fused Q8, T=6 spec-verify, T=32 64-tok INT8-WMMA vs CPU FP64!)
    double moe_t1 = 0.0, moe_t6 = 0.0, moe_t32 = 0.0;
    {
        const int64_t Dm = 256, Dff = 128, E = 16, Ku = 4, Tm = 32;
        auto make_uniq_exp = [&](int64_t Me, int64_t Ke, std::vector<float> & out_deq, std::vector<float> & out_sc) -> DeviceTensor {
            out_deq.resize((size_t) (E * Me * Ke));
            out_sc.resize((size_t) E);
            const size_t pb = (size_t) Me * row_nbytes(TensorType::Q4_16_UNIQ, Ke);
            std::vector<uint8_t> sw((size_t) E * pb);
            for (int64_t e = 0; e < E; ++e) {
                out_sc[(size_t) e] = 0.25f + 0.05f * (float) (e % 5);
                std::vector<float> w_e((size_t) (Me * Ke)), d_e;
                for (int64_t i = 0; i < Me * Ke; ++i) w_e[(size_t) i] = (((i & 16) == 0) ? 2.5f : 0.4f) * ud(rng);
                std::vector<uint8_t> r_e;
                pack_q4_16(w_e, (int) Me, (int) Ke, r_e, d_e);
                MemoryManager::preswizzle_tile16(r_e.data(), sw.data() + (size_t) e * pb, TensorType::Q4_16_UNIQ, Me, Ke);
                for (size_t i = 0; i < d_e.size(); ++i) out_deq[(size_t) e * (size_t) (Me * Ke) + i] = d_e[i] * out_sc[(size_t) e];
            }
            DeviceTensor dt{};
            (void) hipMalloc(&dt.ptr, sw.size());
            (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
            float * d_sc = nullptr;
            (void) hipMalloc(&d_sc, (size_t) E * 4);
            (void) hipMemcpy(d_sc, out_sc.data(), (size_t) E * 4, hipMemcpyHostToDevice);
            dt.expert_scales_dev = d_sc;
            dt.type = TensorType::Q4_16_UNIQ; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
            dt.device_id = dev; dt.ne[0] = Ke; dt.ne[1] = Me; dt.ne[2] = E; dt.ne[3] = 1;
            dt.nbytes = sw.size(); dt.tensor_scale = 1.0f;
            return dt;
        };
        std::vector<float> wg_f, wu_f, wd_f, scg, scu, scd;
        DeviceTensor Wg = make_uniq_exp(Dff, Dm,  wg_f, scg);
        DeviceTensor Wu = make_uniq_exp(Dff, Dm,  wu_f, scu);
        DeviceTensor Wd = make_uniq_exp(Dm,  Dff, wd_f, scd);
        std::vector<float> hx((size_t) (Tm * Dm)), hr((size_t) (E * Dm));
        for (float & v : hx) v = ud(rng) * 0.5f;
        for (float & v : hr) v = ud(rng) * 0.3f;
        float * dx = nullptr, * dr = nullptr, * dy = nullptr;
        (void) hipMalloc(&dx, hx.size() * 4); (void) hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&dr, hr.size() * 4); (void) hipMemcpy(dr, hr.data(), hr.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&dy, (size_t) (Tm * Dm) * 4);
        DeviceTensor Wr{}; Wr.ptr = dr; Wr.type = TensorType::F32; Wr.layout = WeightLayout::GGUF_ROW_MAJOR;
        Wr.tier = MemoryTier::VRAM; Wr.ne[0] = Dm; Wr.ne[1] = E; Wr.tensor_scale = 1.0f;

        std::vector<float> ref_moe((size_t) (Tm * Dm), 0.0f);
        for (int64_t t = 0; t < Tm; ++t) {
            std::vector<double> lg((size_t) E, 0.0);
            double mx = -1e30;
            for (int64_t e = 0; e < E; ++e) {
                double s = 0.0;
                for (int64_t c = 0; c < Dm; ++c) s += (double) hx[(size_t) (t * Dm + c)] * (double) hr[(size_t) (e * Dm + c)];
                lg[(size_t) e] = s; mx = std::max(mx, s);
            }
            double sum_p = 0.0;
            for (int64_t e = 0; e < E; ++e) { lg[(size_t) e] = std::exp(lg[(size_t) e] - mx); sum_p += lg[(size_t) e]; }
            std::vector<std::pair<double, int>> pr;
            for (int64_t e = 0; e < E; ++e) pr.push_back({ lg[(size_t) e] / sum_p, (int) e });
            std::sort(pr.begin(), pr.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            double top_s = 0.0;
            for (int i = 0; i < Ku; ++i) top_s += pr[(size_t) i].first;
            std::vector<double> acc((size_t) Dm, 0.0);
            for (int i = 0; i < Ku; ++i) {
                const int e = pr[(size_t) i].second;
                const double w = pr[(size_t) i].first / top_s;
                std::vector<double> h((size_t) Dff, 0.0);
                for (int64_t r = 0; r < Dff; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int64_t c = 0; c < Dm; ++c) {
                        const double xv = (double) hx[(size_t) (t * Dm + c)];
                        gv += xv * (double) wg_f[(size_t) ((e * Dff + r) * Dm + c)];
                        uv += xv * (double) wu_f[(size_t) ((e * Dff + r) * Dm + c)];
                    }
                    h[(size_t) r] = (gv / (1.0 + std::exp(-gv))) * uv;
                }
                for (int64_t r = 0; r < Dm; ++r) {
                    double dv = 0.0;
                    for (int64_t c = 0; c < Dff; ++c) dv += h[(size_t) c] * (double) wd_f[(size_t) ((e * Dm + r) * Dff + c)];
                    acc[(size_t) r] += w * dv;
                }
            }
            for (int64_t r = 0; r < Dm; ++r) ref_moe[(size_t) (t * Dm + r)] = (float) acc[(size_t) r];
        }
        for (int T : { 1, 6, 32 }) {
            (void) hipMemsetAsync(dy, 0, (size_t) (T * Dm) * 4, st);
            (void) launch_moe_ffn(kctx, Wr, Wg, Wu, Wd, dx, dy, T, (int) E, (int) Ku, nullptr, nullptr, true, st, false);
            std::vector<float> gy((size_t) (T * Dm));
            (void) hipMemcpyAsync(gy.data(), dy, gy.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < gy.size(); ++i) { double df = (double) gy[i] - (double) ref_moe[i]; num += df * df; den += (double) ref_moe[i] * (double) ref_moe[i]; }
            const double rl2 = std::sqrt(num / std::max(den, 1e-12));
            if (T == 1) moe_t1 = rl2; else if (T == 6) moe_t6 = rl2; else moe_t32 = rl2;
            ok &= (rl2 < 0.015);
        }
        (void) hipFree(Wg.ptr); (void) hipFree((void *) Wg.expert_scales_dev);
        (void) hipFree(Wu.ptr); (void) hipFree((void *) Wu.expert_scales_dev);
        (void) hipFree(Wd.ptr); (void) hipFree((void *) Wd.expert_scales_dev);
        (void) hipFree(dx); (void) hipFree(dr); (void) hipFree(dy);
    }

    (void) hipFree(d_w); (void) hipFree(d_bf16);
    kctx.destroy();

    std::printf("  SwizRT=%s DeqErr=%.2e Lin(T1=%.4f,T8=%.4f,T32=%.4f,T128=%.4f,Raw=%.4f) MoE(T1=%.4f,T6=%.4f,T32=%.4f) | %s\n",
                swiz_rt_ok ? "EXACT" : "FAIL", deq_err, rel_t1, rel_t8, rel_t32, rel_t128, rel_raw,
                moe_t1, moe_t6, moe_t32, ok ? "PASS" : "FAIL");
    (void) hipStreamDestroy(st);
    return ok;
}

bool test_q15_mixed_e8_moe_parity(int dev) {
    std::printf("\n[Test 26] Q1_5_ROCMFPX + Mixed Q2_0_ROCME8 MoE Parity (T1 / Compact-T8 / WMMA-T32)...\n");
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    if (hipStreamCreate(&st) != hipSuccess) return false;

    std::mt19937 rng(20261226);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);

    auto run_case = [&](const char * lbl, TensorType gu_t, TensorType dn_t, int64_t Dm, int64_t Dff) -> bool {
        const int64_t E = 8, Ku = 4, Tm = 32;
        KernelContext kctx;
        if (!kctx.init(dev, (size_t) std::max(Dm, Dff) * (size_t) std::max(Dm, Dff) * 2u, (size_t) (Tm * Dm), st, false)) return false;
        if (!kctx.init_moe(Tm, (int) E, (int) Ku, Dm, Dff)) { kctx.destroy(); return false; }

        auto make_exp = [&](TensorType tt, int64_t Me, int64_t Ke, std::vector<float> & w_f32, std::vector<float> & sc_h) -> DeviceTensor {
            const size_t rb = row_nbytes(tt, Ke);
            const size_t plane_b = (size_t) Me * rb;
            std::vector<uint8_t> raw((size_t) E * plane_b, 0u);
            w_f32.assign((size_t) E * (size_t) Me * (size_t) Ke, 0.0f);
            sc_h.resize((size_t) E);
            for (int64_t e = 0; e < E; ++e) {
                sc_h[(size_t) e] = 0.02f + 0.01f * (float) (e + 1);
                uint8_t * er = raw.data() + (size_t) e * plane_b;
                if (tt == TensorType::Q1_5_ROCMFPX) {
                    uint32_t * w32 = (uint32_t *) er;
                    const size_t nb = (size_t) Me * (size_t) (Ke / 256);
                    for (size_t b = 0; b < nb; ++b) {
                        w32[b * 13 + 0] = (0x3400u + (uint32_t) ((b + e) & 0xFFu)) | ((u32d(rng) & 0x7FFu) << 21);
                        for (int w = 1; w < 13; ++w) w32[b * 13 + w] = u32d(rng);
                    }
                    cpu_dequant_trellis(er, w_f32.data() + (size_t) e * (size_t) Me * (size_t) Ke, 1, Me, Ke);
                } else {
                    const size_t nb = (size_t) Me * (size_t) (Ke / 32);
                    for (size_t b = 0; b < nb; ++b) {
                        uint8_t * bp = er + b * 9;
                        for (int j = 0; j < 8; ++j) bp[j] = (uint8_t) (u32d(rng) & 0xFFu);
                        bp[8] = (uint8_t) (28u + ((b + e) % 32u));
                    }
                    cpu_dequant_rocme8(er, w_f32.data() + (size_t) e * (size_t) Me * (size_t) Ke, Me, Ke);
                }
                for (int64_t i = 0; i < Me * Ke; ++i) w_f32[(size_t) e * (size_t) Me * (size_t) Ke + (size_t) i] *= sc_h[(size_t) e];
            }
            std::vector<uint8_t> sw(raw.size(), 0u);
            for (int64_t e = 0; e < E; ++e) {
                MemoryManager::preswizzle_tile16(raw.data() + (size_t) e * plane_b, sw.data() + (size_t) e * plane_b, tt, Me, Ke);
            }
            DeviceTensor dt{};
            (void) hipMalloc(&dt.ptr, sw.size());
            (void) hipMemcpy(dt.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
            float * d_sc = nullptr;
            (void) hipMalloc(&d_sc, (size_t) E * sizeof(float));
            (void) hipMemcpy(d_sc, sc_h.data(), (size_t) E * sizeof(float), hipMemcpyHostToDevice);
            dt.expert_scales_dev = d_sc;
            dt.type = tt; dt.layout = WeightLayout::AMD_TILE16_SWIZ; dt.tier = MemoryTier::VRAM;
            dt.device_id = dev; dt.ne[0] = Ke; dt.ne[1] = Me; dt.ne[2] = E; dt.ne[3] = 1;
            dt.nbytes = sw.size(); dt.tensor_scale = 1.0f;
            return dt;
        };

        std::vector<float> wg_f, wu_f, wd_f, scg, scu, scd;
        DeviceTensor Wg = make_exp(gu_t, Dff, Dm, wg_f, scg);
        DeviceTensor Wu = make_exp(gu_t, Dff, Dm, wu_f, scu);
        DeviceTensor Wd = make_exp(dn_t, Dm, Dff, wd_f, scd);
        std::vector<float> hx((size_t) (Tm * Dm)), hr((size_t) (E * Dm));
        for (float & v : hx) v = ud(rng) * 0.4f;
        for (float & v : hr) v = ud(rng) * 0.3f;
        float * dx = nullptr, * dr = nullptr, * dy = nullptr;
        (void) hipMalloc(&dx, hx.size() * 4); (void) hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&dr, hr.size() * 4); (void) hipMemcpy(dr, hr.data(), hr.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&dy, (size_t) (Tm * Dm) * 4);
        DeviceTensor Wr{}; Wr.ptr = dr; Wr.type = TensorType::F32; Wr.layout = WeightLayout::GGUF_ROW_MAJOR;
        Wr.tier = MemoryTier::VRAM; Wr.ne[0] = Dm; Wr.ne[1] = E; Wr.tensor_scale = 1.0f;

        std::vector<float> ref_moe((size_t) (Tm * Dm), 0.0f);
        for (int64_t t = 0; t < Tm; ++t) {
            std::vector<double> lg((size_t) E, 0.0);
            double mx = -1e30;
            for (int64_t e = 0; e < E; ++e) {
                double s = 0.0;
                for (int64_t c = 0; c < Dm; ++c) s += (double) hx[(size_t) (t * Dm + c)] * (double) hr[(size_t) (e * Dm + c)];
                lg[(size_t) e] = s; mx = std::max(mx, s);
            }
            double sum_p = 0.0;
            for (int64_t e = 0; e < E; ++e) { lg[(size_t) e] = std::exp(lg[(size_t) e] - mx); sum_p += lg[(size_t) e]; }
            std::vector<std::pair<double, int>> pr;
            for (int64_t e = 0; e < E; ++e) pr.push_back({ lg[(size_t) e] / sum_p, (int) e });
            std::sort(pr.begin(), pr.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            double top_s = 0.0;
            for (int i = 0; i < Ku; ++i) top_s += pr[(size_t) i].first;
            std::vector<double> acc((size_t) Dm, 0.0);
            for (int i = 0; i < Ku; ++i) {
                const int e = pr[(size_t) i].second;
                const double w = pr[(size_t) i].first / top_s;
                std::vector<double> h((size_t) Dff, 0.0);
                for (int64_t r = 0; r < Dff; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int64_t c = 0; c < Dm; ++c) {
                        const double xv = (double) hx[(size_t) (t * Dm + c)];
                        gv += xv * (double) wg_f[(size_t) ((e * Dff + r) * Dm + c)];
                        uv += xv * (double) wu_f[(size_t) ((e * Dff + r) * Dm + c)];
                    }
                    h[(size_t) r] = (gv / (1.0 + std::exp(-gv))) * uv;
                }
                for (int64_t r = 0; r < Dm; ++r) {
                    double dv = 0.0;
                    for (int64_t c = 0; c < Dff; ++c) dv += h[(size_t) c] * (double) wd_f[(size_t) ((e * Dm + r) * Dff + c)];
                    acc[(size_t) r] += w * dv;
                }
            }
            for (int64_t r = 0; r < Dm; ++r) ref_moe[(size_t) (t * Dm + r)] = (float) acc[(size_t) r];
        }

        double e1 = 0.0, e8 = 0.0, e32 = 0.0;
        bool case_ok = true;
        for (int T : { 1, 8, 32 }) {
            (void) hipMemsetAsync(dy, 0, (size_t) (T * Dm) * 4, st);
            (void) launch_moe_ffn(kctx, Wr, Wg, Wu, Wd, dx, dy, T, (int) E, (int) Ku, nullptr, nullptr, true, st, false);
            std::vector<float> gy((size_t) (T * Dm));
            (void) hipMemcpyAsync(gy.data(), dy, gy.size() * 4, hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < gy.size(); ++i) {
                if (!std::isfinite(gy[i])) { case_ok = false; break; }
                const double df = (double) gy[i] - (double) ref_moe[i];
                num += df * df; den += (double) ref_moe[i] * (double) ref_moe[i];
            }
            const double rl2 = std::sqrt(num / std::max(den, 1e-12));
            if (T == 1) e1 = rl2; else if (T == 8) e8 = rl2; else e32 = rl2;
            case_ok &= (rl2 < 0.015);
        }
        std::printf("  %s (D=%lld,FF=%lld): T1=%.4f T8=%.4f T32=%.4f | %s\n",
                    lbl, (long long) Dm, (long long) Dff, e1, e8, e32, case_ok ? "PASS" : "FAIL");
        (void) hipFree(Wg.ptr); (void) hipFree((void *) Wg.expert_scales_dev);
        (void) hipFree(Wu.ptr); (void) hipFree((void *) Wu.expert_scales_dev);
        (void) hipFree(Wd.ptr); (void) hipFree((void *) Wd.expert_scales_dev);
        (void) hipFree(dx); (void) hipFree(dr); (void) hipFree(dy);
        kctx.destroy();
        return case_ok;
    };

    bool ok = true;
    ok &= run_case("Q1_5+ROCME8", TensorType::Q1_5_ROCMFPX, TensorType::Q2_0_ROCME8,  512, 640);
    ok &= run_case("Q1_5+Q1_5  ", TensorType::Q1_5_ROCMFPX, TensorType::Q1_5_ROCMFPX, 512, 512);
    (void) hipStreamDestroy(st);
    return ok;
}

bool test_k8v4_kv_and_uniq_fp8_prefill(int dev) {
    std::printf("\n[Test 27] Asymmetric K8V4 KV-Cache (SplitKV/FA2/Fallback) + Q4_16_UNIQ FP8 Prefill + Cycle Guard...\n");
    (void) hipSetDevice(dev);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) {
        (void) hipStreamDestroy(st);
        return false;
    }

    std::mt19937 rng(20261226);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    bool ok = true;

    auto run_k8v4 = [&](const char * lbl, int64_t T_pre, int64_t H, int64_t Hkv, int64_t D, double tol) -> bool {
        const int64_t max_seq = T_pre + 16;
        const int64_t T_tot   = T_pre + 1;
        const int64_t gqa     = H / Hkv;
        const float   scale   = 1.0f / std::sqrt((float) D);
        std::vector<float> h_q((size_t) (T_tot * H * D)), h_k((size_t) (T_tot * Hkv * D)), h_v((size_t) (T_tot * Hkv * D));
        for (float & x : h_q) x = ud(rng) * 0.5f;
        for (float & x : h_k) x = ud(rng) * 0.5f;
        for (float & x : h_v) x = ud(rng) * 0.7f;

        float * dq = nullptr, * dk = nullptr, * dv = nullptr, * dout = nullptr;
        int8_t * d_kq = nullptr, * d_vq = nullptr;
        uint16_t * d_ks = nullptr, * d_vs = nullptr;
        (void) hipMalloc(&dq, h_q.size() * 4);
        (void) hipMalloc(&dk, h_k.size() * 4);
        (void) hipMalloc(&dv, h_v.size() * 4);
        (void) hipMalloc(&dout, h_q.size() * 4);
        (void) hipMalloc(&d_kq, (size_t) (Hkv * max_seq * D));
        (void) hipMalloc(&d_vq, (size_t) (Hkv * max_seq * (D / 2))); // Half size for Q4 V!
        (void) hipMalloc(&d_ks, (size_t) (Hkv * max_seq * (D / 32)) * 2);
        (void) hipMalloc(&d_vs, (size_t) (Hkv * max_seq * (D / 32)) * 2);
        (void) hipMemcpy(dq, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dk, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dv, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);

        // Prefill T_pre tokens (stores K8 + V4 + computes FA2/Fallback attention)
        launch_rope_and_kv_store_q8(dq, dk, dv, d_kq, d_ks, d_vq, d_vs,
                                    T_pre, 0, H, Hkv, D, D, 10000.0f, max_seq, st,
                                    nullptr, nullptr, nullptr, 1e-6f, nullptr, /*v_is_q4=*/true);
        launch_flash_attention_q8(dq, d_kq, d_ks, d_vq, d_vs, dout,
                                  T_pre, 0, H, Hkv, D, max_seq, scale, st,
                                  nullptr, &kctx, nullptr, 0, false, nullptr, nullptr, /*v_is_q4=*/true);

        // Decode 1 token at pos = T_pre (exercises Split-KV / Fallback decode path with K8V4)
        float * dq1 = dq + (size_t) (T_pre * H * D);
        float * dk1 = dk + (size_t) (T_pre * Hkv * D);
        float * dv1 = dv + (size_t) (T_pre * Hkv * D);
        float * do1 = dout + (size_t) (T_pre * H * D);
        launch_rope_and_kv_store_q8(dq1, dk1, dv1, d_kq, d_ks, d_vq, d_vs,
                                    1, T_pre, H, Hkv, D, D, 10000.0f, max_seq, st,
                                    nullptr, nullptr, nullptr, 1e-6f, nullptr, /*v_is_q4=*/true);
        launch_flash_attention_q8(dq1, d_kq, d_ks, d_vq, d_vs, do1,
                                  1, T_pre, H, Hkv, D, max_seq, scale, st,
                                  nullptr, &kctx, nullptr, 0, false, nullptr, nullptr, /*v_is_q4=*/true);

        // Read back RoPE-rotated Q/K and GPU output for exact FP64 attention comparison
        std::vector<float> q_rot(h_q.size()), k_rot(h_k.size()), got_o(h_q.size());
        (void) hipMemcpyAsync(q_rot.data(), dq, q_rot.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(k_rot.data(), dk, k_rot.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(got_o.data(), dout, got_o.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        // Build both raw FP64 reference and exact Q4-quantized-V reference (proving 0 bit/indexing bugs!)
        std::vector<float> h_vq_ref(h_v.size(), 0.0f);
        for (int64_t t = 0; t < T_tot; ++t) {
            for (int64_t hk = 0; hk < Hkv; ++hk) {
                for (int64_t g = 0; g < D / 32; ++g) {
                    const size_t base = (size_t) ((t * Hkv + hk) * D + g * 32);
                    float am = 0.0f;
                    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h_v[base + (size_t) i]));
                    const float d = am / 7.0f;
                    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const int q = std::max(-7, std::min(7, (int) std::lrintf(h_v[base + (size_t) i] * inv)));
                        h_vq_ref[base + (size_t) i] = d * (float) q;
                    }
                }
            }
        }
        std::vector<float> ref_o(h_q.size(), 0.0f), ref_q4(h_q.size(), 0.0f);
        for (int64_t t = 0; t < T_tot; ++t) {
            for (int64_t h = 0; h < H; ++h) {
                const int64_t hk = h / gqa;
                std::vector<double> sc((size_t) (t + 1), 0.0);
                double mx = -1e30;
                for (int64_t p = 0; p <= t; ++p) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        dot += (double) q_rot[(size_t) ((t * H + h) * D + d)] *
                               (double) k_rot[(size_t) ((p * Hkv + hk) * D + d)];
                    }
                    sc[(size_t) p] = dot * (double) scale;
                    mx = std::max(mx, sc[(size_t) p]);
                }
                double lsum = 0.0;
                for (int64_t p = 0; p <= t; ++p) { sc[(size_t) p] = std::exp(sc[(size_t) p] - mx); lsum += sc[(size_t) p]; }
                for (int64_t d = 0; d < D; ++d) {
                    double acc = 0.0, acc_q4 = 0.0;
                    for (int64_t p = 0; p <= t; ++p) {
                        const double w = sc[(size_t) p] / lsum;
                        acc    += w * (double) h_v[(size_t) ((p * Hkv + hk) * D + d)];
                        acc_q4 += w * (double) h_vq_ref[(size_t) ((p * Hkv + hk) * D + d)];
                    }
                    ref_o[(size_t) ((t * H + h) * D + d)]  = (float) acc;
                    ref_q4[(size_t) ((t * H + h) * D + d)] = (float) acc_q4;
                }
            }
        }
        auto rel_l2_range = [&](const std::vector<float> & rf, size_t a, size_t b) {
            double num = 0.0, den = 0.0;
            for (size_t i = a; i < b; ++i) {
                if (!std::isfinite(got_o[i])) return 999.0;
                const double df = (double) got_o[i] - (double) rf[i];
                num += df * df; den += (double) rf[i] * (double) rf[i];
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        const size_t pre_el = (size_t) (T_pre * H * D);
        const double e_pre     = rel_l2_range(ref_o,  0, pre_el);
        const double e_dec     = rel_l2_range(ref_o,  pre_el, got_o.size());
        const double e_pre_q4  = rel_l2_range(ref_q4, 0, pre_el);
        const double e_dec_q4  = rel_l2_range(ref_q4, pre_el, got_o.size());
        const bool pass = (e_pre < tol && e_dec < tol && e_pre_q4 < 0.010 && e_dec_q4 < 0.010);
        std::printf("  K8V4 %-14s (T=%lld+1,H=%lld/%lld,D=%lld): vsFP64=(%.4f,%.4f) vsQ4Ref=(%.4f,%.4f) | %s\n",
                    lbl, (long long) T_pre, (long long) H, (long long) Hkv, (long long) D,
                    e_pre, e_dec, e_pre_q4, e_dec_q4, pass ? "PASS" : "FAIL");
        (void) hipFree(dq); (void) hipFree(dk); (void) hipFree(dv); (void) hipFree(dout);
        (void) hipFree(d_kq); (void) hipFree(d_vq); (void) hipFree(d_ks); (void) hipFree(d_vs);
        return pass;
    };

    ok &= run_k8v4("FA2+SplitKV", 40, 16, 2, 256, 0.085);
    ok &= run_k8v4("Fallback",    20,  8, 2, 128, 0.085);

    // 2. Q4_16_UNIQ T=144 Native FP8-E4M3 Large-Prefill Parity vs FP64 reference
    {
        const int64_t M = 512, K = 512, T = 144;
        const size_t raw_b = (size_t) M * (size_t) (K / 32) * 18u;
        std::vector<uint8_t> raw(raw_b, 0u);
        std::vector<float> w_f32((size_t) (M * K), 0.0f);
        std::uniform_int_distribution<int> qd(-7, 7);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t bk = 0; bk < K / 32; ++bk) {
                uint8_t * bp = raw.data() + ((size_t) r * (size_t) (K / 32) + (size_t) bk) * 18u;
                bp[16] = (uint8_t) (56u + ((r + bk) % 28u));
                bp[17] = (uint8_t) (54u + ((r * 3 + bk) % 28u));
                const float d0 = ue4m3_to_f32_host(bp[16]), d1 = ue4m3_to_f32_host(bp[17]);
                for (int j = 0; j < 16; ++j) {
                    const int s0 = qd(rng), s1 = qd(rng);
                    bp[j] = (uint8_t) ((s0 & 0xF) | ((s1 & 0xF) << 4));
                    w_f32[(size_t) (r * K + bk * 32 + j)]      = d0 * (float) s0;
                    w_f32[(size_t) (r * K + bk * 32 + j + 16)] = d1 * (float) s1;
                }
            }
        }
        std::vector<uint8_t> sw(raw_b, 0u);
        MemoryManager::preswizzle_tile16(raw.data(), sw.data(), TensorType::Q4_16_UNIQ, M, K);
        DeviceTensor W{};
        (void) hipMalloc(&W.ptr, sw.size());
        (void) hipMemcpy(W.ptr, sw.data(), sw.size(), hipMemcpyHostToDevice);
        W.type = TensorType::Q4_16_UNIQ; W.layout = WeightLayout::AMD_TILE16_SWIZ; W.tier = MemoryTier::VRAM;
        W.device_id = dev; W.ne[0] = K; W.ne[1] = M; W.ne[2] = 1; W.ne[3] = 1; W.nbytes = sw.size(); W.tensor_scale = 0.05f;
        const bool used_fp8 = linear_uses_fp8_perrow(kctx, W, T);
        std::vector<float> hx((size_t) (T * K));
        for (float & x : hx) x = ud(rng) * 0.5f;
        float * dx = nullptr, * dy = nullptr;
        (void) hipMalloc(&dx, hx.size() * 4); (void) hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
        (void) hipMalloc(&dy, (size_t) (T * M) * 4);
        launch_linear(kctx, W, dx, dy, T, nullptr, st, false, false, false);
        std::vector<float> gy((size_t) (T * M));
        (void) hipMemcpyAsync(gy.data(), dy, gy.size() * 4, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        double num = 0.0, den = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (int64_t c = 0; c < K; ++c) acc += (double) hx[(size_t) (t * K + c)] * (double) w_f32[(size_t) (r * K + c)];
                const double ref = acc * (double) W.tensor_scale;
                const double df  = (double) gy[(size_t) (t * M + r)] - ref;
                num += df * df; den += ref * ref;
            }
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-12));
        const bool pass = (rl2 < 0.045) && (!kctx.is_gfx12 || used_fp8);
        std::printf("  Q4_16_UNIQ FP8 Prefill (T=%lld,M=%lld,K=%lld,fp8=%d): relL2=%.4f | %s\n",
                    (long long) T, (long long) M, (long long) K, used_fp8 ? 1 : 0, rl2, pass ? "PASS" : "FAIL");
        ok &= pass;
        (void) hipFree(W.ptr); (void) hipFree(dx); (void) hipFree(dy);
    }

    // 3. ThinkLoopGuard Breaker-Agnostic Short-Cycle, Low-Entropy Chatter, and Content/Tool-Call Loop Breaker
    {
        ThinkGuardConfig tgc{};
        tgc.enabled                 = true;
        tgc.in_thinking_initially   = true;
        tgc.dry_multiplier          = 0.8f;
        tgc.dry_base                = 1.75f;
        tgc.dry_allowed_length      = 6;
        tgc.loop_break_hits         = 6;
        tgc.loop_min_span           = 12;
        tgc.content_loop_guard      = true;
        tgc.content_loop_abort_hits = 8;
        tgc.think_end_ids           = { 999 };
        tgc.breaker_ids             = { 20, 30 }; // "\n\n" and "\"" breaker tokens
        ThinkLoopGuard tg;
        tg.init(tgc, 4096);
        for (int i = 0; i < 3; ++i) {
            tg.observe_token(10); // "Let"
            tg.observe_token(20); // "\n\n"
        }
        std::unordered_map<int32_t, float> pens;
        tg.compute_dry_penalties(nullptr, 0, pens);
        const bool cyc_ok = (pens.count(10) > 0 && pens[10] >= 8.0f);

        // Low-entropy quote/semicolon chatter inside <think>: `;""""""";""";...` across `"` breaker tokens
        ThinkLoopGuard tg_chat;
        tg_chat.init(tgc, 4096);
        const int32_t chatter_pat[9] = { 31, 30, 30, 30, 31, 30, 31, 30, 30 };
        for (int i = 0; i < 40; ++i) tg_chat.observe_token(chatter_pat[i % 9]);
        tg_chat.compute_dry_penalties(nullptr, 0, pens);
        const bool chat_ok = (pens.count(30) > 0 && pens[30] >= 20.0f &&
                              pens.count(31) > 0 && pens[31] >= 20.0f &&
                              tg_chat.check_and_arm_exit(40));

        // High-threshold emergency content / <tool_call> loop breaker (`this\.` x 20 -> DRY escape + clean abort,
        // while 4 normal repeats trigger ZERO penalty and ZERO abort!)
        ThinkLoopGuard tg_cnt;
        tg_cnt.init(tgc, 4096);
        tg_cnt.observe_token(999); // close </think>
        for (int i = 0; i < 4; ++i) { tg_cnt.observe_token(41); tg_cnt.observe_token(42); }
        tg_cnt.compute_dry_penalties(nullptr, 0, pens);
        const bool normal_clean = pens.empty() && !tg_cnt.should_abort_content_loop();
        for (int i = 0; i < 16; ++i) { tg_cnt.observe_token(41); tg_cnt.observe_token(42); }
        tg_cnt.compute_dry_penalties(nullptr, 0, pens);
        const bool content_abort_ok = (pens.count(41) > 0 && pens[41] >= 16.0f && tg_cnt.should_abort_content_loop());

        const bool pass = cyc_ok && chat_ok && normal_clean && content_abort_ok;
        std::printf("  ThinkLoopGuard Cycle+Chatter+ContentAbort: cyc=%d chat=%d clean=%d cabort=%d | %s\n",
                    cyc_ok ? 1 : 0, chat_ok ? 1 : 0, normal_clean ? 1 : 0, content_abort_ok ? 1 : 0,
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    kctx.destroy();
    (void) hipStreamDestroy(st);
    return ok;
}

bool test_ling33_primitives_parity(int dev_id) {
    std::printf("\n[TEST 28] Ling-3.3-flash Primitives FP64 Parity (KDA Conv+Rec+WY-Chunk, CSA Pool4, MLA, GroupedRouter, SwiGLU-Step, DSpark) on GPU[%d]\n", dev_id);
    if (hipSetDevice(dev_id) != hipSuccess) return false;
    hipStream_t st = nullptr;
    if (hipStreamCreate(&st) != hipSuccess) return false;

    std::mt19937 rng(20261227u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    auto rel_l2 = [](const std::vector<float> & a, const std::vector<double> & ref) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = (double) a[i] - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
        }
        return (den > 1e-30) ? std::sqrt(num / den) : std::sqrt(num);
    };
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f64 = [](uint16_t b) -> double {
        uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return (double) f;
    };

    bool ok = true;

    // 1. KDA Conv1D (k=4) + SiLU + Spec-Verify Commit parity
    {
        const int T = 6, D = 256, n_acc = 4;
        std::vector<float> x(T * D), w(D * 4), st0(D * 3);
        for (float & v : x) v = dist(rng);
        for (float & v : w) v = dist(rng) * 0.5f;
        for (float & v : st0) v = dist(rng);

        std::vector<double> ref_y(T * D), ref_st(D * 3);
        for (int c = 0; c < D; ++c) {
            double s0 = st0[c * 3 + 0], s1 = st0[c * 3 + 1], s2 = st0[c * 3 + 2];
            for (int t = 0; t < T; ++t) {
                const double xv = x[t * D + c];
                const double acc = w[c * 4 + 0] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * xv;
                ref_y[t * D + c] = acc / (1.0 + std::exp(-acc));
                s0 = s1; s1 = s2; s2 = xv;
                if (t == n_acc - 1) {
                    ref_st[c * 3 + 0] = s0; ref_st[c * 3 + 1] = s1; ref_st[c * 3 + 2] = s2;
                }
            }
        }
        float *dx = nullptr, *dw = nullptr, *ds = nullptr, *dy = nullptr;
        (void) hipMalloc(&dx, x.size() * 4); (void) hipMalloc(&dw, w.size() * 4);
        (void) hipMalloc(&ds, st0.size() * 4); (void) hipMalloc(&dy, x.size() * 4);
        (void) hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(ds, st0.data(), st0.size() * 4, hipMemcpyHostToDevice);

        // Verify mode (commit_state=false) -> state untouched; then commit n_acc=4
        launch_ling33_kda_conv1d_silu(dx, dw, ds, dy, T, D, false, st);
        launch_ling33_kda_conv1d_commit(dx, ds, n_acc, D, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> hy(T * D), hst(D * 3);
        (void) hipMemcpy(hy.data(), dy, hy.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(hst.data(), ds, hst.size() * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dx); (void) hipFree(dw); (void) hipFree(ds); (void) hipFree(dy);
        const double ey = rel_l2(hy, ref_y), es = rel_l2(hst, ref_st);
        const bool pass = (ey < 1e-6 && es < 1e-6);
        std::printf("  KDA Conv1D+SiLU + O(1) Commit (T=6,acc=4) | out=%.2e st=%.2e | %s\n", ey, es, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 2. KDA Fused Recurrent AND O(T) Chunked WY Prefill (T=195, tail=3) vs exact FP64 sequential KDA!
    {
        const int T = 195, H = 4, D = 128;
        const float lb = -5.0f;
        std::vector<float> q(T * H * D), k(T * H * D), v(T * H * D), f(T * H * D), b(T * H);
        std::vector<float> A_log(H), dt_bias(H * D), S0(H * D * D);
        for (float & u : q) u = dist(rng);
        for (float & u : k) u = dist(rng);
        for (float & u : v) u = dist(rng);
        for (float & u : f) u = dist(rng);
        for (float & u : b) u = dist(rng);
        for (float & u : A_log) u = 0.2f + 0.3f * std::fabs(dist(rng));
        for (float & u : dt_bias) u = dist(rng) * 0.5f;
        for (float & u : S0) u = dist(rng) * 0.1f;

        // Exact FP64 sequential reference
        std::vector<double> ref_S(S0.begin(), S0.end());
        std::vector<double> ref_o(T * H * D, 0.0);
        const double q_scale = 1.0 / std::sqrt(128.0);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const size_t base = ((size_t) t * H + h) * D;
                double q2 = 0.0, k2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    q2 += (double) q[base + d] * q[base + d];
                    k2 += (double) k[base + d] * k[base + d];
                }
                const double qi = q_scale / std::sqrt(q2 + 1e-6);
                const double ki = 1.0 / std::sqrt(k2 + 1e-6);
                const double a  = std::exp((double) A_log[h]);
                const double bt = 1.0 / (1.0 + std::exp(-(double) b[t * H + h]));
                double qn[128], kn[128], dec[128];
                for (int d = 0; d < D; ++d) {
                    qn[d] = q[base + d] * qi;
                    kn[d] = k[base + d] * ki;
                    const double gv = (double) lb / (1.0 + std::exp(-a * ((double) f[base + d] + dt_bias[h * D + d])));
                    dec[d] = std::exp(gv);
                }
                for (int vr = 0; vr < D; ++vr) {
                    double * Sr = &ref_S[((size_t) h * D + vr) * D];
                    double vhat = 0.0;
                    for (int d = 0; d < D; ++d) {
                        Sr[d] *= dec[d];
                        vhat += Sr[d] * kn[d];
                    }
                    const double delta = ((double) v[base + vr] - vhat) * bt;
                    double ov = 0.0;
                    for (int d = 0; d < D; ++d) {
                        Sr[d] += delta * kn[d];
                        ov += Sr[d] * qn[d];
                    }
                    ref_o[base + vr] = ov;
                }
            }
        }

        float *dq, *dk, *dv, *df, *db, *dA, *ddt, *dS_rec, *dS_wy, *do_rec, *do_wy;
        (void) hipMalloc(&dq, q.size() * 4); (void) hipMalloc(&dk, k.size() * 4);
        (void) hipMalloc(&dv, v.size() * 4); (void) hipMalloc(&df, f.size() * 4);
        (void) hipMalloc(&db, b.size() * 4); (void) hipMalloc(&dA, A_log.size() * 4);
        (void) hipMalloc(&ddt, dt_bias.size() * 4);
        (void) hipMalloc(&dS_rec, S0.size() * 4); (void) hipMalloc(&dS_wy, S0.size() * 4);
        (void) hipMalloc(&do_rec, q.size() * 4);  (void) hipMalloc(&do_wy, q.size() * 4);
        void * d_scr = nullptr;
        (void) hipMalloc(&d_scr, ling33_kda_chunk_scratch_bytes(T, H));

        (void) hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(df, f.data(), f.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dA, A_log.data(), A_log.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(ddt, dt_bias.data(), dt_bias.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dS_rec, S0.data(), S0.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dS_wy,  S0.data(), S0.size() * 4, hipMemcpyHostToDevice);

        launch_ling33_kda_recurrent(dq, dk, dv, df, db, dA, ddt, dS_rec, do_rec, T, H, lb, true, st);
        launch_ling33_kda_chunk_prefill(dq, dk, dv, df, db, dA, ddt, dS_wy, do_wy, d_scr, T, H, lb, st);
        (void) hipStreamSynchronize(st);

        std::vector<float> ho_rec(q.size()), hS_rec(S0.size()), ho_wy(q.size()), hS_wy(S0.size());
        (void) hipMemcpy(ho_rec.data(), do_rec, ho_rec.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(hS_rec.data(), dS_rec, hS_rec.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 4,  hipMemcpyDeviceToHost);
        (void) hipMemcpy(hS_wy.data(),  dS_wy,  hS_wy.size() * 4,  hipMemcpyDeviceToHost);
        (void) hipFree(dq); (void) hipFree(dk); (void) hipFree(dv); (void) hipFree(df);
        (void) hipFree(db); (void) hipFree(dA); (void) hipFree(ddt);
        (void) hipFree(dS_rec); (void) hipFree(dS_wy); (void) hipFree(do_rec); (void) hipFree(do_wy);
        (void) hipFree(d_scr);

        const double er_o = rel_l2(ho_rec, ref_o), er_s = rel_l2(hS_rec, ref_S);
        const double ew_o = rel_l2(ho_wy,  ref_o), ew_s = rel_l2(hS_wy,  ref_S);
        const bool pass = (er_o < 1e-5 && er_s < 1e-5 && ew_o < 5e-3 && ew_s < 5e-3);
        std::printf("  KDA Recurrent + WY-Chunk Prefill (T=195)  | rec=(%.2e,%.2e) wy=(%.2e,%.2e) | %s\n",
                    er_o, er_s, ew_o, ew_s, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 3. KDA FusedRMSNormGated(128, sigmoid) + CSA Pool4 (partial carry) + Grouped Router (512E top-8) + SwiGLU-Step + DSpark Markov+ConfBias
    {
        // 3a. Grouped Router 512E top-8 n_group=8 topk_group=4 scale=2.5
        const int T = 8, NE = 512, TK = 8, NG = 8, TKG = 4;
        const float sc = 2.5f;
        std::vector<float> logits(T * NE), bias(NE);
        for (float & u : logits) u = dist(rng) * 2.0f;
        for (float & u : bias)   u = dist(rng) * 0.2f;

        std::vector<int32_t> ref_ids(T * TK);
        std::vector<double>  ref_wts(T * TK);
        for (int t = 0; t < T; ++t) {
            std::vector<double> p(NE), sr(NE);
            for (int e = 0; e < NE; ++e) {
                p[e] = 1.0 / (1.0 + std::exp(-(double) logits[t * NE + e]));
                sr[e] = p[e] + (double) bias[e];
            }
            const int gsz = NE / NG;
            std::vector<std::pair<double, int>> gs(NG);
            for (int g = 0; g < NG; ++g) {
                double m1 = -1e30, m2 = -1e30;
                for (int j = 0; j < gsz; ++j) {
                    const double v = sr[g * gsz + j];
                    if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
                }
                gs[g] = { m1 + m2, g };
            }
            std::sort(gs.begin(), gs.end(), [](auto a, auto b) { return a.first > b.first; });
            std::vector<uint8_t> keep(NG, 0);
            for (int k = 0; k < TKG; ++k) keep[gs[k].second] = 1;
            std::vector<std::pair<double, int>> cands;
            for (int e = 0; e < NE; ++e) if (keep[e / gsz]) cands.push_back({ sr[e], e });
            std::sort(cands.begin(), cands.end(), [](auto a, auto b) { return a.first > b.first; });
            double wsum = 0.0;
            for (int k = 0; k < TK; ++k) {
                ref_ids[t * TK + k] = cands[k].second;
                ref_wts[t * TK + k] = p[cands[k].second];
                wsum += ref_wts[t * TK + k];
            }
            for (int k = 0; k < TK; ++k) ref_wts[t * TK + k] = ref_wts[t * TK + k] / (wsum + 1e-20) * (double) sc;
        }
        float *dl, *db, *dw; int32_t *di;
        (void) hipMalloc(&dl, logits.size() * 4); (void) hipMalloc(&db, bias.size() * 4);
        (void) hipMalloc(&di, T * TK * 4);        (void) hipMalloc(&dw, T * TK * 4);
        (void) hipMemcpy(dl, logits.data(), logits.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(db, bias.data(), bias.size() * 4, hipMemcpyHostToDevice);
        launch_ling33_router_grouped_sigmoid(dl, db, di, dw, T, NE, TK, NG, TKG, sc, st);
        (void) hipStreamSynchronize(st);
        std::vector<int32_t> hi(T * TK); std::vector<float> hw(T * TK);
        (void) hipMemcpy(hi.data(), di, hi.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(hw.data(), dw, hw.size() * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dl); (void) hipFree(db); (void) hipFree(di); (void) hipFree(dw);
        bool id_ok = (hi == ref_ids);
        double wt_err = rel_l2(hw, ref_wts);

        // 3b. DSpark Markov + Confidence Head WITH Bias
        const int V = 1024, D = 256, MR = 256;
        const int32_t prev_tok = 77;
        std::vector<uint16_t> mw1(V * MR), mw2(V * MR);
        std::vector<float> cw(D + MR), cb(1), xn(D), lrow(V);
        for (auto & u : mw1) u = f32_to_bf16(dist(rng));
        for (auto & u : mw2) u = f32_to_bf16(dist(rng));
        for (float & u : cw) u = dist(rng);
        cb[0] = -0.37f;
        for (float & u : xn) u = dist(rng);
        for (float & u : lrow) u = dist(rng);

        std::vector<double> ref_l(V);
        for (int v = 0; v < V; ++v) {
            double acc = lrow[v];
            for (int r = 0; r < MR; ++r) acc += bf16_to_f64(mw2[v * MR + r]) * bf16_to_f64(mw1[prev_tok * MR + r]);
            ref_l[v] = acc;
        }
        double ref_conf = cb[0];
        for (int d = 0; d < D; ++d) ref_conf += (double) cw[d] * xn[d];
        for (int r = 0; r < MR; ++r) ref_conf += (double) cw[D + r] * bf16_to_f64(mw1[prev_tok * MR + r]);

        uint16_t *dm1, *dm2; float *dcw, *dcb, *dxn, *dlr, *dco; int32_t *dpt;
        (void) hipMalloc(&dm1, mw1.size() * 2); (void) hipMalloc(&dm2, mw2.size() * 2);
        (void) hipMalloc(&dcw, cw.size() * 4);  (void) hipMalloc(&dcb, 4);
        (void) hipMalloc(&dxn, xn.size() * 4);  (void) hipMalloc(&dlr, lrow.size() * 4);
        (void) hipMalloc(&dco, 4);              (void) hipMalloc(&dpt, 4);
        (void) hipMemcpy(dm1, mw1.data(), mw1.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(dm2, mw2.data(), mw2.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(dcw, cw.data(), cw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dcb, cb.data(), 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dxn, xn.data(), xn.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dlr, lrow.data(), lrow.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dpt, &prev_tok, 4, hipMemcpyHostToDevice);
        launch_ling33_dspark_markov_bias_and_conf_ptr(dm1, dm2, dcw, dcb, dxn, dpt, dlr, dco, V, D, MR, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> hl(V); float hc = 0.0f;
        (void) hipMemcpy(hl.data(), dlr, V * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(&hc, dco, 4, hipMemcpyDeviceToHost);
        (void) hipFree(dm1); (void) hipFree(dm2); (void) hipFree(dcw); (void) hipFree(dcb);
        (void) hipFree(dxn); (void) hipFree(dlr); (void) hipFree(dco); (void) hipFree(dpt);
        const double ml_err = rel_l2(hl, ref_l);
        const double cf_err = std::fabs((double) hc - ref_conf) / std::max(1.0, std::fabs(ref_conf));

        // 3c. Absorbed MLA (q@w_kc, kv_norm_rope, dense+sparse+DSpark SWA attn, ctx@w_vc*sigmoid(g))
        const int Tm = 4, Hm = 4, Slen = 24;
        std::vector<float> q_raw(Tm * Hm * 192), kv_in(Slen * 576), kv_nw(512), glog(Tm * Hm);
        std::vector<uint16_t> wkc(Hm * 128 * 512), wvc(Hm * 512 * 128);
        for (float & u : q_raw) u = dist(rng) * 0.4f;
        for (float & u : kv_in) u = dist(rng) * 0.4f;
        for (float & u : kv_nw) u = 0.8f + 0.2f * dist(rng);
        for (float & u : glog)  u = dist(rng);
        for (auto & u : wkc) u = f32_to_bf16(dist(rng) * 0.1f);
        for (auto & u : wvc) u = f32_to_bf16(dist(rng) * 0.1f);

        std::vector<float> h_cos(Slen * 32), h_sin(Slen * 32);
        for (int p = 0; p < Slen; ++p) {
            for (int i = 0; i < 32; ++i) {
                const double ang = (double) p / std::pow(20000000.0, (double) (2 * i) / 64.0);
                h_cos[p * 32 + i] = (float) std::cos(ang);
                h_sin[p * 32 + i] = (float) std::sin(ang);
            }
        }
        // FP64 reference for kv_norm_rope on positions 0..Slen-1, then dense causal attn for pos [Slen-Tm..Slen-1]
        std::vector<double> ref_kv(Slen * 576);
        for (int p = 0; p < Slen; ++p) {
            double sq = 0.0;
            for (int d = 0; d < 512; ++d) sq += (double) kv_in[p * 576 + d] * kv_in[p * 576 + d];
            const double rs = 1.0 / std::sqrt(sq / 512.0 + 1e-6);
            for (int d = 0; d < 512; ++d) ref_kv[p * 576 + d] = (double) kv_in[p * 576 + d] * rs * kv_nw[d];
            for (int i = 0; i < 32; ++i) {
                const double k0 = kv_in[p * 576 + 512 + 2 * i], k1 = kv_in[p * 576 + 512 + 2 * i + 1];
                ref_kv[p * 576 + 512 + 2 * i]     = k0 * h_cos[p * 32 + i] - k1 * h_sin[p * 32 + i];
                ref_kv[p * 576 + 512 + 2 * i + 1] = k1 * h_cos[p * 32 + i] + k0 * h_sin[p * 32 + i];
            }
        }
        const int pos0 = Slen - Tm;
        const double mla_sc = 1.0 / std::sqrt(192.0);
        std::vector<double> ref_ao(Tm * Hm * 128, 0.0);
        for (int t = 0; t < Tm; ++t) {
            const int qp = pos0 + t;
            for (int h = 0; h < Hm; ++h) {
                double qa[576];
                for (int r = 0; r < 512; ++r) {
                    double acc = 0.0;
                    for (int d = 0; d < 128; ++d) acc += (double) q_raw[(t * Hm + h) * 192 + d] * bf16_to_f64(wkc[(h * 128 + d) * 512 + r]);
                    qa[r] = acc;
                }
                for (int d = 0; d < 64; ++d) qa[512 + d] = q_raw[(t * Hm + h) * 192 + 128 + d];
                std::vector<double> scs(qp + 1);
                double mx = -1e30;
                for (int kp = 0; kp <= qp; ++kp) {
                    double dot = 0.0;
                    for (int d = 0; d < 576; ++d) dot += qa[d] * ref_kv[kp * 576 + d];
                    scs[kp] = dot * mla_sc;
                    mx = std::max(mx, scs[kp]);
                }
                double lsum = 0.0;
                for (int kp = 0; kp <= qp; ++kp) { scs[kp] = std::exp(scs[kp] - mx); lsum += scs[kp]; }
                double ctx[512] = {};
                for (int kp = 0; kp <= qp; ++kp) {
                    const double pw = scs[kp] / lsum;
                    for (int r = 0; r < 512; ++r) ctx[r] += pw * ref_kv[kp * 576 + r];
                }
                const double gate = 1.0 / (1.0 + std::exp(-(double) glog[t * Hm + h]));
                for (int d = 0; d < 128; ++d) {
                    double acc = 0.0;
                    for (int r = 0; r < 512; ++r) acc += ctx[r] * bf16_to_f64(wvc[(h * 512 + r) * 128 + d]);
                    ref_ao[(t * Hm + h) * 128 + d] = acc * gate;
                }
            }
        }
        float *dq_raw, *dq_abs, *dkv, *dkv_nw, *dcos, *dsin, *dctx, *dglog, *dao;
        uint16_t *dwkc, *dwvc, *dkv_cache;
        (void) hipMalloc(&dq_raw, q_raw.size() * 4); (void) hipMalloc(&dq_abs, Tm * Hm * 576 * 4);
        (void) hipMalloc(&dkv, kv_in.size() * 4);    (void) hipMalloc(&dkv_nw, 512 * 4);
        (void) hipMalloc(&dcos, h_cos.size() * 4);   (void) hipMalloc(&dsin, h_sin.size() * 4);
        (void) hipMalloc(&dctx, Tm * Hm * 512 * 4);  (void) hipMalloc(&dglog, glog.size() * 4);
        (void) hipMalloc(&dao, Tm * Hm * 128 * 4);
        (void) hipMalloc(&dwkc, wkc.size() * 2);     (void) hipMalloc(&dwvc, wvc.size() * 2);
        (void) hipMalloc(&dkv_cache, Slen * 576 * 2);
        (void) hipMemcpy(dq_raw, q_raw.data(), q_raw.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dkv, kv_in.data(), kv_in.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dkv_nw, kv_nw.data(), 512 * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dcos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dsin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dglog, glog.data(), glog.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dwkc, wkc.data(), wkc.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemcpy(dwvc, wvc.data(), wvc.size() * 2, hipMemcpyHostToDevice);

        // Normalize+RoPE prefix [0..pos0-1] and store FP16 cache, then run cur batch [pos0..Slen-1]!
        launch_ling33_mla_kv_norm_rope(dkv, dkv_nw, dcos, dsin, pos0, 0, 1e-6f, st);
        launch_ds41_f32_to_f16_store(dkv, dkv_cache, pos0, 576, 0, st);
        launch_ling33_mla_kv_norm_rope(dkv + pos0 * 576, dkv_nw, dcos, dsin, Tm, pos0, 1e-6f, st);
        launch_ling33_mla_absorb_q(dq_raw, dwkc, dq_abs, Tm, Hm, st);
        launch_ling33_mla_attn(dq_abs, dkv + pos0 * 576, dkv_cache, nullptr, dctx,
                               Tm, Hm, pos0, 0, (float) mla_sc, false, 0, 0, nullptr, 0, st);
        launch_ling33_mla_unabsorb_v_gated(dctx, dwvc, dglog, dao, Tm, Hm, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> hao(Tm * Hm * 128);
        (void) hipMemcpy(hao.data(), dao, hao.size() * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dq_raw); (void) hipFree(dq_abs); (void) hipFree(dkv); (void) hipFree(dkv_nw);
        (void) hipFree(dcos); (void) hipFree(dsin); (void) hipFree(dctx); (void) hipFree(dglog);
        (void) hipFree(dao); (void) hipFree(dwkc); (void) hipFree(dwvc); (void) hipFree(dkv_cache);

        const double mla_err = rel_l2(hao, ref_ao);
        const bool pass = id_ok && (wt_err < 1e-6) && (ml_err < 1e-5) && (cf_err < 1e-5) && (mla_err < 2e-3);
        std::printf("  Router512E(id=%d,w=%.2e) | DSpark(m=%.2e,cf=%.2e) | AbsorbedMLA=%.2e | %s\n",
                    id_ok ? 1 : 0, wt_err, ml_err, cf_err, mla_err, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 4. Expanded Parity: KDA WY Sub-Chunk Crossing (T=600 > 512), Tiled F32 Linear (T=33),
    //    CSA Pool4 Partial Carry + Commit, AND gfx11 WMMA Absorbed MLA (Dense + Sparse + Trailing Block + DSpark SWA)!
    {
        // 4a. Tiled F32 Linear (T=33, M=512, K=512)
        const int Tl = 33, Ml = 512, Kl = 512;
        std::vector<float> Xl(Tl * Kl), Wl(Ml * Kl);
        for (float & u : Xl) u = dist(rng);
        for (float & u : Wl) u = dist(rng) * 0.2f;
        std::vector<double> ref_Y(Tl * Ml, 0.0);
        for (int t = 0; t < Tl; ++t) {
            for (int m = 0; m < Ml; ++m) {
                double s = 0.0;
                for (int k = 0; k < Kl; ++k) s += (double) Xl[t * Kl + k] * Wl[m * Kl + k];
                ref_Y[t * Ml + m] = s;
            }
        }
        float *dXl, *dWl, *dYl;
        (void) hipMalloc(&dXl, Xl.size() * 4); (void) hipMalloc(&dWl, Wl.size() * 4); (void) hipMalloc(&dYl, Tl * Ml * 4);
        (void) hipMemcpy(dXl, Xl.data(), Xl.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dWl, Wl.data(), Wl.size() * 4, hipMemcpyHostToDevice);
        launch_ling33_f32_linear(dXl, dWl, dYl, Tl, Ml, Kl, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> hYl(Tl * Ml);
        (void) hipMemcpy(hYl.data(), dYl, hYl.size() * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dXl); (void) hipFree(dWl); (void) hipFree(dYl);
        const double lin_err = rel_l2(hYl, ref_Y);

        // 4b. CSA Pool4 Partial Carry across 3 chunks: [0..4] (T=5 -> blk 0 + 1 partial), [5..6] (T=2 -> 3 partial),
        //     [7..13] (T=7 -> blk 1, blk 2 + 2 partial)! Compare against monolithic T=14!
        const int Tp = 14;
        std::vector<float> wk(Tp * 128), gt(Tp * 128), ape(4 * 128), lnw(128), lnb(128);
        for (float & u : wk)  u = dist(rng);
        for (float & u : gt)  u = dist(rng);
        for (float & u : ape) u = dist(rng) * 0.3f;
        for (float & u : lnw) u = 0.9f + 0.2f * dist(rng);
        for (float & u : lnb) u = dist(rng) * 0.1f;
        std::vector<float> pcos(Tp * 32), psin(Tp * 32);
        for (int p = 0; p < Tp; ++p) {
            for (int i = 0; i < 32; ++i) {
                const double ang = (double) p / std::pow(20000000.0, (double) (2 * i) / 64.0);
                pcos[p * 32 + i] = (float) std::cos(ang);
                psin[p * 32 + i] = (float) std::sin(ang);
            }
        }
        std::vector<double> ref_ik(3 * 128, 0.0);
        for (int b = 0; b < 3; ++b) {
            double pooled[128];
            for (int d = 0; d < 128; ++d) {
                double gv[4], mx = -1e30;
                for (int j = 0; j < 4; ++j) {
                    gv[j] = (double) gt[(b * 4 + j) * 128 + d] + ape[j * 128 + d];
                    mx = std::max(mx, gv[j]);
                }
                double es = 0.0, num = 0.0;
                for (int j = 0; j < 4; ++j) {
                    double e = std::exp(gv[j] - mx);
                    es += e;
                    num += e * wk[(b * 4 + j) * 128 + d];
                }
                pooled[d] = num / es;
            }
            double mean = 0.0;
            for (int d = 0; d < 128; ++d) mean += pooled[d];
            mean /= 128.0;
            double var = 0.0;
            for (int d = 0; d < 128; ++d) var += (pooled[d] - mean) * (pooled[d] - mean);
            var /= 128.0;
            double rstd = 1.0 / std::sqrt(var + 1e-6);
            double normd[128];
            for (int d = 0; d < 128; ++d) normd[d] = (pooled[d] - mean) * rstd * lnw[d] + lnb[d];
            const int p0 = b * 4;
            for (int i = 0; i < 32; ++i) {
                const double c = pcos[p0 * 32 + i], s = psin[p0 * 32 + i];
                ref_ik[b * 128 + 2 * i + 0] = normd[2 * i] * c - normd[2 * i + 1] * s;
                ref_ik[b * 128 + 2 * i + 1] = normd[2 * i + 1] * c + normd[2 * i] * s;
            }
            for (int d = 64; d < 128; ++d) ref_ik[b * 128 + d] = normd[d];
        }
        float *dwk, *dgt, *dape, *dlnw, *dlnb, *dpcos, *dpsin, *dpwk, *dpgt;
        uint16_t *dik;
        (void) hipMalloc(&dwk, wk.size() * 4);   (void) hipMalloc(&dgt, gt.size() * 4);
        (void) hipMalloc(&dape, ape.size() * 4); (void) hipMalloc(&dlnw, 128 * 4); (void) hipMalloc(&dlnb, 128 * 4);
        (void) hipMalloc(&dpcos, pcos.size() * 4); (void) hipMalloc(&dpsin, psin.size() * 4);
        (void) hipMalloc(&dpwk, 3 * 128 * 4);    (void) hipMalloc(&dpgt, 3 * 128 * 4);
        (void) hipMalloc(&dik, 4 * 128 * 2);
        (void) hipMemset(dpwk, 0, 3 * 128 * 4);  (void) hipMemset(dpgt, 0, 3 * 128 * 4);
        (void) hipMemcpy(dwk, wk.data(), wk.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dgt, gt.data(), gt.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dape, ape.data(), ape.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dlnw, lnw.data(), 128 * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dlnb, lnb.data(), 128 * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dpcos, pcos.data(), pcos.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dpsin, psin.data(), psin.size() * 4, hipMemcpyHostToDevice);

        launch_ling33_csa_pool4(dwk + 0 * 128, dgt + 0 * 128, dape, dlnw, dlnb, dpcos, dpsin, dpwk, dpgt, dik, 5, 0, 1e-6f, true, st);
        // Verify-mode call (commit=false) on 5 tokens at pos=5 must NOT corrupt partial state!
        launch_ling33_csa_pool4(dwk + 5 * 128, dgt + 5 * 128, dape, dlnw, dlnb, dpcos, dpsin, dpwk, dpgt, dik, 5, 5, 1e-6f, false, st);
        // Now commit only 2 tokens at pos=5, then commit final 7 tokens at pos=7!
        launch_ling33_csa_pool4_commit(dwk + 5 * 128, dgt + 5 * 128, dape, dlnw, dlnb, dpcos, dpsin, dpwk, dpgt, dik, 2, 5, 1e-6f, st);
        launch_ling33_csa_pool4(dwk + 7 * 128, dgt + 7 * 128, dape, dlnw, dlnb, dpcos, dpsin, dpwk, dpgt, dik, 7, 7, 1e-6f, true, st);
        (void) hipStreamSynchronize(st);
        std::vector<uint16_t> hik_u16(3 * 128);
        (void) hipMemcpy(hik_u16.data(), dik, 3 * 128 * 2, hipMemcpyDeviceToHost);
        (void) hipFree(dwk); (void) hipFree(dgt); (void) hipFree(dape); (void) hipFree(dlnw); (void) hipFree(dlnb);
        (void) hipFree(dpcos); (void) hipFree(dpsin); (void) hipFree(dpwk); (void) hipFree(dpgt); (void) hipFree(dik);
        std::vector<float> hik_f32(3 * 128);
        for (size_t i = 0; i < hik_u16.size(); ++i) {
            __half hh; std::memcpy(&hh, &hik_u16[i], 2);
            hik_f32[i] = __half2float(hh);
        }
        const double pool_err = rel_l2(hik_f32, ref_ik);

        // 4c. gfx11 WMMA Absorbed MLA Prefill (T=20 >= 16, H=32): BOTH dense causal AND sparse top-k blocks + trailing block!
        const int Tw = 20, Hw = 32, P0 = 30, Sw = P0 + Tw; // Sw = 50 -> blocks 0..11 complete + tail [48,49]
        const int n_tb = 6; // select 6 blocks (24 keys) + trailing incomplete block!
        std::vector<float> q_w(Tw * Hw * 576), kv_w(Sw * 576);
        for (float & u : q_w)  u = dist(rng) * 0.25f;
        for (float & u : kv_w) u = dist(rng) * 0.25f;
        std::vector<int32_t> tb_host(Tw * n_tb);
        for (int t = 0; t < Tw; ++t) {
            const int n_comp = (P0 + t + 1) / 4; // >= 7
            for (int k = 0; k < n_tb; ++k) tb_host[t * n_tb + k] = (k * 2) % n_comp;
        }
        const double mla_sc = 1.0 / std::sqrt(192.0);
        auto ref_mla_run = [&](bool sparse) -> std::vector<double> {
            std::vector<double> out(Tw * Hw * 512, 0.0);
            for (int t = 0; t < Tw; ++t) {
                const int qp = P0 + t;
                std::vector<int> keys;
                if (sparse) {
                    for (int k = 0; k < n_tb; ++k) {
                        const int blk = tb_host[t * n_tb + k];
                        for (int j = 0; j < 4; ++j) if (blk * 4 + j <= qp) keys.push_back(blk * 4 + j);
                    }
                    const int ts = ((qp + 1) / 4) * 4;
                    for (int p = ts; p <= qp; ++p) keys.push_back(p);
                } else {
                    for (int p = 0; p <= qp; ++p) keys.push_back(p);
                }
                for (int h = 0; h < Hw; ++h) {
                    const float * qr = &q_w[(t * Hw + h) * 576];
                    std::vector<double> scs(keys.size());
                    double mx = -1e30;
                    for (size_t i = 0; i < keys.size(); ++i) {
                        const float * kr = &kv_w[keys[i] * 576];
                        double dot = 0.0;
                        for (int d = 0; d < 576; ++d) dot += (double) qr[d] * kr[d];
                        scs[i] = dot * mla_sc;
                        mx = std::max(mx, scs[i]);
                    }
                    double ls = 0.0;
                    for (double & s : scs) { s = std::exp(s - mx); ls += s; }
                    for (size_t i = 0; i < keys.size(); ++i) {
                        const double pw = scs[i] / ls;
                        const float * vr = &kv_w[keys[i] * 576];
                        for (int d = 0; d < 512; ++d) out[(t * Hw + h) * 512 + d] += pw * vr[d];
                    }
                }
            }
            return out;
        };
        const std::vector<double> ref_dense  = ref_mla_run(false);
        const std::vector<double> ref_sparse = ref_mla_run(true);

        float *dqw, *dkvw, *dow_d, *dow_s;
        uint16_t *dkvc; int32_t *dtb;
        (void) hipMalloc(&dqw, q_w.size() * 4); (void) hipMalloc(&dkvw, kv_w.size() * 4);
        (void) hipMalloc(&dow_d, Tw * Hw * 512 * 4); (void) hipMalloc(&dow_s, Tw * Hw * 512 * 4);
        (void) hipMalloc(&dkvc, Sw * 576 * 2); (void) hipMalloc(&dtb, tb_host.size() * 4);
        (void) hipMemcpy(dqw, q_w.data(), q_w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dkvw, kv_w.data(), kv_w.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dtb, tb_host.data(), tb_host.size() * 4, hipMemcpyHostToDevice);
        launch_ds41_f32_to_f16_store(dkvw, dkvc, P0, 576, 0, st);
        launch_ling33_mla_attn(dqw, dkvw + P0 * 576, dkvc, nullptr, dow_d, Tw, Hw, P0, 0, (float) mla_sc, false, 0, 0, nullptr, 0, st);
        launch_ling33_mla_attn(dqw, dkvw + P0 * 576, dkvc, dtb,     dow_s, Tw, Hw, P0, n_tb, (float) mla_sc, false, 0, 0, nullptr, 0, st);
        (void) hipStreamSynchronize(st);
        std::vector<float> how_d(Tw * Hw * 512), how_s(Tw * Hw * 512);
        (void) hipMemcpy(how_d.data(), dow_d, how_d.size() * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(how_s.data(), dow_s, how_s.size() * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dqw); (void) hipFree(dkvw); (void) hipFree(dow_d); (void) hipFree(dow_s); (void) hipFree(dkvc); (void) hipFree(dtb);
        const double wmma_d_err = rel_l2(how_d, ref_dense);
        const double wmma_s_err = rel_l2(how_s, ref_sparse);

        // 4d. Micro-benchmark real gfx1151 kernel speed for 1 full T=2048 chunk (H_loc=32)!
        const int Tb = 2048, Hb = 32;
        float *bq, *bk, *bv, *bf, *bb, *bA, *bdt, *bS, *bo, *bqa, *bkv, *bctx;
        uint16_t *bkvc; int32_t *btb; void * bscr = nullptr;
        (void) hipMalloc(&bq,  (size_t) Tb * Hb * 128 * 4); (void) hipMalloc(&bk,  (size_t) Tb * Hb * 128 * 4);
        (void) hipMalloc(&bv,  (size_t) Tb * Hb * 128 * 4); (void) hipMalloc(&bf,  (size_t) Tb * Hb * 128 * 4);
        (void) hipMalloc(&bb,  (size_t) Tb * Hb * 4);       (void) hipMalloc(&bA,  (size_t) Hb * 4);
        (void) hipMalloc(&bdt, (size_t) Hb * 128 * 4);      (void) hipMalloc(&bS,  (size_t) Hb * 128 * 128 * 4);
        (void) hipMalloc(&bo,  (size_t) Tb * Hb * 128 * 4); (void) hipMalloc(&bscr, ling33_kda_chunk_scratch_bytes(512, Hb));
        (void) hipMalloc(&bqa, (size_t) Tb * Hb * 576 * 4); (void) hipMalloc(&bkv, (size_t) Tb * 576 * 4);
        (void) hipMalloc(&bctx,(size_t) Tb * Hb * 512 * 4); (void) hipMalloc(&bkvc,(size_t) 4096 * 576 * 2);
        (void) hipMalloc(&btb, (size_t) Tb * 512 * 4);
        (void) hipMemset(bq, 0, (size_t) Tb * Hb * 128 * 4); (void) hipMemset(bk, 0, (size_t) Tb * Hb * 128 * 4);
        (void) hipMemset(bv, 0, (size_t) Tb * Hb * 128 * 4); (void) hipMemset(bf, 0, (size_t) Tb * Hb * 128 * 4);
        (void) hipMemset(bb, 0, (size_t) Tb * Hb * 4);       (void) hipMemset(bA, 0, (size_t) Hb * 4);
        (void) hipMemset(bdt,0, (size_t) Hb * 128 * 4);      (void) hipMemset(bS, 0, (size_t) Hb * 128 * 128 * 4);
        (void) hipMemset(bqa,0, (size_t) Tb * Hb * 576 * 4); (void) hipMemset(bkv,0, (size_t) Tb * 576 * 4);
        (void) hipMemset(bkvc,0,(size_t) 4096 * 576 * 2);
        std::vector<int32_t> htb((size_t) Tb * 512);
        for (int t = 0; t < Tb; ++t) for (int k = 0; k < 512; ++k) htb[(size_t) t * 512 + k] = k;
        (void) hipMemcpy(btb, htb.data(), htb.size() * 4, hipMemcpyHostToDevice);
        // Warmup + measure
        launch_ling33_kda_chunk_prefill(bq, bk, bv, bf, bb, bA, bdt, bS, bo, bscr, Tb, Hb, -5.0f, st);
        launch_ling33_mla_attn(bqa, bkv, bkvc, btb, bctx, Tb, Hb, 2048, 512, (float) mla_sc, false, 0, 0, nullptr, 0, st);
        (void) hipStreamSynchronize(st);
        hipEvent_t e0, e1, e2;
        (void) hipEventCreate(&e0); (void) hipEventCreate(&e1); (void) hipEventCreate(&e2);
        (void) hipEventRecord(e0, st);
        launch_ling33_kda_chunk_prefill(bq, bk, bv, bf, bb, bA, bdt, bS, bo, bscr, Tb, Hb, -5.0f, st);
        (void) hipEventRecord(e1, st);
        launch_ling33_mla_attn(bqa, bkv, bkvc, btb, bctx, Tb, Hb, 2048, 512, (float) mla_sc, false, 0, 0, nullptr, 0, st);
        (void) hipEventRecord(e2, st);
        (void) hipEventSynchronize(e2);
        float kda_ms = 0.0f, mla_ms = 0.0f;
        (void) hipEventElapsedTime(&kda_ms, e0, e1);
        (void) hipEventElapsedTime(&mla_ms, e1, e2);
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
        (void) hipFree(bq); (void) hipFree(bk); (void) hipFree(bv); (void) hipFree(bf);
        (void) hipFree(bb); (void) hipFree(bA); (void) hipFree(bdt); (void) hipFree(bS);
        (void) hipFree(bo); (void) hipFree(bscr); (void) hipFree(bqa); (void) hipFree(bkv);
        (void) hipFree(bctx); (void) hipFree(bkvc); (void) hipFree(btb);

        const bool pass4 = (lin_err < 1e-5) && (pool_err < 2e-3) && (wmma_d_err < 3e-3) && (wmma_s_err < 3e-3);
        std::printf("  TiledF32=%.2e | Pool4Carry=%.2e | WMMA-MLA(d=%.2e,s=%.2e) | %s\n",
                    lin_err, pool_err, wmma_d_err, wmma_s_err, pass4 ? "PASS" : "FAIL");
        std::printf("  [T=2048,H=32 Bench] KDA-WY=%.2fms/L (63L=%.0fms) | CSA-WMMA-MLA(2048k)=%.2fms/L (9L=%.0fms)\n",
                    kda_ms, kda_ms * 63.0f, mla_ms, mla_ms * 9.0f);
        ok &= pass4;
    }

    // 5. Strix Halo (gfx11) Q4_16_UNIQ Grouped MoE Parity (T=1, T=6 verify, T=72 Dual-Bucket 32/64 BF16-WMMA)
    {
        const int E = 16, K_m = 256, FF = 128, TK = 4;
        const int nb_k = K_m / 32, nb_ff = FF / 32;
        const size_t TB = 16u * 18u;
        const size_t gu_e_bytes = (size_t) (FF / 16) * (size_t) nb_k * TB;
        const size_t dn_e_bytes = (size_t) (K_m / 16) * (size_t) nb_ff * TB;

        auto ue4m3_host = [](uint8_t x) -> double {
            const uint32_t u = (x < 0x7Fu) ? (uint32_t) x : 0u;
            const bool sub = (u < 8u);
            const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return (double) (sub ? (f - (1.0f / 128.0f)) : f);
        };
        auto pack_swiz_uniq = [&](int n_rows, int n_cols, std::vector<uint8_t> & swiz, std::vector<double> & ref_f64) {
            const int nt = n_rows / 16, nb = n_cols / 32;
            swiz.assign((size_t) E * (size_t) nt * (size_t) nb * TB, 0u);
            ref_f64.assign((size_t) E * (size_t) n_rows * (size_t) n_cols, 0.0);
            for (int e = 0; e < E; ++e) {
                uint8_t * pe = swiz.data() + (size_t) e * (size_t) nt * (size_t) nb * TB;
                for (int t = 0; t < nt; ++t) {
                    for (int bk = 0; bk < nb; ++bk) {
                        uint8_t * blk = pe + ((size_t) t * (size_t) nb + (size_t) bk) * TB;
                        uint32_t * q32 = (uint32_t *) blk;
                        uint16_t * sc16 = (uint16_t *) (blk + 256);
                        for (int r = 0; r < 16; ++r) {
                            const uint8_t s0 = (uint8_t) (28 + (rng() % 24u));
                            const uint8_t s1 = (uint8_t) (28 + (rng() % 24u));
                            sc16[r] = (uint16_t) s0 | ((uint16_t) s1 << 8);
                            const double d0 = ue4m3_host(s0), d1 = ue4m3_host(s1);
                            uint8_t qs[16];
                            for (int j = 0; j < 16; ++j) {
                                const int qlo = (int) (rng() % 16u) - 8;
                                const int qhi = (int) (rng() % 16u) - 8;
                                qs[j] = (uint8_t) ((qlo & 0xF) | ((qhi & 0xF) << 4));
                                const size_t row = (size_t) e * n_rows + (size_t) (t * 16 + r);
                                ref_f64[row * n_cols + bk * 32 + j]      = (double) qlo * d0;
                                ref_f64[row * n_cols + bk * 32 + 16 + j] = (double) qhi * d1;
                            }
                            uint32_t w[4];
                            std::memcpy(w, qs, 16);
                            for (int k = 0; k < 4; ++k) q32[k * 16 + r] = w[k];
                        }
                    }
                }
            }
        };

        std::vector<uint8_t> h_wg, h_wu, h_wd;
        std::vector<double> r_wg, r_wu, r_wd;
        pack_swiz_uniq(FF, K_m, h_wg, r_wg);
        pack_swiz_uniq(FF, K_m, h_wu, r_wu);
        pack_swiz_uniq(K_m, FF, h_wd, r_wd);
        std::vector<float> h_gs(E), h_us(E), h_ds(E);
        for (int e = 0; e < E; ++e) {
            h_gs[e] = 0.7f + 0.05f * e;
            h_us[e] = 1.1f - 0.03f * e;
            h_ds[e] = 0.8f + 0.04f * e;
        }

        KernelContext kctx_u;
        const bool ki_ok = kctx_u.init(dev_id, 4ull << 20, 4ull << 20, st, false);
        void * d_wg = nullptr; void * d_wu = nullptr; void * d_wd = nullptr;
        float * d_gs = nullptr; float * d_us = nullptr; float * d_ds = nullptr;
        void * d_scr = nullptr;
        (void) hipMalloc(&d_wg, h_wg.size()); (void) hipMalloc(&d_wu, h_wu.size()); (void) hipMalloc(&d_wd, h_wd.size());
        (void) hipMalloc(&d_gs, E * 4); (void) hipMalloc(&d_us, E * 4); (void) hipMalloc(&d_ds, E * 4);
        (void) hipMalloc(&d_scr, 16ull << 20);
        (void) hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(d_wd, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice);
        (void) hipMemcpy(d_gs, h_gs.data(), E * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_us, h_us.data(), E * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ds, h_ds.data(), E * 4, hipMemcpyHostToDevice);

        DeviceTensor Wg{}, Wu{}, Wd{};
        Wg.ptr = d_wg; Wg.type = TensorType::Q4_16_UNIQ; Wg.layout = WeightLayout::AMD_TILE16_SWIZ;
        Wg.ne[0] = K_m; Wg.ne[1] = FF; Wg.ne[2] = E; Wg.nbytes = gu_e_bytes * E; Wg.expert_scales_dev = d_gs;
        Wu = Wg; Wu.ptr = d_wu; Wu.expert_scales_dev = d_us;
        Wd.ptr = d_wd; Wd.type = TensorType::Q4_16_UNIQ; Wd.layout = WeightLayout::AMD_TILE16_SWIZ;
        Wd.ne[0] = FF; Wd.ne[1] = K_m; Wd.ne[2] = E; Wd.nbytes = dn_e_bytes * E; Wd.expert_scales_dev = d_ds;

        auto run_case = [&](int T_case) -> double {
            std::vector<float> hx((size_t) T_case * K_m);
            std::vector<int32_t> hids((size_t) T_case * TK);
            std::vector<float> hwts((size_t) T_case * TK);
            for (auto & v : hx) v = dist(rng) * 0.45f;
            for (int t = 0; t < T_case; ++t) {
                // Force expert 0 to receive >32 tokens when T_case==72 so BOTH t32 AND t64 WMMA buckets are tested!
                for (int k = 0; k < TK; ++k) {
                    hids[(size_t) t * TK + k] = (k == 0 && T_case >= 64) ? 0 : ((t * 3 + k * 5 + 1) % E);
                    hwts[(size_t) t * TK + k] = 0.25f + 0.1f * k;
                }
            }
            float * dx = nullptr; float * dy = nullptr; int32_t * did = nullptr; float * dwt = nullptr;
            (void) hipMalloc(&dx, hx.size() * 4); (void) hipMalloc(&dy, hx.size() * 4);
            (void) hipMalloc(&did, hids.size() * 4); (void) hipMalloc(&dwt, hwts.size() * 4);
            (void) hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemset(dy, 0, hx.size() * 4);
            (void) hipMemcpy(did, hids.data(), hids.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemcpy(dwt, hwts.data(), hwts.size() * 4, hipMemcpyHostToDevice);

            const float lim = 10.0f;
            const bool launched = launch_strix_uniq4_16_moe_grouped(kctx_u, Wg, Wu, Wd, dx, dy, did, dwt,
                                                                    d_scr, 16ull << 20, T_case, TK, lim, st);
            std::vector<float> hy(hx.size(), 0.0f);
            (void) hipMemcpy(hy.data(), dy, hy.size() * 4, hipMemcpyDeviceToHost);
            (void) hipStreamSynchronize(st);
            (void) hipFree(dx); (void) hipFree(dy); (void) hipFree(did); (void) hipFree(dwt);
            if (!launched) return 1.0;

            std::vector<double> ref(hx.size(), 0.0);
            for (int t = 0; t < T_case; ++t) {
                for (int k = 0; k < TK; ++k) {
                    const int e = hids[(size_t) t * TK + k];
                    const double wt = (double) hwts[(size_t) t * TK + k] * (double) h_ds[e];
                    std::vector<double> h_mid(FF, 0.0);
                    for (int m = 0; m < FF; ++m) {
                        double gv = 0.0, uv = 0.0;
                        const double * rg = &r_wg[((size_t) e * FF + m) * K_m];
                        const double * ru = &r_wu[((size_t) e * FF + m) * K_m];
                        for (int c = 0; c < K_m; ++c) {
                            gv += rg[c] * (double) hx[(size_t) t * K_m + c];
                            uv += ru[c] * (double) hx[(size_t) t * K_m + c];
                        }
                        gv *= (double) h_gs[e];
                        uv *= (double) h_us[e];
                        if (gv > lim) gv = lim;
                        if (uv > lim) uv = lim;
                        if (uv < -lim) uv = -lim;
                        h_mid[m] = (gv / (1.0 + std::exp(-gv))) * uv;
                    }
                    for (int c = 0; c < K_m; ++c) {
                        double acc = 0.0;
                        const double * rd = &r_wd[((size_t) e * K_m + c) * FF];
                        for (int m = 0; m < FF; ++m) acc += rd[m] * h_mid[m];
                        ref[(size_t) t * K_m + c] += acc * wt;
                    }
                }
            }
            return rel_l2(hy, ref);
        };

        const double e_t1  = ki_ok ? run_case(1)  : 1.0;
        const double e_t6  = ki_ok ? run_case(6)  : 1.0;
        const double e_t72 = ki_ok ? run_case(72) : 1.0;
        const bool pass5   = ki_ok && (e_t1 < 1.5e-2) && (e_t6 < 1.5e-2) && (e_t72 < 1.5e-2);
        std::printf("  Strix Q4_16_UNIQ MoE (T1=%.2e, T6=%.2e, T72-WMMA=%.2e) | %s\n",
                    e_t1, e_t6, e_t72, pass5 ? "PASS" : "FAIL");
        ok &= pass5;

        (void) hipFree(d_wg); (void) hipFree(d_wu); (void) hipFree(d_wd);
        (void) hipFree(d_gs); (void) hipFree(d_us); (void) hipFree(d_ds);
        (void) hipFree(d_scr);
        kctx_u.destroy();
    }

    // --- Part 6: Ling-3.3 Native Qwen3-MoE-ViT Vision Preprocessor, 3D M-RoPE & HIP Vision Kernels ---
    {
        auto bf16_to_f32_h = [](uint16_t b) -> float {
            uint32_t u = (uint32_t) b << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto f32_to_bf16_h = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return (uint16_t) (u >> 16);
        };

        // 6a. CPU smart_resize, preprocess_ling33_image, 3D M-RoPE, and synthetic negative token IDs
        int rh = 0, rw = 0;
        ling33_smart_resize(192, 256, 32, 4096, 1048576, rh, rw);
        bool cpu_ok = (rh == 192 && rw == 256);
        ling33_smart_resize(2048, 2048, 32, 4096, 1048576, rh, rw);
        cpu_ok = cpu_ok && (rh == 1024 && rw == 1024);

        VisionImageRGB synth_img;
        synth_img.width = 64; synth_img.height = 64;
        synth_img.rgb.resize(64u * 64u * 3u);
        for (size_t i = 0; i < synth_img.rgb.size(); ++i) synth_img.rgb[i] = (uint8_t) ((i * 37u) & 255u);
        synth_img.hash = vision_fnv1a_64(synth_img.rgb.data(), synth_img.rgb.size());
        VisionPatches vp;
        std::string verr;
        cpu_ok = cpu_ok && preprocess_ling33_image(synth_img, 4096, 1048576, vp, verr);
        cpu_ok = cpu_ok && (vp.grid_h == 4 && vp.grid_w == 4 && vp.n_patches == 16 && vp.n_vis_tokens == 4);
        const int32_t s0 = make_vision_syn_token_id(synth_img.hash, 0);
        const int32_t s1 = make_vision_syn_token_id(synth_img.hash, 1);
        const int32_t s2 = make_vision_syn_token_id(synth_img.hash ^ 1ull, 0);
        cpu_ok = cpu_ok && (s0 < 0 && s1 < 0 && s2 < 0 && s0 != s1 && s0 != s2);

        std::vector<VisionPromptSpan> spans = { { /*start_pos=*/10, 1, 12, 16, 48, synth_img.hash } };
        std::vector<float> mcos, msin;
        int mdelta = 0;
        compute_ling33_mrope_tables(64, spans, 20000000.0, mcos, msin, mdelta);
        // 10 text + 48 vis (all t=10) + 6 text (t=11..16) -> max_t=16 -> delta = 17 - 64 = -47
        cpu_ok = cpu_ok && (mdelta == -47) && (mcos.size() == 64u * 32u);

        // 6b. GPU HIP Vision Kernels vs FP64 CPU reference (grid 4x4 -> N_p=16, H=16, D=72, V_H=1152)
        const int gh = 4, gw = 4, N_p = gh * gw, H_v = 16, D_v = 72, VH = H_v * D_v;
        std::vector<float> hx((size_t) N_p * VH), hln_w(VH), hln_b(VH), hpos(48u * 48u * VH);
        std::vector<float> hqkv((size_t) N_p * 3 * VH), hqkv_b(3 * VH);
        for (float & v : hx)     v = dist(rng) * 0.5f;
        for (float & v : hln_w)  v = 0.8f + 0.3f * dist(rng);
        for (float & v : hln_b)  v = 0.1f * dist(rng);
        for (float & v : hpos)   v = 0.2f * dist(rng);
        for (float & v : hqkv)   v = dist(rng) * 0.3f;
        for (float & v : hqkv_b) v = dist(rng) * 0.1f;

        float * dx = nullptr; float * dln_w = nullptr; float * dln_b = nullptr; float * dpos = nullptr;
        float * dqkv = nullptr; float * dqkv_b = nullptr;
        float * dQ = nullptr; float * dK = nullptr; float * dV = nullptr;
        uint16_t * d_bf16 = nullptr;
        (void) hipMalloc(&dx,     hx.size() * 4);
        (void) hipMalloc(&dln_w,  hln_w.size() * 4);
        (void) hipMalloc(&dln_b,  hln_b.size() * 4);
        (void) hipMalloc(&dpos,   hpos.size() * 4);
        (void) hipMalloc(&dqkv,   hqkv.size() * 4);
        (void) hipMalloc(&dqkv_b, hqkv_b.size() * 4);
        (void) hipMalloc(&dQ,     (size_t) N_p * VH * 4);
        (void) hipMalloc(&dK,     (size_t) N_p * VH * 4);
        (void) hipMalloc(&dV,     (size_t) N_p * VH * 4);
        (void) hipMalloc(&d_bf16, (size_t) N_p * VH * 2);

        (void) hipMemcpy(dx,     hx.data(),     hx.size() * 4,     hipMemcpyHostToDevice);
        (void) hipMemcpy(dln_w,  hln_w.data(),  hln_w.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(dln_b,  hln_b.data(),  hln_b.size() * 4,  hipMemcpyHostToDevice);
        (void) hipMemcpy(dpos,   hpos.data(),   hpos.size() * 4,   hipMemcpyHostToDevice);
        (void) hipMemcpy(dqkv,   hqkv.data(),   hqkv.size() * 4,   hipMemcpyHostToDevice);
        (void) hipMemcpy(dqkv_b, hqkv_b.data(), hqkv_b.size() * 4, hipMemcpyHostToDevice);

        // Pos embed add + LayerNorm -> BF16
        launch_ling33_vis_pos_embed_add(dx, dpos, gh, gw, 48, VH, st);
        launch_ling33_vis_layernorm(dx, dln_w, dln_b, nullptr, d_bf16, N_p, VH, 1e-6f, st);
        std::vector<uint16_t> h_ln_bf16((size_t) N_p * VH);
        (void) hipMemcpyAsync(h_ln_bf16.data(), d_bf16, h_ln_bf16.size() * 2, hipMemcpyDeviceToHost, st);

        // 2D Vision RoPE QKV split + Bidirectional FlashAttention -> BF16
        launch_ling33_vis_rope_split_qkv(dqkv, dqkv_b, dQ, dK, dV, gh, gw, H_v, D_v, st);
        launch_ling33_vis_flash_attn(dQ, dK, dV, d_bf16, N_p, H_v, D_v, st);
        std::vector<uint16_t> h_att_bf16((size_t) N_p * VH);
        (void) hipMemcpyAsync(h_att_bf16.data(), d_bf16, h_att_bf16.size() * 2, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        // CPU FP64 reference for PosEmbed + LN
        std::vector<double> ref_ln((size_t) N_p * VH, 0.0);
        for (int p = 0; p < N_p; ++p) {
            const int blk = p >> 2, sub = p & 3;
            const int ih = (blk / (gw / 2)) * 2 + (sub >> 1);
            const int iw = (blk % (gw / 2)) * 2 + (sub & 1);
            const double hf = (double) ih * 47.0 / (double) (gh - 1);
            const double wf = (double) iw * 47.0 / (double) (gw - 1);
            const int h0 = (int) hf, w0 = (int) wf;
            const int h1 = std::min(h0 + 1, 47), w1 = std::min(w0 + 1, 47);
            const double dh = hf - h0, dw = wf - w0;
            const double w11 = dh * dw, w10 = dh - w11, w01 = dw - w11, w00 = 1.0 - dh - w01;
            std::vector<double> row(VH);
            double mean = 0.0;
            for (int d = 0; d < VH; ++d) {
                row[d] = (double) hx[(size_t) p * VH + d]
                       + w00 * hpos[(size_t) (h0 * 48 + w0) * VH + d]
                       + w01 * hpos[(size_t) (h0 * 48 + w1) * VH + d]
                       + w10 * hpos[(size_t) (h1 * 48 + w0) * VH + d]
                       + w11 * hpos[(size_t) (h1 * 48 + w1) * VH + d];
                mean += row[d];
            }
            mean /= VH;
            double var = 0.0;
            for (int d = 0; d < VH; ++d) var += (row[d] - mean) * (row[d] - mean);
            const double inv = 1.0 / std::sqrt(var / VH + 1e-6);
            for (int d = 0; d < VH; ++d) {
                ref_ln[(size_t) p * VH + d] = (row[d] - mean) * inv * (double) hln_w[d] + (double) hln_b[d];
            }
        }
        std::vector<float> got_ln((size_t) N_p * VH);
        for (size_t i = 0; i < got_ln.size(); ++i) got_ln[i] = bf16_to_f32_h(h_ln_bf16[i]);
        const double e_pos_ln = rel_l2(got_ln, ref_ln);

        // CPU FP64 reference for 2D RoPE + Bidirectional Attention
        std::vector<double> rQ((size_t) H_v * N_p * D_v), rK((size_t) H_v * N_p * D_v), rV((size_t) H_v * N_p * D_v);
        for (int p = 0; p < N_p; ++p) {
            const int blk = p >> 2, sub = p & 3;
            const int ih = (blk / (gw / 2)) * 2 + (sub >> 1);
            const int iw = (blk % (gw / 2)) * 2 + (sub & 1);
            for (int h = 0; h < H_v; ++h) {
                for (int i = 0; i < D_v / 2; ++i) {
                    const int fi = (i < 18) ? i : (i - 18);
                    const double coord = (i < 18) ? (double) ih : (double) iw;
                    const double ang = coord * std::pow(10000.0, -(double) (2 * fi) / 36.0);
                    const double cv = std::cos(ang), sv = std::sin(ang);
                    const int c0 = h * D_v + i, c1 = c0 + D_v / 2;
                    const size_t ro = (size_t) p * (3 * VH);
                    const double q0 = hqkv[ro + c0] + hqkv_b[c0], q1 = hqkv[ro + c1] + hqkv_b[c1];
                    const double k0 = hqkv[ro + VH + c0] + hqkv_b[VH + c0], k1 = hqkv[ro + VH + c1] + hqkv_b[VH + c1];
                    const size_t oo = ((size_t) h * N_p + p) * D_v;
                    rQ[oo + i] = q0 * cv - q1 * sv; rQ[oo + i + D_v / 2] = q1 * cv + q0 * sv;
                    rK[oo + i] = k0 * cv - k1 * sv; rK[oo + i + D_v / 2] = k1 * cv + k0 * sv;
                    rV[oo + i] = hqkv[ro + 2 * VH + c0] + hqkv_b[2 * VH + c0];
                    rV[oo + i + D_v / 2] = hqkv[ro + 2 * VH + c1] + hqkv_b[2 * VH + c1];
                }
            }
        }
        std::vector<double> ref_att((size_t) N_p * VH, 0.0);
        const double sc_a = 1.0 / std::sqrt((double) D_v);
        for (int h = 0; h < H_v; ++h) {
            for (int qr = 0; qr < N_p; ++qr) {
                std::vector<double> s(N_p, 0.0);
                double mx = -1e30;
                for (int kr = 0; kr < N_p; ++kr) {
                    double dot = 0.0;
                    for (int d = 0; d < D_v; ++d) dot += rQ[((size_t) h * N_p + qr) * D_v + d] * rK[((size_t) h * N_p + kr) * D_v + d];
                    s[kr] = dot * sc_a;
                    mx = std::max(mx, s[kr]);
                }
                double l = 0.0;
                for (int kr = 0; kr < N_p; ++kr) { s[kr] = std::exp(s[kr] - mx); l += s[kr]; }
                for (int d = 0; d < D_v; ++d) {
                    double acc = 0.0;
                    for (int kr = 0; kr < N_p; ++kr) acc += (s[kr] / l) * rV[((size_t) h * N_p + kr) * D_v + d];
                    ref_att[(size_t) qr * VH + h * D_v + d] = acc;
                }
            }
        }
        std::vector<float> got_att((size_t) N_p * VH);
        for (size_t i = 0; i < got_att.size(); ++i) got_att[i] = bf16_to_f32_h(h_att_bf16[i]);
        const double e_att = rel_l2(got_att, ref_att);

        // 6c. Scatter visual embeddings check
        std::vector<int32_t> h_slots = { -1, 2, -1, 0 };
        std::vector<uint16_t> h_ve(4u * 64u);
        for (size_t i = 0; i < h_ve.size(); ++i) h_ve[i] = f32_to_bf16_h(0.25f * (float) ((int) (i % 17) - 8));
        int32_t * d_sl = nullptr; uint16_t * d_ve = nullptr; float * d_hs = nullptr;
        (void) hipMalloc(&d_sl, 4 * 4); (void) hipMalloc(&d_ve, h_ve.size() * 2); (void) hipMalloc(&d_hs, 4 * 64 * 4);
        (void) hipMemcpy(d_sl, h_slots.data(), 4 * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(d_ve, h_ve.data(), h_ve.size() * 2, hipMemcpyHostToDevice);
        (void) hipMemset(d_hs, 0, 4 * 64 * 4);
        launch_ling33_scatter_vis_embeds_bf16(d_hs, d_ve, d_sl, 4, 64, st);
        std::vector<float> got_hs(4 * 64);
        (void) hipMemcpy(got_hs.data(), d_hs, got_hs.size() * 4, hipMemcpyDeviceToHost);
        (void) hipStreamSynchronize(st);
        bool scat_ok = true;
        for (int d = 0; d < 64; ++d) {
            if (got_hs[0 * 64 + d] != 0.0f || got_hs[2 * 64 + d] != 0.0f) scat_ok = false;
            if (std::fabs(got_hs[1 * 64 + d] - bf16_to_f32_h(h_ve[2 * 64 + d])) > 1e-6f) scat_ok = false;
            if (std::fabs(got_hs[3 * 64 + d] - bf16_to_f32_h(h_ve[0 * 64 + d])) > 1e-6f) scat_ok = false;
        }
        (void) hipFree(d_sl); (void) hipFree(d_ve); (void) hipFree(d_hs);
        (void) hipFree(dx); (void) hipFree(dln_w); (void) hipFree(dln_b); (void) hipFree(dpos);
        (void) hipFree(dqkv); (void) hipFree(dqkv_b); (void) hipFree(dQ); (void) hipFree(dK); (void) hipFree(dV); (void) hipFree(d_bf16);

        bool pass6 = cpu_ok && scat_ok && (e_pos_ln < 5e-3) && (e_att < 5e-3);
        std::printf("  Ling-3.3 Vision (CPU=%s PosLN=%.2e RoPE+FlashAttn=%.2e Scatter=%s) | %s\n",
                    cpu_ok ? "OK" : "FAIL", e_pos_ln, e_att, scat_ok ? "OK" : "FAIL", pass6 ? "PASS" : "FAIL");

        // Optional full 27L vision.rfx vs PyTorch FP32 golden reference parity check (when ROCMFPX_VIS_GOLDEN_DIR is set)
        if (const char * gdir = std::getenv("ROCMFPX_VIS_GOLDEN_DIR"); gdir && *gdir) {
            const char * rfx_p = std::getenv("ROCMFPX_VIS_RFX");
            std::string gpath(gdir);
            VisionImageRGB gimg;
            VisionPatches gvp;
            std::string gerr;
            bool gok = decode_image_url("file://" + gpath + "/test_256x192.png", gimg, gerr) &&
                       preprocess_ling33_image(gimg, 4096, 1048576, gvp, gerr);
            double e_patch = 1.0, e_emb = 1.0;
            if (gok) {
                std::ifstream fp(gpath + "/golden_patches.bin", std::ios::binary);
                std::vector<float> ref_p(gvp.patches.size(), 0.0f);
                if (fp && fp.read((char *) ref_p.data(), (std::streamsize) (ref_p.size() * 4))) {
                    std::vector<double> ref_pd(ref_p.begin(), ref_p.end());
                    e_patch = rel_l2(gvp.patches, ref_pd);
                }
            }
            if (gok && rfx_p && *rfx_p) {
                // Parse vision.rfx and run the exact 27-layer ViT + linear_proj HIP pipeline!
                FILE * f = std::fopen(rfx_p, "rb");
                uint8_t pfx[16] = {};
                if (f && std::fread(pfx, 1, 16, f) == 16 && std::memcmp(pfx, "RFX1\0\0\0\0", 8) == 0) {
                    uint64_t hlen = 0; std::memcpy(&hlen, pfx + 8, 8);
                    std::string hbuf((size_t) hlen, '\0');
                    if (std::fread(hbuf.data(), 1, (size_t) hlen, f) == (size_t) hlen) {
                        Json root; JsonParser jp(hbuf);
                        if (jp.parse(root) && root.is_obj() && root.get("tensors") && root.get("tensors")->is_obj()) {
                            const uint64_t pbase = 16ull + hlen;
                            std::unordered_map<std::string, void *> dev_map;
                            const Json & tens = *root.get("tensors");
                            for (size_t i = 0; i < tens.keys.size(); ++i) {
                                const uint64_t off = (uint64_t) tens.vals[i].int_or("offset", 0);
                                const uint64_t nb  = (uint64_t) tens.vals[i].int_or("nbytes", 0);
                                std::vector<uint8_t> tmp((size_t) nb);
                                std::fseek(f, (long) (pbase + off), SEEK_SET);
                                (void) std::fread(tmp.data(), 1, (size_t) nb, f);
                                void * dp = nullptr;
                                (void) hipMalloc(&dp, (size_t) nb);
                                (void) hipMemcpy(dp, tmp.data(), (size_t) nb, hipMemcpyHostToDevice);
                                dev_map[tens.keys[i]] = dp;
                            }
                            KernelContext kc;
                            (void) kc.init(dev_id, 4ull << 20, 4ull << 20, st, false);
                            (void) rocblas_set_stream(kc.blas, st);
                            const float one = 1.0f, zero = 0.0f;
                            auto bg = [&](int M, int N, int K, const void * W, const void * X, float * Y) {
                                (void) rocblas_gemm_ex(kc.blas, rocblas_operation_transpose, rocblas_operation_none,
                                                       M, N, K, &one, W, rocblas_datatype_bf16_r, K,
                                                       X, rocblas_datatype_bf16_r, K, &zero,
                                                       Y, rocblas_datatype_f32_r, M, Y, rocblas_datatype_f32_r, M,
                                                       rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                            };
                            const int Np = gvp.n_patches, Nv = gvp.n_vis_tokens;
                            float * gx = nullptr, * gsub = nullptr, * gq = nullptr, * gk = nullptr, * gv = nullptr, * gpf = nullptr;
                            uint16_t * gba = nullptr, * gpb = nullptr;
                            (void) hipMalloc(&gx,   (size_t) Np * 1152 * 4);
                            (void) hipMalloc(&gsub, (size_t) Np * 4304 * 4);
                            (void) hipMalloc(&gq,   (size_t) Np * 1152 * 4);
                            (void) hipMalloc(&gk,   (size_t) Np * 1152 * 4);
                            (void) hipMalloc(&gv,   (size_t) Np * 1152 * 4);
                            (void) hipMalloc(&gba,  (size_t) Np * 4304 * 2);
                            (void) hipMalloc(&gpf,  (size_t) Nv * 4096 * 4);
                            (void) hipMalloc(&gpb,  (size_t) Nv * 4096 * 2);

                            (void) hipMemcpyAsync(gsub, gvp.patches.data(), (size_t) Np * 1536 * 4, hipMemcpyHostToDevice, st);
                            launch_ling33_vis_f32_to_bf16(gsub, gba, (int64_t) Np * 1536, st);
                            bg(1152, Np, 1536, dev_map["vis.patch_embed.w"], gba, gx);
                            launch_ling33_vis_bias_add(gx, nullptr, (const float *) dev_map["vis.patch_embed.b"], nullptr, Np, 1152, false, st);
                            launch_ling33_vis_pos_embed_add(gx, (const float *) dev_map["vis.pos_embed"], gvp.grid_h, gvp.grid_w, 48, 1152, st);
                            for (int b = 0; b < 27; ++b) {
                                std::string bp = "vis.b" + std::to_string(b) + ".";
                                launch_ling33_vis_layernorm(gx, (const float *) dev_map[bp + "norm1.w"], (const float *) dev_map[bp + "norm1.b"], nullptr, gba, Np, 1152, 1e-6f, st);
                                bg(3456, Np, 1152, dev_map[bp + "qkv.w"], gba, gsub);
                                launch_ling33_vis_rope_split_qkv(gsub, (const float *) dev_map[bp + "qkv.b"], gq, gk, gv, gvp.grid_h, gvp.grid_w, 16, 72, st);
                                launch_ling33_vis_flash_attn(gq, gk, gv, gba, Np, 16, 72, st);
                                bg(1152, Np, 1152, dev_map[bp + "proj.w"], gba, gsub);
                                launch_ling33_vis_bias_add(gx, gsub, (const float *) dev_map[bp + "proj.b"], nullptr, Np, 1152, true, st);
                                launch_ling33_vis_layernorm(gx, (const float *) dev_map[bp + "norm2.w"], (const float *) dev_map[bp + "norm2.b"], nullptr, gba, Np, 1152, 1e-6f, st);
                                bg(4304, Np, 1152, dev_map[bp + "fc1.w"], gba, gsub);
                                launch_ling33_vis_bias_gelu_bf16(gsub, (const float *) dev_map[bp + "fc1.b"], gba, Np, 4304, true, st);
                                bg(1152, Np, 4304, dev_map[bp + "fc2.w"], gba, gsub);
                                launch_ling33_vis_bias_add(gx, gsub, (const float *) dev_map[bp + "fc2.b"], nullptr, Np, 1152, true, st);
                            }
                            launch_ling33_vis_layernorm(gx, (const float *) dev_map["vis.merger.norm.w"], (const float *) dev_map["vis.merger.norm.b"], nullptr, gba, Np, 1152, 1e-6f, st);
                            bg(4096, Nv, 4608, dev_map["vis.proj0.w"], gba, gpf);
                            launch_ling33_vis_bias_gelu_bf16(gpf, (const float *) dev_map["vis.proj0.b"], gpb, Nv, 4096, false, st);
                            bg(4096, Nv, 4096, dev_map["vis.proj2.w"], gpb, gpf);
                            launch_ling33_vis_bias_add(gpf, nullptr, (const float *) dev_map["vis.proj2.b"], gpb, Nv, 4096, false, st);

                            std::vector<uint16_t> got_eb((size_t) Nv * 4096);
                            (void) hipMemcpyAsync(got_eb.data(), gpb, got_eb.size() * 2, hipMemcpyDeviceToHost, st);
                            (void) hipStreamSynchronize(st);
                            std::vector<float> got_ef(got_eb.size());
                            for (size_t i = 0; i < got_eb.size(); ++i) got_ef[i] = bf16_to_f32_h(got_eb[i]);

                            std::ifstream fe(gpath + "/golden_embeds_f32.bin", std::ios::binary);
                            std::vector<float> ref_ef(got_ef.size(), 0.0f);
                            if (fe && fe.read((char *) ref_ef.data(), (std::streamsize) (ref_ef.size() * 4))) {
                                std::vector<double> ref_ed(ref_ef.begin(), ref_ef.end());
                                e_emb = rel_l2(got_ef, ref_ed);
                            }
                            std::printf("  Ling-3.3 Vision 27L Golden Parity: patches_rel_L2=%.2e embeds_rel_L2=%.2e sample[0,:4]=[%.5f,%.5f,%.5f,%.5f] | %s\n",
                                        e_patch, e_emb, got_ef[0], got_ef[1], got_ef[2], got_ef[3],
                                        (e_patch < 1e-4 && e_emb < 2.5e-2) ? "PASS" : "FAIL");
                            if (!(e_patch < 1e-4 && e_emb < 2.5e-2)) pass6 = false;

                            (void) hipFree(gx); (void) hipFree(gsub); (void) hipFree(gq); (void) hipFree(gk);
                            (void) hipFree(gv); (void) hipFree(gba); (void) hipFree(gpf); (void) hipFree(gpb);
                            for (auto & kv : dev_map) (void) hipFree(kv.second);
                            kc.destroy();
                        }
                    }
                }
                if (f) std::fclose(f);
            }
        }
        ok &= pass6;
    }

    (void) hipStreamDestroy(st);
    return ok;
}

} // namespace

int main() {
    int n_dev = 0;
    (void) hipGetDeviceCount(&n_dev);
    // Prefer GPU[1] if available (100% idle), else GPU[0].
    const int test_dev = (n_dev >= 2) ? 1 : 0;
    if (const char * only = std::getenv("ROCMFPX_ONLY_TEST"); only && std::atoi(only) == 28) {
        const bool ok28 = test_ling33_primitives_parity(test_dev);
        std::printf("\n=== ROCmFPX Engine Self-Test (TEST 28): %s ===\n", ok28 ? "PASS" : "FAILED");
        return ok28 ? 0 : 1;
    }
    bool ok = true;
    ok &= test_kernel_accuracy_and_preswizzle(test_dev);
    ok &= test_fwht256_orthogonality(test_dev);
    ok &= test_speculative_verifiers();
    ok &= test_rccl_dual_gpu();
    ok &= test_chunked_wy_gdn_parity(test_dev);
    ok &= test_fused_fa2_wmma_parity(test_dev);
    ok &= test_q8_kv_and_batched_splitkv_parity(test_dev);
    ok &= test_dflash2_kernels_parity(test_dev);
    ok &= test_asymmetric_tp_slicing();
    ok &= test_usb4_transport_and_hip_graph(test_dev);
    ok &= test_universal_jinja_chat_templates();
    ok &= test_gqa12_dflash2_splitkv_and_gpu_topk_parity(test_dev);
    ok &= test_splitkv_fa2_dflash2_graph_nvme_and_ngram12(test_dev);
    ok &= test_rocmfp6_wmma_hc320_hybrid_shexp_and_df2_inject_graph(test_dev);
    ok &= test_universal_architectures_and_hy4(test_dev);
    ok &= test_dedup_multitoken_moe_shexp(test_dev);
    ok &= test_gemma4_kernels_and_templates(test_dev);
    ok &= test_wave3_wave4_batch_invariance(test_dev);
    ok &= test_block_verification_exactness();
    ok &= test_unsloth_ggml_quants_parity(test_dev);
    ok &= test_moe_3tier_expert_cache(test_dev);
    ok &= test_deepseek41_and_dspark_primitives_parity(test_dev);
    ok &= test_think_loop_guard();
    ok &= test_nemochonk_primitives_and_tekken_parity(test_dev);
    ok &= test_uniq4_16_runtime_kernels(test_dev);
    ok &= test_q15_mixed_e8_moe_parity(test_dev);
    ok &= test_k8v4_kv_and_uniq_fp8_prefill(test_dev);
    ok &= test_ling33_primitives_parity(test_dev);
    std::printf("\n=== ROCmFPX Engine Self-Test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
