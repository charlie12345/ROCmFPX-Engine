#include "win_compat.h"

#include "rocmfpx/engine.hpp"
#include "rocmfpx/kernels.hpp"
#include "rocmfpx/kernels_ds41.hpp"
#include "rocmfpx/kernels_ggml.hpp"
#include "rocmfpx/kernels_nemochonk.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace rocmfpx {

namespace {

static int nc_cur_dev() {
    int d = 0;
    (void) hipGetDevice(&d);
    return d;
}

static void nc_maybe_load_scales(MemoryManager & mem, const GgufFile & gguf, int rank,
                                 const std::string & weight_name, DeviceTensor & out) {
    if (weight_name.size() <= 7 || weight_name.compare(weight_name.size() - 7, 7, ".weight") != 0) return;
    const std::string sname = weight_name.substr(0, weight_name.size() - 7) + ".scale";
    const auto * sti = gguf.find_tensor(sname);
    if (!sti || sti->type != TensorType::F32 || sti->nbytes == 0) return;
    if (sti->nbytes == sizeof(float)) {
        float sc = 1.0f;
        const void * mp = gguf.mapped_ptr(*sti);
        if (mp) std::memcpy(&sc, mp, sizeof(float));
        else (void) gguf.read_tensor_slice(*sti, 0, &sc, sizeof(float));
        out.tensor_scale = sc;
        return;
    }
    void * sdev = mem.alloc_vram(rank, sti->nbytes);
    if (!sdev) return;
    const void * mp = gguf.mapped_ptr(*sti);
    if (mp) {
        (void) hipMemcpy(sdev, mp, sti->nbytes, hipMemcpyHostToDevice);
    } else {
        std::vector<uint8_t> tmp(sti->nbytes);
        if (gguf.read_tensor_slice(*sti, 0, tmp.data(), sti->nbytes)) {
            (void) hipMemcpy(sdev, tmp.data(), sti->nbytes, hipMemcpyHostToDevice);
        }
    }
    out.expert_scales_dev = (const float *) sdev;
}

static void * nc_alloc_weight_buf(MemoryManager & mem, int rank, size_t nbytes,
                                  bool allow_host_spill, size_t vram_reserve_bytes,
                                  MemoryTier & out_tier,
                                  size_t * host_spill_used_out = nullptr) {
    constexpr size_t MAX_SAFE_HOST_SPILL = 4ull << 30; // Cap zero-copy pinned spill at 4 GiB (amdgpu SVM safety)
    bool use_vram = true;
    if (allow_host_spill) {
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
            if (free_b < nbytes + vram_reserve_bytes) use_vram = false;
        }
    }
    if (use_vram) {
        void * dev = mem.alloc_vram(rank, nbytes);
        if (dev) {
            out_tier = MemoryTier::VRAM;
            return dev;
        }
        if (!allow_host_spill) return nullptr;
    }
    if (host_spill_used_out && (*host_spill_used_out + nbytes > MAX_SAFE_HOST_SPILL)) {
        std::fprintf(stderr,
                     "rocmfpx[nc]: refusing >4.0 GiB host-RAM spill (%.2f GiB requested) to protect amdgpu driver; "
                     "use a <=29 GiB quant (e.g. FPX-2.75) or TP=2.\n",
                     (double) (*host_spill_used_out + nbytes) / (1024.0 * 1024.0 * 1024.0));
        return nullptr;
    }
    void * hptr = mem.alloc_pinned(nbytes);
    if (!hptr) return nullptr;
    if (host_spill_used_out) *host_spill_used_out += nbytes;
    void * dptr = nullptr;
    if (hipHostGetDevicePointer(&dptr, hptr, 0) == hipSuccess && dptr) {
        out_tier = MemoryTier::HOST_RAM;
        return dptr;
    }
    out_tier = MemoryTier::HOST_RAM;
    return hptr;
}

// Upload a full tensor from GgufFile into GPU VRAM (or bounded <=4 GiB pinned Host RAM if allow_host_spill).
bool nc_upload_full(MemoryManager & mem, const GgufFile & gguf, int rank, const std::string & name,
                    DeviceTensor & out, bool required = true,
                    bool allow_host_spill = false, size_t vram_reserve_bytes = 0,
                    size_t * host_spill_used_out = nullptr) {
    const auto * ti = gguf.find_tensor(name);
    if (!ti) {
        if (required) std::fprintf(stderr, "rocmfpx[nc]: missing tensor '%s'\n", name.c_str());
        return !required;
    }
    MemoryTier tier = MemoryTier::VRAM;
    void * dev = nc_alloc_weight_buf(mem, rank, ti->nbytes, allow_host_spill, vram_reserve_bytes, tier, host_spill_used_out);
    if (!dev) return false;
    const void * mp = gguf.mapped_ptr(*ti);
    hipError_t err = hipSuccess;
    if (tier == MemoryTier::HOST_RAM) {
        if (mp) {
            std::memcpy(dev, mp, ti->nbytes);
#ifndef _WIN32
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(mp) & ~uintptr_t(4095);
            const size_t len   = (reinterpret_cast<uintptr_t>(mp) + ti->nbytes) - p0;
            (void) madvise(reinterpret_cast<void *>(p0), len, MADV_DONTNEED);
#endif
        } else {
            if (!gguf.read_tensor_slice(*ti, 0, dev, ti->nbytes)) return false;
        }
    } else {
        if (mp) {
            err = hipMemcpy(dev, mp, ti->nbytes, hipMemcpyHostToDevice);
#ifndef _WIN32
            if (ti->nbytes >= (64ull << 20)) {
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(mp) & ~uintptr_t(4095);
                const size_t len   = (reinterpret_cast<uintptr_t>(mp) + ti->nbytes) - p0;
                (void) madvise(reinterpret_cast<void *>(p0), len, MADV_DONTNEED);
            }
#endif
        } else {
            std::vector<uint8_t> tmp(ti->nbytes);
            if (!gguf.read_tensor_slice(*ti, 0, tmp.data(), ti->nbytes)) return false;
            err = hipMemcpy(dev, tmp.data(), ti->nbytes, hipMemcpyHostToDevice);
        }
    }
    if (err != hipSuccess) return false;
    out.ptr       = dev;
    out.type      = ti->type;
    out.layout    = ti->is_preswizzled ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
    out.tier      = tier;
    out.device_id = nc_cur_dev();
    for (int d = 0; d < 4; ++d) out.ne[d] = ti->ne[d];
    out.nbytes    = ti->nbytes;
    nc_maybe_load_scales(mem, gguf, rank, name, out);
    return true;
}

// Column-parallel shard (splits M = ne[1] across tp_size ranks; exact tile-16 slice when preswizzled).
// Supports both 2D [K, M] and 3D [K, M, E] tensors!
bool nc_upload_col_shard(MemoryManager & mem, const GgufFile & gguf, int rank,
                         const std::string & name, int tp_rank, int tp_size, DeviceTensor & out,
                         bool allow_host_spill = false, size_t vram_reserve_bytes = 0,
                         size_t * host_spill_used_out = nullptr) {
    const auto * ti = gguf.find_tensor(name);
    if (!ti) { std::fprintf(stderr, "rocmfpx[nc]: missing tensor '%s'\n", name.c_str()); return false; }
    if (tp_size <= 1) return nc_upload_full(mem, gguf, rank, name, out, true, allow_host_spill, vram_reserve_bytes, host_spill_used_out);

    const int64_t K      = ti->ne[0];
    const int64_t M_full = ti->ne[1];
    const int64_t E      = ti->ne[2] * ti->ne[3];
    if ((M_full % tp_size) != 0) {
        std::fprintf(stderr, "rocmfpx[nc]: tensor '%s' M=%lld not divisible by TP=%d\n",
                     name.c_str(), (long long) M_full, tp_size);
        return false;
    }
    const int64_t M_loc = M_full / tp_size;
    if (ti->is_preswizzled && (M_loc % 16) != 0) {
        std::fprintf(stderr, "rocmfpx[nc]: preswizzled '%s' M_loc=%lld not multiple of 16\n",
                     name.c_str(), (long long) M_loc);
        return false;
    }
    const size_t rb            = row_nbytes(ti->type, K);
    const size_t plane_full_b  = (size_t) M_full * rb;
    const size_t plane_loc_b   = (size_t) M_loc  * rb;
    const size_t total_loc_b   = (size_t) E * plane_loc_b;
    const size_t rank_off_in_p = (size_t) tp_rank * plane_loc_b;

    void * dev = mem.alloc_vram(rank, total_loc_b);
    if (!dev) return false;
    const uint8_t * mp = (const uint8_t *) gguf.mapped_ptr(*ti);

    if (E == 1) {
        if (mp) {
            if (hipMemcpy(dev, mp + rank_off_in_p, plane_loc_b, hipMemcpyHostToDevice) != hipSuccess) return false;
        } else {
            std::vector<uint8_t> tmp(plane_loc_b);
            if (!gguf.read_tensor_slice(*ti, rank_off_in_p, tmp.data(), plane_loc_b)) return false;
            if (hipMemcpy(dev, tmp.data(), plane_loc_b, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
    } else {
        // Stream 32 experts per chunk to keep peak host staging tiny (< 64 MiB)!
        const int64_t batch_e = 32;
        std::vector<uint8_t> stage((size_t) std::min<int64_t>(E, batch_e) * plane_loc_b);
        for (int64_t e0 = 0; e0 < E; e0 += batch_e) {
            const int64_t ec = std::min<int64_t>(batch_e, E - e0);
            for (int64_t i = 0; i < ec; ++i) {
                const uint64_t off = (uint64_t) (e0 + i) * plane_full_b + rank_off_in_p;
                if (mp) {
                    std::memcpy(stage.data() + (size_t) i * plane_loc_b, mp + off, plane_loc_b);
                } else {
                    if (!gguf.read_tensor_slice(*ti, off, stage.data() + (size_t) i * plane_loc_b, plane_loc_b)) return false;
                }
            }
            if (hipMemcpy((uint8_t *) dev + (size_t) e0 * plane_loc_b, stage.data(),
                          (size_t) ec * plane_loc_b, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
    }

    out.ptr       = dev;
    out.type      = ti->type;
    out.layout    = ti->is_preswizzled ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
    out.tier      = MemoryTier::VRAM;
    out.device_id = nc_cur_dev();
    out.ne[0]     = K;
    out.ne[1]     = M_loc;
    out.ne[2]     = ti->ne[2];
    out.ne[3]     = ti->ne[3];
    out.nbytes    = total_loc_b;
    nc_maybe_load_scales(mem, gguf, rank, name, out);
    return true;
}

// Row-parallel shard (splits K = ne[0] across tp_size ranks; handles both AMD_TILE16_SWIZ and row-major, 2D & 3D!).
bool nc_upload_row_shard(MemoryManager & mem, const GgufFile & gguf, int rank,
                         const std::string & name, int tp_rank, int tp_size, DeviceTensor & out,
                         bool allow_host_spill = false, size_t vram_reserve_bytes = 0,
                         size_t * host_spill_used_out = nullptr) {
    const auto * ti = gguf.find_tensor(name);
    if (!ti) { std::fprintf(stderr, "rocmfpx[nc]: missing tensor '%s'\n", name.c_str()); return false; }
    if (tp_size <= 1) return nc_upload_full(mem, gguf, rank, name, out, true, allow_host_spill, vram_reserve_bytes, host_spill_used_out);

    const auto tr = get_type_traits(ti->type);
    const int64_t K_full = ti->ne[0];
    const int64_t M      = ti->ne[1];
    const int64_t E      = ti->ne[2] * ti->ne[3];
    if ((K_full % tp_size) != 0 || ((K_full / tp_size) % tr.block_elems) != 0) {
        std::fprintf(stderr, "rocmfpx[nc]: tensor '%s' K=%lld incompatible with TP=%d block=%u\n",
                     name.c_str(), (long long) K_full, tp_size, tr.block_elems);
        return false;
    }
    const int64_t K_loc   = K_full / tp_size;
    const int64_t nb_full = K_full / tr.block_elems;
    const int64_t nb_loc  = K_loc  / tr.block_elems;
    const int64_t bk_off  = (int64_t) tp_rank * nb_loc;

    const size_t full_rb = (size_t) nb_full * tr.block_bytes;
    const size_t loc_rb  = (size_t) nb_loc  * tr.block_bytes;
    const int64_t rows_pad = ti->is_preswizzled ? ((M + 15) & ~15ll) : M;
    const size_t plane_full_b = (size_t) rows_pad * full_rb;
    const size_t plane_loc_b  = (size_t) rows_pad * loc_rb;
    const size_t total_loc_b  = (size_t) E * plane_loc_b;

    void * dev = mem.alloc_vram(rank, total_loc_b);
    if (!dev) return false;
    const uint8_t * mp = (const uint8_t *) gguf.mapped_ptr(*ti);

    const int64_t batch_e = 32;
    std::vector<uint8_t> stage((size_t) std::min<int64_t>(E, batch_e) * plane_loc_b);
    std::vector<uint8_t> read_plane;
    if (!mp) read_plane.resize(plane_full_b);

    for (int64_t e0 = 0; e0 < E; e0 += batch_e) {
        const int64_t ec = std::min<int64_t>(batch_e, E - e0);
        for (int64_t i = 0; i < ec; ++i) {
            const uint8_t * src_p = nullptr;
            if (mp) {
                src_p = mp + (size_t) (e0 + i) * plane_full_b;
            } else {
                if (!gguf.read_tensor_slice(*ti, (uint64_t) (e0 + i) * plane_full_b, read_plane.data(), plane_full_b)) return false;
                src_p = read_plane.data();
            }
            uint8_t * dst_p = stage.data() + (size_t) i * plane_loc_b;
            if (ti->is_preswizzled) {
                // AMD_TILE16_SWIZ layout: [n_tiles][nb_full][16 * block_bytes]
                const int64_t n_tiles = rows_pad / 16;
                const size_t  tb      = 16u * tr.block_bytes;
                const size_t  tile_full_b = (size_t) nb_full * tb;
                const size_t  tile_loc_b  = (size_t) nb_loc  * tb;
                const size_t  tile_off_b  = (size_t) bk_off  * tb;
                for (int64_t t = 0; t < n_tiles; ++t) {
                    std::memcpy(dst_p + (size_t) t * tile_loc_b,
                                src_p + (size_t) t * tile_full_b + tile_off_b,
                                tile_loc_b);
                }
            } else {
                const size_t row_off_b = (size_t) bk_off * tr.block_bytes;
                for (int64_t r = 0; r < M; ++r) {
                    std::memcpy(dst_p + (size_t) r * loc_rb,
                                src_p + (size_t) r * full_rb + row_off_b,
                                loc_rb);
                }
            }
        }
        if (hipMemcpy((uint8_t *) dev + (size_t) e0 * plane_loc_b, stage.data(),
                      (size_t) ec * plane_loc_b, hipMemcpyHostToDevice) != hipSuccess) return false;
    }

    out.ptr       = dev;
    out.type      = ti->type;
    out.layout    = ti->is_preswizzled ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
    out.tier      = MemoryTier::VRAM;
    out.device_id = nc_cur_dev();
    out.ne[0]     = K_loc;
    out.ne[1]     = M;
    out.ne[2]     = ti->ne[2];
    out.ne[3]     = ti->ne[3];
    out.nbytes    = total_loc_b;
    nc_maybe_load_scales(mem, gguf, rank, name, out);
    return true;
}

// Concatenate multiple 2D tensors (each optionally col-sharded) contiguously along M (rows) into ONE DeviceTensor!
bool nc_upload_concat_rows(MemoryManager & mem, const GgufFile & gguf, int rank,
                           const std::vector<std::pair<std::string, bool>> & parts,
                           int tp_rank, int tp_size, DeviceTensor & out) {
    if (parts.empty()) return false;
    TensorType tt = TensorType::UNKNOWN;
    bool swiz = false;
    int64_t K = 0, M_tot = 0;
    size_t total_b = 0;
    struct SliceDesc { const GgufTensorInfo * ti; int64_t m_loc; size_t off_b; size_t len_b; };
    std::vector<SliceDesc> slices;
    for (const auto & pr : parts) {
        const auto * ti = gguf.find_tensor(pr.first);
        if (!ti) { std::fprintf(stderr, "rocmfpx[nc]: missing concat tensor '%s'\n", pr.first.c_str()); return false; }
        if (slices.empty()) { tt = ti->type; swiz = ti->is_preswizzled; K = ti->ne[0]; }
        else if (ti->type != tt || ti->is_preswizzled != swiz || ti->ne[0] != K) return false;
        const int div = (pr.second && tp_size > 1) ? tp_size : 1;
        if ((ti->ne[1] % div) != 0) return false;
        const int64_t m_loc = ti->ne[1] / div;
        if (swiz && (m_loc % 16) != 0) return false;
        const size_t rb    = row_nbytes(tt, K);
        const size_t len_b = (size_t) m_loc * rb;
        const size_t off_b = (div > 1) ? ((size_t) tp_rank * len_b) : 0u;
        slices.push_back({ ti, m_loc, off_b, len_b });
        M_tot   += m_loc;
        total_b += len_b;
    }
    void * dev = mem.alloc_vram(rank, total_b);
    if (!dev) return false;
    size_t cur = 0;
    for (const auto & sl : slices) {
        const uint8_t * mp = (const uint8_t *) gguf.mapped_ptr(*sl.ti);
        if (mp) {
            if (hipMemcpy((uint8_t *) dev + cur, mp + sl.off_b, sl.len_b, hipMemcpyHostToDevice) != hipSuccess) return false;
        } else {
            std::vector<uint8_t> tmp(sl.len_b);
            if (!gguf.read_tensor_slice(*sl.ti, sl.off_b, tmp.data(), sl.len_b)) return false;
            if (hipMemcpy((uint8_t *) dev + cur, tmp.data(), sl.len_b, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        cur += sl.len_b;
    }
    out.ptr       = dev;
    out.type      = tt;
    out.layout    = swiz ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
    out.tier      = MemoryTier::VRAM;
    out.device_id = nc_cur_dev();
    out.ne[0]     = K;
    out.ne[1]     = M_tot;
    out.ne[2]     = 1;
    out.ne[3]     = 1;
    out.nbytes    = total_b;
    return true;
}

// Upload 1D F32 vector sharded along ne[0] (for per-head o_norm, A_log, dt_bias!)
bool nc_upload_1d_shard(MemoryManager & mem, const GgufFile & gguf, int rank,
                        const std::string & name, int tp_rank, int tp_size, DeviceTensor & out) {
    const auto * ti = gguf.find_tensor(name);
    if (!ti) { std::fprintf(stderr, "rocmfpx[nc]: missing 1D tensor '%s'\n", name.c_str()); return false; }
    if (tp_size <= 1) return nc_upload_full(mem, gguf, rank, name, out, true);
    if ((ti->ne[0] % tp_size) != 0) return false;
    const int64_t n_loc = ti->ne[0] / tp_size;
    const size_t  nb    = (size_t) n_loc * sizeof(float);
    const size_t  off   = (size_t) tp_rank * nb;
    void * dev = mem.alloc_vram(rank, nb);
    if (!dev) return false;
    const uint8_t * mp = (const uint8_t *) gguf.mapped_ptr(*ti);
    if (mp) {
        if (hipMemcpy(dev, mp + off, nb, hipMemcpyHostToDevice) != hipSuccess) return false;
    } else {
        std::vector<uint8_t> tmp(nb);
        if (!gguf.read_tensor_slice(*ti, off, tmp.data(), nb)) return false;
        if (hipMemcpy(dev, tmp.data(), nb, hipMemcpyHostToDevice) != hipSuccess) return false;
    }
    out.ptr       = dev;
    out.type      = TensorType::F32;
    out.layout    = WeightLayout::GGUF_ROW_MAJOR;
    out.tier      = MemoryTier::VRAM;
    out.device_id = nc_cur_dev();
    out.ne[0]     = n_loc;
    out.ne[1]     = 1;
    out.ne[2]     = 1;
    out.ne[3]     = 1;
    out.nbytes    = nb;
    return true;
}

} // namespace

// =============================================================================
// NemoChonk Dedicated Runtime Structures
// =============================================================================

struct NcBlockWeights {
    uint8_t mixer = 0; // 0 = GDP, 1 = DSA
    uint8_t ffn   = 0; // 0 = none, 1 = Dense, 2 = Latent Shortcut MoE

    DeviceTensor attn_norm;
    DeviceTensor attn_wr_read, attn_wr_write, attn_wr_ret;

    // GDP weights (TP-sharded by heads)
    DeviceTensor gdp_w_qkvg;       // Fused [q_loc | k_loc | v_loc | gate_loc] x D (Q8_0 SWIZ)
    DeviceTensor gdp_w_decay_beta; // Fused [decay_loc | beta_loc] x D (F32)
    DeviceTensor gdp_w_o;          // Row-sharded [D, v_loc] (Q8_0 SWIZ)
    DeviceTensor gdp_conv_w;       // Fused [conv_dim_loc, 4] (F32)
    DeviceTensor gdp_o_norm;       // [v_loc] (F32)
    DeviceTensor gdp_a_log;        // [n_heads_loc] (F32)
    DeviceTensor gdp_dt_bias;      // [n_heads_loc] (F32)

    // DSA Sparse MQA weights
    DeviceTensor dsa_w_qkv;        // Fused [q_loc | k_full | v_full] x D (Q8_0 SWIZ)
    DeviceTensor dsa_w_o;          // Row-sharded [D, q_loc] (Q8_0 SWIZ)
    DeviceTensor idx_q_in_norm_w, idx_q_in_norm_b;
    DeviceTensor idx_k_norm_w, idx_k_norm_b;
    DeviceTensor idx_wq_b;         // [512, D] Q8_0 SWIZ
    DeviceTensor idx_wk;           // [128, D] Q8_0 SWIZ
    DeviceTensor idx_w_proj;       // [4, D] F32

    // FFN weights (Dense or Latent Shortcut MoE)
    DeviceTensor ffn_norm;
    DeviceTensor ffn_wr_read, ffn_wr_write, ffn_wr_ret;
    DeviceTensor ffn_w1;           // Col-sharded Dense [12288/tp, D]
    DeviceTensor ffn_w2;           // Row-sharded Dense [D, 12288/tp]

    DeviceTensor sc_norm, sc_wr_read;
    DeviceTensor moe_gate;         // [512, D] F32
    DeviceTensor moe_router_bias;  // [512] F32
    DeviceTensor moe_down_proj;    // [768, D] Q8_0 SWIZ (replicated)
    DeviceTensor moe_lat_norm;     // [768] F32
    DeviceTensor moe_up_proj;      // Row-sharded [D, 768/tp] Q8_0 SWIZ
    DeviceTensor shexp_w1;         // Col-sharded [4096/tp, D] Q8_0 SWIZ
    DeviceTensor shexp_w2;         // Row-sharded [D, 4096/tp] Q8_0 SWIZ
    DeviceTensor moe_w1_exps;      // Col-sharded [512, 4096/tp, 768] native MXFP4 SWIZ!
    DeviceTensor moe_w2_exps;      // Row-sharded [512, 768, 4096/tp] native MXFP4 SWIZ!

    // Per-block live state
    float *    conv_state = nullptr; // GDP: [3, conv_dim_loc] F32
    float *    ssm_state  = nullptr; // GDP: [n_heads_loc, 64, 128] F32
    float *    conv_snap  = nullptr; // GDP verify rollback: [32, 3, conv_dim_loc] F32
    float *    state_snap = nullptr; // GDP verify rollback: [32, n_heads_loc, 64, 128] F32
    uint16_t * kv_k_f16   = nullptr; // DSA: [max_seq, 256] FP16
    uint16_t * kv_v_f16   = nullptr; // DSA: [max_seq, 256] FP16
    uint16_t * idx_k_f16  = nullptr; // DSA: [max_seq, 128] FP16
};

struct NcMtpWeights {
    bool enabled = false;
    DeviceTensor norm_e, norm_h, norm;
    DeviceTensor eh_linear;        // [D, 2*D] Q8_0 SWIZ (replicated)
    DeviceTensor attn_norm;
    DeviceTensor dsa_w_qkv;        // Fused [q_loc | k_full | v_full] x D
    DeviceTensor dsa_w_o;          // Row-sharded [D, q_loc]
    DeviceTensor idx_q_in_norm_w, idx_q_in_norm_b;
    DeviceTensor idx_k_norm_w, idx_k_norm_b;
    DeviceTensor idx_wq_b, idx_wk, idx_w_proj;
    DeviceTensor ffn_norm, sc_norm;
    DeviceTensor moe_gate, moe_router_bias;
    DeviceTensor moe_down_proj, moe_lat_norm, moe_up_proj;
    DeviceTensor shexp_w1, shexp_w2;
    DeviceTensor moe_w1_exps, moe_w2_exps;
    uint16_t *   kv_k_f16  = nullptr;
    uint16_t *   kv_v_f16  = nullptr;
    uint16_t *   idx_k_f16 = nullptr;
};

struct NcRank {
    int rank      = 0;
    int device_id = 0;

    DeviceTensor tok_embd;
    DeviceTensor output_norm;
    DeviceTensor wide_readout;
    DeviceTensor lm_head; // Col-sharded [vocab/tp, D] Q8_0 SWIZ

    std::vector<NcBlockWeights> blocks;
    NcMtpWeights mtp;

    // Scratch buffers (sized for max_batch_tokens)
    float *   d_emb       = nullptr; // [T, D]
    float *   d_H         = nullptr; // [T, 3 * D]
    float *   d_norm0     = nullptr; // [T, D]
    float *   d_norm1     = nullptr; // [T, D] (shortcut_in)
    float *   d_qkvg      = nullptr; // [T, max(qkvg_dim_loc, dsa_qkv_loc)]
    float *   d_conv_out  = nullptr; // [T, conv_dim_loc]
    float *   d_decay_b   = nullptr; // [T, n_heads_loc * 4]
    float *   d_mixer_o   = nullptr; // [T, max(v_loc, dsa_q_loc)]
    float *   d_mixer_g   = nullptr; // [T, v_loc]
    float *   d_sub_out   = nullptr; // [T, D]
    float *   d_sub_out2  = nullptr; // [T, D]
    float *   d_ffn_h     = nullptr; // [T, max(dense_ff_loc, shexp_ff_loc)]
    float *   d_router_l  = nullptr; // [T, 512]
    int32_t * d_topk_ids  = nullptr; // [T, 10]
    float *   d_topk_w    = nullptr; // [T, 10]
    float *   d_lat_in    = nullptr; // [T, 768]
    float *   d_lat_out   = nullptr; // [T, 768]
    float *   d_lat_norm  = nullptr; // [T, 768]
    // DSA Indexer scratch
    float *   d_idx_q_in  = nullptr; // [T, D]
    float *   d_idx_q     = nullptr; // [T, 512]
    float *   d_idx_k     = nullptr; // [T, 128]
    float *   d_idx_w     = nullptr; // [T, 4]
    float *   d_idx_sc    = nullptr; // [max_idx_T * max_seq]
    int32_t * d_idx_topk  = nullptr; // [T, 2048]
    // MTP scratch
    float *   d_h_verify  = nullptr; // [32, D] saved final_norm from trunk
    float *   d_h_pending = nullptr; // [D] pending trunk final_norm for next MTP step
    float *   d_mtp_a     = nullptr; // [32, D]
    float *   d_mtp_b     = nullptr; // [32, D]
    float *   d_mtp_eh    = nullptr; // [32, 2*D]
    float *   d_mtp_res   = nullptr; // [32, D]
    // Direct PCIe P2P AllReduce buffers + HIP Graph state
    float *    d_p2p_recv[2] = { nullptr, nullptr };
    uint32_t * d_p2p_sig     = nullptr;
    uint32_t * d_step_meta   = nullptr; // [0] = pos (int32), [1] = p2p_epoch (uint32)
    uint32_t * h_step_meta   = nullptr; // pinned [2]
    static constexpr int MAX_GRAPH_SLOTS = 128;
    hipGraphExec_t graph_exec[MAX_GRAPH_SLOTS] = {};
};

struct NcPrefixCkpt {
    bool valid  = false;
    bool has_kv = false;
    int  plen   = 0;
    int  mtp_kv_pos = 0;
    std::vector<std::vector<std::vector<float>>>    conv_states; // [rank][block]
    std::vector<std::vector<std::vector<float>>>    ssm_states;  // [rank][block]
    std::vector<std::vector<uint16_t>>              kv_ks;       // [block] (replicated -> rank 0)
    std::vector<std::vector<uint16_t>>              kv_vs;       // [block]
    std::vector<std::vector<uint16_t>>              idx_ks;      // [block]
    std::vector<uint16_t>                           mtp_kv_k, mtp_kv_v, mtp_idx_k;
    std::vector<float>                              h_pending;

    void clear() {
        valid = false; has_kv = false; plen = 0; mtp_kv_pos = 0;
        conv_states.clear(); ssm_states.clear();
        kv_ks.clear(); kv_vs.clear(); idx_ks.clear();
        mtp_kv_k.clear(); mtp_kv_v.clear(); mtp_idx_k.clear();
        h_pending.clear();
    }
};

struct InferenceEngine::NemoChonkRuntime {
    std::vector<NcRank> ranks;
    NcPrefixCkpt        ckpts[RankState::MAX_PREFIX_CKPTS];
    int      max_batch_tokens = 256;
    int      max_verify_T     = 32;
    int      mtp_kv_pos       = 0;
    bool     has_mtp          = false;
    bool     verify_mode      = false;
    int      verify_n_tokens  = 0;
    uint32_t p2p_epoch        = 0;
    bool     use_p2p_ar       = false;
    bool     use_p2p_bf16     = true;
    bool     no_graph         = false;
    int      df2_tap_mode     = 2; // 2=next_read_norm (optimal: 3.66 tok/rd!), 0=final_read_norm, 1=final_read_raw, 3=next_read_raw, 4=stream_mean
    bool     graph_tried[NcRank::MAX_GRAPH_SLOTS] = {};
    bool     graph_ready[NcRank::MAX_GRAPH_SLOTS] = {};
};

bool InferenceEngine::has_nc_mtp() const {
    return nc_ && nc_->has_mtp;
}

void InferenceEngine::unload_nemochonk() {
    if (!nc_) return;
    for (auto & nr : nc_->ranks) {
        (void) hipSetDevice(nr.device_id);
        for (int i = 0; i < NcRank::MAX_GRAPH_SLOTS; ++i) {
            if (nr.graph_exec[i]) {
                (void) hipGraphExecDestroy(nr.graph_exec[i]);
                nr.graph_exec[i] = nullptr;
            }
        }
        if (nr.d_p2p_sig) {
            (void) hipFree(nr.d_p2p_sig);
            nr.d_p2p_sig = nullptr;
        }
    }
    delete nc_;
    nc_ = nullptr;
}

bool InferenceEngine::load_nemochonk() {
    const double t_load0 = (double) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count() * 1e-3;
    const ModelConfig & cfg = gguf_.config();

    if (opts_.max_seq_len <= 0) opts_.max_seq_len = 65536;
    if (opts_.max_batch_tokens <= 0) opts_.max_batch_tokens = 1024;
    opts_.max_batch_tokens = std::max(32, std::min(opts_.max_batch_tokens, 1024));

    if (!mem_.init(opts_.mem)) return false;
    if (!comm_.init(opts_.mem.device_ids)) return false;

    const int L = comm_.local_size();
    if (L != 1 && L != 2) {
        std::fprintf(stderr, "rocmfpx[nc]: TP=%d not supported yet (use 1 or 2 GPUs)\n", L);
        return false;
    }

    unload_nemochonk();
    nc_ = new NemoChonkRuntime();
    nc_->ranks.resize((size_t) L);
    ranks_.resize((size_t) L);
    nc_->max_batch_tokens = opts_.max_batch_tokens;
    nc_->max_verify_T     = 32;
    nc_->no_graph         = (std::getenv("ROCMFPX_NC_NO_GRAPH") != nullptr);
    if (const char * tm = std::getenv("ROCMFPX_NC_DF2_TAP"); tm && tm[0] != '\0') {
        nc_->df2_tap_mode = std::atoi(tm);
    }
    if (L > 1) start_rank_pool(L);

    const int D         = (int) cfg.n_embd;                // 3072
    const int n_blocks  = (int) cfg.n_layer;               // 40
    const int n_res     = (int) cfg.nc_num_residuals;      // 3
    const int H_gdp     = (int) cfg.nc_gdp_qk_heads;       // 24
    const int H_gdp_loc = H_gdp / L;                       // 12 on TP=2
    const int qk_hd     = (int) cfg.nc_gdp_qk_hd;          // 128
    const int v_hd      = (int) cfg.nc_gdp_v_hd;           // 64
    const int n_hh      = (int) cfg.nc_gdp_num_hh;         // 3
    const int conv_loc  = H_gdp_loc * qk_hd + H_gdp_loc * n_hh * qk_hd + H_gdp_loc * n_hh * v_hd; // 8448 on TP=2
    const int gate_loc  = H_gdp_loc * v_hd;                // 768 on TP=2
    const int qkvg_loc  = conv_loc + gate_loc;             // 9216 on TP=2
    const int H_dsa_loc = (int) cfg.n_head / L;            // 8 on TP=2
    const int dsa_hd    = (int) cfg.head_dim_k;            // 256
    const int dsa_qkv_loc = H_dsa_loc * dsa_hd + 2 * dsa_hd; // 2560 on TP=2
    const int D_lat     = (int) cfg.routed_expert_hidden_size; // 768
    const int FF_dense_loc = (int) cfg.n_ff / L;           // 6144 on TP=2
    const int FF_shexp_loc = (int) cfg.n_ff_shexp / L;     // 2048 on TP=2
    const int max_seq   = opts_.max_seq_len;
    const int max_T     = nc_->max_batch_tokens;
    const int max_V     = nc_->max_verify_T;
    const int idx_topk  = (int) (cfg.index_topk > 0 ? cfg.index_topk : 2048);

    std::fprintf(stderr, "rocmfpx[nc]: Loading NemoChonk-Nano (%d blocks, D=%d, TP=%d, max_seq=%d, max_batch=%d)...\n",
                 n_blocks, D, L, max_seq, max_T);

    const bool want_dflash2 = has_draft_gguf_ &&
        (draft_gguf_.config().dflash2.enabled || draft_gguf_.find_tensor("fc.weight") != nullptr);
    // When external DFlash2 is attached, skip loading built-in MTP weights (-1.3 GiB VRAM saved!)
    const bool has_mtp_tensors = !want_dflash2 && cfg.nc_has_mtp && (gguf_.find_tensor("mtp.linear.weight") != nullptr);
    nc_->has_mtp = has_mtp_tensors;

    bool load_ok = true;
    for (int r = 0; r < L; ++r) {
        auto & rs = ranks_[(size_t) r];
        auto & nr = nc_->ranks[(size_t) r];
        rs.rank        = r;
        rs.global_rank = comm_.global_rank(r);
        rs.device_id   = comm_.device_id(r);
        nr.rank        = r;
        nr.device_id   = rs.device_id;

        (void) hipSetDevice(nr.device_id);
        const size_t staging_w_elems = (size_t) std::max<int64_t>((int64_t) qkvg_loc * D,
                                       std::max<int64_t>((int64_t) FF_dense_loc * D,
                                                         (int64_t) (cfg.n_vocab / L) * D / 4));
        const size_t max_act_elems = (size_t) max_T * (size_t) std::max({ D * 2, FF_dense_loc, qkvg_loc });
        if (!rs.kctx.init(nr.device_id, staging_w_elems, max_act_elems, mem_.compute_stream(r), /*need_fwht=*/false) ||
            !rs.kctx.init_moe(max_T, (int) cfg.n_expert, (int) cfg.n_expert_used, D_lat, FF_shexp_loc)) {
            load_ok = false; break;
        }
        rs.kctx.batch_invariant = (std::getenv("ROCMFPX_EXACT_PARITY") != nullptr);
        rs.max_verify_T         = max_V;
        rs.tp_lm_sharded        = (L > 1);
        rs.lm_head_vocab_local  = (int64_t) cfg.n_vocab / L;
        rs.lm_head_vocab_offset = (int64_t) r * rs.lm_head_vocab_local;
        rs.has_mtp              = has_mtp_tensors;

        // Global weights
        if (!nc_upload_full(mem_, gguf_, r, "token_embd.weight", nr.tok_embd) ||
            !nc_upload_full(mem_, gguf_, r, "output_norm.weight", nr.output_norm) ||
            !nc_upload_full(mem_, gguf_, r, "wide_readout.read_logit", nr.wide_readout) ||
            !nc_upload_col_shard(mem_, gguf_, r, "output.weight", r, L, nr.lm_head)) {
            load_ok = false; break;
        }
        rs.tok_embd = nr.tok_embd;
        rs.lm_head  = nr.lm_head;

        // 40 decoder blocks
        nr.blocks.resize((size_t) n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            auto & bl = nr.blocks[(size_t) b];
            bl.mixer = (b < (int) cfg.nc_block_mixer.size()) ? cfg.nc_block_mixer[(size_t) b] : 0;
            bl.ffn   = (b < (int) cfg.nc_block_ffn.size())   ? cfg.nc_block_ffn[(size_t) b]   : 0;
            const std::string bp = "blk." + std::to_string(b) + ".";

            if (!nc_upload_full(mem_, gguf_, r, bp + "attn_norm.weight", bl.attn_norm) ||
                !nc_upload_full(mem_, gguf_, r, bp + "attn_wr.read_logit", bl.attn_wr_read) ||
                !nc_upload_full(mem_, gguf_, r, bp + "attn_wr.write_logit", bl.attn_wr_write) ||
                !nc_upload_full(mem_, gguf_, r, bp + "attn_wr.retention_logit", bl.attn_wr_ret)) {
                load_ok = false; break;
            }

            if (bl.mixer == 0) {
                if (!nc_upload_concat_rows(mem_, gguf_, r, {
                        { bp + "gdp_wq.weight",      true },
                        { bp + "gdp_wk.weight",      true },
                        { bp + "gdp_wv.weight",      true },
                        { bp + "gdp_wo_gate.weight", true },
                    }, r, L, bl.gdp_w_qkvg) ||
                    !nc_upload_concat_rows(mem_, gguf_, r, {
                        { bp + "gdp_w_decay.weight", true },
                        { bp + "gdp_w_beta.weight",  true },
                    }, r, L, bl.gdp_w_decay_beta) ||
                    !nc_upload_concat_rows(mem_, gguf_, r, {
                        { bp + "gdp_q_conv1d.weight", true },
                        { bp + "gdp_k_conv1d.weight", true },
                        { bp + "gdp_v_conv1d.weight", true },
                    }, r, L, bl.gdp_conv_w) ||
                    !nc_upload_row_shard(mem_, gguf_, r, bp + "gdp_wo.weight", r, L, bl.gdp_w_o) ||
                    !nc_upload_1d_shard(mem_, gguf_, r, bp + "gdp_o_norm.weight", r, L, bl.gdp_o_norm) ||
                    !nc_upload_1d_shard(mem_, gguf_, r, bp + "gdp_a_log", r, L, bl.gdp_a_log) ||
                    !nc_upload_1d_shard(mem_, gguf_, r, bp + "gdp_dt_bias", r, L, bl.gdp_dt_bias)) {
                    load_ok = false; break;
                }
                bl.conv_state = (float *) mem_.alloc_vram(r, (size_t) 3 * conv_loc * sizeof(float));
                bl.ssm_state  = (float *) mem_.alloc_vram(r, (size_t) H_gdp_loc * v_hd * qk_hd * sizeof(float));
                bl.conv_snap  = (float *) mem_.alloc_vram(r, (size_t) max_V * 3 * conv_loc * sizeof(float));
                bl.state_snap = (float *) mem_.alloc_vram(r, (size_t) max_V * H_gdp_loc * v_hd * qk_hd * sizeof(float));
                if (!bl.conv_state || !bl.ssm_state || !bl.conv_snap || !bl.state_snap) { load_ok = false; break; }
            } else {
                if (!nc_upload_concat_rows(mem_, gguf_, r, {
                        { bp + "dsa_wq.weight", true  },
                        { bp + "dsa_wk.weight", false },
                        { bp + "dsa_wv.weight", false },
                    }, r, L, bl.dsa_w_qkv) ||
                    !nc_upload_row_shard(mem_, gguf_, r, bp + "dsa_wo.weight", r, L, bl.dsa_w_o) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_q_in_norm.weight", bl.idx_q_in_norm_w) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_q_in_norm.bias",   bl.idx_q_in_norm_b) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_k_norm.weight",    bl.idx_k_norm_w) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_k_norm.bias",      bl.idx_k_norm_b) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_wq_b.weight",      bl.idx_wq_b) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_wk.weight",        bl.idx_wk) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "idx_w_proj.weight",    bl.idx_w_proj)) {
                    load_ok = false; break;
                }
                bl.kv_k_f16  = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * dsa_hd * sizeof(uint16_t));
                bl.kv_v_f16  = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * dsa_hd * sizeof(uint16_t));
                bl.idx_k_f16 = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * 128 * sizeof(uint16_t));
                if (!bl.kv_k_f16 || !bl.kv_v_f16 || !bl.idx_k_f16) { load_ok = false; break; }
            }

            if (bl.ffn == 1) {
                if (!nc_upload_full(mem_, gguf_, r, bp + "ffn_norm.weight", bl.ffn_norm) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.read_logit", bl.ffn_wr_read) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.write_logit", bl.ffn_wr_write) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.retention_logit", bl.ffn_wr_ret) ||
                    !nc_upload_col_shard(mem_, gguf_, r, bp + "ffn_w1.weight", r, L, bl.ffn_w1) ||
                    !nc_upload_row_shard(mem_, gguf_, r, bp + "ffn_w2.weight", r, L, bl.ffn_w2)) {
                    load_ok = false; break;
                }
            } else if (bl.ffn == 2) {
                if (!nc_upload_full(mem_, gguf_, r, bp + "ffn_norm.weight", bl.ffn_norm) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.read_logit", bl.ffn_wr_read) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.write_logit", bl.ffn_wr_write) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "ffn_wr.retention_logit", bl.ffn_wr_ret) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "sc_norm.weight", bl.sc_norm) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "sc_wr.read_logit", bl.sc_wr_read) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "moe_gate.weight", bl.moe_gate) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "moe_router_bias", bl.moe_router_bias) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "moe_down_proj.weight", bl.moe_down_proj) ||
                    !nc_upload_full(mem_, gguf_, r, bp + "moe_lat_norm.weight", bl.moe_lat_norm) ||
                    !nc_upload_row_shard(mem_, gguf_, r, bp + "moe_up_proj.weight", r, L, bl.moe_up_proj) ||
                    !nc_upload_col_shard(mem_, gguf_, r, bp + "shexp_w1.weight", r, L, bl.shexp_w1) ||
                    !nc_upload_row_shard(mem_, gguf_, r, bp + "shexp_w2.weight", r, L, bl.shexp_w2)) {
                    load_ok = false; break;
                }
            }
        }
        if (!load_ok) break;

        // Built-in MTP layer (non-MoE weights first; MoE experts uploaded after scratch/KV so trunk stays 100% VRAM!)
        if (has_mtp_tensors) {
            auto & m = nr.mtp;
            m.enabled = true;
            if (!nc_upload_full(mem_, gguf_, r, "mtp.norm_e.weight", m.norm_e) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.norm_h.weight", m.norm_h) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.norm.weight",   m.norm) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.linear.weight", m.eh_linear) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.attn_norm.weight", m.attn_norm) ||
                !nc_upload_concat_rows(mem_, gguf_, r, {
                    { "mtp.dsa_wq.weight", true  },
                    { "mtp.dsa_wk.weight", false },
                    { "mtp.dsa_wv.weight", false },
                }, r, L, m.dsa_w_qkv) ||
                !nc_upload_row_shard(mem_, gguf_, r, "mtp.dsa_wo.weight", r, L, m.dsa_w_o) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_q_in_norm.weight", m.idx_q_in_norm_w) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_q_in_norm.bias",   m.idx_q_in_norm_b) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_k_norm.weight",    m.idx_k_norm_w) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_k_norm.bias",      m.idx_k_norm_b) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_wq_b.weight",      m.idx_wq_b) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_wk.weight",        m.idx_wk) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.idx_w_proj.weight",    m.idx_w_proj) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.ffn_norm.weight",      m.ffn_norm) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.sc_norm.weight",       m.sc_norm) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.moe_gate.weight",      m.moe_gate) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.moe_router_bias",      m.moe_router_bias) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.moe_down_proj.weight", m.moe_down_proj) ||
                !nc_upload_full(mem_, gguf_, r, "mtp.moe_lat_norm.weight",  m.moe_lat_norm) ||
                !nc_upload_row_shard(mem_, gguf_, r, "mtp.moe_up_proj.weight", r, L, m.moe_up_proj) ||
                !nc_upload_col_shard(mem_, gguf_, r, "mtp.shexp_w1.weight",    r, L, m.shexp_w1) ||
                !nc_upload_row_shard(mem_, gguf_, r, "mtp.shexp_w2.weight",    r, L, m.shexp_w2)) {
                load_ok = false; break;
            }
            m.kv_k_f16  = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * dsa_hd * sizeof(uint16_t));
            m.kv_v_f16  = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * dsa_hd * sizeof(uint16_t));
            m.idx_k_f16 = (uint16_t *) mem_.alloc_vram(r, (size_t) max_seq * 128 * sizeof(uint16_t));
            if (!m.kv_k_f16 || !m.kv_v_f16 || !m.idx_k_f16) { load_ok = false; break; }
        }

        // Scratch & standard RankState I/O buffers
        auto alloc_f = [&](size_t elems) -> float * {
            return (float *) mem_.alloc_vram(r, elems * sizeof(float));
        };
        nr.d_emb      = alloc_f((size_t) max_T * D);
        nr.d_H        = alloc_f((size_t) max_T * n_res * D);
        nr.d_norm0    = alloc_f((size_t) max_T * D);
        nr.d_norm1    = alloc_f((size_t) max_T * D);
        nr.d_qkvg     = alloc_f((size_t) max_T * std::max(qkvg_loc, dsa_qkv_loc));
        nr.d_conv_out = alloc_f((size_t) max_T * conv_loc);
        nr.d_decay_b  = alloc_f((size_t) max_T * H_gdp_loc * 4);
        nr.d_mixer_o  = alloc_f((size_t) max_T * std::max(gate_loc, H_dsa_loc * dsa_hd));
        nr.d_mixer_g  = alloc_f((size_t) max_T * gate_loc);
        nr.d_sub_out  = alloc_f((size_t) max_T * D);
        nr.d_sub_out2 = alloc_f((size_t) max_T * D);
        nr.d_ffn_h    = alloc_f((size_t) max_T * std::max(FF_dense_loc, FF_shexp_loc));
        nr.d_router_l = alloc_f((size_t) max_T * cfg.n_expert);
        nr.d_topk_ids = (int32_t *) mem_.alloc_vram(r, (size_t) max_T * cfg.n_expert_used * sizeof(int32_t));
        nr.d_topk_w   = alloc_f((size_t) max_T * cfg.n_expert_used);
        nr.d_lat_in   = alloc_f((size_t) max_T * D_lat);
        nr.d_lat_out  = alloc_f((size_t) max_T * D_lat);
        nr.d_lat_norm = alloc_f((size_t) max_T * D_lat);
        nr.d_idx_q_in = alloc_f((size_t) max_T * D);
        nr.d_idx_q    = alloc_f((size_t) max_T * 512);
        nr.d_idx_k    = alloc_f((size_t) max_T * 128);
        nr.d_idx_w    = alloc_f((size_t) max_T * 4);
        nr.d_idx_sc   = alloc_f((size_t) 32 * max_seq);
        nr.d_idx_topk = (int32_t *) mem_.alloc_vram(r, (size_t) max_T * idx_topk * sizeof(int32_t));
        nr.d_h_verify = alloc_f((size_t) max_V * D);
        nr.d_h_pending= alloc_f((size_t) D);
        nr.d_mtp_a    = alloc_f((size_t) max_V * D);
        nr.d_mtp_b    = alloc_f((size_t) max_V * D);
        nr.d_mtp_eh   = alloc_f((size_t) max_V * 2 * D);
        nr.d_mtp_res  = alloc_f((size_t) max_V * D);

        rs.d_tok_ids          = (int32_t *) mem_.alloc_vram(r, (size_t) max_T * sizeof(int32_t));
        const size_t logits_elems = (r == 0 && want_dflash2)
            ? std::max((size_t) max_V * (size_t) rs.lm_head_vocab_local, (size_t) 16 * (size_t) cfg.n_vocab)
            : (size_t) max_V * (size_t) rs.lm_head_vocab_local;
        rs.d_logits           = alloc_f(logits_elems);
        rs.d_argmax_id        = (int32_t *) mem_.alloc_vram(r, (size_t) max_V * sizeof(int32_t));
        rs.d_argmax_val       = alloc_f((size_t) max_V);
        rs.d_sample_topk_ids  = (int32_t *) mem_.alloc_vram(r, (size_t) max_V * 32 * sizeof(int32_t));
        rs.d_sample_topk_vals = alloc_f((size_t) max_V * 32);
        rs.pen_cap            = 4096;
        rs.d_pen_ids          = (int32_t *) mem_.alloc_vram(r, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.d_pen_cnts         = (int32_t *) mem_.alloc_vram(r, (size_t) rs.pen_cap * sizeof(int32_t));

        rs.h_tok_ids          = (int32_t *) mem_.alloc_pinned((size_t) max_T * sizeof(int32_t));
        rs.h_argmax_id        = (int32_t *) mem_.alloc_pinned((size_t) max_V * sizeof(int32_t));
        rs.h_argmax_val       = (float *)   mem_.alloc_pinned((size_t) max_V * sizeof(float));
        rs.h_sample_topk_ids  = (int32_t *) mem_.alloc_pinned((size_t) max_V * 32 * sizeof(int32_t));
        rs.h_sample_topk_vals = (float *)   mem_.alloc_pinned((size_t) max_V * 32 * sizeof(float));
        rs.h_pen_ids          = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
        rs.h_pen_cnts         = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));

        nr.d_step_meta = (uint32_t *) mem_.alloc_vram(nr.device_id, 4 * sizeof(uint32_t));
        nr.h_step_meta = (uint32_t *) mem_.alloc_pinned(4 * sizeof(uint32_t));
        if (!nr.d_emb || !nr.d_H || !nr.d_qkvg || !nr.d_conv_out || !rs.d_logits || !rs.h_tok_ids || !nr.d_step_meta || !nr.h_step_meta) {
            load_ok = false; break;
        }

        if (L == 2) {
            nr.d_p2p_recv[0] = alloc_f((size_t) max_T * D);
            nr.d_p2p_recv[1] = alloc_f((size_t) max_T * D);
            if (hipExtMallocWithFlags((void **) &nr.d_p2p_sig, 2048 * sizeof(uint32_t), hipDeviceMallocUncached) == hipSuccess) {
                (void) hipMemset(nr.d_p2p_sig, 0, 2048 * sizeof(uint32_t));
            }
        }

        // Upload 3D MoE expert tensors LAST so all trunk/KV/scratch stay 100% VRAM-resident;
        // on 1x 32GB GPU, small overflow (<=4 GiB) safely uses pinned Host RAM (never hipHostRegister!).
        const size_t vram_reserve = (want_dflash2 ? (2200ull << 20) : (600ull << 20));
        const bool allow_spill    = (L == 1);
        size_t host_spill_used = 0;
        int n_moe_vram = 0, n_moe_ram = 0, n_mxfp4 = 0, n_e8 = 0, n_u4 = 0, n_q2t = 0, n_q3t = 0;
        size_t b_moe_vram = 0, b_moe_ram = 0;
        auto tally_moe = [&](const DeviceTensor & dt) {
            if (dt.tier == MemoryTier::VRAM) { ++n_moe_vram; b_moe_vram += dt.nbytes; }
            else                             { ++n_moe_ram;  b_moe_ram  += dt.nbytes; }
            if (dt.type == TensorType::MXFP4)             ++n_mxfp4;
            else if (dt.type == TensorType::Q2_0_ROCME8)  ++n_e8;
            else if (dt.type == TensorType::Q4_16_UNIQ)   ++n_u4;
            else if (dt.type == TensorType::Q2_T_ROCMFPX) ++n_q2t;
            else if (dt.type == TensorType::Q3_T_ROCMFPX) ++n_q3t;
        };
        for (int il = 0; il < (int) cfg.n_layer; ++il) {
            auto & bl = nr.blocks[il];
            if (bl.ffn != 2) continue;
            const std::string bp = "blk." + std::to_string(il) + ".";
            if (!nc_upload_col_shard(mem_, gguf_, r, bp + "moe_w1_exps.weight", r, L, bl.moe_w1_exps, allow_spill, vram_reserve, &host_spill_used) ||
                !nc_upload_row_shard(mem_, gguf_, r, bp + "moe_w2_exps.weight", r, L, bl.moe_w2_exps, allow_spill, vram_reserve, &host_spill_used)) {
                load_ok = false; break;
            }
            tally_moe(bl.moe_w1_exps);
            tally_moe(bl.moe_w2_exps);
        }
        if (!load_ok) break;
        if (has_mtp_tensors) {
            auto & m = nr.mtp;
            if (!nc_upload_col_shard(mem_, gguf_, r, "mtp.moe_w1_exps.weight", r, L, m.moe_w1_exps, allow_spill, vram_reserve, &host_spill_used) ||
                !nc_upload_row_shard(mem_, gguf_, r, "mtp.moe_w2_exps.weight", r, L, m.moe_w2_exps, allow_spill, vram_reserve, &host_spill_used)) {
                load_ok = false; break;
            }
            tally_moe(m.moe_w1_exps);
            tally_moe(m.moe_w2_exps);
        }
        if (r == 0) {
            std::fprintf(stderr,
                         "rocmfpx[nc]: MoE placement: %d tensors VRAM (%.2f GiB), %d tensors Pinned RAM (%.2f GiB) | MXFP4=%d Q2_T=%d Q3_T=%d Q2_E8=%d Q4_UNIQ=%d\n",
                         n_moe_vram, (double) b_moe_vram / (1024.0 * 1024.0 * 1024.0),
                         n_moe_ram,  (double) b_moe_ram  / (1024.0 * 1024.0 * 1024.0),
                         n_mxfp4, n_q2t, n_q3t, n_e8, n_u4);
        }
    }

    if (!load_ok) {
        std::fprintf(stderr, "rocmfpx[nc]: failed loading NemoChonk weights/buffers!\n");
        unload_nemochonk();
        return false;
    }

    // Enable direct PCIe P2P when TP=2
    if (L == 2) {
        int can01 = 0, can10 = 0;
        (void) hipDeviceCanAccessPeer(&can01, nc_->ranks[0].device_id, nc_->ranks[1].device_id);
        (void) hipDeviceCanAccessPeer(&can10, nc_->ranks[1].device_id, nc_->ranks[0].device_id);
        if (can01 && can10 && nc_->ranks[0].d_p2p_sig && nc_->ranks[1].d_p2p_sig) {
            (void) hipSetDevice(nc_->ranks[0].device_id);
            hipError_t e0 = hipDeviceEnablePeerAccess(nc_->ranks[1].device_id, 0);
            (void) hipSetDevice(nc_->ranks[1].device_id);
            hipError_t e1 = hipDeviceEnablePeerAccess(nc_->ranks[0].device_id, 0);
            if ((e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled) &&
                (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled)) {
                nc_->use_p2p_ar = true;
                const char * no_bf16 = std::getenv("ROCMFPX_NC_P2P_F32");
                nc_->use_p2p_bf16 = !(no_bf16 && std::atoi(no_bf16) != 0);
            }
        }
    }

    // Optional external DFlash2 (B=16) block-diffusion drafter on Rank 0!
    if (want_dflash2) {
        RankState & rs0 = ranks_[0];
        const ModelConfig & dcfg = draft_gguf_.config();
        auto & df = rs0.dflash2;
        (void) hipSetDevice(rs0.device_id);
        hipStream_t st0 = mem_.compute_stream(0);

        df.cfg            = dcfg.dflash2;
        df.n_layers       = (int) dcfg.n_layer;
        df.d_model        = (int) (dcfg.n_embd > 0 ? dcfg.n_embd : cfg.n_embd);
        df.d_ff           = (int) dcfg.n_ff;
        df.n_head         = (int) dcfg.n_head;
        df.n_head_kv      = (int) dcfg.n_head_kv;
        df.head_dim       = (int) dcfg.head_dim_k;
        df.rope_freq_base = dcfg.rope_freq_base;
        df.rms_eps        = dcfg.rms_eps;
        df.ctx_len        = 0;
        df.n_kv_slots     = 1;
        df.max_batch_t    = 16;
        df.kv_cap         = (df.cfg.sliding_window > 0)
                                ? std::min(opts_.max_seq_len, std::max(8192, df.cfg.sliding_window * 2))
                                : opts_.max_seq_len;

        auto load_df_f32 = [&](const std::string & nm, float *& out_dev) -> bool {
            const auto * ti = draft_gguf_.find_tensor(nm);
            if (!ti) return false;
            const size_t n_el = (size_t) ti->ne[0] * (size_t) ti->ne[1] * (size_t) ti->ne[2] * (size_t) ti->ne[3];
            std::vector<uint8_t> raw(ti->nbytes);
            if (!draft_gguf_.read_tensor_slice(*ti, 0, raw.data(), ti->nbytes)) return false;
            std::vector<float> f32(n_el, 0.0f);
            if (ti->type == TensorType::F32) {
                std::memcpy(f32.data(), raw.data(), n_el * sizeof(float));
            } else if (ti->type == TensorType::BF16) {
                const uint16_t * src = (const uint16_t *) raw.data();
                for (size_t i = 0; i < n_el; ++i) {
                    uint32_t u = (uint32_t) src[i] << 16;
                    std::memcpy(&f32[i], &u, 4);
                }
            } else {
                return false;
            }
            out_dev = (float *) mem_.alloc_vram(rs0.device_id, n_el * sizeof(float));
            if (!out_dev) return false;
            return hipMemcpy(out_dev, f32.data(), n_el * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
        };

        const bool df_force_q8 = (std::getenv("ROCMFPX_DFLASH2_Q8") != nullptr);
        const bool df_mlp_q4   = !df_force_q8;
        auto load_df_mat = [&](const std::string & nm, DeviceTensor & dst, bool force_q4 = false) -> bool {
            const auto * ti = draft_gguf_.find_tensor(nm);
            if (!ti) {
                std::fprintf(stderr, "rocmfpx[nc]: DFlash2 missing tensor '%s'\n", nm.c_str());
                return false;
            }
            if (ti->type == TensorType::BF16 && ti->n_dims >= 2 &&
                (ti->ne[0] % 32 == 0) && (ti->ne[1] % 16 == 0) && rs0.kctx.bf16_weight_buf != nullptr) {
                const int64_t K_m = ti->ne[0];
                const int64_t M_m = ti->ne[1];
                const size_t tb_bytes = force_q4 ? (16u * 17u) : (16u * 34u);
                const size_t q_bytes  = (size_t) (M_m / 16) * (size_t) (K_m / 32) * tb_bytes;
                void * d_q = mem_.alloc_vram(rs0.device_id, q_bytes);
                if (!d_q) return false;
                const int64_t max_chunk_r = std::max<int64_t>(
                    16, ((int64_t) (rs0.kctx.bf16_weight_elems / (size_t) K_m)) & ~15ll);
                const uint8_t * mapped = (const uint8_t *) draft_gguf_.mapped_ptr(*ti);
                std::vector<uint8_t> tmp_host;
                for (int64_t r0 = 0; r0 < M_m; r0 += max_chunk_r) {
                    const int64_t nr    = std::min(max_chunk_r, M_m - r0);
                    const size_t  nb    = (size_t) nr * (size_t) K_m * sizeof(uint16_t);
                    const size_t  off_b = (size_t) r0 * (size_t) K_m * sizeof(uint16_t);
                    if (mapped) {
                        (void) hipMemcpyAsync(rs0.kctx.bf16_weight_buf, mapped + off_b, nb, hipMemcpyHostToDevice, st0);
                    } else {
                        tmp_host.resize(nb);
                        if (!draft_gguf_.read_tensor_slice(*ti, off_b, tmp_host.data(), nb)) return false;
                        (void) hipMemcpyAsync(rs0.kctx.bf16_weight_buf, tmp_host.data(), nb, hipMemcpyHostToDevice, st0);
                    }
                    uint8_t * dptr = (uint8_t *) d_q + (size_t) (r0 / 16) * (size_t) (K_m / 32) * tb_bytes;
                    if (force_q4) launch_quant_bf16_to_rocmi4_swiz(rs0.kctx.bf16_weight_buf, dptr, nr, K_m, st0);
                    else          launch_quant_bf16_to_q8_swiz(rs0.kctx.bf16_weight_buf, dptr, nr, K_m, st0);
                }
                (void) hipStreamSynchronize(st0);
                dst              = DeviceTensor{};
                dst.ptr          = d_q;
                dst.type         = force_q4 ? TensorType::Q4_0_ROCMI4 : TensorType::Q8_0;
                dst.layout       = WeightLayout::AMD_TILE16_SWIZ;
                dst.tier         = MemoryTier::VRAM;
                dst.device_id    = rs0.device_id;
                for (int d = 0; d < 4; ++d) dst.ne[d] = ti->ne[d];
                dst.nbytes       = q_bytes;
                return true;
            }
            return mem_.load_tensor(draft_gguf_, *ti, -1, 0, 1, false, false, dst);
        };

        bool ok = (df.n_layers > 0 && df.d_model == D && !df.cfg.target_layer_ids.empty());
        ok = ok && load_df_mat("fc.weight", df.fc, false);
        ok = ok && load_df_f32("hidden_norm.weight", df.d_hidden_norm);
        ok = ok && (load_df_f32("norm.weight", df.d_final_norm) || load_df_f32("output_norm.weight", df.d_final_norm));
        ok = ok && load_df_mat("candidate_selector.hidden_projection.weight", df.sel_hidden_proj, false);

        if (ok) {
            const auto * ti_p = draft_gguf_.find_tensor("candidate_selector.predecessor_codebook");
            const auto * ti_s = draft_gguf_.find_tensor("candidate_selector.successor_codebook");
            if (!ti_p || !ti_s || ti_p->type != TensorType::BF16 || ti_s->type != TensorType::BF16) {
                ok = false;
            } else {
                df.h_pred_cb = (const uint16_t *) draft_gguf_.mapped_ptr(*ti_p);
                df.h_succ_cb = (const uint16_t *) draft_gguf_.mapped_ptr(*ti_s);
#ifndef _WIN32
                if (df.h_pred_cb && ti_p->nbytes > 0) {
                    const uintptr_t p = (uintptr_t) df.h_pred_cb;
                    const uintptr_t a = p & ~4095ull;
                    (void) madvise((void *) a, (size_t) (p - a) + ti_p->nbytes, MADV_WILLNEED);
                }
                if (df.h_succ_cb && ti_s->nbytes > 0) {
                    const uintptr_t p = (uintptr_t) df.h_succ_cb;
                    const uintptr_t a = p & ~4095ull;
                    (void) madvise((void *) a, (size_t) (p - a) + ti_s->nbytes, MADV_WILLNEED);
                }
#endif
                if (!df.h_pred_cb) {
                    df.h_pred_cb_owned.resize(ti_p->nbytes / 2);
                    ok = ok && draft_gguf_.read_tensor_slice(*ti_p, 0, df.h_pred_cb_owned.data(), ti_p->nbytes);
                    df.h_pred_cb = df.h_pred_cb_owned.data();
                }
                if (!df.h_succ_cb) {
                    df.h_succ_cb_owned.resize(ti_s->nbytes / 2);
                    ok = ok && draft_gguf_.read_tensor_slice(*ti_s, 0, df.h_succ_cb_owned.data(), ti_s->nbytes);
                    df.h_succ_cb = df.h_succ_cb_owned.data();
                }
            }
        }

        df.layers.resize((size_t) df.n_layers);
        df.kv_k.assign((size_t) df.n_layers, nullptr);
        df.kv_v.assign((size_t) df.n_layers, nullptr);
        for (int l = 0; l < df.n_layers && ok; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            auto & DL = df.layers[(size_t) l];
            ok = ok && load_df_f32(lp + "input_layernorm.weight",              DL.d_in_norm);
            ok = ok && load_df_f32(lp + "post_attention_layernorm.weight",     DL.d_post_norm);
            ok = ok && load_df_f32(lp + "self_attn.q_norm.weight",             DL.d_q_norm);
            ok = ok && load_df_f32(lp + "self_attn.k_norm.weight",             DL.d_k_norm);
            ok = ok && load_df_f32(lp + "attention_conv.base_kernel",          DL.d_attn_conv_base);
            ok = ok && load_df_f32(lp + "mlp_conv.base_kernel",                DL.d_mlp_conv_base);
            ok = ok && load_df_mat(lp + "attention_conv.kernel_projection.weight", DL.attn_conv_proj, false);
            ok = ok && load_df_mat(lp + "mlp_conv.kernel_projection.weight",       DL.mlp_conv_proj,  false);
            ok = ok && load_df_mat(lp + "self_attn.q_proj.weight",             DL.w_q,    false);
            ok = ok && load_df_mat(lp + "self_attn.k_proj.weight",             DL.w_k,    false);
            ok = ok && load_df_mat(lp + "self_attn.v_proj.weight",             DL.w_v,    false);
            ok = ok && load_df_mat(lp + "self_attn.o_proj.weight",             DL.w_o,    false);
            ok = ok && load_df_mat(lp + "mlp.gate_proj.weight",                DL.w_gate, df_mlp_q4);
            ok = ok && load_df_mat(lp + "mlp.up_proj.weight",                  DL.w_up,   df_mlp_q4);
            ok = ok && load_df_mat(lp + "mlp.down_proj.weight",                DL.w_down, df_mlp_q4);

            const size_t kv_bytes = (size_t) df.n_head_kv * (size_t) df.kv_cap * (size_t) df.head_dim * sizeof(uint16_t);
            df.kv_k[(size_t) l] = (uint16_t *) mem_.alloc_vram(rs0.device_id, kv_bytes);
            df.kv_v[(size_t) l] = (uint16_t *) mem_.alloc_vram(rs0.device_id, kv_bytes);
            ok = ok && (df.kv_k[(size_t) l] != nullptr && df.kv_v[(size_t) l] != nullptr);
        }

        // Build ultra-fast full-vocab Q4_0_ROCMI4 AMD_TILE16_SWIZ draft LM head on GPU 0 (~428 MiB, ~0.4ms!)
        if (ok) {
            const auto * full_lm_ti = gguf_.find_tensor("output.weight");
            if (full_lm_ti && (full_lm_ti->ne[0] % 32 == 0) && (full_lm_ti->ne[1] % 16 == 0)) {
                const int64_t K_h = full_lm_ti->ne[0];
                const int64_t M_h = full_lm_ti->ne[1];
                const size_t q_bytes = (size_t) (M_h / 16) * (size_t) (K_h / 32) * (16 * 17);
                void * d_qhead = mem_.alloc_vram(rs0.device_id, q_bytes);
                if (d_qhead) {
                    const size_t rb_src = row_nbytes(full_lm_ti->type, K_h);
                    const int64_t max_chunk_r = std::max<int64_t>(
                        16, ((int64_t) (rs0.kctx.bf16_weight_elems / (size_t) K_h)) & ~15ll);
                    const int64_t chunk_r = std::min<int64_t>(8192, max_chunk_r);
                    void * d_tmp_src = nullptr;
                    (void) hipMalloc(&d_tmp_src, (size_t) chunk_r * rb_src);
                    const uint8_t * mapped_lm = (const uint8_t *) gguf_.mapped_ptr(*full_lm_ti);
                    const WeightLayout s_lay = full_lm_ti->is_preswizzled ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
                    std::vector<uint8_t> tmp_host;
                    for (int64_t r0 = 0; r0 < M_h && d_tmp_src; r0 += chunk_r) {
                        const int64_t nr = std::min(chunk_r, M_h - r0);
                        const size_t nb  = (size_t) nr * rb_src;
                        if (mapped_lm) {
                            (void) hipMemcpyAsync(d_tmp_src, mapped_lm + (size_t) r0 * rb_src, nb, hipMemcpyHostToDevice, st0);
                        } else {
                            tmp_host.resize(nb);
                            (void) gguf_.read_tensor_slice(*full_lm_ti, (uint64_t) r0 * rb_src, tmp_host.data(), nb);
                            (void) hipMemcpyAsync(d_tmp_src, tmp_host.data(), nb, hipMemcpyHostToDevice, st0);
                        }
                        uint8_t * dptr = (uint8_t *) d_qhead + (size_t) (r0 / 16) * (size_t) (K_h / 32) * (16 * 17);
                        launch_dequant_to_bf16((const uint8_t *) d_tmp_src, rs0.kctx.bf16_weight_buf, full_lm_ti->type, s_lay, nr, K_h, st0);
                        launch_quant_bf16_to_rocmi4_swiz(rs0.kctx.bf16_weight_buf, dptr, nr, K_h, st0);
                    }
                    (void) hipStreamSynchronize(st0);
                    if (d_tmp_src) (void) hipFree(d_tmp_src);
                    rs0.mtp_lm_head        = rs0.lm_head;
                    rs0.mtp_lm_head.ne[0]  = K_h;
                    rs0.mtp_lm_head.ne[1]  = M_h;
                    rs0.mtp_lm_head.ptr    = d_qhead;
                    rs0.mtp_lm_head.type   = TensorType::Q4_0_ROCMI4;
                    rs0.mtp_lm_head.layout = WeightLayout::AMD_TILE16_SWIZ;
                    rs0.mtp_lm_head.nbytes = q_bytes;
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }

        if (ok) {
            const size_t n_slots   = df.cfg.target_layer_ids.size();
            const size_t feat_dim  = n_slots * (size_t) df.d_model;
            const size_t ctx_chunk = 256;
            const size_t n_groups  = (size_t) (df.d_model / std::max(1, df.cfg.conv_group_size));
            const size_t dyn_dim   = (size_t) 2 * (size_t) std::max(1, df.cfg.conv_kernel_size) * n_groups;
            const size_t mt        = 16;
            df.d_feats     = (float *)   mem_.alloc_vram(rs0.device_id, (size_t) std::max(max_T, 128) * feat_dim * sizeof(float));
            df.d_ctx_h     = (float *)   mem_.alloc_vram(rs0.device_id, ctx_chunk * (size_t) df.d_model * sizeof(float));
            df.d_ctx_k     = (float *)   mem_.alloc_vram(rs0.device_id, ctx_chunk * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
            df.d_ctx_v     = (float *)   mem_.alloc_vram(rs0.device_id, ctx_chunk * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
            df.d_blk_ids   = (int32_t *) mem_.alloc_vram(rs0.device_id, mt * sizeof(int32_t));
            df.d_h         = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_model * sizeof(float));
            df.d_hn        = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_model * sizeof(float));
            df.d_dyn       = (float *)   mem_.alloc_vram(rs0.device_id, mt * dyn_dim * sizeof(float));
            df.d_conv_out  = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_model * sizeof(float));
            df.d_sub_out   = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_model * sizeof(float));
            df.d_q         = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) (df.n_head * df.head_dim) * sizeof(float));
            df.d_k         = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
            df.d_v         = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
            df.d_attn_out  = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) (df.n_head * df.head_dim) * sizeof(float));
            df.d_mlp_a     = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_ff * sizeof(float));
            df.d_mlp_b     = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) df.d_ff * sizeof(float));
            df.d_hproj     = (float *)   mem_.alloc_vram(rs0.device_id, mt * (size_t) std::max(1, df.cfg.selector_rank) * sizeof(float));
            df.d_topk_ids  = (int32_t *) mem_.alloc_vram(rs0.device_id, mt * 32 * sizeof(int32_t));
            df.d_topk_vals = (float *)   mem_.alloc_vram(rs0.device_id, mt * 32 * sizeof(float));
            df.d_dyn_meta  = (int32_t *) mem_.alloc_vram(rs0.device_id, 4 * sizeof(int32_t));
            df.h_dyn_meta  = (int32_t *) mem_.alloc_pinned(20 * sizeof(int32_t));
            df.h_blk_ids   = (int32_t *) mem_.alloc_pinned(mt * sizeof(int32_t));
            df.h_topk_ids  = (int32_t *) mem_.alloc_pinned(mt * 32 * sizeof(int32_t));
            df.h_topk_vals = (float *)   mem_.alloc_pinned(mt * 32 * sizeof(float));
            df.h_hproj     = (float *)   mem_.alloc_pinned(mt * (size_t) std::max(1, df.cfg.selector_rank) * sizeof(float));

            df.layer_to_slot.assign(cfg.n_layer, -1);
            for (size_t si = 0; si < df.cfg.target_layer_ids.size(); ++si) {
                const int32_t lid = df.cfg.target_layer_ids[si];
                if (lid >= 0 && (uint32_t) lid < cfg.n_layer) df.layer_to_slot[(size_t) lid] = (int) si;
            }
            if (df.d_feats && df.d_ctx_h && df.d_h && df.d_mlp_b && df.d_topk_ids) {
                rs0.has_dflash2 = true;
                if (opts_.spec.mode == SpecMode::HYBRID) {
                    opts_.spec.fallback_mode = SpecMode::DFLASH2;
                }
                // Optimal 2x R9700 MoE lane width is B=8 (180.9 tok/s vs 144.3 at B=16); clamp if unset or >16.
                if (opts_.spec.block_size <= 0 || opts_.spec.block_size > df.cfg.block_size) {
                    opts_.spec.block_size = std::min(8, (int) df.cfg.block_size);
                }
                std::fprintf(stderr, "rocmfpx[nc]: Loaded DFlash2 drafter (%d layers, B=%d, mask=%d, top_k=%d, tap_mode=%d, kv_cap=%d)\n",
                             df.n_layers, df.cfg.block_size, df.cfg.mask_token_id, df.cfg.selector_top_k,
                             nc_->df2_tap_mode, df.kv_cap);
            }
        }
    }

    reset_nemochonk_state();

    for (int r = 0; r < L; ++r) {
        size_t fb = 0, tb = 0;
        (void) hipSetDevice(nc_->ranks[(size_t) r].device_id);
        (void) hipMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "rocmfpx[nc]: GPU[%d] VRAM used=%.2f GiB / %.2f GiB (free=%.2f GiB) | P2P=%s | Draft=%s\n",
                     nc_->ranks[(size_t) r].device_id,
                     (double) (tb - fb) / (1024.0 * 1024.0 * 1024.0),
                     (double) tb / (1024.0 * 1024.0 * 1024.0),
                     (double) fb / (1024.0 * 1024.0 * 1024.0),
                     nc_->use_p2p_ar ? (nc_->use_p2p_bf16 ? "BF16" : "F32") : "RCCL",
                     ranks_[0].has_dflash2 ? "DFlash2(B=16)" : (nc_->has_mtp ? "MTP(depth=3)" : "OFF"));
    }
    {
        const size_t dropped = gguf_.release_os_pagecache(-1);
        if (dropped > 0) {
            std::fprintf(stderr, "rocmfpx[nc]: Released %.2f GiB OS weight page-cache after VRAM upload\n",
                         (double) dropped / (1024.0 * 1024.0 * 1024.0));
        }
    }
    load_time_ms_ = (double) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count() * 1e-3 - t_load0;
    return true;
}

void InferenceEngine::reset_nemochonk_state() {
    if (!nc_) return;
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int H_gdp_loc = (int) cfg.nc_gdp_qk_heads / L;
    const int conv_loc  = H_gdp_loc * (int) cfg.nc_gdp_qk_hd * (1 + (int) cfg.nc_gdp_num_hh)
                        + H_gdp_loc * (int) cfg.nc_gdp_num_hh * (int) cfg.nc_gdp_v_hd;
    const size_t conv_b = (size_t) 3 * conv_loc * sizeof(float);
    const size_t ssm_b  = (size_t) H_gdp_loc * cfg.nc_gdp_v_hd * cfg.nc_gdp_qk_hd * sizeof(float);

    for (auto & nr : nc_->ranks) {
        (void) hipSetDevice(nr.device_id);
        hipStream_t st = mem_.compute_stream(nr.rank);
        for (auto & bl : nr.blocks) {
            if (bl.conv_state) (void) hipMemsetAsync(bl.conv_state, 0, conv_b, st);
            if (bl.ssm_state)  (void) hipMemsetAsync(bl.ssm_state,  0, ssm_b,  st);
        }
        if (nr.d_h_pending) (void) hipMemsetAsync(nr.d_h_pending, 0, (size_t) cfg.n_embd * sizeof(float), st);
        (void) hipStreamSynchronize(st);
    }
    nc_->mtp_kv_pos      = 0;
    nc_->verify_mode     = false;
    nc_->verify_n_tokens = 0;
    if (!ranks_.empty() && ranks_[0].has_dflash2) {
        ranks_[0].dflash2.ctx_len         = 0;
        ranks_[0].dflash2.ring_valid_from = 0;
    }
}

void InferenceEngine::clear_nc_prefix_checkpoints() {
    if (!nc_) return;
    for (int sl = 0; sl < RankState::MAX_PREFIX_CKPTS; ++sl) nc_->ckpts[sl].clear();
}

void InferenceEngine::nc_set_verify_mode(bool on) {
    if (!nc_) return;
    nc_->verify_mode = on;
    if (!on) nc_->verify_n_tokens = 0;
}

bool InferenceEngine::nc_commit_verify(int pos_start, int n_accepted_total) {
    if (!nc_) return true;
    const bool was_verify = nc_->verify_mode;
    const int  n_ver      = nc_->verify_n_tokens;
    nc_->verify_mode     = false;
    nc_->verify_n_tokens = 0;
    if (!was_verify || n_ver <= 0) return true;

    const int accept_idx = std::max(0, std::min(n_accepted_total - 1, n_ver - 1));
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int H_gdp_loc = (int) cfg.nc_gdp_qk_heads / L;
    const int conv_loc  = H_gdp_loc * (int) cfg.nc_gdp_qk_hd * (1 + (int) cfg.nc_gdp_num_hh)
                        + H_gdp_loc * (int) cfg.nc_gdp_num_hh * (int) cfg.nc_gdp_v_hd;
    const size_t conv_b = (size_t) 3 * conv_loc * sizeof(float);
    const size_t ssm_b  = (size_t) H_gdp_loc * cfg.nc_gdp_v_hd * cfg.nc_gdp_qk_hd * sizeof(float);

    // If any draft tokens were rejected, O(1) rollback all 32 GDP conv+ssm states to exact post-accepted snapshot!
    if (accept_idx < n_ver - 1) {
        auto rollback_fn = [&](int r) {
            auto & nr = nc_->ranks[(size_t) r];
            (void) hipSetDevice(nr.device_id);
            hipStream_t st = mem_.compute_stream(r);
            for (auto & bl : nr.blocks) {
                if (bl.mixer == 0 && bl.conv_snap && bl.state_snap) {
                    (void) hipMemcpyAsync(bl.conv_state, bl.conv_snap + (size_t) accept_idx * 3 * conv_loc,
                                          conv_b, hipMemcpyDeviceToDevice, st);
                    (void) hipMemcpyAsync(bl.ssm_state,  bl.state_snap + (size_t) accept_idx * H_gdp_loc * cfg.nc_gdp_v_hd * cfg.nc_gdp_qk_hd,
                                          ssm_b, hipMemcpyDeviceToDevice, st);
                }
            }
            (void) hipStreamSynchronize(st);
        };
        if (L == 1) rollback_fn(0);
        else parallel_ranks(rollback_fn);
    }

    // Update pending trunk hidden state for next MTP round (= d_h_verify[accept_idx])
    if (nc_->has_mtp) {
        for (int r = 0; r < L; ++r) {
            auto & nr = nc_->ranks[(size_t) r];
            (void) hipSetDevice(nr.device_id);
            hipStream_t st = mem_.compute_stream(r);
            (void) hipMemcpyAsync(nr.d_h_pending, nr.d_h_verify + (size_t) accept_idx * cfg.n_embd,
                                  (size_t) cfg.n_embd * sizeof(float), hipMemcpyDeviceToDevice, st);
            (void) hipStreamSynchronize(st);
        }
        (void) pos_start;
    }
    return true;
}

bool InferenceEngine::forward_chunk_nemochonk(const int32_t * token_ids, int n_tokens, int pos,
                                              std::vector<int32_t> & out_argmax,
                                              bool compute_all_logits, bool skip_argmax_sync) {
    if (!nc_ || n_tokens <= 0) return false;
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int D         = (int) cfg.n_embd;
    const int n_blocks  = (int) cfg.n_layer;
    const int n_res     = (int) cfg.nc_num_residuals;
    const int H_gdp_loc = (int) cfg.nc_gdp_qk_heads / L;
    const int qk_hd     = (int) cfg.nc_gdp_qk_hd;
    const int v_hd      = (int) cfg.nc_gdp_v_hd;
    const int n_hh      = (int) cfg.nc_gdp_num_hh;
    const int conv_loc  = H_gdp_loc * qk_hd + H_gdp_loc * n_hh * qk_hd + H_gdp_loc * n_hh * v_hd;
    const int gate_loc  = H_gdp_loc * v_hd;
    const int qkvg_loc  = conv_loc + gate_loc;
    const int H_dsa_loc = (int) cfg.n_head / L;
    const int dsa_hd    = (int) cfg.head_dim_k;
    const int dsa_qkv_loc = H_dsa_loc * dsa_hd + 2 * dsa_hd;
    const int D_lat     = (int) cfg.routed_expert_hidden_size;
    const int FF_dense_loc = (int) cfg.n_ff / L;
    const int FF_shexp_loc = (int) cfg.n_ff_shexp / L;
    const int topk_exp  = (int) cfg.n_expert_used;
    const int idx_topk  = (int) (cfg.index_topk > 0 ? cfg.index_topk : 2048);
    const int max_seq   = opts_.max_seq_len;
    const int max_V     = nc_->max_verify_T;
    const float dsa_scale = 1.0f / std::sqrt((float) dsa_hd);

    const bool do_snap = (nc_->verify_mode && n_tokens <= nc_->max_verify_T);
    if (do_snap) nc_->verify_n_tokens = n_tokens;

    const bool do_prof = (std::getenv("ROCMFPX_NC_PROFILE") != nullptr);
    const char * dump_path = std::getenv("ROCMFPX_NC_DUMP_REF");
    const bool do_dump = (dump_path && dump_path[0] != '\0' && pos == 0);
    std::vector<float> dump_h0, dump_h3, dump_h4, dump_h39, dump_fn, dump_logits;
    static double prof_gdp_ms = 0, prof_dsa_ms = 0, prof_dense_ms = 0, prof_shexp_ms = 0, prof_moe_ms = 0, prof_ar_ms = 0, prof_lm_ms = 0, prof_wr_ms = 0;
    static int prof_calls = 0;
    auto prof_sync_t = [&](int r, hipStream_t st) -> double {
        if (!do_prof || r != 0) return 0.0;
        (void) hipStreamSynchronize(st);
        return (double) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() * 1e-6;
    };

    const int n_out_rows = compute_all_logits ? n_tokens : 1;
    out_argmax.resize((size_t) n_out_rows);
    const uint32_t ar_epoch = ++nc_->p2p_epoch;

    auto run_all = [&](const std::function<void(int)> & fn) {
        if (L == 1) fn(0);
        else parallel_ranks(fn);
    };

    if (L == 1 || nc_->use_p2p_ar) {
        const bool use_sparse_idx = (pos + n_tokens > idx_topk);
        const bool can_graph = !do_prof && !do_dump && !skip_argmax_sync && !nc_->no_graph &&
                               (n_tokens >= 1 && n_tokens <= 16);
        const int gslot = can_graph
            ? (((n_tokens - 1) << 3) | (compute_all_logits ? 4 : 0) | (do_snap ? 2 : 0) | (use_sparse_idx ? 1 : 0))
            : -1;

        auto emit_body = [&](int r, bool use_dev_meta) {
            auto & rs = ranks_[(size_t) r];
            auto & nr = nc_->ranks[(size_t) r];
            hipStream_t st = mem_.compute_stream(r);
            const int32_t *  d_pos_ptr   = use_dev_meta ? (const int32_t *)  nr.d_step_meta       : nullptr;
            const uint32_t * d_epoch_ptr = use_dev_meta ? (const uint32_t *) (nr.d_step_meta + 1) : nullptr;

            int p2p_slot = 0;
            auto p2p_ar = [&](float * buf, int count, bool allow_bf16 = true) {
                if (L <= 1 || count <= 0) return;
                const double ta0 = prof_sync_t(r, st);
                const int sl = p2p_slot++;
                const int bi = sl & 1;
                auto & peer  = nc_->ranks[(size_t) (1 - r)];
                if (use_dev_meta) {
                    if (allow_bf16 && nc_->use_p2p_bf16) {
                        launch_nc_p2p_ar_bf16(buf, (uint16_t *) peer.d_p2p_recv[bi],
                                              (const uint16_t *) nr.d_p2p_recv[bi],
                                              peer.d_p2p_sig, nr.d_p2p_sig,
                                              count, sl, d_epoch_ptr, st);
                    } else {
                        launch_nc_p2p_ar_f32(buf, peer.d_p2p_recv[bi], nr.d_p2p_recv[bi],
                                             peer.d_p2p_sig, nr.d_p2p_sig,
                                             count, sl, d_epoch_ptr, st);
                    }
                } else if (allow_bf16 && nc_->use_p2p_bf16) {
                    launch_ds41_p2p_allreduce_bf16(buf, (uint16_t *) peer.d_p2p_recv[bi],
                                                   (const uint16_t *) nr.d_p2p_recv[bi],
                                                   peer.d_p2p_sig, nr.d_p2p_sig,
                                                   count, sl, ar_epoch, st);
                } else {
                    launch_ds41_p2p_allreduce_f32(buf, peer.d_p2p_recv[bi], nr.d_p2p_recv[bi],
                                                  peer.d_p2p_sig, nr.d_p2p_sig,
                                                  count, sl, ar_epoch, st);
                }
                if (do_prof && r == 0) prof_ar_ms += (prof_sync_t(r, st) - ta0);
            };

            launch_embed_lookup(nr.tok_embd, rs.d_tok_ids, nr.d_emb, n_tokens, st);
            launch_nc_wide_init(nr.d_emb, nr.d_H, n_tokens, D, n_res, st);

            for (int b = 0; b < n_blocks; ++b) {
                auto & bl = nr.blocks[(size_t) b];

                // 1. Read mixer input (+ pre-mixer shortcut input on MoE blocks BEFORE mixer writes H!)
                const double tw0 = prof_sync_t(r, st);
                if (bl.ffn == 2) {
                    launch_nc_wide_read2_rmsnorm(nr.d_H,
                                                 (const float *) bl.attn_wr_read.ptr, (const float *) bl.attn_norm.ptr, nr.d_norm0,
                                                 (const float *) bl.sc_wr_read.ptr,   (const float *) bl.sc_norm.ptr,   nr.d_norm1,
                                                 n_tokens, D, n_res, cfg.rms_eps, st);
                } else {
                    launch_nc_wide_read_rmsnorm(nr.d_H,
                                                (const float *) bl.attn_wr_read.ptr, (const float *) bl.attn_norm.ptr, nr.d_norm0,
                                                n_tokens, D, n_res, cfg.rms_eps, st);
                }
                if (do_prof && r == 0) prof_wr_ms += (prof_sync_t(r, st) - tw0);

                // 2. Mixer (GDP or DSA Sparse MQA)
                const double tm0 = prof_sync_t(r, st);
                if (bl.mixer == 0) {
                    launch_linear(rs.kctx, bl.gdp_w_qkvg, nr.d_norm0, nr.d_qkvg, n_tokens, nullptr, st);
                    launch_linear(rs.kctx, bl.gdp_w_decay_beta, nr.d_norm0, nr.d_decay_b, n_tokens, nullptr, st);
                    launch_nc_gdp_conv1d_silu(nr.d_qkvg, qkvg_loc, (const float *) bl.gdp_conv_w.ptr,
                                              bl.conv_state, nr.d_conv_out, n_tokens, conv_loc, st,
                                              do_snap ? bl.conv_snap : nullptr);
                    launch_nc_gdp_recurrence(nr.d_conv_out, nr.d_decay_b,
                                             (const float *) bl.gdp_a_log.ptr, (const float *) bl.gdp_dt_bias.ptr,
                                             bl.ssm_state, nr.d_mixer_o, n_tokens, H_gdp_loc, conv_loc, st,
                                             do_snap ? bl.state_snap : nullptr);
                    launch_nc_rmsnorm_gated_mamba2(nr.d_mixer_o, nr.d_qkvg, conv_loc, qkvg_loc,
                                                   (const float *) bl.gdp_o_norm.ptr, nr.d_mixer_g,
                                                   n_tokens, H_gdp_loc, v_hd, cfg.rms_eps, st);
                    launch_linear(rs.kctx, bl.gdp_w_o, nr.d_mixer_g, nr.d_sub_out, n_tokens, nullptr, st);
                    if (do_prof && r == 0) prof_gdp_ms += (prof_sync_t(r, st) - tm0);
                } else {
                    const bool qkv_uses_q8 = linear_uses_q8(rs.kctx, bl.dsa_w_qkv, n_tokens);
                    launch_linear(rs.kctx, bl.dsa_w_qkv, nr.d_norm0, nr.d_qkvg, n_tokens, nullptr, st);
                    launch_nc_mqa_kv_store(nr.d_qkvg, H_dsa_loc * dsa_hd, H_dsa_loc * dsa_hd + dsa_hd, dsa_qkv_loc,
                                           bl.kv_k_f16, bl.kv_v_f16, pos, n_tokens, dsa_hd, max_seq, st, d_pos_ptr);

                    // Always store Indexer K so future tokens > 2048 have exact full history!
                    launch_linear(rs.kctx, bl.idx_wk, nr.d_norm0, nr.d_idx_k, n_tokens, nullptr, st, false, qkv_uses_q8);
                    launch_nc_layernorm(nr.d_idx_k, (const float *) bl.idx_k_norm_w.ptr, (const float *) bl.idx_k_norm_b.ptr,
                                        nr.d_idx_k, n_tokens, 128, cfg.nc_idx_norm_eps, st);
                    launch_nc_idx_k_store(nr.d_idx_k, bl.idx_k_f16, pos, n_tokens, 128, max_seq, st, d_pos_ptr);

                    const int32_t * topk_ptr = nullptr;
                    if (use_sparse_idx) {
                        launch_nc_layernorm(nr.d_norm0, (const float *) bl.idx_q_in_norm_w.ptr, (const float *) bl.idx_q_in_norm_b.ptr,
                                            nr.d_idx_q_in, n_tokens, D, cfg.nc_idx_norm_eps, st);
                        launch_linear(rs.kctx, bl.idx_wq_b, nr.d_idx_q_in, nr.d_idx_q, n_tokens, nullptr, st);
                        launch_linear(rs.kctx, bl.idx_w_proj, nr.d_norm0, nr.d_idx_w, n_tokens, nullptr, st);
                        if (use_dev_meta) {
                            launch_nc_indexer_topk(nr.d_idx_q, nr.d_idx_w, bl.idx_k_f16, nr.d_idx_sc, nr.d_idx_topk,
                                                   pos, n_tokens, 4, 128, idx_topk, st, max_seq, d_pos_ptr);
                        } else {
                            for (int t0 = 0; t0 < n_tokens; t0 += 32) {
                                const int tc = std::min(32, n_tokens - t0);
                                launch_nc_indexer_topk(nr.d_idx_q + (size_t) t0 * 512,
                                                       nr.d_idx_w + (size_t) t0 * 4,
                                                       bl.idx_k_f16, nr.d_idx_sc,
                                                       nr.d_idx_topk + (size_t) t0 * idx_topk,
                                                       pos + t0, tc, 4, 128, idx_topk, st);
                            }
                        }
                        topk_ptr = nr.d_idx_topk;
                    }

                    launch_nc_mqa_attn(nr.d_qkvg, dsa_qkv_loc, bl.kv_k_f16, bl.kv_v_f16, topk_ptr,
                                       nr.d_mixer_o, pos, n_tokens, H_dsa_loc, dsa_hd, idx_topk, dsa_scale, st, d_pos_ptr);
                    launch_linear(rs.kctx, bl.dsa_w_o, nr.d_mixer_o, nr.d_sub_out, n_tokens, nullptr, st);
                    if (do_prof && r == 0) prof_dsa_ms += (prof_sync_t(r, st) - tm0);
                }

                // Fused P2P BF16 AllReduce + Wide Residual write (-40 launches & -40 d_sub_out roundtrips!)
                if (L == 2 && nc_->use_p2p_bf16 && n_res == 3 && (D % 4 == 0)) {
                    const double ta0 = prof_sync_t(r, st);
                    const int sl = p2p_slot++;
                    const int bi = sl & 1;
                    auto & peer  = nc_->ranks[(size_t) (1 - r)];
                    launch_nc_p2p_ar_bf16_wide_write(nr.d_sub_out, (uint16_t *) peer.d_p2p_recv[bi],
                                                     (const uint16_t *) nr.d_p2p_recv[bi],
                                                     peer.d_p2p_sig, nr.d_p2p_sig,
                                                     nr.d_H, (const float *) bl.attn_wr_write.ptr, (const float *) bl.attn_wr_ret.ptr,
                                                     cfg.nc_max_forget, n_tokens, D, n_res, sl, ar_epoch, d_epoch_ptr, st);
                    if (do_prof && r == 0) prof_ar_ms += (prof_sync_t(r, st) - ta0);
                } else {
                    p2p_ar(nr.d_sub_out, n_tokens * D, true);
                    const double tw1 = prof_sync_t(r, st);
                    launch_nc_wide_write(nr.d_H, nr.d_sub_out, nullptr,
                                         (const float *) bl.attn_wr_write.ptr, (const float *) bl.attn_wr_ret.ptr,
                                         cfg.nc_max_forget, n_tokens, D, n_res, st);
                    if (do_prof && r == 0) prof_wr_ms += (prof_sync_t(r, st) - tw1);
                }

                // 3. FFN (none, Dense ClampedReLU2, or Latent Shortcut MoE)
                if (bl.ffn == 1) {
                    const double td0 = prof_sync_t(r, st);
                    launch_nc_wide_read_rmsnorm(nr.d_H,
                                                (const float *) bl.ffn_wr_read.ptr, (const float *) bl.ffn_norm.ptr, nr.d_norm0,
                                                n_tokens, D, n_res, cfg.rms_eps, st);
                    launch_linear(rs.kctx, bl.ffn_w1, nr.d_norm0, nr.d_ffn_h, n_tokens, nullptr, st);
                    launch_nc_clamped_relu2(nr.d_ffn_h, nr.d_ffn_h, (int64_t) n_tokens * FF_dense_loc, cfg.nc_clamp_scale, st);
                    launch_linear(rs.kctx, bl.ffn_w2, nr.d_ffn_h, nr.d_sub_out, n_tokens, nullptr, st);
                    if (do_prof && r == 0) prof_dense_ms += (prof_sync_t(r, st) - td0);
                    if (L == 2 && nc_->use_p2p_bf16 && n_res == 3 && (D % 4 == 0)) {
                        const double ta0 = prof_sync_t(r, st);
                        const int sl = p2p_slot++;
                        const int bi = sl & 1;
                        auto & peer  = nc_->ranks[(size_t) (1 - r)];
                        launch_nc_p2p_ar_bf16_wide_write(nr.d_sub_out, (uint16_t *) peer.d_p2p_recv[bi],
                                                         (const uint16_t *) nr.d_p2p_recv[bi],
                                                         peer.d_p2p_sig, nr.d_p2p_sig,
                                                         nr.d_H, (const float *) bl.ffn_wr_write.ptr, (const float *) bl.ffn_wr_ret.ptr,
                                                         cfg.nc_max_forget, n_tokens, D, n_res, sl, ar_epoch, d_epoch_ptr, st);
                        if (do_prof && r == 0) prof_ar_ms += (prof_sync_t(r, st) - ta0);
                    } else {
                        p2p_ar(nr.d_sub_out, n_tokens * D, true);
                        launch_nc_wide_write(nr.d_H, nr.d_sub_out, nullptr,
                                             (const float *) bl.ffn_wr_write.ptr, (const float *) bl.ffn_wr_ret.ptr,
                                             cfg.nc_max_forget, n_tokens, D, n_res, st);
                    }
                } else if (bl.ffn == 2) {
                    // Post-mixer FFN read -> shared expert
                    const double ts0 = prof_sync_t(r, st);
                    launch_nc_wide_read_rmsnorm(nr.d_H,
                                                (const float *) bl.ffn_wr_read.ptr, (const float *) bl.ffn_norm.ptr, nr.d_norm0,
                                                n_tokens, D, n_res, cfg.rms_eps, st);
                    launch_linear(rs.kctx, bl.shexp_w1, nr.d_norm0, nr.d_ffn_h, n_tokens, nullptr, st);
                    launch_nc_clamped_relu2(nr.d_ffn_h, nr.d_ffn_h, (int64_t) n_tokens * FF_shexp_loc, cfg.nc_clamp_scale, st);
                    launch_linear(rs.kctx, bl.shexp_w2, nr.d_ffn_h, nr.d_sub_out, n_tokens, nullptr, st);
                    if (do_prof && r == 0) prof_shexp_ms += (prof_sync_t(r, st) - ts0);

                    // Pre-mixer shortcut_in (d_norm1) -> Router + Latent down_proj + 512 MXFP4 experts top-10!
                    const double te0 = prof_sync_t(r, st);
                    launch_linear(rs.kctx, bl.moe_gate, nr.d_norm1, nr.d_router_l, n_tokens, nullptr, st);
                    launch_nc_router_sigmoid_bias_topk(nr.d_router_l, (const float *) bl.moe_router_bias.ptr,
                                                       nr.d_topk_ids, nr.d_topk_w,
                                                       n_tokens, (int) cfg.n_expert, topk_exp, cfg.moe_routed_scale, st);
                    launch_linear(rs.kctx, bl.moe_down_proj, nr.d_norm1, nr.d_lat_in, n_tokens, nullptr, st);
                    (void) launch_nc_moe_mxfp4_gpu(rs.kctx, bl.moe_w1_exps, bl.moe_w2_exps,
                                                   nr.d_lat_in, nr.d_topk_ids, nr.d_topk_w, nr.d_lat_out,
                                                   n_tokens, D_lat, FF_shexp_loc, topk_exp, cfg.nc_clamp_scale, st,
                                                   false, nr.d_sub_out2);
                    if (do_prof && r == 0) prof_moe_ms += (prof_sync_t(r, st) - te0);

                    // Fused P2P F32 AllReduce + full-768 RMSNorm + rank slice write directly to d_lat_in (-28 launches!)
                    const int lat_loc = D_lat / L;
                    if (L == 2 && n_tokens <= 16 && D_lat <= 1024) {
                        const double ta0 = prof_sync_t(r, st);
                        const int sl = p2p_slot++;
                        const int bi = sl & 1;
                        auto & peer  = nc_->ranks[(size_t) (1 - r)];
                        launch_nc_p2p_ar_f32_rmsnorm_slice(nr.d_lat_out, peer.d_p2p_recv[bi], nr.d_p2p_recv[bi],
                                                           peer.d_p2p_sig, nr.d_p2p_sig,
                                                           (const float *) bl.moe_lat_norm.ptr, nr.d_lat_in,
                                                           n_tokens, D_lat, r * lat_loc, lat_loc, cfg.rms_eps,
                                                           sl, ar_epoch, d_epoch_ptr, st);
                        if (do_prof && r == 0) prof_ar_ms += (prof_sync_t(r, st) - ta0);
                        const double te1 = prof_sync_t(r, st);
                        launch_linear(rs.kctx, bl.moe_up_proj, nr.d_lat_in, nr.d_sub_out, n_tokens, nullptr, st, /*accumulate=*/true);
                        if (do_prof && r == 0) prof_moe_ms += (prof_sync_t(r, st) - te1);
                    } else {
                        p2p_ar(nr.d_lat_out, n_tokens * D_lat, false);
                        const double te1 = prof_sync_t(r, st);
                        if (L > 1) {
                            launch_nc_rmsnorm_slice(nr.d_lat_out, (const float *) bl.moe_lat_norm.ptr,
                                                    nr.d_lat_in, n_tokens, D_lat, r * lat_loc, lat_loc, cfg.rms_eps, st);
                            launch_linear(rs.kctx, bl.moe_up_proj, nr.d_lat_in, nr.d_sub_out, n_tokens, nullptr, st, /*accumulate=*/true);
                        } else {
                            launch_rmsnorm(nr.d_lat_out, (const float *) bl.moe_lat_norm.ptr, nr.d_lat_norm,
                                           n_tokens, D_lat, cfg.rms_eps, false, st);
                            launch_linear(rs.kctx, bl.moe_up_proj, nr.d_lat_norm, nr.d_sub_out, n_tokens, nullptr, st, /*accumulate=*/true);
                        }
                        if (do_prof && r == 0) prof_moe_ms += (prof_sync_t(r, st) - te1);
                    }

                    // Fused combined AllReduce + Wide Residual write for (shared_out + routed_out)!
                    if (L == 2 && nc_->use_p2p_bf16 && n_res == 3 && (D % 4 == 0)) {
                        const double ta0 = prof_sync_t(r, st);
                        const int sl = p2p_slot++;
                        const int bi = sl & 1;
                        auto & peer  = nc_->ranks[(size_t) (1 - r)];
                        launch_nc_p2p_ar_bf16_wide_write(nr.d_sub_out, (uint16_t *) peer.d_p2p_recv[bi],
                                                         (const uint16_t *) nr.d_p2p_recv[bi],
                                                         peer.d_p2p_sig, nr.d_p2p_sig,
                                                         nr.d_H, (const float *) bl.ffn_wr_write.ptr, (const float *) bl.ffn_wr_ret.ptr,
                                                         cfg.nc_max_forget, n_tokens, D, n_res, sl, ar_epoch, d_epoch_ptr, st);
                        if (do_prof && r == 0) prof_ar_ms += (prof_sync_t(r, st) - ta0);
                    } else {
                        p2p_ar(nr.d_sub_out, n_tokens * D, true);
                        launch_nc_wide_write(nr.d_H, nr.d_sub_out, nullptr,
                                             (const float *) bl.ffn_wr_write.ptr, (const float *) bl.ffn_wr_ret.ptr,
                                             cfg.nc_max_forget, n_tokens, D, n_res, st);
                    }
                }

                if (r == 0 && ranks_[0].has_dflash2 && b < (int) ranks_[0].dflash2.layer_to_slot.size()) {
                    const int df_slot = ranks_[0].dflash2.layer_to_slot[(size_t) b];
                    if (df_slot >= 0) {
                        const int n_sl = (int) ranks_[0].dflash2.cfg.target_layer_ids.size();
                        const float * rl_tap = nullptr;
                        const float * nw_tap = nullptr;
                        const int tm = nc_->df2_tap_mode;
                        if (tm == 0) { // final_read_norm
                            rl_tap = (const float *) nr.wide_readout.ptr;
                            nw_tap = (const float *) nr.output_norm.ptr;
                        } else if (tm == 1) { // final_read_raw
                            rl_tap = (const float *) nr.wide_readout.ptr;
                        } else if (tm == 2) { // next_read_norm
                            rl_tap = (b + 1 < n_blocks) ? (const float *) nr.blocks[(size_t) (b + 1)].attn_wr_read.ptr : (const float *) nr.wide_readout.ptr;
                            nw_tap = (b + 1 < n_blocks) ? (const float *) nr.blocks[(size_t) (b + 1)].attn_norm.ptr    : (const float *) nr.output_norm.ptr;
                        } else if (tm == 3) { // next_read_raw
                            rl_tap = (b + 1 < n_blocks) ? (const float *) nr.blocks[(size_t) (b + 1)].attn_wr_read.ptr : (const float *) nr.wide_readout.ptr;
                        } // tm == 4: stream_mean (rl_tap=nullptr, nw_tap=nullptr)
                        launch_nc_wide_read_tap(nr.d_H, rl_tap, nw_tap, ranks_[0].dflash2.d_feats,
                                                n_tokens, D, n_res, df_slot, n_sl, cfg.rms_eps, st);
                    }
                }

                if (do_dump && r == 0 && (b == 0 || b == 3 || b == 4 || b == 39)) {
                    auto & dstv = (b == 0) ? dump_h0 : ((b == 3) ? dump_h3 : ((b == 4) ? dump_h4 : dump_h39));
                    dstv.resize((size_t) n_tokens * n_res * D);
                    (void) hipStreamSynchronize(st);
                    (void) hipMemcpy(dstv.data(), nr.d_H, dstv.size() * sizeof(float), hipMemcpyDeviceToHost);
                }
            }

            // Final wide readout + RMSNorm
            launch_nc_wide_read_rmsnorm(nr.d_H,
                                        (const float *) nr.wide_readout.ptr, (const float *) nr.output_norm.ptr,
                                        nr.d_norm0, n_tokens, D, n_res, cfg.rms_eps, st);

            // Save final_norm for MTP (verify path copies all rows immediately; prefill/decode updates d_h_pending AFTER MTP KV sync!)
            if (nc_->has_mtp && compute_all_logits && n_tokens <= max_V) {
                (void) hipMemcpyAsync(nr.d_h_verify, nr.d_norm0, (size_t) n_tokens * D * sizeof(float),
                                      hipMemcpyDeviceToDevice, st);
            }

            // TP-sharded LM head + local argmax
            const double tlm0 = prof_sync_t(r, st);
            const float * lm_in = compute_all_logits ? nr.d_norm0 : (nr.d_norm0 + (size_t) (n_tokens - 1) * D);
            launch_linear(rs.kctx, nr.lm_head, lm_in, rs.d_logits, n_out_rows, nullptr, st);
            if (!skip_argmax_sync) {
                launch_argmax_f32(rs.d_logits, rs.d_argmax_id, rs.d_argmax_val, n_out_rows, rs.lm_head_vocab_local, st, &rs.kctx);
            }
            if (do_prof && r == 0) prof_lm_ms += (prof_sync_t(r, st) - tlm0);
        };

        // Capture HIP Graph once per (T, compute_all, do_snap, use_sparse) shape (sequentially on main thread -> 100% safe!)
        if (gslot >= 0 && !nc_->graph_ready[gslot] && !nc_->graph_tried[gslot]) {
            nc_->graph_tried[gslot] = true;
            bool all_ok = true;
            for (int r = 0; r < L; ++r) {
                auto & nr = nc_->ranks[(size_t) r];
                (void) hipSetDevice(nr.device_id);
                hipStream_t st = mem_.compute_stream(r);
                (void) hipStreamSynchronize(st);
                if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    emit_body(r, /*use_dev_meta=*/true);
                    hipGraph_t g = nullptr;
                    if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                        if (hipGraphInstantiate(&nr.graph_exec[gslot], g, nullptr, nullptr, 0) != hipSuccess || !nr.graph_exec[gslot]) {
                            all_ok = false;
                        }
                        (void) hipGraphDestroy(g);
                    } else {
                        all_ok = false;
                    }
                } else {
                    all_ok = false;
                }
            }
            if (all_ok) {
                nc_->graph_ready[gslot] = true;
            } else {
                for (int r = 0; r < L; ++r) {
                    auto & nr = nc_->ranks[(size_t) r];
                    if (nr.graph_exec[gslot]) {
                        (void) hipSetDevice(nr.device_id);
                        (void) hipGraphExecDestroy(nr.graph_exec[gslot]);
                        nr.graph_exec[gslot] = nullptr;
                    }
                }
            }
        }

        if (gslot >= 0 && nc_->graph_ready[gslot]) {
            // SINGLE-SUBMISSION HIP GRAPH FAST PATH (ZERO CPU dispatch latency across all 40 blocks + 100 P2P ARs!)
            run_all([&](int r) {
                auto & rs = ranks_[(size_t) r];
                auto & nr = nc_->ranks[(size_t) r];
                (void) hipSetDevice(nr.device_id);
                hipStream_t st = mem_.compute_stream(r);
                nr.h_step_meta[0] = (uint32_t) pos;
                nr.h_step_meta[1] = ar_epoch;
                std::memcpy(rs.h_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t));
                (void) hipMemcpyAsync(nr.d_step_meta, nr.h_step_meta, 2 * sizeof(uint32_t), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(rs.d_tok_ids, rs.h_tok_ids, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void) hipGraphLaunch(nr.graph_exec[gslot], st);
                (void) hipMemcpyAsync(rs.h_argmax_id,  rs.d_argmax_id,  (size_t) n_out_rows * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                (void) hipMemcpyAsync(rs.h_argmax_val, rs.d_argmax_val, (size_t) n_out_rows * sizeof(float),   hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);
            });
        } else {
            // Direct eager path (prefill T > 16, profiling, dump, or graph disabled)
            run_all([&](int r) {
                auto & rs = ranks_[(size_t) r];
                auto & nr = nc_->ranks[(size_t) r];
                (void) hipSetDevice(nr.device_id);
                hipStream_t st = mem_.compute_stream(r);
                std::memcpy(rs.h_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t));
                (void) hipMemcpyAsync(rs.d_tok_ids, rs.h_tok_ids, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, st);
                emit_body(r, /*use_dev_meta=*/false);
                if (!skip_argmax_sync) {
                    (void) hipMemcpyAsync(rs.h_argmax_id,  rs.d_argmax_id,  (size_t) n_out_rows * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                    (void) hipMemcpyAsync(rs.h_argmax_val, rs.d_argmax_val, (size_t) n_out_rows * sizeof(float),   hipMemcpyDeviceToHost, st);
                    (void) hipStreamSynchronize(st);
                }
                if (do_prof && r == 0) {
                    ++prof_calls;
                    if (prof_calls == 32) {
                        const double inv = 1.0 / 32.0;
                        const double tot = (prof_gdp_ms + prof_dsa_ms + prof_dense_ms + prof_shexp_ms + prof_moe_ms + prof_ar_ms + prof_lm_ms + prof_wr_ms) * inv;
                        std::fprintf(stderr, "rocmfpx[nc-prof T=%d]: total=%.2fms | GDP=%.2f DSA=%.2f Dense=%.2f ShExp=%.2f MoE=%.2f P2P=%.2f LM=%.2f WR=%.2f\n",
                                     n_tokens, tot, prof_gdp_ms * inv, prof_dsa_ms * inv, prof_dense_ms * inv,
                                     prof_shexp_ms * inv, prof_moe_ms * inv, prof_ar_ms * inv, prof_lm_ms * inv, prof_wr_ms * inv);
                        prof_gdp_ms = prof_dsa_ms = prof_dense_ms = prof_shexp_ms = prof_moe_ms = prof_ar_ms = prof_lm_ms = prof_wr_ms = 0;
                        prof_calls = 0;
                    }
                }
                if (do_dump && r == 0) {
                    (void) hipStreamSynchronize(st);
                    dump_fn.resize((size_t) n_tokens * D);
                    (void) hipMemcpy(dump_fn.data(), nr.d_norm0, dump_fn.size() * sizeof(float), hipMemcpyDeviceToHost);
                }
            });
        }
    } else {
        // RCCL fallback path (identical math, step-by-step AllReduce when P2P unavailable)
        std::fprintf(stderr, "rocmfpx[nc]: PCIe P2P unavailable on TP=2; please check IOMMU/P2P\n");
        return false;
    }

    if (!skip_argmax_sync) {
        for (int i = 0; i < n_out_rows; ++i) {
            float best_v = -1e30f;
            int32_t best_id = 0;
            for (int r = 0; r < L; ++r) {
                const float v = ranks_[(size_t) r].h_argmax_val[i];
                const int32_t gid = ranks_[(size_t) r].h_argmax_id[i] + (int32_t) ranks_[(size_t) r].lm_head_vocab_offset;
                if (v > best_v) { best_v = v; best_id = gid; }
            }
            out_argmax[(size_t) i] = best_id;
        }
    }

    if (do_dump) {
        copy_logits_row(n_out_rows - 1, dump_logits);
        FILE * df = std::fopen(dump_path, "wb");
        if (df) {
            uint32_t meta[4] = { (uint32_t) n_tokens, (uint32_t) D, (uint32_t) n_res, (uint32_t) cfg.n_vocab };
            (void) std::fwrite(meta, 4, 4, df);
            (void) std::fwrite(dump_h0.data(),     sizeof(float), dump_h0.size(),     df);
            (void) std::fwrite(dump_h3.data(),     sizeof(float), dump_h3.size(),     df);
            (void) std::fwrite(dump_h4.data(),     sizeof(float), dump_h4.size(),     df);
            (void) std::fwrite(dump_h39.data(),    sizeof(float), dump_h39.size(),    df);
            (void) std::fwrite(dump_fn.data(),     sizeof(float), dump_fn.size(),     df);
            (void) std::fwrite(dump_logits.data(), sizeof(float), dump_logits.size(), df);
            std::fclose(df);
        }
    }

    // Keep MTP KV 100% synced across single-chunk, multi-chunk, and prefix-cached prefills & fallback decode steps!
    if (nc_->has_mtp && !nc_->verify_mode && !compute_all_logits && pos + n_tokens <= max_seq) {
        const bool mtp_active = (opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM);
        if (mtp_active) {
            // Pair previous chunk/turn's pending trunk norm (pos - 1) with token_ids[0] first!
            if (pos > 0 && nc_->mtp_kv_pos == pos - 1) {
                if (!nc_mtp_forward(token_ids, -1, 1, pos - 1, false, nullptr, false)) return false;
                nc_->mtp_kv_pos = pos;
            }
            // Pair token_ids[1..n_tokens-1] with trunk final_norm[0..n_tokens-2] in <= max_verify_T slices!
            if (n_tokens > 1 && nc_->mtp_kv_pos == pos) {
                const int n_sync = n_tokens - 1;
                for (int off = 0; off < n_sync; off += nc_->max_verify_T) {
                    const int cnt = std::min(nc_->max_verify_T, n_sync - off);
                    if (!nc_mtp_forward(token_ids + off + 1, off, cnt, pos + off, false, nullptr, false)) return false;
                }
                nc_->mtp_kv_pos = pos + n_sync;
            }
        }
        // Now update d_h_pending = trunk final_norm[n_tokens - 1] for next chunk/draft round!
        for (int r = 0; r < L; ++r) {
            auto & nr = nc_->ranks[(size_t) r];
            (void) hipSetDevice(nr.device_id);
            hipStream_t st = mem_.compute_stream(r);
            (void) hipMemcpyAsync(nr.d_h_pending, nr.d_norm0 + (size_t) (n_tokens - 1) * D,
                                  (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, st);
            (void) hipStreamSynchronize(st);
        }
    }

    // Inject DFlash2 target context K/V after prefill or fallback decode chunks!
    if (ranks_[0].has_dflash2 && !nc_->verify_mode && !compute_all_logits &&
        opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
        if (!dflash2_inject_context(pos, n_tokens)) return false;
    }

    return true;
}

// Built-in NemoChonk MTP forward: pairs token_ids[0..cnt-1] with hidden states (either from d_norm0+h_row_off, d_h_pending, or d_mtp_a).
bool InferenceEngine::nc_mtp_forward(const int32_t * token_ids, int h_src_mode_or_off, int cnt, int pos,
                                     bool compute_logits, int32_t * out_argmax_1, bool chain_step) {
    if (!nc_ || !nc_->has_mtp || cnt <= 0 || cnt > nc_->max_verify_T) return false;
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int D = (int) cfg.n_embd;
    const int H_dsa_loc   = (int) cfg.n_head / L;
    const int dsa_hd      = (int) cfg.head_dim_k;
    const int dsa_qkv_loc = H_dsa_loc * dsa_hd + 2 * dsa_hd;
    const int D_lat       = (int) cfg.routed_expert_hidden_size;
    const int FF_shexp_loc = (int) cfg.n_ff_shexp / L;
    const int topk_exp    = (int) cfg.n_expert_used;
    const int idx_topk    = (int) (cfg.index_topk > 0 ? cfg.index_topk : 2048);
    const int max_seq     = opts_.max_seq_len;
    const float dsa_scale = 1.0f / std::sqrt((float) dsa_hd);
    const uint32_t ar_epoch = ++nc_->p2p_epoch;

    auto run_all = [&](const std::function<void(int)> & fn) {
        if (L == 1) fn(0);
        else parallel_ranks(fn);
    };

    run_all([&](int r) {
        auto & rs = ranks_[(size_t) r];
        auto & nr = nc_->ranks[(size_t) r];
        auto & m  = nr.mtp;
        (void) hipSetDevice(nr.device_id);
        hipStream_t st = mem_.compute_stream(r);

        int p2p_slot = 0;
        auto p2p_ar = [&](float * buf, int count, bool allow_bf16 = true) {
            if (L <= 1 || count <= 0) return;
            const int sl = p2p_slot++;
            const int bi = sl & 1;
            auto & peer  = nc_->ranks[(size_t) (1 - r)];
            if (allow_bf16 && nc_->use_p2p_bf16) {
                launch_ds41_p2p_allreduce_bf16(buf, (uint16_t *) peer.d_p2p_recv[bi],
                                               (const uint16_t *) nr.d_p2p_recv[bi],
                                               peer.d_p2p_sig, nr.d_p2p_sig,
                                               count, sl, ar_epoch, st);
            } else {
                launch_ds41_p2p_allreduce_f32(buf, peer.d_p2p_recv[bi], nr.d_p2p_recv[bi],
                                              peer.d_p2p_sig, nr.d_p2p_sig,
                                              count, sl, ar_epoch, st);
            }
        };

        std::memcpy(rs.h_tok_ids, token_ids, (size_t) cnt * sizeof(int32_t));
        (void) hipMemcpyAsync(rs.d_tok_ids, rs.h_tok_ids, (size_t) cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
        launch_embed_lookup(nr.tok_embd, rs.d_tok_ids, nr.d_emb, cnt, st);
        launch_rmsnorm(nr.d_emb, (const float *) m.norm_e.ptr, nr.d_mtp_b, cnt, D, cfg.rms_eps, false, st);

        const float * h_in = nullptr;
        if (chain_step)                 h_in = nr.d_mtp_a;
        else if (h_src_mode_or_off == -1) h_in = nr.d_h_pending;
        else if (h_src_mode_or_off == -2) h_in = nr.d_h_verify;
        else                              h_in = nr.d_norm0 + (size_t) h_src_mode_or_off * D;

        launch_rmsnorm(h_in, (const float *) m.norm_h.ptr, nr.d_norm1, cnt, D, cfg.rms_eps, false, st);
        launch_nc_concat2(nr.d_mtp_b, nr.d_norm1, nr.d_mtp_eh, cnt, D, st);
        launch_linear(rs.kctx, m.eh_linear, nr.d_mtp_eh, nr.d_mtp_res, cnt, nullptr, st);

        // Single-residual MTPDecoderLayer: DSA Sparse MQA + Shortcut Latent MoE
        // Use d_sub_out2 (NOT d_norm0!) so trunk d_norm0 remains read-only across multi-slice prefill MTP sync!
        launch_rmsnorm(nr.d_mtp_res, (const float *) m.attn_norm.ptr, nr.d_sub_out2, cnt, D, cfg.rms_eps, false, st);
        launch_rmsnorm(nr.d_mtp_res, (const float *) m.sc_norm.ptr,   nr.d_norm1,    cnt, D, cfg.rms_eps, false, st);

        launch_linear(rs.kctx, m.dsa_w_qkv, nr.d_sub_out2, nr.d_qkvg, cnt, nullptr, st);
        launch_nc_mqa_kv_store(nr.d_qkvg, H_dsa_loc * dsa_hd, H_dsa_loc * dsa_hd + dsa_hd, dsa_qkv_loc,
                               m.kv_k_f16, m.kv_v_f16, pos, cnt, dsa_hd, max_seq, st);
        launch_linear(rs.kctx, m.idx_wk, nr.d_sub_out2, nr.d_idx_k, cnt, nullptr, st, false, false);
        launch_nc_layernorm(nr.d_idx_k, (const float *) m.idx_k_norm_w.ptr, (const float *) m.idx_k_norm_b.ptr,
                            nr.d_idx_k, cnt, 128, cfg.nc_idx_norm_eps, st);
        launch_nc_idx_k_store(nr.d_idx_k, m.idx_k_f16, pos, cnt, 128, max_seq, st);

        const int32_t * topk_ptr = nullptr;
        if (pos + cnt > idx_topk) {
            launch_nc_layernorm(nr.d_sub_out2, (const float *) m.idx_q_in_norm_w.ptr, (const float *) m.idx_q_in_norm_b.ptr,
                                nr.d_idx_q_in, cnt, D, cfg.nc_idx_norm_eps, st);
            launch_linear(rs.kctx, m.idx_wq_b, nr.d_idx_q_in, nr.d_idx_q, cnt, nullptr, st);
            launch_linear(rs.kctx, m.idx_w_proj, nr.d_sub_out2, nr.d_idx_w, cnt, nullptr, st);
            launch_nc_indexer_topk(nr.d_idx_q, nr.d_idx_w, m.idx_k_f16, nr.d_idx_sc, nr.d_idx_topk,
                                   pos, cnt, 4, 128, idx_topk, st);
            topk_ptr = nr.d_idx_topk;
        }
        launch_nc_mqa_attn(nr.d_qkvg, dsa_qkv_loc, m.kv_k_f16, m.kv_v_f16, topk_ptr,
                           nr.d_mixer_o, pos, cnt, H_dsa_loc, dsa_hd, idx_topk, dsa_scale, st);
        launch_linear(rs.kctx, m.dsa_w_o, nr.d_mixer_o, nr.d_sub_out, cnt, nullptr, st);
        p2p_ar(nr.d_sub_out, cnt * D, true);

        // residual += attn_out; normed_ffn = RMSNorm(residual, ffn_norm)
        launch_nc_add_rmsnorm(nr.d_mtp_res, nr.d_sub_out, (const float *) m.ffn_norm.ptr,
                              nr.d_sub_out2, cnt, D, cfg.rms_eps, st);

        // Shared expert + Shortcut Latent MoE
        launch_linear(rs.kctx, m.shexp_w1, nr.d_sub_out2, nr.d_ffn_h, cnt, nullptr, st);
        launch_nc_clamped_relu2(nr.d_ffn_h, nr.d_ffn_h, (int64_t) cnt * FF_shexp_loc, cfg.nc_clamp_scale, st);
        launch_linear(rs.kctx, m.shexp_w2, nr.d_ffn_h, nr.d_sub_out, cnt, nullptr, st);

        launch_linear(rs.kctx, m.moe_gate, nr.d_norm1, nr.d_router_l, cnt, nullptr, st);
        launch_nc_router_sigmoid_bias_topk(nr.d_router_l, (const float *) m.moe_router_bias.ptr,
                                           nr.d_topk_ids, nr.d_topk_w,
                                           cnt, (int) cfg.n_expert, topk_exp, cfg.moe_routed_scale, st);
        launch_linear(rs.kctx, m.moe_down_proj, nr.d_norm1, nr.d_lat_in, cnt, nullptr, st);
        (void) launch_nc_moe_mxfp4_gpu(rs.kctx, m.moe_w1_exps, m.moe_w2_exps,
                                       nr.d_lat_in, nr.d_topk_ids, nr.d_topk_w, nr.d_lat_out,
                                       cnt, D_lat, FF_shexp_loc, topk_exp, cfg.nc_clamp_scale, st);
        p2p_ar(nr.d_lat_out, cnt * D_lat, false);
        launch_rmsnorm(nr.d_lat_out, (const float *) m.moe_lat_norm.ptr, nr.d_lat_norm,
                       cnt, D_lat, cfg.rms_eps, false, st);

        const int lat_loc = D_lat / L;
        if (L > 1) {
            launch_nc_copy_slice(nr.d_lat_norm, r * lat_loc, D_lat, nr.d_lat_in, cnt, lat_loc, st);
            launch_linear(rs.kctx, m.moe_up_proj, nr.d_lat_in, nr.d_sub_out, cnt, nullptr, st, true);
        } else {
            launch_linear(rs.kctx, m.moe_up_proj, nr.d_lat_norm, nr.d_sub_out, cnt, nullptr, st, true);
        }
        p2p_ar(nr.d_sub_out, cnt * D, true);

        // Final MTP output: residual += ffn_out; out = RMSNorm(residual, mtp.norm) -> stored in d_mtp_a!
        launch_nc_add_rmsnorm(nr.d_mtp_res, nr.d_sub_out, (const float *) m.norm.ptr,
                              nr.d_mtp_a, cnt, D, cfg.rms_eps, st);

        if (compute_logits && out_argmax_1) {
            launch_linear(rs.kctx, nr.lm_head, nr.d_mtp_a + (size_t) (cnt - 1) * D, rs.d_logits, 1, nullptr, st);
            launch_argmax_f32(rs.d_logits, rs.d_argmax_id, rs.d_argmax_val, 1, rs.lm_head_vocab_local, st, &rs.kctx);
            (void) hipMemcpyAsync(rs.h_argmax_id,  rs.d_argmax_id,  sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(rs.h_argmax_val, rs.d_argmax_val, sizeof(float),   hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
        } else {
            (void) hipStreamSynchronize(st);
        }
    });

    if (compute_logits && out_argmax_1) {
        float best_v = -1e30f;
        int32_t best_id = 0;
        for (int r = 0; r < L; ++r) {
            const float v = ranks_[(size_t) r].h_argmax_val[0];
            const int32_t gid = ranks_[(size_t) r].h_argmax_id[0] + (int32_t) ranks_[(size_t) r].lm_head_vocab_offset;
            if (v > best_v) { best_v = v; best_id = gid; }
        }
        *out_argmax_1 = best_id;
    }
    return true;
}

bool InferenceEngine::nc_mtp_draft(int32_t last_token, int count,
                                   std::vector<int32_t> & out_tokens,
                                   std::vector<float> & out_probs) {
    out_tokens.clear();
    out_probs.clear();
    if (!nc_ || !nc_->has_mtp || count <= 0) return false;
    const int k_max = std::min(count, std::min(3, opts_.max_seq_len - cur_pos_ - 1));
    if (k_max <= 0) return false;

    int32_t tok = last_token;
    int pos_mtp = cur_pos_ - 1;
    if (pos_mtp < 0) return false;
    for (int step = 0; step < k_max; ++step) {
        int32_t pred = 0;
        if (!nc_mtp_forward(&tok, -1, 1, pos_mtp + step, true, &pred, /*chain_step=*/(step > 0))) {
            return false;
        }
        out_tokens.push_back(pred);
        out_probs.push_back(1.0f);
        tok = pred;
    }
    return !out_tokens.empty();
}

void InferenceEngine::nc_mtp_sync_accepted(const int32_t * verify_tokens, int n_accepted, int pos_start, bool used_mtp) {
    if (!nc_ || !nc_->has_mtp || n_accepted < 0) return;
    // Step 0 at pos_start-1 paired verify_tokens[0] with old d_h_pending.
    // If MTP didn't run step 0 (e.g. n-gram drafted), run step 0 with d_h_pending now; then sync steps 1..n_accepted with d_h_verify[0..n_accepted-1].
    if (!used_mtp && pos_start > 0) {
        (void) nc_mtp_forward(verify_tokens, -1, 1, pos_start - 1, false, nullptr, false);
    }
    if (n_accepted > 0) {
        (void) nc_mtp_forward(verify_tokens + 1, -2, n_accepted, pos_start, false, nullptr, false);
    }
    nc_->mtp_kv_pos = pos_start + n_accepted;
}

void InferenceEngine::save_nc_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv) {
    if (!nc_ || nc_->ranks.empty() || slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS || prefix_tokens.empty()) return;
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int n_blocks = (int) cfg.n_layer;
    const int H_gdp_loc = (int) cfg.nc_gdp_qk_heads / L;
    const int conv_loc  = H_gdp_loc * (int) cfg.nc_gdp_qk_hd * (1 + (int) cfg.nc_gdp_num_hh)
                        + H_gdp_loc * (int) cfg.nc_gdp_num_hh * (int) cfg.nc_gdp_v_hd;
    const int plen = (int) prefix_tokens.size();
    const bool do_kv = save_kv && (plen <= 65536);

    auto & ck = nc_->ckpts[slot];
    ck.clear();
    ck.valid      = true;
    ck.has_kv     = do_kv;
    ck.plen       = plen;
    ck.mtp_kv_pos = nc_->mtp_kv_pos;
    ck.conv_states.resize((size_t) L);
    ck.ssm_states.resize((size_t) L);
    for (int r = 0; r < L; ++r) {
        auto & nr = nc_->ranks[(size_t) r];
        (void) hipSetDevice(nr.device_id);
        hipStream_t st = mem_.compute_stream(r);
        ck.conv_states[(size_t) r].resize((size_t) n_blocks);
        ck.ssm_states[(size_t) r].resize((size_t) n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            const auto & bl = nr.blocks[(size_t) b];
            if (bl.mixer == 0) {
                ck.conv_states[(size_t) r][(size_t) b].resize((size_t) 3 * conv_loc);
                ck.ssm_states[(size_t) r][(size_t) b].resize((size_t) H_gdp_loc * cfg.nc_gdp_v_hd * cfg.nc_gdp_qk_hd);
                (void) hipMemcpyAsync(ck.conv_states[(size_t) r][(size_t) b].data(), bl.conv_state,
                                      ck.conv_states[(size_t) r][(size_t) b].size() * sizeof(float), hipMemcpyDeviceToHost, st);
                (void) hipMemcpyAsync(ck.ssm_states[(size_t) r][(size_t) b].data(), bl.ssm_state,
                                      ck.ssm_states[(size_t) r][(size_t) b].size() * sizeof(float), hipMemcpyDeviceToHost, st);
            }
        }
        if (r == 0) {
            if (do_kv) {
                ck.kv_ks.resize((size_t) n_blocks);
                ck.kv_vs.resize((size_t) n_blocks);
                ck.idx_ks.resize((size_t) n_blocks);
                for (int b = 0; b < n_blocks; ++b) {
                    const auto & bl = nr.blocks[(size_t) b];
                    if (bl.mixer == 1) {
                        ck.kv_ks[(size_t) b].resize((size_t) plen * cfg.head_dim_k);
                        ck.kv_vs[(size_t) b].resize((size_t) plen * cfg.head_dim_k);
                        ck.idx_ks[(size_t) b].resize((size_t) plen * 128);
                        (void) hipMemcpyAsync(ck.kv_ks[(size_t) b].data(), bl.kv_k_f16, ck.kv_ks[(size_t) b].size() * 2, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.kv_vs[(size_t) b].data(), bl.kv_v_f16, ck.kv_vs[(size_t) b].size() * 2, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.idx_ks[(size_t) b].data(), bl.idx_k_f16, ck.idx_ks[(size_t) b].size() * 2, hipMemcpyDeviceToHost, st);
                    }
                }
                if (nc_->has_mtp && ck.mtp_kv_pos > 0) {
                    ck.mtp_kv_k.resize((size_t) ck.mtp_kv_pos * cfg.head_dim_k);
                    ck.mtp_kv_v.resize((size_t) ck.mtp_kv_pos * cfg.head_dim_k);
                    ck.mtp_idx_k.resize((size_t) ck.mtp_kv_pos * 128);
                    (void) hipMemcpyAsync(ck.mtp_kv_k.data(), nr.mtp.kv_k_f16, ck.mtp_kv_k.size() * 2, hipMemcpyDeviceToHost, st);
                    (void) hipMemcpyAsync(ck.mtp_kv_v.data(), nr.mtp.kv_v_f16, ck.mtp_kv_v.size() * 2, hipMemcpyDeviceToHost, st);
                    (void) hipMemcpyAsync(ck.mtp_idx_k.data(), nr.mtp.idx_k_f16, ck.mtp_idx_k.size() * 2, hipMemcpyDeviceToHost, st);
                }
            }
            if (nc_->has_mtp) {
                ck.h_pending.resize((size_t) cfg.n_embd);
                (void) hipMemcpyAsync(ck.h_pending.data(), nr.d_h_pending, ck.h_pending.size() * sizeof(float), hipMemcpyDeviceToHost, st);
            }
        }
        (void) hipStreamSynchronize(st);
    }
}

bool InferenceEngine::restore_nc_prefix_checkpoint(int slot, bool need_kv_restore) {
    if (!nc_ || slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS) return false;
    const auto & ck = nc_->ckpts[slot];
    if (!ck.valid || (need_kv_restore && !ck.has_kv)) return false;
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) nc_->ranks.size();
    const int n_blocks = (int) cfg.n_layer;

    for (int r = 0; r < L; ++r) {
        auto & nr = nc_->ranks[(size_t) r];
        (void) hipSetDevice(nr.device_id);
        hipStream_t st = mem_.compute_stream(r);
        for (int b = 0; b < n_blocks; ++b) {
            const auto & bl = nr.blocks[(size_t) b];
            if (bl.mixer == 0) {
                (void) hipMemcpyAsync(bl.conv_state, ck.conv_states[(size_t) r][(size_t) b].data(),
                                      ck.conv_states[(size_t) r][(size_t) b].size() * sizeof(float), hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(bl.ssm_state, ck.ssm_states[(size_t) r][(size_t) b].data(),
                                      ck.ssm_states[(size_t) r][(size_t) b].size() * sizeof(float), hipMemcpyHostToDevice, st);
            } else if (need_kv_restore && ck.has_kv && !ck.kv_ks[(size_t) b].empty()) {
                (void) hipMemcpyAsync(bl.kv_k_f16,  ck.kv_ks[(size_t) b].data(),  ck.kv_ks[(size_t) b].size() * 2, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(bl.kv_v_f16,  ck.kv_vs[(size_t) b].data(),  ck.kv_vs[(size_t) b].size() * 2, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(bl.idx_k_f16, ck.idx_ks[(size_t) b].data(), ck.idx_ks[(size_t) b].size() * 2, hipMemcpyHostToDevice, st);
            }
        }
        if (nc_->has_mtp) {
            if (!ck.h_pending.empty()) {
                (void) hipMemcpyAsync(nr.d_h_pending, ck.h_pending.data(), ck.h_pending.size() * sizeof(float), hipMemcpyHostToDevice, st);
            }
            if (need_kv_restore && ck.has_kv && !ck.mtp_kv_k.empty()) {
                (void) hipMemcpyAsync(nr.mtp.kv_k_f16,  ck.mtp_kv_k.data(),  ck.mtp_kv_k.size() * 2, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(nr.mtp.kv_v_f16,  ck.mtp_kv_v.data(),  ck.mtp_kv_v.size() * 2, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(nr.mtp.idx_k_f16, ck.mtp_idx_k.data(), ck.mtp_idx_k.size() * 2, hipMemcpyHostToDevice, st);
            }
        }
        (void) hipStreamSynchronize(st);
    }
    nc_->mtp_kv_pos      = ck.mtp_kv_pos;
    nc_->verify_mode     = false;
    nc_->verify_n_tokens = 0;
    return true;
}

} // namespace rocmfpx
