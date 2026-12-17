#pragma once

#include "gguf.hpp"
#include "types.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rocmfpx {

struct MemoryPolicy {
    std::vector<int> device_ids       = { 0 };
    ParallelMode     parallel_mode    = ParallelMode::SINGLE_GPU;
    bool             preswizzle_amd   = true;   // Load-time AMD tile-16 weight preswizzling
    size_t           vram_budget_mb   = 0;      // 0 = auto (85% of free VRAM per GPU)
    size_t           ram_offload_mb   = 0;      // Pinned Host RAM budget for overflow/cold layers
    size_t           moe_vram_cache_mb = 0;     // Wave 11B: L1 VRAM MoE Expert Cache budget per GPU (MiB)
    size_t           moe_ram_cache_mb  = 0;     // Wave 11B: L2 Bounded Host RAM MoE Expert LRU Cache (MiB, never mlocked!)
    size_t           ssd_cache_mb     = 2048;   // Pinned LRU cache for SSD-backed lazy tables (e.g. PLE)
    bool             ssd_direct_io    = false;  // Optional O_DIRECT reads for SSD cache
    bool             keep_ple_on_ssd  = true;   // Keep huge per_layer_token_embd on SSD LRU cache
    bool             force_uma        = false;  // Force Unified-Memory APU zero-copy mode (Strix Halo/Gorgon)
    std::vector<float> tp_split;                // Optional asymmetric TP MoE split ratios (empty = auto-balance)
};

struct MemoryStats {
    size_t vram_bytes_per_gpu[8] = {};
    size_t host_pinned_bytes     = 0;
    size_t ssd_backed_bytes      = 0;
    size_t preswizzled_tensors   = 0;
    uint64_t ssd_cache_hits      = 0;
    uint64_t ssd_cache_misses    = 0;
    uint64_t dma_prefetch_bytes  = 0;
    bool        gpu_is_uma[8]    = {};
    std::string gpu_arch[8];
    std::string gpu_name[8];
    std::string tp_moe_split_desc;
};

// Compute per-layer aligned [off, len] slices of n_ff_exp across W ranks matching target_weights.
void compute_moe_tp_splits(int n_layers,
                           int64_t n_ff_exp,
                           int64_t align_ff,
                           const std::vector<double> & target_weights,
                           std::vector<std::vector<int64_t>> & out_off,
                           std::vector<std::vector<int64_t>> & out_len);

// Pinned-RAM LRU cache backed by NVMe SSD pread() for giant sparse tables (PLE / cold experts).
class SsdRowCache {
public:
    SsdRowCache() = default;
    ~SsdRowCache();

    bool init(int fd, uint64_t base_offset, size_t row_bytes, size_t max_cache_bytes);
    // Fetches row_idx into caller's pinned/host buffer (zero syscalls on LRU hit).
    const void * get_row(uint64_t row_idx, bool & hit);
    // Batch-fetches n rows in parallel (posix_fadvise WILLNEED + persistent NVMe pread pool on misses).
    void get_rows_batch(const uint64_t * row_ids, size_t n, const void ** out_ptrs);
    // Non-blocking NVMe prefetch hint (used during MTP drafting to overlap NVMe reads with GPU compute!).
    void prefetch_rows(const uint64_t * row_ids, size_t n);
    // Clear LRU slots (and optionally drop OS page cache via POSIX_FADV_DONTNEED) for cold-NVMe benchmarks.
    void clear(bool drop_os_pagecache = false);
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    size_t   capacity_rows() const { return max_rows_; }

private:
    struct MissReq {
        size_t    out_i;
        uint64_t  row_idx;
        uint8_t * dst;
    };
    void stop_pool();
    void start_pool(int n_threads);

    int      fd_          = -1;
    uint64_t base_offset_ = 0;
    size_t   row_bytes_   = 0;
    size_t   max_rows_    = 0;
    uint8_t * pool_       = nullptr; // pinned host memory pool (hipHostMalloc)

    struct Slot {
        uint64_t row_idx = UINT64_MAX;
        size_t   pool_slot = 0;
    };
    std::list<Slot> lru_;
    std::unordered_map<uint64_t, std::list<Slot>::iterator> index_;
    size_t   used_slots_ = 0;
    uint64_t hits_       = 0;
    uint64_t misses_     = 0;

    // Persistent zero-spawn work-stealing NVMe I/O worker pool (16 threads -> QD=16!)
    std::vector<std::thread> workers_;
    std::mutex               pool_mtx_;
    std::condition_variable  pool_cv_;
    std::condition_variable  pool_done_cv_;
    const MissReq *          cur_misses_  = nullptr;
    size_t                   cur_count_   = 0;
    std::atomic<size_t>      cur_next_{ 0 };
    uint64_t                 cur_gen_     = 0;
    int                      active_cnt_  = 0;
    bool                     stop_flag_   = false;

    // Non-blocking background async NVMe page-cache prefetch pool (zero lock contention with LRU!)
    std::vector<std::thread> pf_workers_;
    std::mutex               pf_mtx_;
    std::condition_variable  pf_cv_;
    std::vector<uint64_t>    pf_offsets_;
    bool                     pf_stop_     = false;
};

// Wave 11B: True 3-Tier MoE Expert Cache (L1 VRAM LRU -> L2 Bounded Host RAM LRU -> L3 16-Thread O_DIRECT NVMe).
// Eliminates the 2-tier (VRAM -> O_DIRECT NVMe) wall when MoE weights exceed system RAM (e.g. 178 GiB DeepSeek-V4.1
// on 125 GiB RAM + 2x R9700) without ever mlock/hipHostRegister-pinning host experts or thrashing Linux page cache!
struct MoEExpertBacking {
    int      fd[3]        = { -1, -1, -1 }; // O_DIRECT (or fallback) file descriptors for gate, up, down shards
    uint64_t base_off[3]  = { 0, 0, 0 };    // Absolute byte offset of expert 0 for gate, up, down
    size_t   exp_bytes[3] = { 0, 0, 0 };    // Per-expert byte size for gate, up, down
    bool     direct_io[3] = { false, false, false };
};

struct MoEExpertCacheStats {
    uint64_t l1_hits          = 0; // Resident in VRAM L1 (0 copies, 0 syscalls)
    uint64_t l2_hits          = 0; // Resident in Host RAM L2 -> async PCIe DMA to VRAM L1 (0 SSD I/O!)
    uint64_t l3_misses        = 0; // Cold tail miss -> 16-thread O_DIRECT NVMe -> promoted to L2 + L1
    uint64_t l2_to_l1_bytes   = 0;
    uint64_t l3_nvme_bytes    = 0;
    double   l2_dma_ms        = 0.0;
    double   l3_io_ms         = 0.0;
    size_t   l1_capacity_slots = 0;
    size_t   l2_capacity_slots = 0;
    size_t   slot_bytes        = 0;
};

struct MoEExpertPtrs {
    void * gate = nullptr; // GPU VRAM pointers inside L1 pool
    void * up   = nullptr;
    void * down = nullptr;
};

class MoEExpertCache {
public:
    MoEExpertCache() = default;
    ~MoEExpertCache();
    MoEExpertCache(const MoEExpertCache &) = delete;
    MoEExpertCache & operator=(const MoEExpertCache &) = delete;

    // Initialize 3-tier cache on device `device_id`.
    // - `layers`: per-layer NVMe file descriptors & offsets for (gate, up, down) expert tensors
    // - `vram_l1_bytes`: L1 GPU VRAM pool budget (hipMalloc)
    // - `ram_l2_bytes`:  L2 bounded Host RAM LRU budget (normal aligned_alloc, NEVER mlocked/pinned!)
    // - `staging_slots`: compact hipHostMalloc pinned DMA ring slots (e.g. 16 slots ~= 192 MiB)
    bool init(int device_id,
              const std::vector<MoEExpertBacking> & layers,
              size_t vram_l1_bytes,
              size_t ram_l2_bytes,
              size_t staging_slots = 16,
              int n_io_threads = 16);

    void destroy();
    void reset_stats();

    // Fetch a batch of active experts (same layer, e.g. top-6 for 1 token or unique experts for a DSpark block)
    // into L1 VRAM. Handles deduplication, L1 hits, L2 RAM -> L1 pinned DMA promotions, and parallel
    // 16-thread O_DIRECT NVMe L3 reads -> L2 RAM + L1 VRAM simultaneously.
    // Records an event on `dma_stream` and makes `compute_stream` wait on it before returning!
    bool fetch_experts(int layer_id,
                       const int32_t * expert_ids,
                       size_t n_experts,
                       hipStream_t compute_stream,
                       MoEExpertPtrs * out_ptrs,
                       bool skip_freq_inc = false);

    // Wave 11C: Zero-Duplication Exclusive Tiering (Permanent Pinned-L1 VRAM + Permanent Resident-L2 DDR5 RAM
    // + Shared Double-Buffered VRAM Streaming Ring)! Zero eviction of pinned L1 experts, zero L1/L2 duplication,
    // O(1) flat-array lookup, and 0 NVMe misses whenever L1 + L2 >= rank MoE size!
    bool init_exclusive(int device_id,
                        const std::vector<MoEExpertBacking> & layers,
                        int n_experts_total,
                        int32_t exp_start,
                        int32_t exp_end,
                        size_t vram_l1_bytes,
                        size_t ram_l2_bytes,
                        size_t stream_ring_slots = 32,
                        int n_io_threads = 16);

    bool is_exclusive() const { return exclusive_mode_; }

    // O(1) zero-GPU-call L1 VRAM lookup for split L1/L2 overlapped MoE execution (also records frequency!).
    bool lookup_l1_exclusive(int layer_id,
                             const int32_t * expert_ids,
                             size_t n_experts,
                             MoEExpertPtrs * out_ptrs,
                             uint8_t * out_is_hit);

    // Wave 11J: Register pre-warmed Exclusive L2 DDR5 pool per-layer with hipHostRegisterMapped (0 cross-chunk straddles, 0 mlock!)
    // Unlocks 94+ GB/s dual-PCIe Gen5 direct H2D & Zero-Copy GPU reads while respecting Linux TTM & OS RAM safety caps.
    size_t register_l2_layer_exclusive(int layer_id);
    size_t register_l2_pool_exclusive(size_t max_bytes = 0);
    bool   is_l2_registered() const { return !l2_reg_chunks_.empty(); }
    bool   is_layer_l2_registered(int layer_id) const {
        return layer_id >= 0 && (size_t) layer_id < parts_.size() && parts_[(size_t) layer_id].ram_dev_base != nullptr;
    }
    size_t layer_l2_bytes(int layer_id) const {
        return (layer_id >= 0 && (size_t) layer_id < parts_.size()) ? parts_[(size_t) layer_id].ram_bytes : 0;
    }
    uint8_t * l2_dev_ptr(int layer_id, const uint8_t * host_ptr) const;

    // Wave 11J: O(1) unified L1 VRAM + Zero-Copy PCIe Gen5 L2 lookup for T <= 16 decode/verify!
    // out_tier[i]: 1 = L1 VRAM hit, 2 = registered L2 Zero-Copy GPU pointer, 0 = miss/unregistered.
    bool lookup_l1_or_zc_exclusive(int layer_id,
                                   const int32_t * expert_ids,
                                   size_t n_experts,
                                   MoEExpertPtrs * out_ptrs,
                                   uint8_t * out_tier);

    // Wave 11J: 2-stage double-buffered async prefetch for overlapped prefill MoE (T > 16)!
    int  prefetch_experts_exclusive(int layer_id,
                                    const int32_t * expert_ids,
                                    size_t n_experts,
                                    MoEExpertPtrs * out_ptrs);
    void wait_prefetched_exclusive(int bank, hipStream_t compute_stream);
    void release_prefetched_exclusive(int bank, hipStream_t compute_stream);

    // Swap hottest L2 RAM experts into L1 VRAM slots based on observed routing frequency (0 pinned growth!).
    size_t rebalance_l1_hot(int max_swaps_per_layer = 16);

    // Preload [exp_start, exp_end) exclusively: first n_pin -> L1 VRAM ONLY, remaining -> L2 RAM ONLY!
    // Optional `priority_eids` puts hottest experts into permanent L1 VRAM at startup.
    bool preload_layer_exclusive(int layer_id, int32_t exp_start, int32_t exp_end,
                                 const std::vector<int32_t> * priority_eids = nullptr);

    // Preload a layer's expert subset [exp_start, exp_end) sequentially from disk into L2 RAM + L1 VRAM
    // (used at startup when L1+L2 can hold the whole rank slice -> 0 NVMe misses during inference!).
    bool preload_layer_range(int layer_id, int32_t exp_start, int32_t exp_end, size_t max_l1_preload = 0);

    // Query partition capacity for sizing / diagnostics.
    size_t l1_capacity_for_layer(int layer_id) const;
    size_t l2_capacity_for_layer(int layer_id) const;

    MoEExpertCacheStats stats() const { return stats_; }

private:
    struct LruEntry {
        uint64_t key  = UINT64_MAX; // ((uint64_t) layer_id << 32) | (uint32_t) expert_id
        size_t   slot = 0;
    };
    struct Partition {
        size_t slot_bytes   = 0;
        size_t l1_max_slots = 0;
        size_t l2_max_slots = 0;
        uint8_t * vram_base    = nullptr;
        uint8_t * ram_base     = nullptr;
        uint8_t * ram_dev_base = nullptr;
        size_t    ram_bytes    = 0;

        std::list<LruEntry> l1_lru;
        std::unordered_map<uint64_t, std::list<LruEntry>::iterator> l1_idx;
        size_t l1_used = 0;

        std::list<LruEntry> l2_lru;
        std::unordered_map<uint64_t, std::list<LruEntry>::iterator> l2_idx;
        size_t l2_used = 0;

        std::unordered_map<uint64_t, uint16_t> freq;
        uint64_t access_clock = 0;
    };
    struct IoTask {
        int       kind;      // 0 = L2->stage memcpy (cached RAM -> WC pinned), 1 = L3 O_DIRECT single projection read (+ optional L2->stage mirror)
        int       layer_id;
        int32_t   expert_id;
        int       proj;      // 0=gate, 1=up, 2=down (for kind==1)
        uint8_t * src;       // source pointer (for kind==0)
        uint8_t * dst;       // primary destination (cached L2 RAM if admitted, else H2D staging)
        uint8_t * dst_stage; // optional write-only H2D staging mirror (when kind==1 && dst is L2 RAM)
        size_t    nbytes;
    };

    static uint64_t make_key(int layer_id, int32_t expert_id) {
        return ((uint64_t) (uint32_t) layer_id << 32) | (uint64_t) (uint32_t) expert_id;
    }
    void start_io_pool(int n_threads);
    void stop_io_pool();
    void dispatch_io_tasks(const std::vector<IoTask> & tasks);
    void read_proj_l3(int layer_id, int32_t expert_id, int proj, uint8_t * dst,
                      uint8_t * aligned_bounce, size_t bounce_cap) const;

    int device_id_ = 0;
    std::vector<MoEExpertBacking> layers_;
    bool   per_layer_mode_ = false;
    size_t max_slot_bytes_ = 0;
    size_t stage_slots_    = 0;

    uint8_t * vram_l1_pool_    = nullptr; // Single contiguous hipMalloc on device_id_
    uint8_t * ram_l2_pool_     = nullptr; // Single contiguous aligned_alloc(4096) — normal bounded RAM, zero mlock!
    uint8_t * stage_pinned_[2] = { nullptr, nullptr }; // Double-buffered hipHostMalloc H2D staging rings
    hipStream_t dma_stream_    = nullptr;
    hipEvent_t  comp_event_    = nullptr; // compute_stream -> dma_stream ordering before L1 eviction
    hipEvent_t  bank_event_[2] = { nullptr, nullptr }; // dma_stream -> host/compute completion per H2D bank
    bool        bank_busy_[2]  = { false, false };
    int         cur_bank_      = 0;

    std::vector<Partition> parts_;
    MoEExpertCacheStats stats_{};

    // Wave 11C Exclusive Mode state (permanent L1 pin + permanent L2 RAM + shared double-buffered streaming ring!)
    bool      exclusive_mode_       = false;
    int       excl_n_experts_       = 0;
    int32_t   excl_exp_start_       = 0;
    int32_t   excl_exp_end_         = 0;
    size_t    excl_ring_slots_      = 0;
    uint8_t * vram_stream_ring_[2]  = { nullptr, nullptr }; // Double-buffered shared VRAM ring (~330 MiB total!)
    hipEvent_t ring_comp_ev_[2]     = { nullptr, nullptr };
    bool       ring_comp_armed_[2]  = { false, false };
    int        last_ring_bank_      = -1;
    std::vector<std::vector<uint8_t *>> excl_l1_ptr_;       // [layer][eid] -> permanent VRAM ptr (or nullptr)
    std::vector<std::vector<uint8_t *>> excl_l2_ptr_;       // [layer][eid] -> permanent DDR5 RAM ptr (or nullptr)
    std::vector<std::vector<uint32_t>>  excl_freq_;         // [layer][eid] -> empirical activation frequency for Hot-L1 promotion
    uint8_t *                           swap_bounce_ = nullptr; // 1-slot reusable host buffer for L1<->L2 hot swaps
    std::vector<size_t>                 excl_l1_used_;
    std::vector<size_t>                 excl_l2_used_;
    static constexpr size_t             kL2RegChunkBytes = 2ull * 1024 * 1024 * 1024; // 2 GiB slabs
    struct L2RegChunk {
        uint8_t * host_ptr = nullptr;
        uint8_t * dev_ptr  = nullptr;
        size_t    bytes    = 0;
    };
    size_t                              l2_pool_bytes_ = 0;
    std::vector<L2RegChunk>             l2_reg_chunks_;

    // Persistent work-stealing NVMe L3 + parallel RAM memcpy worker pool (zero spawn overhead!)
    std::vector<std::thread> workers_;
    std::mutex               pool_mtx_;
    std::condition_variable  pool_cv_;
    std::condition_variable  pool_done_cv_;
    const IoTask *           cur_tasks_  = nullptr;
    size_t                   cur_count_  = 0;
    std::atomic<size_t>      cur_next_{ 0 };
    uint64_t                 cur_gen_    = 0;
    int                      active_cnt_ = 0;
    bool                     stop_flag_  = false;
};

// 3-tier hybrid allocator + load-time AMD preswizzler + async DMA prefetch manager.
class MemoryManager {
public:
    MemoryManager() = default;
    ~MemoryManager();

    bool init(const MemoryPolicy & policy);
    void release_all();

    // Load a tensor from GGUF onto VRAM (optionally preswizzled), Pinned Host RAM, or SSD cache.
    // For Tensor Parallelism, shard_dim = 0 (split K), 1 (split M/rows), or -1 (replicated).
    // Optional custom_off/custom_len override symmetric world_size slicing along shard_dim (asymmetric TP).
    bool load_tensor(const GgufFile & file,
                     const GgufTensorInfo & ti,
                     int shard_dim,
                     int rank,
                     int world_size,
                     bool allow_preswizzle,
                     bool force_host_ram,
                     DeviceTensor & out,
                     int64_t custom_off = -1,
                     int64_t custom_len = -1);

    // Load a tensor gathering arbitrary contiguous [start, count) ranges along dim 0 or dim 1
    // (enables exact modulo-grouped GDN head sharding across TP ranks with Hadamard support!).
    bool load_tensor_ranges(const GgufFile & file,
                            const GgufTensorInfo & ti,
                            int shard_dim,
                            const std::vector<std::pair<int64_t, int64_t>> & ranges,
                            int rank,
                            bool allow_preswizzle,
                            bool force_host_ram,
                            DeviceTensor & out);

    // Scratch / workspace allocation on a specific GPU.
    void * alloc_vram(int device_id, size_t nbytes);
    void * alloc_pinned(size_t nbytes);

    // Async DMA stream per GPU for overlapping Tier-1 Host RAM -> VRAM prefetches with compute.
    hipStream_t dma_stream(int rank) const { return dma_streams_[rank]; }
    hipStream_t compute_stream(int rank) const { return compute_streams_[rank]; }

    // Stream a HOST_RAM tensor into a VRAM staging buffer asynchronously on dma_stream.
    bool prefetch_to_vram(const DeviceTensor & src, void * dst_vram, int rank);

    const MemoryPolicy & policy() const { return policy_; }
    const MemoryStats &  stats() const { return stats_; }
    MemoryStats &        stats_mut() { return stats_; }

    // CPU-side preswizzle transform: packs 16 consecutive rows into tile-interleaved layout.
    static void preswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                  TensorType type, int64_t n_rows, int64_t n_cols);
    static void unswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                 TensorType type, int64_t n_rows, int64_t n_cols);

private:
    MemoryPolicy policy_;
    MemoryStats  stats_;
    std::vector<hipStream_t> compute_streams_;
    std::vector<hipStream_t> dma_streams_;
    std::vector<std::pair<int, void *>> vram_allocs_;
    std::vector<void *>                 pinned_allocs_;
    size_t vram_limit_per_gpu_[8] = {};
};

} // namespace rocmfpx
