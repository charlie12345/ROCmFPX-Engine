#include "win_compat.h"

#include "rocmfpx/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace rocmfpx {

SsdRowCache::~SsdRowCache() {
    stop_pool();
    if (pool_) {
        (void) hipHostFree(pool_);
        pool_ = nullptr;
    }
}

void SsdRowCache::stop_pool() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            stop_flag_ = true;
            ++cur_gen_;
        }
        pool_cv_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        stop_flag_ = false;
    }
    if (!pf_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(pf_mtx_);
            pf_stop_ = true;
            pf_offsets_.clear();
        }
        pf_cv_.notify_all();
        for (auto & th : pf_workers_) {
            if (th.joinable()) th.join();
        }
        pf_workers_.clear();
        pf_stop_ = false;
    }
}

void SsdRowCache::start_pool(int n_threads) {
    stop_pool();
    if (n_threads <= 0) return;
    workers_.reserve((size_t) n_threads);
    for (int tw = 0; tw < n_threads; ++tw) {
        workers_.emplace_back([this]() {
            uint64_t seen_gen = 0;
            for (;;) {
                const MissReq * reqs = nullptr;
                size_t cnt = 0;
                {
                    std::unique_lock<std::mutex> lk(pool_mtx_);
                    pool_cv_.wait(lk, [&]() { return stop_flag_ || cur_gen_ != seen_gen; });
                    if (stop_flag_) return;
                    seen_gen = cur_gen_;
                    reqs = cur_misses_;
                    cnt  = cur_count_;
                }
                for (;;) {
                    const size_t j = cur_next_.fetch_add(1, std::memory_order_relaxed);
                    if (j >= cnt) break;
                    const int64_t off = (int64_t) (base_offset_ + reqs[j].row_idx * row_bytes_);
                    size_t done = 0;
                    while (done < row_bytes_) {
                        ssize_t r = fpx::pread_some(fd_, reqs[j].dst + done, row_bytes_ - done, off + (int64_t) done);
                        if (r <= 0) break;
                        done += (size_t) r;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mtx_);
                    if (--active_cnt_ == 0) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }

    // 4 background async prefetcher threads warm OS page cache via concurrent pread() during GPU work!
    const int n_pf = std::min(4, std::max(1, n_threads / 4));
    pf_workers_.reserve((size_t) n_pf);
    for (int pw = 0; pw < n_pf; ++pw) {
        pf_workers_.emplace_back([this]() {
            std::vector<uint8_t> scratch(row_bytes_);
            for (;;) {
                uint64_t off_u = 0;
                {
                    std::unique_lock<std::mutex> lk(pf_mtx_);
                    pf_cv_.wait(lk, [&]() { return pf_stop_ || !pf_offsets_.empty(); });
                    if (pf_stop_) return;
                    off_u = pf_offsets_.back();
                    pf_offsets_.pop_back();
                }
                if (fd_ >= 0 && !scratch.empty()) {
                    const ssize_t r = fpx::pread_some(fd_, scratch.data(), scratch.size(), (int64_t) off_u);
                    (void) r;
                }
            }
        });
    }
}

bool SsdRowCache::init(int fd, uint64_t base_offset, size_t row_bytes, size_t max_cache_bytes) {
    stop_pool();
    fd_          = fd;
    base_offset_ = base_offset;
    row_bytes_   = row_bytes;
    max_rows_    = row_bytes > 0 ? std::max<size_t>(1, max_cache_bytes / row_bytes) : 0;
    used_slots_  = 0;
    hits_        = 0;
    misses_      = 0;
    lru_.clear();
    index_.clear();
    if (pool_) {
        (void) hipHostFree(pool_);
        pool_ = nullptr;
    }
    if (max_rows_ == 0) return false;
    const size_t total_bytes = max_rows_ * row_bytes_;
    if (hipHostMalloc(&pool_, total_bytes, hipHostMallocDefault) != hipSuccess) {
        pool_ = nullptr;
        return false;
    }
    index_.reserve(max_rows_ * 2);
    const int hw = (int) std::thread::hardware_concurrency();
    const int n_io = std::min(16, std::max(4, hw > 0 ? hw : 8));
    start_pool(n_io);
    return true;
}

const void * SsdRowCache::get_row(uint64_t row_idx, bool & hit) {
    auto it = index_.find(row_idx);
    if (it != index_.end()) {
        hit = true;
        ++hits_;
        lru_.splice(lru_.begin(), lru_, it->second);
        return pool_ + it->second->pool_slot * row_bytes_;
    }

    hit = false;
    ++misses_;
    size_t slot_id = 0;
    if (used_slots_ < max_rows_) {
        slot_id = used_slots_++;
        lru_.push_front({ row_idx, slot_id });
        index_[row_idx] = lru_.begin();
    } else {
        auto last = std::prev(lru_.end());
        slot_id = last->pool_slot;
        index_.erase(last->row_idx);
        last->row_idx = row_idx;
        lru_.splice(lru_.begin(), lru_, last);
        index_[row_idx] = lru_.begin();
    }

    uint8_t * dst = pool_ + slot_id * row_bytes_;
    const int64_t off = (int64_t) (base_offset_ + row_idx * row_bytes_);
    size_t done = 0;
    while (done < row_bytes_) {
        ssize_t n = fpx::pread_some(fd_, dst + done, row_bytes_ - done, off + (int64_t) done);
        if (n <= 0) break;
        done += (size_t) n;
    }
    return dst;
}

void SsdRowCache::prefetch_rows(const uint64_t * row_ids, size_t n) {
    if (fd_ < 0 || row_bytes_ == 0 || n == 0) return;
    if (!pf_workers_.empty()) {
        std::lock_guard<std::mutex> lk(pf_mtx_);
        if (pf_offsets_.size() > 256) pf_offsets_.clear();
        bool added = false;
        for (size_t i = 0; i < n; ++i) {
            if (index_.find(row_ids[i]) != index_.end()) continue;
            pf_offsets_.push_back(base_offset_ + row_ids[i] * row_bytes_);
            added = true;
        }
        if (added) pf_cv_.notify_all();
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        if (index_.find(row_ids[i]) != index_.end()) continue;
        const int64_t off = (int64_t) (base_offset_ + row_ids[i] * row_bytes_);
        fpx::advise_willneed(fd_, off, (int64_t) row_bytes_);
    }
}

void SsdRowCache::clear(bool drop_os_pagecache) {
    {
        std::lock_guard<std::mutex> lk(pf_mtx_);
        pf_offsets_.clear();
    }
    lru_.clear();
    index_.clear();
    used_slots_ = 0;
    hits_       = 0;
    misses_     = 0;
    if (drop_os_pagecache && fd_ >= 0) {
        fpx::advise_dontneed(fd_, (int64_t) base_offset_, 0);
    }
}

void SsdRowCache::get_rows_batch(const uint64_t * row_ids, size_t n, const void ** out_ptrs) {
    if (n == 0) return;
    std::vector<MissReq> misses;
    misses.reserve(n);

    // Phase 1: Resolve all LRU hits and allocate pool slots for misses (handles duplicate row_ids in batch!).
    for (size_t i = 0; i < n; ++i) {
        const uint64_t rid = row_ids[i];
        auto it = index_.find(rid);
        if (it != index_.end()) {
            ++hits_;
            lru_.splice(lru_.begin(), lru_, it->second);
            out_ptrs[i] = pool_ + it->second->pool_slot * row_bytes_;
            continue;
        }
        ++misses_;
        size_t slot_id = 0;
        if (used_slots_ < max_rows_) {
            slot_id = used_slots_++;
            lru_.push_front({ rid, slot_id });
            index_[rid] = lru_.begin();
        } else {
            auto last = std::prev(lru_.end());
            slot_id = last->pool_slot;
            index_.erase(last->row_idx);
            last->row_idx = rid;
            lru_.splice(lru_.begin(), lru_, last);
            index_[rid] = lru_.begin();
        }
        uint8_t * dst = pool_ + slot_id * row_bytes_;
        out_ptrs[i] = dst;
        misses.push_back({ i, rid, dst });
    }

    if (misses.empty()) return;

    // Phase 2: Persistent zero-spawn 16-worker work-stealing NVMe parallel pread (+ caller participates!).
    // Eliminates serial pread stalls on 2..7 cold decode misses AND avoids tail imbalance when mixing
    // OS page-cache hits (~0.5us) with cold NVMe misses (~150us)!
    if (misses.size() >= 2 && !workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            cur_misses_ = misses.data();
            cur_count_  = misses.size();
            cur_next_.store(0, std::memory_order_relaxed);
            active_cnt_ = (int) workers_.size();
            ++cur_gen_;
        }
        pool_cv_.notify_all();
        // Caller immediately steals work so even 2-miss batches pay zero wakeup latency on the first read!
        for (;;) {
            const size_t j = cur_next_.fetch_add(1, std::memory_order_relaxed);
            if (j >= misses.size()) break;
            const int64_t off = (int64_t) (base_offset_ + misses[j].row_idx * row_bytes_);
            size_t done = 0;
            while (done < row_bytes_) {
                ssize_t r = fpx::pread_some(fd_, misses[j].dst + done, row_bytes_ - done, off + (int64_t) done);
                if (r <= 0) break;
                done += (size_t) r;
            }
        }
        {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            pool_done_cv_.wait(lk, [&]() { return active_cnt_ == 0; });
        }
    } else {
        for (const auto & m : misses) {
            const int64_t off = (int64_t) (base_offset_ + m.row_idx * row_bytes_);
            size_t done = 0;
            while (done < row_bytes_) {
                ssize_t r = fpx::pread_some(fd_, m.dst + done, row_bytes_ - done, off + (int64_t) done);
                if (r <= 0) break;
                done += (size_t) r;
            }
        }
    }
}

MemoryManager::~MemoryManager() {
    release_all();
}

bool MemoryManager::init(const MemoryPolicy & policy) {
    release_all();
    policy_ = policy;
    stats_  = MemoryStats{};

    const int n_dev = (int) policy_.device_ids.size();
    compute_streams_.resize(n_dev, nullptr);
    dma_streams_.resize(n_dev, nullptr);

    for (int r = 0; r < n_dev; ++r) {
        const int dev = policy_.device_ids[r];
        if (hipSetDevice(dev) != hipSuccess) {
            std::fprintf(stderr, "rocmfpx: hipSetDevice(%d) failed\n", dev);
            return false;
        }
        if (hipStreamCreateWithFlags(&compute_streams_[r], hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&dma_streams_[r], hipStreamNonBlocking) != hipSuccess) {
            return false;
        }
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            std::string arch = prop.gcnArchName;
            auto colon = arch.find(':');
            if (colon != std::string::npos) arch.resize(colon);
            stats_.gpu_arch[r] = arch;
            stats_.gpu_name[r] = prop.name;
            const char * env_uma = std::getenv("ROCMFPX_UMA");
            const bool uma_env = (env_uma && std::atoi(env_uma) != 0);
            stats_.gpu_is_uma[r] = (prop.integrated != 0) || policy_.force_uma || uma_env;
        }
        size_t free_b = 0, total_b = 0;
        (void) hipMemGetInfo(&free_b, &total_b);
        if (policy_.vram_budget_mb > 0) {
            vram_limit_per_gpu_[r] = policy_.vram_budget_mb * 1024ull * 1024ull;
        } else if (stats_.gpu_is_uma[r]) {
            // Unified-memory APUs (Strix Point / Strix Halo / Gorgon) can safely utilize up to 90% of unified pool.
            vram_limit_per_gpu_[r] = (size_t) (double(free_b) * 0.90);
        } else {
            // Discrete GPUs: reserve min(15%, 1.25 GiB) headroom for KV cache + scratch so 17+ GiB MoE shards stay 100% VRAM-resident.
            const size_t reserve = std::min<size_t>((size_t) (double(free_b) * 0.15), 1280ull * 1024 * 1024);
            vram_limit_per_gpu_[r] = (free_b > reserve) ? (free_b - reserve) : (size_t) (double(free_b) * 0.85);
        }
    }
    return true;
}

void MemoryManager::release_all() {
    for (auto & p : vram_allocs_) {
        (void) hipSetDevice(p.first);
        (void) hipFree(p.second);
    }
    vram_allocs_.clear();
    for (void * p : pinned_allocs_) {
        (void) hipHostFree(p);
    }
    pinned_allocs_.clear();
    for (size_t r = 0; r < compute_streams_.size(); ++r) {
        (void) hipSetDevice(policy_.device_ids[r]);
        if (compute_streams_[r]) (void) hipStreamDestroy(compute_streams_[r]);
        if (dma_streams_[r]) (void) hipStreamDestroy(dma_streams_[r]);
    }
    compute_streams_.clear();
    dma_streams_.clear();
}

void * MemoryManager::alloc_vram(int device_id, size_t nbytes) {
    if (nbytes == 0) return nullptr;
    if (hipSetDevice(device_id) != hipSuccess) return nullptr;
    void * p = nullptr;
    if (hipMalloc(&p, nbytes) != hipSuccess) return nullptr;
    vram_allocs_.push_back({ device_id, p });
    for (size_t r = 0; r < policy_.device_ids.size(); ++r) {
        if (policy_.device_ids[r] == device_id) {
            stats_.vram_bytes_per_gpu[r] += nbytes;
            break;
        }
    }
    return p;
}

void * MemoryManager::alloc_pinned(size_t nbytes) {
    if (nbytes == 0) return nullptr;
    void * p = nullptr;
    if (hipHostMalloc(&p, nbytes, hipHostMallocDefault) != hipSuccess) return nullptr;
    pinned_allocs_.push_back(p);
    stats_.host_pinned_bytes += nbytes;
    return p;
}

// Load-time AMD tile-16 weight preswizzling for 100% coalesced Wave32 loads.
// For 4-byte-aligned ROCmTrellis blocks (Q2_T=17, Q3_T=25, Q4_T=33 u32 words per 256 weights):
//   Raw:      row_r[bk * n_words + w]
//   Swizzled: tile_t[bk * n_words * 16 + w * 16 + r_in_tile]
// So 16 consecutive lanes loading word `w` read ONE contiguous 64-byte cacheline!
void MemoryManager::preswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                      TensorType type, int64_t n_rows, int64_t n_cols) {
    const auto tr = get_type_traits(type);
    const int64_t n_blocks_k = n_cols / tr.block_elems;
    const size_t  row_bytes  = (size_t) n_blocks_k * tr.block_bytes;

    const int64_t n_tiles = (n_rows + 15) / 16;

    if (tr.is_trellis && (tr.block_bytes % 4 == 0)) {
        const size_t n_words = tr.block_bytes / 4;
        const uint32_t * s32 = (const uint32_t *) src;
        uint32_t *       d32 = (uint32_t *) dst;
        const size_t row_words = (size_t) n_blocks_k * n_words;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint32_t * dt = d32 + (size_t) t * 16 * row_words;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint32_t * db = dt + (size_t) bk * n_words * 16;
                for (size_t w = 0; w < n_words; ++w) {
                    uint32_t * dw = db + w * 16;
                    for (int r = 0; r < 16; ++r) {
                        const int64_t rr = t * 16 + r;
                        dw[r] = (rr < n_rows) ? s32[(size_t) rr * row_words + (size_t) bk * n_words + w] : 0u;
                    }
                }
            }
        }
        return;
    }

    // For Q2_0_ROCME8 (9B = 4B signs + 4B idx + 1B e): 16 rows x 1 K-block = 144 bytes (2x 64B coalesced + 16B e!).
    if (type == TensorType::Q2_0_ROCME8) {
        const size_t tile_blk_bytes = 16 * 9;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * s32 = (uint32_t *) db;
                uint32_t * i32 = (uint32_t *) (db + 64);
                uint8_t *  sc  = db + 128;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 9;
                        uint32_t sv, iv;
                        std::memcpy(&sv, sb,     4);
                        std::memcpy(&iv, sb + 4, 4);
                        s32[r] = sv;
                        i32[r] = iv;
                        sc[r]  = sb[8];
                    } else {
                        s32[r] = 0; i32[r] = 0; sc[r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q2_0_ROCMFPX (10B = 8B qs + 2B e[2]): 16 rows x 1 K-block = 160 bytes.
    if (type == TensorType::Q2_0_ROCMFPX) {
        const size_t tile_blk_bytes = 16 * 10;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint16_t * e16 = (uint16_t *) (db + 128);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 10;
                        uint32_t w[2]; uint16_t ev;
                        std::memcpy(w,   sb,     8);
                        std::memcpy(&ev, sb + 8, 2);
                        q32[0 * 16 + r] = w[0];
                        q32[1 * 16 + r] = w[1];
                        e16[r] = ev;
                    } else {
                        q32[0 * 16 + r] = 0; q32[1 * 16 + r] = 0; e16[r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q6_0_ROCMFPX (26B = 24B qs + 2B e[2]): 16 rows x 1 K-block = 416 bytes.
    if (type == TensorType::Q6_0_ROCMFPX) {
        const size_t tile_blk_bytes = 16 * 26;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint16_t * e16 = (uint16_t *) (db + 384);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 26;
                        uint32_t w[6]; uint16_t ev;
                        std::memcpy(w,   sb,      24);
                        std::memcpy(&ev, sb + 24,  2);
                        for (int k = 0; k < 6; ++k) q32[k * 16 + r] = w[k];
                        e16[r] = ev;
                    } else {
                        for (int k = 0; k < 6; ++k) q32[k * 16 + r] = 0;
                        e16[r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For byte-packed 17B ROCmI4/ROCmFP4 blocks: group 16 rows per K-block (zero-padding tail rows if n_rows % 16 != 0).
    if (type == TensorType::Q4_0_ROCMI4 || type == TensorType::Q4_0_ROCMFP4_FAST) {
        const size_t tile_blk_bytes = 16 * 17;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t * db = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint8_t *  sc  = db + 256;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 17;
                        uint32_t w[4];
                        std::memcpy(w, sb, 16);
                        q32[0 * 16 + r] = w[0];
                        q32[1 * 16 + r] = w[1];
                        q32[2 * 16 + r] = w[2];
                        q32[3 * 16 + r] = w[3];
                        sc[r] = sb[16];
                    } else {
                        q32[0 * 16 + r] = 0; q32[1 * 16 + r] = 0; q32[2 * 16 + r] = 0; q32[3 * 16 + r] = 0;
                        sc[r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q8_0 (34B = 2B fp16 scale + 32B int8 qs): 16 rows x 1 K-block = 544 bytes (zero-padding tail rows if needed).
    if (type == TensorType::Q8_0) {
        const size_t tile_blk_bytes = 16 * 34;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint16_t * d16 = (uint16_t *) (db + 512);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 34;
                        uint16_t d; std::memcpy(&d, sb, 2);
                        d16[r] = d;
                        uint32_t w[8]; std::memcpy(w, sb + 2, 32);
                        for (int k = 0; k < 8; ++k) q32[k * 16 + r] = w[k];
                    } else {
                        d16[r] = 0;
                        for (int k = 0; k < 8; ++k) q32[k * 16 + r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q6_K (210B): 16 rows x 1 K-block = 3360 bytes (zero-padding tail rows if needed).
    if (type == TensorType::Q6_K) {
        const size_t tile_blk_bytes = 16 * 210;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * ql32 = (uint32_t *) db;
                uint32_t * qh32 = (uint32_t *) (db + 2048);
                uint32_t * sc32 = (uint32_t *) (db + 3072);
                uint16_t * d16  = (uint16_t *) (db + 3328);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 210;
                        uint32_t ql[32], qh[16], sc[4]; uint16_t d;
                        std::memcpy(ql, sb,       128);
                        std::memcpy(qh, sb + 128,  64);
                        std::memcpy(sc, sb + 192,  16);
                        std::memcpy(&d, sb + 208,   2);
                        for (int k = 0; k < 32; ++k) ql32[k * 16 + r] = ql[k];
                        for (int k = 0; k < 16; ++k) qh32[k * 16 + r] = qh[k];
                        for (int k = 0; k <  4; ++k) sc32[k * 16 + r] = sc[k];
                        d16[r] = d;
                    } else {
                        for (int k = 0; k < 32; ++k) ql32[k * 16 + r] = 0;
                        for (int k = 0; k < 16; ++k) qh32[k * 16 + r] = 0;
                        for (int k = 0; k <  4; ++k) sc32[k * 16 + r] = 0;
                        d16[r] = 0;
                    }
                }
            }
        }
        return;
    }

    std::memcpy(dst, src, (size_t) n_rows * row_bytes);
}

void MemoryManager::unswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                     TensorType type, int64_t n_rows, int64_t n_cols) {
    const auto tr = get_type_traits(type);
    const int64_t n_blocks_k = n_cols / tr.block_elems;
    const size_t  row_bytes  = (size_t) n_blocks_k * tr.block_bytes;
    const int64_t n_tiles    = (n_rows + 15) / 16;

    if (tr.is_trellis && (tr.block_bytes % 4 == 0)) {
        const size_t n_words = tr.block_bytes / 4;
        const uint32_t * s32 = (const uint32_t *) src;
        uint32_t *       d32 = (uint32_t *) dst;
        const size_t row_words = (size_t) n_blocks_k * n_words;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint32_t * st = s32 + (size_t) t * 16 * row_words;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint32_t * sb = st + (size_t) bk * n_words * 16;
                for (size_t w = 0; w < n_words; ++w) {
                    const uint32_t * sw = sb + w * 16;
                    for (int r = 0; r < 16; ++r) {
                        const int64_t rr = t * 16 + r;
                        if (rr < n_rows) d32[(size_t) rr * row_words + (size_t) bk * n_words + w] = sw[r];
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q2_0_ROCME8) {
        const size_t tile_blk_bytes = 16 * 9;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * s32 = (const uint32_t *) sb;
                const uint32_t * i32 = (const uint32_t *) (sb + 64);
                const uint8_t *  sc  = sb + 128;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 9;
                        uint32_t sv = s32[r], iv = i32[r];
                        std::memcpy(db,     &sv, 4);
                        std::memcpy(db + 4, &iv, 4);
                        db[8] = sc[r];
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q2_0_ROCMFPX) {
        const size_t tile_blk_bytes = 16 * 10;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint16_t * e16 = (const uint16_t *) (sb + 128);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 10;
                        uint32_t w[2] = { q32[0 * 16 + r], q32[1 * 16 + r] };
                        uint16_t ev = e16[r];
                        std::memcpy(db,     w,   8);
                        std::memcpy(db + 8, &ev, 2);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q6_0_ROCMFPX) {
        const size_t tile_blk_bytes = 16 * 26;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint16_t * e16 = (const uint16_t *) (sb + 384);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 26;
                        uint32_t w[6];
                        for (int k = 0; k < 6; ++k) w[k] = q32[k * 16 + r];
                        uint16_t ev = e16[r];
                        std::memcpy(db,      w,   24);
                        std::memcpy(db + 24, &ev,  2);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q4_0_ROCMI4 || type == TensorType::Q4_0_ROCMFP4_FAST) {
        const size_t tile_blk_bytes = 16 * 17;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t * sb = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint8_t *  sc  = sb + 256;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 17;
                        uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                        std::memcpy(db, w, 16);
                        db[16] = sc[r];
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q8_0) {
        const size_t tile_blk_bytes = 16 * 34;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint16_t * d16 = (const uint16_t *) (sb + 512);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 34;
                        uint16_t d = d16[r];
                        std::memcpy(db, &d, 2);
                        uint32_t w[8];
                        for (int k = 0; k < 8; ++k) w[k] = q32[k * 16 + r];
                        std::memcpy(db + 2, w, 32);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q6_K) {
        const size_t tile_blk_bytes = 16 * 210;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb   = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * ql32 = (const uint32_t *) sb;
                const uint32_t * qh32 = (const uint32_t *) (sb + 2048);
                const uint32_t * sc32 = (const uint32_t *) (sb + 3072);
                const uint16_t * d16  = (const uint16_t *) (sb + 3328);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 210;
                        uint32_t ql[32], qh[16], sc[4];
                        for (int k = 0; k < 32; ++k) ql[k] = ql32[k * 16 + r];
                        for (int k = 0; k < 16; ++k) qh[k] = qh32[k * 16 + r];
                        for (int k = 0; k <  4; ++k) sc[k] = sc32[k * 16 + r];
                        uint16_t d = d16[r];
                        std::memcpy(db,       ql, 128);
                        std::memcpy(db + 128, qh,  64);
                        std::memcpy(db + 192, sc,  16);
                        std::memcpy(db + 208, &d,   2);
                    }
                }
            }
        }
        return;
    }

    std::memcpy(dst, src, (size_t) n_rows * row_bytes);
}

void compute_moe_tp_splits(int n_layers,
                           int64_t n_ff_exp,
                           int64_t align_ff,
                           const std::vector<double> & target_weights,
                           std::vector<std::vector<int64_t>> & out_off,
                           std::vector<std::vector<int64_t>> & out_len) {
    const int W = (int) target_weights.size();
    out_off.assign((size_t) std::max(0, n_layers), std::vector<int64_t>((size_t) std::max(0, W), 0));
    out_len.assign((size_t) std::max(0, n_layers), std::vector<int64_t>((size_t) std::max(0, W), 0));
    if (n_layers <= 0 || W <= 0 || n_ff_exp <= 0 || align_ff <= 0) return;

    const int64_t n_chunks = n_ff_exp / align_ff;
    if (n_chunks < W || (n_ff_exp % align_ff) != 0) {
        for (int il = 0; il < n_layers; ++il) {
            for (int r = 0; r < W; ++r) {
                out_off[(size_t) il][(size_t) r] = 0;
                out_len[(size_t) il][(size_t) r] = n_ff_exp;
            }
        }
        return;
    }

    std::vector<double> w((size_t) W, 1.0 / (double) W);
    double wsum = 0.0;
    for (int r = 0; r < W; ++r) {
        if (target_weights[(size_t) r] > 0.0) wsum += target_weights[(size_t) r];
    }
    if (wsum > 0.0) {
        for (int r = 0; r < W; ++r) {
            w[(size_t) r] = std::max(0.0, target_weights[(size_t) r]) / wsum;
        }
    }

    bool is_uniform = (W == 1) || ((n_chunks % W) == 0);
    if (is_uniform && W > 1) {
        for (int r = 0; r < W; ++r) {
            if (std::abs(w[(size_t) r] - 1.0 / (double) W) > 1e-4) {
                is_uniform = false;
                break;
            }
        }
    }
    if (is_uniform) {
        const int64_t per = (n_chunks / W) * align_ff;
        for (int il = 0; il < n_layers; ++il) {
            for (int r = 0; r < W; ++r) {
                out_off[(size_t) il][(size_t) r] = (int64_t) r * per;
                out_len[(size_t) il][(size_t) r] = per;
            }
        }
        return;
    }

    std::vector<int64_t> cum((size_t) W, 0);
    std::vector<int64_t> c((size_t) W, 1);
    std::vector<double>  tgt((size_t) W, 0.0);
    for (int il = 0; il < n_layers; ++il) {
        int64_t csum = 0;
        for (int r = 0; r < W; ++r) {
            tgt[(size_t) r] = (double) (il + 1) * (double) n_chunks * w[(size_t) r];
            const double want = tgt[(size_t) r] - (double) cum[(size_t) r];
            c[(size_t) r] = std::max<int64_t>(1, (int64_t) std::llround(want));
            csum += c[(size_t) r];
        }
        while (csum > n_chunks) {
            int best = -1;
            double best_err = -1e30;
            for (int r = 0; r < W; ++r) {
                if (c[(size_t) r] <= 1) continue;
                const double err = (double) (cum[(size_t) r] + c[(size_t) r]) - tgt[(size_t) r];
                if (err > best_err) { best_err = err; best = r; }
            }
            if (best < 0) break;
            --c[(size_t) best];
            --csum;
        }
        while (csum < n_chunks) {
            int best = 0;
            double best_err = -1e30;
            for (int r = 0; r < W; ++r) {
                const double err = tgt[(size_t) r] - (double) (cum[(size_t) r] + c[(size_t) r]);
                if (err > best_err) { best_err = err; best = r; }
            }
            ++c[(size_t) best];
            ++csum;
        }
        int64_t off_ch = 0;
        for (int r = 0; r < W; ++r) {
            out_off[(size_t) il][(size_t) r] = off_ch * align_ff;
            out_len[(size_t) il][(size_t) r] = c[(size_t) r] * align_ff;
            off_ch += c[(size_t) r];
            cum[(size_t) r] += c[(size_t) r];
        }
    }
}

bool MemoryManager::load_tensor(const GgufFile & file,
                                const GgufTensorInfo & ti,
                                int shard_dim,
                                int rank,
                                int world_size,
                                bool allow_preswizzle,
                                bool force_host_ram,
                                DeviceTensor & out,
                                int64_t custom_off,
                                int64_t custom_len) {
    const int dev_idx = (rank >= 0 && rank < (int) policy_.device_ids.size()) ? rank : 0;
    out = DeviceTensor{};
    out.type         = ti.type;
    out.device_id    = policy_.device_ids[dev_idx];
    out.file_off     = ti.abs_offset;
    out.has_hadamard = file.config().hadamard_weights.count(ti.name) > 0;
    out.tensor_scale = 1.0f;
    out.expert_scales_host = nullptr;
    out.hadamard_signs_dev = nullptr;
    for (int d = 0; d < 4; ++d) out.ne[d] = ti.ne[d];

    const auto tr = get_type_traits(ti.type);
    const bool has_custom = (custom_off >= 0 && custom_len > 0 &&
                             (shard_dim == 0 || shard_dim == 1));

    // Attach exact per-tensor Hadamard-256 sign vector (with exact symmetric or custom TP K-slice if shard_dim == 0).
    if (out.has_hadamard) {
        const auto & signs_map = file.config().hadamard_signs;
        auto sit = signs_map.find((uint32_t) ti.ne[0]);
        if (sit != signs_map.end()) {
            const bool k_custom  = (has_custom && shard_dim == 0 && ti.n_dims >= 2 &&
                                    custom_off + custom_len <= ti.ne[0]);
            const bool k_sharded = k_custom || (world_size > 1 && shard_dim == 0 && ti.n_dims >= 2 &&
                                                ((ti.ne[0] / tr.block_elems) % world_size == 0));
            const size_t s_len = k_custom ? (size_t) custom_len
                                          : (k_sharded ? (size_t) (ti.ne[0] / world_size) : (size_t) ti.ne[0]);
            const size_t s_off = k_custom ? (size_t) custom_off
                                          : (k_sharded ? (size_t) rank * s_len : 0);
            int8_t * d_s = (int8_t *) alloc_vram(out.device_id, s_len);
            if (d_s && hipMemcpy(d_s, sit->second.data() + s_off, s_len, hipMemcpyHostToDevice) == hipSuccess) {
                out.hadamard_signs_dev = d_s;
            }
        }
    }

    // Load companion ROCmFPX / ROCmTrellis *.scale tensor if present (scalar or per-expert).
    if (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".weight") == 0) {
        const std::string sname = ti.name.substr(0, ti.name.size() - 7) + ".scale";
        if (const auto * sti = file.find_tensor(sname)) {
            const int64_t n_sc = sti->ne[0] * sti->ne[1] * sti->ne[2] * sti->ne[3];
            if (n_sc == 1 && sti->type == TensorType::F32) {
                float sc = 1.0f;
                if (file.read_tensor_slice(*sti, 0, &sc, sizeof(float))) {
                    out.tensor_scale = sc;
                }
            } else if (n_sc > 1 && sti->type == TensorType::F32) {
                float * h_sc = (float *) alloc_pinned((size_t) n_sc * sizeof(float));
                if (h_sc && file.read_tensor_slice(*sti, 0, h_sc, (size_t) n_sc * sizeof(float))) {
                    out.expert_scales_host = h_sc;
                    float * d_sc = (float *) alloc_vram(out.device_id, (size_t) n_sc * sizeof(float));
                    if (d_sc && hipMemcpy(d_sc, h_sc, (size_t) n_sc * sizeof(float), hipMemcpyHostToDevice) == hipSuccess) {
                        out.expert_scales_dev = d_sc;
                    }
                }
            }
        }
    }

    // Keep huge per_layer_token_embd on NVMe SSD LRU cache if requested.
    if (policy_.keep_ple_on_ssd && ti.name.find("per_layer_token_embd") != std::string::npos) {
        out.tier   = MemoryTier::SSD_CACHE;
        out.nbytes = ti.nbytes;
        stats_.ssd_backed_bytes += ti.nbytes;
        return true;
    }

    // ZERO-CPU-PRESWIZZLE FAST PATH: tensor is already stored on disk in AMD_TILE16_SWIZ layout!
    // Supports single-GPU direct mmap->VRAM DMA, TP column-parallel tile slicing, and TP row-parallel K-block slicing!
    std::vector<uint8_t> host_buf;
    std::vector<uint8_t> swiz_buf;
    const uint8_t * upload_ptr = nullptr;
    size_t slice_bytes = ti.nbytes;
    bool already_swizzled = false;

    const bool want_swiz = allow_preswizzle && policy_.preswizzle_amd &&
        (ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
         ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
         ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
         ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
         ti.type == TensorType::Q6_0_ROCMFPX ||
         ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K) &&
        ((ti.n_dims == 2 && ti.ne[1] >= 16) || (ti.n_dims == 3 && (ti.ne[1] % 16 == 0)));

    if (ti.is_preswizzled && want_swiz) {
        const uint8_t * mapped = (const uint8_t *) file.mapped_ptr(ti);
        const int64_t n_planes = ti.ne[2] * ti.ne[3];
        const size_t  rb_full  = row_nbytes(ti.type, ti.ne[0]);
        const int64_t rows_pad_full = (ti.ne[1] + 15) & ~15ll;
        const size_t  plane_sw_full = (size_t) rows_pad_full * rb_full;

        const bool swiz_d1_ok = ((world_size > 1 || has_custom) && shard_dim == 1 && ti.n_dims >= 2) &&
            (has_custom ? (custom_off + custom_len <= ti.ne[1] && (custom_off % 16 == 0) && (custom_len % 16 == 0))
                        : ((ti.ne[1] % world_size == 0) && ((ti.ne[1] / world_size) % 16 == 0)));
        const bool swiz_d0_ok = ((world_size > 1 || has_custom) && shard_dim == 0 && ti.n_dims >= 2) &&
            (has_custom ? (custom_off + custom_len <= ti.ne[0] &&
                           (custom_off % tr.block_elems == 0) && (custom_len % tr.block_elems == 0))
                        : ((ti.ne[0] / tr.block_elems) % world_size == 0));

        if (swiz_d1_ok) {
            // Column-parallel TP slice on pre-swizzled tiles (100% contiguous per plane, ZERO preswizzling!).
            const int64_t rows_off   = has_custom ? custom_off : (int64_t) rank * (ti.ne[1] / world_size);
            const int64_t rows_local = has_custom ? custom_len : (ti.ne[1] / world_size);
            const size_t  plane_off  = (size_t) rows_off * rb_full;
            const size_t  plane_loc  = (size_t) rows_local * rb_full;
            out.ne[1]   = rows_local;
            slice_bytes = (size_t) n_planes * plane_loc;
            host_buf.resize(slice_bytes);
            for (int64_t p = 0; p < n_planes; ++p) {
                const uint64_t rel_off = (uint64_t) ((size_t) p * plane_sw_full + plane_off);
                if (mapped) {
                    std::memcpy(host_buf.data() + (size_t) p * plane_loc, mapped + rel_off, plane_loc);
                } else if (!file.read_tensor_slice(ti, rel_off, host_buf.data() + (size_t) p * plane_loc, plane_loc)) {
                    return false;
                }
            }
            upload_ptr       = host_buf.data();
            already_swizzled = true;
        } else if (swiz_d0_ok) {
            // Row-parallel TP slice along K-blocks inside each 16-row tile (ZERO preswizzling!).
            const int64_t cols_off   = has_custom ? custom_off : (int64_t) rank * (ti.ne[0] / world_size);
            const int64_t cols_local = has_custom ? custom_len : (ti.ne[0] / world_size);
            const int64_t n_tiles    = rows_pad_full / 16;
            const size_t  tile_full  = 16 * rb_full;
            const size_t  tile_off   = 16 * row_nbytes(ti.type, cols_off);
            const size_t  tile_loc   = 16 * row_nbytes(ti.type, cols_local);
            const int64_t tot_tiles  = n_planes * n_tiles;
            out.ne[0]   = cols_local;
            slice_bytes = (size_t) tot_tiles * tile_loc;
            host_buf.resize(slice_bytes);
            for (int64_t t = 0; t < tot_tiles; ++t) {
                const uint64_t rel_off = (uint64_t) ((size_t) t * tile_full + tile_off);
                if (mapped) {
                    std::memcpy(host_buf.data() + (size_t) t * tile_loc, mapped + rel_off, tile_loc);
                } else if (!file.read_tensor_slice(ti, rel_off, host_buf.data() + (size_t) t * tile_loc, tile_loc)) {
                    return false;
                }
            }
            upload_ptr       = host_buf.data();
            already_swizzled = true;
        } else if (!has_custom && (world_size <= 1 || shard_dim < 0 ||
                   (shard_dim == 1 && ti.ne[1] % world_size != 0) ||
                   (shard_dim == 0 && (ti.ne[0] / tr.block_elems) % world_size != 0))) {
            // Replicated or Single-GPU: DIRECT mmap -> VRAM hipMemcpy! ZERO CPU copy, ZERO preswizzling!
            slice_bytes = ti.nbytes;
            if (mapped) {
                upload_ptr = mapped;
            } else {
                host_buf.resize(slice_bytes);
                if (!file.read_tensor_slice(ti, 0, host_buf.data(), slice_bytes)) return false;
                upload_ptr = host_buf.data();
            }
            already_swizzled = true;
        }
    }

    if (already_swizzled) {
        out.layout = WeightLayout::AMD_TILE16_SWIZ;
        ++stats_.preswizzled_tensors;
    } else {
        // Standard GGUF / row-major load path (or fallback unswizzle if on-disk swizzled tensor needs odd split/raw).
        std::vector<uint8_t> unswiz_full;
        const uint8_t * unswiz_src = nullptr;
        if (ti.is_preswizzled) {
            const int64_t n_planes = ti.ne[2] * ti.ne[3];
            const size_t  rb       = row_nbytes(ti.type, ti.ne[0]);
            const int64_t rows_pad = (ti.ne[1] + 15) & ~15ll;
            const size_t  plane_sw = (size_t) rows_pad * rb;
            const size_t  plane_rw = (size_t) ti.ne[1] * rb;
            std::vector<uint8_t> tmp_sw;
            const uint8_t * sw_p = (const uint8_t *) file.mapped_ptr(ti);
            if (!sw_p) {
                tmp_sw.resize(ti.nbytes);
                if (!file.read_tensor_slice(ti, 0, tmp_sw.data(), ti.nbytes)) return false;
                sw_p = tmp_sw.data();
            }
            unswiz_full.resize((size_t) n_planes * plane_rw);
            for (int64_t p = 0; p < n_planes; ++p) {
                unswizzle_tile16(sw_p + (size_t) p * plane_sw,
                                 unswiz_full.data() + (size_t) p * plane_rw,
                                 ti.type, ti.ne[1], ti.ne[0]);
            }
            unswiz_src = unswiz_full.data();
        }

        const uint8_t * raw_ptr = nullptr;
        const uint8_t * src_base = unswiz_src ? unswiz_src : (const uint8_t *) file.mapped_ptr(ti);
        slice_bytes = unswiz_src ? unswiz_full.size() : ti.nbytes;

        const bool raw_d1_ok = ((world_size > 1 || has_custom) && shard_dim == 1 && ti.n_dims >= 2) &&
            (has_custom ? (custom_off + custom_len <= ti.ne[1]) : (ti.ne[1] % world_size == 0));
        const bool raw_d0_ok = ((world_size > 1 || has_custom) && shard_dim == 0 && ti.n_dims >= 1) &&
            (has_custom ? (custom_off + custom_len <= ti.ne[0] &&
                           (custom_off % tr.block_elems == 0) && (custom_len % tr.block_elems == 0))
                        : ((ti.ne[0] / tr.block_elems) % world_size == 0));

        if (raw_d1_ok) {
            const int64_t rows_off   = has_custom ? custom_off : (int64_t) rank * (ti.ne[1] / world_size);
            const int64_t rows_local = has_custom ? custom_len : (ti.ne[1] / world_size);
            const size_t  rb         = row_nbytes(ti.type, ti.ne[0]);
            const int64_t n_planes   = ti.ne[2] * ti.ne[3];
            out.ne[1] = rows_local;
            slice_bytes = (size_t) n_planes * (size_t) rows_local * rb;
            host_buf.resize(slice_bytes);
            for (int64_t p = 0; p < n_planes; ++p) {
                const size_t rel_off = ((size_t) p * (size_t) ti.ne[1] + (size_t) rows_off) * rb;
                if (src_base) {
                    std::memcpy(host_buf.data() + (size_t) p * (size_t) rows_local * rb, src_base + rel_off, (size_t) rows_local * rb);
                } else if (!file.read_tensor_slice(ti, rel_off, host_buf.data() + (size_t) p * (size_t) rows_local * rb, (size_t) rows_local * rb)) {
                    return false;
                }
            }
            raw_ptr = host_buf.data();
        } else if (raw_d0_ok) {
            const int64_t cols_off   = has_custom ? custom_off : (int64_t) rank * (ti.ne[0] / world_size);
            const int64_t cols_local = has_custom ? custom_len : (ti.ne[0] / world_size);
            const size_t  rb_full    = row_nbytes(ti.type, ti.ne[0]);
            const size_t  col_off_b  = row_nbytes(ti.type, cols_off);
            const size_t  rb_local   = row_nbytes(ti.type, cols_local);
            const int64_t n_rows     = ti.ne[1] * ti.ne[2] * ti.ne[3];
            out.ne[0] = cols_local;
            slice_bytes = (size_t) n_rows * rb_local;
            host_buf.resize(slice_bytes);
            for (int64_t r = 0; r < n_rows; ++r) {
                const size_t rel_off = (size_t) r * rb_full + col_off_b;
                if (src_base) {
                    std::memcpy(host_buf.data() + (size_t) r * rb_local, src_base + rel_off, rb_local);
                } else if (!file.read_tensor_slice(ti, rel_off, host_buf.data() + (size_t) r * rb_local, rb_local)) {
                    return false;
                }
            }
            raw_ptr = host_buf.data();
        } else {
            raw_ptr = src_base;
            if (!raw_ptr) {
                host_buf.resize(slice_bytes);
                if (!file.read_tensor_slice(ti, 0, host_buf.data(), slice_bytes)) return false;
                raw_ptr = host_buf.data();
            }
        }

        upload_ptr = raw_ptr;
        if (allow_preswizzle && policy_.preswizzle_amd &&
            (ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
             ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
             ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
             ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
             ti.type == TensorType::Q6_0_ROCMFPX ||
             ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K) &&
            ((ti.n_dims == 2 && out.ne[1] >= 16) || (ti.n_dims == 3 && (out.ne[1] % 16 == 0)))) {
            const int64_t n_planes   = out.ne[2] * out.ne[3];
            const size_t  rb         = row_nbytes(ti.type, out.ne[0]);
            const int64_t rows_pad   = (out.ne[1] + 15) & ~15ll;
            const size_t  plane_b_in = (size_t) out.ne[1] * rb;
            const size_t  plane_b_sw = (size_t) rows_pad  * rb;
            slice_bytes = (size_t) n_planes * plane_b_sw;
            swiz_buf.resize(slice_bytes);
            if (n_planes >= 16) {
                const int n_thr = (int) std::min<int64_t>(16, n_planes);
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_thr);
                for (int tw = 0; tw < n_thr; ++tw) {
                    const int64_t p0 = n_planes * tw / n_thr;
                    const int64_t p1 = n_planes * (tw + 1) / n_thr;
                    workers.emplace_back([&, p0, p1]() {
                        for (int64_t p = p0; p < p1; ++p) {
                            preswizzle_tile16(raw_ptr + (size_t) p * plane_b_in,
                                              swiz_buf.data() + (size_t) p * plane_b_sw,
                                              ti.type, out.ne[1], out.ne[0]);
                        }
                    });
                }
                for (auto & th : workers) th.join();
            } else if (n_planes == 1 && out.ne[1] >= 1024 && (out.ne[1] % 16 == 0)) {
                const int64_t n_tiles = out.ne[1] / 16;
                const int n_thr = (int) std::min<int64_t>(16, n_tiles);
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_thr);
                for (int tw = 0; tw < n_thr; ++tw) {
                    const int64_t r0 = (n_tiles * tw / n_thr) * 16;
                    const int64_t r1 = (n_tiles * (tw + 1) / n_thr) * 16;
                    workers.emplace_back([&, r0, r1]() {
                        if (r1 > r0) {
                            preswizzle_tile16(raw_ptr + (size_t) r0 * rb,
                                              swiz_buf.data() + (size_t) r0 * rb,
                                              ti.type, r1 - r0, out.ne[0]);
                        }
                    });
                }
                for (auto & th : workers) th.join();
            } else {
                for (int64_t p = 0; p < n_planes; ++p) {
                    preswizzle_tile16(raw_ptr + (size_t) p * plane_b_in,
                                      swiz_buf.data() + (size_t) p * plane_b_sw,
                                      ti.type, out.ne[1], out.ne[0]);
                }
            }
            upload_ptr = swiz_buf.data();
            out.layout = WeightLayout::AMD_TILE16_SWIZ;
            ++stats_.preswizzled_tensors;
        }
    }

    // Auto-upcast 1D norms/biases/scales/sinks and tiny conv/shexp-gate weights stored as BF16/F16
    // in Hugging Face safetensors to F32 (all RMSNorm / sink / router-bias / conv1d kernels expect F32!).
    const bool need_f32_upcast =
        (out.type == TensorType::BF16 || out.type == TensorType::F16) &&
        !allow_preswizzle &&
        (ti.n_dims == 1 ||
         ti.name.find("norm") != std::string::npos ||
         ti.name.find("ffn_gate_inp_shexp") != std::string::npos ||
         ti.name.find("ssm_conv1d") != std::string::npos ||
         ti.name.find("ple_conv1d") != std::string::npos ||
         (ti.name.find("ihc_") != std::string::npos &&
          (ti.name.find("scale") != std::string::npos || ti.name.find("base") != std::string::npos)));
    std::vector<float> f32_upcast;
    if (need_f32_upcast) {
        const size_t n_el = slice_bytes / 2;
        f32_upcast.resize(n_el);
        const uint16_t * src16 = (const uint16_t *) upload_ptr;
        if (out.type == TensorType::BF16) {
            for (size_t i = 0; i < n_el; ++i) f32_upcast[i] = bf16_to_f32_host(src16[i]);
        } else {
            for (size_t i = 0; i < n_el; ++i) f32_upcast[i] = fp16_to_f32_host(src16[i]);
        }
        upload_ptr  = (const uint8_t *) f32_upcast.data();
        slice_bytes = n_el * sizeof(float);
        out.type    = TensorType::F32;
    }

    out.nbytes = slice_bytes;

    // Tier selection: Tier 0 VRAM vs Tier 1 Pinned Host RAM overflow.
    const bool over_vram = (stats_.vram_bytes_per_gpu[dev_idx] + slice_bytes > vram_limit_per_gpu_[dev_idx]);
    if (force_host_ram || (over_vram && policy_.ram_offload_mb > 0)) {
        void * hp = alloc_pinned(slice_bytes);
        if (!hp) return false;
        std::memcpy(hp, upload_ptr, slice_bytes);
        out.ptr  = hp;
        out.tier = MemoryTier::HOST_RAM;
        return true;
    }

    void * dp = alloc_vram(out.device_id, slice_bytes);
    if (!dp) {
        // Automatic fallback to Tier-1 Pinned Host RAM if VRAM alloc fails.
        void * hp = alloc_pinned(slice_bytes);
        if (!hp) return false;
        std::memcpy(hp, upload_ptr, slice_bytes);
        out.ptr  = hp;
        out.tier = MemoryTier::HOST_RAM;
        return true;
    }
    if (hipMemcpy(dp, upload_ptr, slice_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }
    out.ptr  = dp;
    out.tier = MemoryTier::VRAM;
    return true;
}

bool MemoryManager::load_tensor_ranges(const GgufFile & file,
                                       const GgufTensorInfo & ti,
                                       int shard_dim,
                                       const std::vector<std::pair<int64_t, int64_t>> & ranges,
                                       int rank,
                                       bool allow_preswizzle,
                                       bool force_host_ram,
                                       DeviceTensor & out) {
    const int dev_idx = (rank >= 0 && rank < (int) policy_.device_ids.size()) ? rank : 0;
    out = DeviceTensor{};
    out.type         = ti.type;
    out.device_id    = policy_.device_ids[dev_idx];
    out.file_off     = ti.abs_offset;
    out.has_hadamard = file.config().hadamard_weights.count(ti.name) > 0;
    out.tensor_scale = 1.0f;
    out.expert_scales_host = nullptr;
    out.hadamard_signs_dev = nullptr;
    for (int d = 0; d < 4; ++d) out.ne[d] = ti.ne[d];

    int64_t tot_len = 0;
    for (const auto & rg : ranges) tot_len += rg.second;
    if (tot_len <= 0) return false;

    const auto tr = get_type_traits(ti.type);

    // Attach exact per-tensor Hadamard-256 sign vector (gathered by the exact same K ranges if shard_dim == 0!).
    if (out.has_hadamard) {
        const auto & signs_map = file.config().hadamard_signs;
        auto sit = signs_map.find((uint32_t) ti.ne[0]);
        if (sit != signs_map.end()) {
            std::vector<int8_t> gathered;
            if (shard_dim == 0 && ti.n_dims >= 2) {
                gathered.reserve((size_t) tot_len);
                for (const auto & rg : ranges) {
                    const int8_t * sp = sit->second.data() + rg.first;
                    gathered.insert(gathered.end(), sp, sp + rg.second);
                }
            } else {
                gathered = sit->second;
            }
            int8_t * d_s = (int8_t *) alloc_vram(out.device_id, gathered.size());
            if (d_s && hipMemcpy(d_s, gathered.data(), gathered.size(), hipMemcpyHostToDevice) == hipSuccess) {
                out.hadamard_signs_dev = d_s;
            }
        }
    }

    // Load companion *.scale tensor if present.
    if (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".weight") == 0) {
        const std::string sname = ti.name.substr(0, ti.name.size() - 7) + ".scale";
        if (const auto * sti = file.find_tensor(sname)) {
            const int64_t n_sc = sti->ne[0] * sti->ne[1] * sti->ne[2] * sti->ne[3];
            if (n_sc == 1 && sti->type == TensorType::F32) {
                float sc = 1.0f;
                if (file.read_tensor_slice(*sti, 0, &sc, sizeof(float))) out.tensor_scale = sc;
            }
        }
    }

    std::vector<uint8_t> host_buf;
    std::vector<uint8_t> swiz_buf;
    const uint8_t * mapped = (const uint8_t *) file.mapped_ptr(ti);
    const uint8_t * upload_ptr = nullptr;
    size_t slice_bytes = 0;
    bool already_swizzled = false;

    const bool want_swiz_r = allow_preswizzle && policy_.preswizzle_amd && ti.n_dims == 2 &&
        (ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
         ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
         ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
         ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
         ti.type == TensorType::Q6_0_ROCMFPX ||
         ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K);

    // Zero-CPU-preswizzle range gather for pre-swizzled tensors on disk!
    if (ti.is_preswizzled && want_swiz_r) {
        bool aligned16 = (shard_dim == 1 && tot_len >= 16);
        if (aligned16) {
            for (const auto & rg : ranges) {
                if ((rg.first % 16 != 0) || (rg.second % 16 != 0)) { aligned16 = false; break; }
            }
        }
        bool aligned_k = (shard_dim == 0 && ti.ne[1] >= 16);
        if (aligned_k) {
            for (const auto & rg : ranges) {
                if ((rg.first % tr.block_elems != 0) || (rg.second % tr.block_elems != 0)) { aligned_k = false; break; }
            }
        }
        if (aligned16) {
            const size_t rb = row_nbytes(ti.type, ti.ne[0]);
            out.ne[1]   = tot_len;
            slice_bytes = (size_t) tot_len * rb;
            host_buf.resize(slice_bytes);
            size_t dst_off = 0;
            for (const auto & rg : ranges) {
                const size_t nbytes_rg = (size_t) rg.second * rb;
                const size_t src_off   = (size_t) rg.first * rb;
                if (mapped) std::memcpy(host_buf.data() + dst_off, mapped + src_off, nbytes_rg);
                else if (!file.read_tensor_slice(ti, src_off, host_buf.data() + dst_off, nbytes_rg)) return false;
                dst_off += nbytes_rg;
            }
            upload_ptr = host_buf.data();
            already_swizzled = true;
        } else if (aligned_k) {
            const int64_t rows_pad = (ti.ne[1] + 15) & ~15ll;
            const int64_t n_tiles  = rows_pad / 16;
            const size_t tile_full = 16 * row_nbytes(ti.type, ti.ne[0]);
            const size_t tile_loc  = 16 * row_nbytes(ti.type, tot_len);
            out.ne[0]   = tot_len;
            slice_bytes = (size_t) n_tiles * tile_loc;
            host_buf.resize(slice_bytes);
            for (int64_t t = 0; t < n_tiles; ++t) {
                size_t dst_col = 0;
                for (const auto & rg : ranges) {
                    const size_t off_b = 16 * row_nbytes(ti.type, rg.first);
                    const size_t len_b = 16 * row_nbytes(ti.type, rg.second);
                    const size_t src_off = (size_t) t * tile_full + off_b;
                    if (mapped) std::memcpy(host_buf.data() + (size_t) t * tile_loc + dst_col, mapped + src_off, len_b);
                    else if (!file.read_tensor_slice(ti, src_off, host_buf.data() + (size_t) t * tile_loc + dst_col, len_b)) return false;
                    dst_col += len_b;
                }
            }
            upload_ptr = host_buf.data();
            already_swizzled = true;
        }
    }

    if (already_swizzled) {
        out.layout = WeightLayout::AMD_TILE16_SWIZ;
        ++stats_.preswizzled_tensors;
    } else {
        std::vector<uint8_t> unswiz_full;
        const uint8_t * src_base = mapped;
        if (ti.is_preswizzled) {
            std::vector<uint8_t> tmp_sw;
            const uint8_t * sw_p = mapped;
            if (!sw_p) {
                tmp_sw.resize(ti.nbytes);
                if (!file.read_tensor_slice(ti, 0, tmp_sw.data(), ti.nbytes)) return false;
                sw_p = tmp_sw.data();
            }
            const size_t rb = row_nbytes(ti.type, ti.ne[0]);
            unswiz_full.resize((size_t) ti.ne[1] * rb);
            unswizzle_tile16(sw_p, unswiz_full.data(), ti.type, ti.ne[1], ti.ne[0]);
            src_base = unswiz_full.data();
        }

        if (shard_dim == 1 && ti.n_dims == 2) {
            const size_t rb = row_nbytes(ti.type, ti.ne[0]);
            out.ne[1] = tot_len;
            slice_bytes = (size_t) tot_len * rb;
            host_buf.resize(slice_bytes);
            size_t dst_off = 0;
            for (const auto & rg : ranges) {
                const size_t nbytes_rg = (size_t) rg.second * rb;
                const size_t src_off   = (size_t) rg.first * rb;
                if (src_base) {
                    std::memcpy(host_buf.data() + dst_off, src_base + src_off, nbytes_rg);
                } else if (!file.read_tensor_slice(ti, src_off, host_buf.data() + dst_off, nbytes_rg)) {
                    return false;
                }
                dst_off += nbytes_rg;
            }
        } else if (shard_dim == 0 && ti.n_dims == 1) {
            const size_t eb = (ti.type == TensorType::F32) ? 4u : 2u;
            out.ne[0] = tot_len;
            slice_bytes = (size_t) tot_len * eb;
            host_buf.resize(slice_bytes);
            size_t dst_off = 0;
            for (const auto & rg : ranges) {
                const size_t nbytes_rg = (size_t) rg.second * eb;
                const size_t src_off   = (size_t) rg.first * eb;
                if (src_base) {
                    std::memcpy(host_buf.data() + dst_off, src_base + src_off, nbytes_rg);
                } else if (!file.read_tensor_slice(ti, src_off, host_buf.data() + dst_off, nbytes_rg)) {
                    return false;
                }
                dst_off += nbytes_rg;
            }
        } else if (shard_dim == 0 && ti.n_dims == 2) {
            for (const auto & rg : ranges) {
                if ((rg.first % tr.block_elems != 0) || (rg.second % tr.block_elems != 0)) return false;
            }
            const size_t rb_full  = row_nbytes(ti.type, ti.ne[0]);
            const size_t rb_local = row_nbytes(ti.type, tot_len);
            const int64_t n_rows  = ti.ne[1];
            out.ne[0] = tot_len;
            slice_bytes = (size_t) n_rows * rb_local;
            host_buf.resize(slice_bytes);
            for (int64_t r = 0; r < n_rows; ++r) {
                size_t dst_col = 0;
                for (const auto & rg : ranges) {
                    const size_t off_b = row_nbytes(ti.type, rg.first);
                    const size_t len_b = row_nbytes(ti.type, rg.second);
                    const size_t src_off = (size_t) r * rb_full + off_b;
                    if (src_base) {
                        std::memcpy(host_buf.data() + (size_t) r * rb_local + dst_col, src_base + src_off, len_b);
                    } else if (!file.read_tensor_slice(ti, src_off, host_buf.data() + (size_t) r * rb_local + dst_col, len_b)) {
                        return false;
                    }
                    dst_col += len_b;
                }
            }
        } else {
            return false;
        }

        upload_ptr = host_buf.data();
        if (want_swiz_r && out.ne[1] >= 16) {
            const size_t  rb       = row_nbytes(ti.type, out.ne[0]);
            const int64_t rows_pad = (out.ne[1] + 15) & ~15ll;
            slice_bytes = (size_t) rows_pad * rb;
            swiz_buf.resize(slice_bytes);
            preswizzle_tile16(host_buf.data(), swiz_buf.data(), ti.type, out.ne[1], out.ne[0]);
            upload_ptr = swiz_buf.data();
            out.layout = WeightLayout::AMD_TILE16_SWIZ;
            ++stats_.preswizzled_tensors;
        }
    }

    // Auto-upcast 1D norms/biases/scales/sinks and tiny conv/shexp-gate weights stored as BF16/F16
    // in Hugging Face safetensors to F32 (all RMSNorm / sink / router-bias / conv1d kernels expect F32!).
    const bool need_f32_upcast =
        (out.type == TensorType::BF16 || out.type == TensorType::F16) &&
        !allow_preswizzle &&
        (ti.n_dims == 1 ||
         ti.name.find("norm") != std::string::npos ||
         ti.name.find("ffn_gate_inp_shexp") != std::string::npos ||
         ti.name.find("ssm_conv1d") != std::string::npos ||
         ti.name.find("ple_conv1d") != std::string::npos ||
         (ti.name.find("ihc_") != std::string::npos &&
          (ti.name.find("scale") != std::string::npos || ti.name.find("base") != std::string::npos)));
    std::vector<float> f32_upcast;
    if (need_f32_upcast) {
        const size_t n_el = slice_bytes / 2;
        f32_upcast.resize(n_el);
        const uint16_t * src16 = (const uint16_t *) upload_ptr;
        if (out.type == TensorType::BF16) {
            for (size_t i = 0; i < n_el; ++i) f32_upcast[i] = bf16_to_f32_host(src16[i]);
        } else {
            for (size_t i = 0; i < n_el; ++i) f32_upcast[i] = fp16_to_f32_host(src16[i]);
        }
        upload_ptr  = (const uint8_t *) f32_upcast.data();
        slice_bytes = n_el * sizeof(float);
        out.type    = TensorType::F32;
    }

    out.nbytes = slice_bytes;
    const bool over_vram = (stats_.vram_bytes_per_gpu[dev_idx] + slice_bytes > vram_limit_per_gpu_[dev_idx]);
    if (force_host_ram || (over_vram && policy_.ram_offload_mb > 0)) {
        void * hp = alloc_pinned(slice_bytes);
        if (!hp) return false;
        std::memcpy(hp, upload_ptr, slice_bytes);
        out.ptr  = hp;
        out.tier = MemoryTier::HOST_RAM;
        return true;
    }
    void * dp = alloc_vram(out.device_id, slice_bytes);
    if (!dp) {
        void * hp = alloc_pinned(slice_bytes);
        if (!hp) return false;
        std::memcpy(hp, upload_ptr, slice_bytes);
        out.ptr  = hp;
        out.tier = MemoryTier::HOST_RAM;
        return true;
    }
    if (hipMemcpy(dp, upload_ptr, slice_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    out.ptr  = dp;
    out.tier = MemoryTier::VRAM;
    return true;
}

bool MemoryManager::prefetch_to_vram(const DeviceTensor & src, void * dst_vram, int rank) {
    if (src.tier != MemoryTier::HOST_RAM || !src.ptr || !dst_vram) return true;
    if (hipSetDevice(policy_.device_ids[rank]) != hipSuccess) return false;
    if (hipMemcpyAsync(dst_vram, src.ptr, src.nbytes, hipMemcpyHostToDevice, dma_streams_[rank]) != hipSuccess) {
        return false;
    }
    stats_.dma_prefetch_bytes += src.nbytes;
    return true;
}

} // namespace rocmfpx
