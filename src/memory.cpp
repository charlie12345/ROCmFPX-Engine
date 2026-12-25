#include "win_compat.h"

#include "rocmfpx/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_set>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace rocmfpx {

SsdRowCache::~SsdRowCache() {
    stop_pool();
    if (pool_) {
        fpx::aligned_free_bytes(pool_);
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
        fpx::aligned_free_bytes(pool_);
        pool_ = nullptr;
    }
    if (max_rows_ == 0) return false;
    const size_t total_bytes = max_rows_ * row_bytes_;
    // Wave 11J: SsdRowCache rows are ALWAYS read/dequantized on CPU -> MUST be CPU-cached RAM
    // (NOT hipHostMallocDefault WC memory, which slowed Q5_K Engram dequant by ~5-10x on ROCm!).
    pool_ = (uint8_t *) fpx::aligned_alloc_bytes(4096, total_bytes);
    if (!pool_) {
        return false;
    }
    if (fd_ >= 0) fpx::advise_random(fd_);
    index_.reserve(max_rows_ * 2);
    const int hw = (int) std::thread::hardware_concurrency();
    const int n_io = std::min(48, std::max(8, hw > 0 ? hw : 8));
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

    // Wave 11J: Sort large NVMe miss batches by ascending row_idx (file offset) for sequential LBA/extent reads!
    if (misses.size() >= 64) {
        std::sort(misses.begin(), misses.end(),
                  [](const MissReq & a, const MissReq & b) { return a.row_idx < b.row_idx; });
    }

    // Phase 2: Persistent zero-spawn work-stealing NVMe parallel pread (+ caller participates!).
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
    if (misses.size() >= 2048 && fd_ >= 0) {
        fpx::advise_dontneed(fd_, (int64_t) base_offset_, 0);
    }
}

// =============================================================================
// Wave 11B: 3-Tier MoEExpertCache (L1 VRAM -> L2 Bounded Host RAM -> L3 O_DIRECT NVMe)
// =============================================================================

MoEExpertCache::~MoEExpertCache() {
    destroy();
}

void MoEExpertCache::stop_io_pool() {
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
}

void MoEExpertCache::read_proj_l3(int layer_id, int32_t expert_id, int proj, uint8_t * dst,
                                  uint8_t * aligned_bounce, size_t bounce_cap) const {
    const auto & b = layers_[(size_t) layer_id];
    const size_t len = b.exp_bytes[proj];
    if (len == 0) return;
    const uint64_t abs_off = b.base_off[proj] + (uint64_t) (uint32_t) expert_id * (uint64_t) len;
    if (b.direct_io[proj] && aligned_bounce && len + 8192 <= bounce_cap) {
        const uint64_t al_off = abs_off & ~4095ULL;
        const size_t   lead   = (size_t) (abs_off - al_off);
        const size_t   al_len = (lead + len + 4095ULL) & ~4095ULL;
        size_t done = 0;
        while (done < al_len && done < lead + len) {
            const ssize_t r = fpx::pread_some(b.fd[proj], aligned_bounce + done, al_len - done, (int64_t) (al_off + done));
            if (r <= 0) break;
            done += (size_t) r;
        }
        std::memcpy(dst, aligned_bounce + lead, len);
    } else {
        size_t done = 0;
        while (done < len) {
            const ssize_t r = fpx::pread_some(b.fd[proj], dst + done, len - done, (int64_t) (abs_off + done));
            if (r <= 0) break;
            done += (size_t) r;
        }
    }
}

void MoEExpertCache::start_io_pool(int n_threads) {
    stop_io_pool();
    if (n_threads <= 0) return;
    size_t max_proj = 0;
    for (const auto & l : layers_) {
        for (int p = 0; p < 3; ++p) max_proj = std::max(max_proj, l.exp_bytes[p]);
    }
    const size_t bounce_cap = ((max_proj + 8192ULL + 4095ULL) & ~4095ULL);

    workers_.reserve((size_t) n_threads);
    for (int tw = 0; tw < n_threads; ++tw) {
        workers_.emplace_back([this, bounce_cap]() {
            uint8_t * bounce = (uint8_t *) fpx::aligned_alloc_bytes(4096, std::max<size_t>(4096, bounce_cap));
            uint64_t seen_gen = 0;
            for (;;) {
                const IoTask * tasks = nullptr;
                size_t cnt = 0;
                {
                    std::unique_lock<std::mutex> lk(pool_mtx_);
                    pool_cv_.wait(lk, [&]() { return stop_flag_ || cur_gen_ != seen_gen; });
                    if (stop_flag_) break;
                    seen_gen = cur_gen_;
                    tasks = cur_tasks_;
                    cnt   = cur_count_;
                }
                for (;;) {
                    const size_t j = cur_next_.fetch_add(1, std::memory_order_relaxed);
                    if (j >= cnt) break;
                    const IoTask & t = tasks[j];
                    if (t.kind == 1) {
                        // Per-projection parallel O_DIRECT NVMe read (3x QD per cold expert miss!)
                        // Writes to cached DDR5 L2 slot (when admitted) and mirrors write-only to H2D staging while L3-cache-hot!
                        // CPU NEVER reads from hipHostMalloc pinned staging (avoids ROCm WC uncached read penalty!).
                        read_proj_l3(t.layer_id, t.expert_id, t.proj, t.dst, bounce, bounce_cap);
                        if (t.dst_stage) {
                            std::memcpy(t.dst_stage, t.dst, t.nbytes);
                        }
                    } else {
                        // Parallel DDR5 memcpy (cached L2 RAM -> write-only H2D pinned staging)
                        std::memcpy(t.dst, t.src, t.nbytes);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mtx_);
                    if (--active_cnt_ == 0) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
            fpx::aligned_free_bytes(bounce);
        });
    }
}

void MoEExpertCache::dispatch_io_tasks(const std::vector<IoTask> & tasks) {
    if (tasks.empty()) return;
    if (tasks.size() == 1 && tasks[0].kind != 1) {
        std::memcpy(tasks[0].dst, tasks[0].src, tasks[0].nbytes);
        return;
    }
    if (workers_.empty()) {
        for (const auto & t : tasks) {
            if (t.kind == 1) read_proj_l3(t.layer_id, t.expert_id, t.proj, t.dst, nullptr, 0);
            else             std::memcpy(t.dst, t.src, t.nbytes);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        cur_tasks_  = tasks.data();
        cur_count_  = tasks.size();
        cur_next_.store(0, std::memory_order_relaxed);
        active_cnt_ = (int) workers_.size();
        ++cur_gen_;
    }
    pool_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool_mtx_);
        pool_done_cv_.wait(lk, [&]() { return active_cnt_ == 0; });
    }
}

bool MoEExpertCache::init(int device_id,
                          const std::vector<MoEExpertBacking> & layers,
                          size_t vram_l1_bytes,
                          size_t ram_l2_bytes,
                          size_t staging_slots,
                          int n_io_threads) {
    destroy();
    device_id_ = device_id;
    layers_    = layers;
    if (layers_.empty()) return false;

    const size_t n_layers = layers_.size();
    std::vector<size_t> layer_slot_b(n_layers, 0);
    size_t max_slot = 0;
    double sum_slot = 0.0;
    for (size_t l = 0; l < n_layers; ++l) {
        const size_t t = ((layers_[l].exp_bytes[0] + 63ULL) & ~63ULL) +
                         ((layers_[l].exp_bytes[1] + 63ULL) & ~63ULL) +
                         ((layers_[l].exp_bytes[2] + 63ULL) & ~63ULL);
        layer_slot_b[l] = (t + 4095ULL) & ~4095ULL;
        max_slot = std::max(max_slot, layer_slot_b[l]);
        sum_slot += (double) layer_slot_b[l];
    }
    if (max_slot == 0) return false;
    max_slot_bytes_ = max_slot;

    // Use exact per-layer compact packing when budget accommodates >= 8 experts/layer (eliminates mixed-UD waste!).
    // Otherwise (tiny test budgets) use a single shared partition across layers.
    per_layer_mode_ = (n_layers > 1) && (vram_l1_bytes / max_slot >= n_layers * 8ULL);
    const size_t n_parts = per_layer_mode_ ? n_layers : 1ULL;
    parts_.assign(n_parts, Partition{});

    size_t total_l1_bytes = 0, total_l2_bytes = 0;
    size_t total_l1_slots = 0, total_l2_slots = 0;
    size_t min_l1_part    = SIZE_MAX;

    if (!per_layer_mode_) {
        parts_[0].slot_bytes   = max_slot;
        parts_[0].l1_max_slots = vram_l1_bytes / max_slot;
        parts_[0].l2_max_slots = ram_l2_bytes  / max_slot;
        if (parts_[0].l1_max_slots == 0) return false;
        total_l1_slots = parts_[0].l1_max_slots;
        total_l2_slots = parts_[0].l2_max_slots;
        total_l1_bytes = total_l1_slots * max_slot;
        total_l2_bytes = total_l2_slots * max_slot;
        min_l1_part    = total_l1_slots;
    } else {
        for (size_t l = 0; l < n_layers; ++l) {
            const double w = (double) layer_slot_b[l] / sum_slot;
            parts_[l].slot_bytes   = layer_slot_b[l];
            parts_[l].l1_max_slots = std::max<size_t>(1, (size_t) ((double) vram_l1_bytes * w) / layer_slot_b[l]);
            parts_[l].l2_max_slots = (ram_l2_bytes > 0) ? ((size_t) ((double) ram_l2_bytes * w) / layer_slot_b[l]) : 0;
            total_l1_slots += parts_[l].l1_max_slots;
            total_l2_slots += parts_[l].l2_max_slots;
            total_l1_bytes += parts_[l].l1_max_slots * layer_slot_b[l];
            total_l2_bytes += parts_[l].l2_max_slots * layer_slot_b[l];
            min_l1_part = std::min(min_l1_part, parts_[l].l1_max_slots);
        }
    }

    stage_slots_ = std::max<size_t>(1, std::min(staging_slots, min_l1_part));

    if (hipSetDevice(device_id_) != hipSuccess) return false;
    if (hipMalloc(&vram_l1_pool_, total_l1_bytes) != hipSuccess) {
        vram_l1_pool_ = nullptr;
        destroy();
        return false;
    }
    for (int b = 0; b < 2; ++b) {
        if (hipHostMalloc(&stage_pinned_[b], stage_slots_ * max_slot_bytes_, hipHostMallocDefault) != hipSuccess) {
            stage_pinned_[b] = nullptr;
            destroy();
            return false;
        }
        bank_busy_[b] = false;
    }
    cur_bank_ = 0;
    if (total_l2_bytes > 0) {
        // Bounded normal aligned host RAM (NEVER mlocked, NEVER hipHostRegistered -> desktop-safe!)
        ram_l2_pool_ = (uint8_t *) fpx::aligned_alloc_bytes(4096, total_l2_bytes);
        if (!ram_l2_pool_) {
            destroy();
            return false;
        }
    }
    if (hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&comp_event_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&bank_event_[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&bank_event_[1], hipEventDisableTiming) != hipSuccess) {
        destroy();
        return false;
    }

    size_t v_off = 0, r_off = 0;
    for (auto & pt : parts_) {
        pt.vram_base = vram_l1_pool_ + v_off;
        v_off += pt.l1_max_slots * pt.slot_bytes;
        pt.l1_idx.reserve(pt.l1_max_slots * 2 + 8);
        pt.freq.reserve(512);
        if (pt.l2_max_slots > 0 && ram_l2_pool_) {
            pt.ram_base = ram_l2_pool_ + r_off;
            r_off += pt.l2_max_slots * pt.slot_bytes;
            pt.l2_idx.reserve(pt.l2_max_slots * 2 + 8);
        }
    }

    stats_ = MoEExpertCacheStats{};
    stats_.l1_capacity_slots = total_l1_slots;
    stats_.l2_capacity_slots = total_l2_slots;
    stats_.slot_bytes        = total_l1_bytes / std::max<size_t>(1, total_l1_slots);

    const int hw = (int) std::thread::hardware_concurrency();
    const int n_thr = (n_io_threads > 0) ? n_io_threads : std::min(16, std::max(4, hw > 0 ? hw : 8));
    start_io_pool(n_thr);
    return true;
}

void MoEExpertCache::destroy() {
    stop_io_pool();
    (void) hipSetDevice(device_id_);
    if (dma_stream_) { (void) hipStreamSynchronize(dma_stream_); }
    for (int b = 0; b < 2; ++b) {
        if (bank_event_[b])       { (void) hipEventDestroy(bank_event_[b]);       bank_event_[b] = nullptr; }
        if (ring_comp_ev_[b])     { (void) hipEventDestroy(ring_comp_ev_[b]);     ring_comp_ev_[b] = nullptr; }
        if (stage_pinned_[b])     { (void) hipHostFree(stage_pinned_[b]);         stage_pinned_[b] = nullptr; }
        if (vram_stream_ring_[b]) { (void) hipFree(vram_stream_ring_[b]);         vram_stream_ring_[b] = nullptr; }
        bank_busy_[b]      = false;
        ring_comp_armed_[b] = false;
    }
    last_ring_bank_ = -1;
    exclusive_mode_ = false;
    excl_l1_ptr_.clear();
    excl_l2_ptr_.clear();
    excl_freq_.clear();
    excl_l1_used_.clear();
    excl_l2_used_.clear();
    if (swap_bounce_) {
        fpx::aligned_free_bytes(swap_bounce_);
        swap_bounce_ = nullptr;
    }
    if (comp_event_) { (void) hipEventDestroy(comp_event_);  comp_event_ = nullptr; }
    if (dma_stream_) { (void) hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (vram_l1_pool_) {
        (void) hipFree(vram_l1_pool_);
        vram_l1_pool_ = nullptr;
    }
    if (!l2_reg_chunks_.empty()) {
        for (const auto & c : l2_reg_chunks_) {
            if (c.host_ptr) (void) hipHostUnregister(c.host_ptr);
        }
        l2_reg_chunks_.clear();
    }
    if (ram_l2_pool_) {
        fpx::aligned_free_bytes(ram_l2_pool_);
        ram_l2_pool_ = nullptr;
    }
    l2_pool_bytes_ = 0;
    parts_.clear();
    cur_bank_ = 0;
}

void MoEExpertCache::reset_stats() {
    const size_t l1c = stats_.l1_capacity_slots;
    const size_t l2c = stats_.l2_capacity_slots;
    const size_t sb  = stats_.slot_bytes;
    stats_ = MoEExpertCacheStats{};
    stats_.l1_capacity_slots = l1c;
    stats_.l2_capacity_slots = l2c;
    stats_.slot_bytes        = sb;
}

bool MoEExpertCache::fetch_experts(int layer_id,
                                   const int32_t * expert_ids,
                                   size_t n_experts,
                                   hipStream_t compute_stream,
                                   MoEExpertPtrs * out_ptrs,
                                   bool skip_freq_inc) {
    if (n_experts == 0) return true;
    if (layer_id < 0 || (size_t) layer_id >= layers_.size()) return false;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const size_t tot_bytes = off2 + ((b.exp_bytes[2] + 63ULL) & ~63ULL);

    // Wave 11C Fast Path: Zero-Duplication Exclusive Tiering (O(1) flat-array lookup + double-buffered ring!)
    if (exclusive_mode_) {
        const auto & l1_row = excl_l1_ptr_[(size_t) layer_id];
        const auto & l2_row = excl_l2_ptr_[(size_t) layer_id];
        auto & freq_row     = excl_freq_[(size_t) layer_id];
        uint8_t * resolved_base[64];
        std::vector<uint8_t *> resolved_vec;
        uint8_t ** res_ptr = (n_experts <= 64) ? resolved_base : (resolved_vec.assign(n_experts, nullptr), resolved_vec.data());

        int32_t uniq_miss[64];
        size_t  n_miss = 0;
        uint8_t miss_idx_for_i[64];

        for (size_t i = 0; i < n_experts; ++i) {
            const int32_t eid = expert_ids[i];
            if (!skip_freq_inc && eid >= 0 && eid < excl_n_experts_) {
                ++freq_row[(size_t) eid];
            }
            uint8_t * p1 = (eid >= 0 && eid < excl_n_experts_) ? l1_row[(size_t) eid] : nullptr;
            if (p1) {
                ++stats_.l1_hits;
                res_ptr[i] = p1;
            } else {
                res_ptr[i] = nullptr;
                size_t found = n_miss;
                for (size_t u = 0; u < n_miss; ++u) {
                    if (uniq_miss[u] == eid) { found = u; break; }
                }
                if (found == n_miss) {
                    if (n_miss >= excl_ring_slots_) return false;
                    uniq_miss[n_miss++] = eid;
                }
                if (i < 64) miss_idx_for_i[i] = (uint8_t) found;
            }
        }

        if (n_miss > 0) {
            (void) hipSetDevice(device_id_);
            // Mark previous layer's ring bank as done on compute_stream (FIFO after prev layer MoE!)
            if (compute_stream && last_ring_bank_ >= 0) {
                (void) hipEventRecord(ring_comp_ev_[last_ring_bank_], compute_stream);
                ring_comp_armed_[last_ring_bank_] = true;
            }
            const int bank = cur_bank_;
            cur_bank_ ^= 1;
            if (bank_busy_[bank]) {
                (void) hipEventSynchronize(bank_event_[bank]);
                bank_busy_[bank] = false;
            }
            if (compute_stream && ring_comp_armed_[bank]) {
                (void) hipStreamWaitEvent(dma_stream_, ring_comp_ev_[bank], 0);
                ring_comp_armed_[bank] = false;
            }

            uint8_t * stage_base = stage_pinned_[bank];
            uint8_t * ring_base  = vram_stream_ring_[bank];
            std::vector<IoTask> l3_tasks;
            struct DirectH2D { uint8_t * dst; const uint8_t * src; size_t nbytes; };
            std::vector<DirectH2D> l2_copies;
            std::vector<DirectH2D> l3_copies;
            l2_copies.reserve(n_miss);
            l3_copies.reserve(n_miss);

            for (size_t m = 0; m < n_miss; ++m) {
                const int32_t eid = uniq_miss[m];
                uint8_t * dst_ring = ring_base + m * max_slot_bytes_;
                uint8_t * p2 = (eid >= 0 && eid < excl_n_experts_) ? l2_row[(size_t) eid] : nullptr;
                if (p2) {
                    ++stats_.l2_hits;
                    stats_.l2_to_l1_bytes += tot_bytes;
                    // Direct PCIe Gen5 H2D from DDR5 L2 RAM -> VRAM (0 CPU WC staging copy!)
                    l2_copies.push_back({ dst_ring, p2, tot_bytes });
                } else {
                    ++stats_.l3_misses;
                    stats_.l3_nvme_bytes  += tot_bytes;
                    stats_.l2_to_l1_bytes += tot_bytes;
                    uint8_t * dst_stage = stage_base + m * max_slot_bytes_;
                    const size_t p_offs[3] = { 0, off1, off2 };
                    for (int p = 0; p < 3; ++p) {
                        if (b.exp_bytes[p] > 0) {
                            l3_tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_stage + p_offs[p], nullptr, b.exp_bytes[p] });
                        }
                    }
                    l3_copies.push_back({ dst_ring, dst_stage, tot_bytes });
                }
            }

            // 1. Launch direct PCIe Gen5 H2D for all L2 RAM hits FIRST
            if (!l2_copies.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                for (const auto & cp : l2_copies) {
                    (void) hipMemcpyAsync(cp.dst, cp.src, cp.nbytes, hipMemcpyHostToDevice, dma_stream_);
                }
                const auto t1 = std::chrono::steady_clock::now();
                stats_.l2_dma_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            // 2. Only read NVMe via O_DIRECT + stage_pinned_ for true L3 misses!
            if (!l3_tasks.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                dispatch_io_tasks(l3_tasks);
                const auto t1 = std::chrono::steady_clock::now();
                stats_.l3_io_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                for (const auto & cp : l3_copies) {
                    (void) hipMemcpyAsync(cp.dst, cp.src, cp.nbytes, hipMemcpyHostToDevice, dma_stream_);
                }
            }

            (void) hipEventRecord(bank_event_[bank], dma_stream_);
            bank_busy_[bank] = true;
            last_ring_bank_  = bank;

            if (compute_stream) {
                (void) hipStreamWaitEvent(compute_stream, bank_event_[bank], 0);
            } else {
                (void) hipEventSynchronize(bank_event_[bank]);
                bank_busy_[bank] = false;
            }

            for (size_t i = 0; i < n_experts; ++i) {
                if (!res_ptr[i]) {
                    size_t m = 0;
                    if (i < 64) {
                        m = miss_idx_for_i[i];
                    } else {
                        for (size_t u = 0; u < n_miss; ++u) {
                            if (uniq_miss[u] == expert_ids[i]) { m = u; break; }
                        }
                    }
                    res_ptr[i] = ring_base + m * max_slot_bytes_;
                }
            }
        }

        for (size_t i = 0; i < n_experts; ++i) {
            uint8_t * base = res_ptr[i];
            out_ptrs[i].gate = base;
            out_ptrs[i].up   = base + off1;
            out_ptrs[i].down = base + off2;
        }
        return true;
    }

    auto & pt = parts_[per_layer_mode_ ? (size_t) layer_id : 0ULL];

    auto get_freq = [&](uint64_t key) -> uint16_t {
        auto it = pt.freq.find(key);
        return (it != pt.freq.end()) ? it->second : (uint16_t) 0;
    };

    // Update scan-resistant TinyLFU frequency counters (with periodic halving for smooth topic adaptation).
    pt.access_clock += n_experts;
    if (pt.access_clock >= 16384ULL) {
        pt.access_clock = 0;
        for (auto & kv : pt.freq) kv.second = (uint16_t) (kv.second >> 1);
    }

    // Phase 1: Deduplicate requested experts, update freq, and pin all L1 hits to front of l1_lru BEFORE any eviction!
    std::vector<int32_t> uniq_miss;
    uniq_miss.reserve(n_experts);
    std::vector<uint8_t *> resolved_base(n_experts, nullptr);
    std::unordered_map<int32_t, size_t> miss_pos;
    std::unordered_map<uint64_t, uint8_t> batch_keys;
    miss_pos.reserve(n_experts * 2);
    batch_keys.reserve(n_experts * 2);

    size_t uniq_l1_hits = 0;
    for (size_t i = 0; i < n_experts; ++i) {
        const int32_t eid  = expert_ids[i];
        const uint64_t key = make_key(layer_id, eid);
        uint16_t & f = pt.freq[key];
        if (f < 65535u) ++f;
        auto bk_it = batch_keys.find(key);
        if (bk_it == batch_keys.end()) {
            bk_it = batch_keys.emplace(key, (uint8_t) 1).first;
        }

        auto it1 = pt.l1_idx.find(key);
        if (it1 != pt.l1_idx.end()) {
            ++stats_.l1_hits;
            pt.l1_lru.splice(pt.l1_lru.begin(), pt.l1_lru, it1->second);
            resolved_base[i] = pt.vram_base + it1->second->slot * pt.slot_bytes;
            if (bk_it->second == 1) { bk_it->second = 2; ++uniq_l1_hits; }
        } else {
            if (miss_pos.find(eid) == miss_pos.end()) {
                miss_pos[eid] = uniq_miss.size();
                uniq_miss.push_back(eid);
            }
        }
    }

    // Helper: pick minimum-frequency victim among bottom `window` entries of an LRU list (skipping protected keys).
    auto pick_victim = [&](std::list<LruEntry> & lru, size_t window, bool skip_batch) -> std::list<LruEntry>::iterator {
        auto it = std::prev(lru.end());
        auto best = lru.end();
        uint16_t best_f = UINT16_MAX;
        size_t scanned = 0;
        for (;;) {
            if (!skip_batch || batch_keys.find(it->key) == batch_keys.end()) {
                const uint16_t fv = get_freq(it->key);
                if (best == lru.end() || fv < best_f) {
                    best = it;
                    best_f = fv;
                    if (fv <= 1) break; // Coldest possible one-hit tail slot — stop immediately!
                }
                if (++scanned >= window) break;
            }
            if (it == lru.begin()) break;
            --it;
        }
        return best;
    };

    // Helper: pick L2 victim among bottom `window` entries — L1-RESIDENT-FIRST RECLAMATION (Zero-D2H)!
    // Reclaims redundant L2 copies of permanently-hot L1 experts (freq >= 4) FIRST to unlock near-exclusive
    // L1+L2 capacity (~94 GiB unique) with ZERO PCIe D2H and ZERO CPU-GPU sync stalls!
    auto pick_l2_victim = [&](size_t window, const std::unordered_set<uint64_t> & skip_keys,
                              bool & out_is_l1_dup) -> std::list<LruEntry>::iterator {
        out_is_l1_dup = false;
        if (pt.l2_lru.empty()) return pt.l2_lru.end();
        auto it = std::prev(pt.l2_lru.end());
        auto best_non_dup = pt.l2_lru.end();
        uint16_t best_f = UINT16_MAX;
        size_t scanned = 0;
        for (;;) {
            if (batch_keys.find(it->key) == batch_keys.end() && skip_keys.find(it->key) == skip_keys.end()) {
                const uint16_t fv = get_freq(it->key);
                // Priority 1: Permanently-hot expert already pinned in L1 VRAM -> reclaim redundant L2 slot (ZERO D2H!)
                if (fv >= 4 && pt.l1_idx.find(it->key) != pt.l1_idx.end()) {
                    out_is_l1_dup = true;
                    return it;
                }
                if (best_non_dup == pt.l2_lru.end() || fv < best_f) {
                    best_non_dup = it;
                    best_f = fv;
                }
                if (++scanned >= window) break;
            }
            if (it == pt.l2_lru.begin()) break;
            --it;
        }
        return best_non_dup;
    };

    // Phase 2: Resolve all unique L1 misses with Zero-WC-Read, Zero-D2H, W-TinyLFU + 3x Parallel O_DIRECT!
    int last_dma_bank = -1;
    std::vector<uint64_t> demote_l1_tail; // Newly loaded cold scans demoted to L1 tail after batch completes

    if (!uniq_miss.empty()) {
        if (uniq_l1_hits + uniq_miss.size() > pt.l1_max_slots) return false;
        (void) hipSetDevice(device_id_);

        // Process L2 hits BEFORE L3 misses so L3 insertions never evict an unread L2 hit in multi-chunk batches.
        if (pt.l2_max_slots > 0 && uniq_miss.size() > 1) {
            std::stable_partition(uniq_miss.begin(), uniq_miss.end(), [&](int32_t eid) {
                return pt.l2_idx.find(make_key(layer_id, eid)) != pt.l2_idx.end();
            });
            for (size_t i = 0; i < uniq_miss.size(); ++i) miss_pos[uniq_miss[i]] = i;
        }

        std::vector<uint8_t *> miss_l1_ptrs(uniq_miss.size(), nullptr);

        // Wait until compute_stream finishes any prior work reading L1 victim slots before H2D overwrites L1!
        if (compute_stream) {
            (void) hipEventRecord(comp_event_, compute_stream);
            (void) hipStreamWaitEvent(dma_stream_, comp_event_, 0);
        }

        struct H2DMove {
            uint8_t * dst_l1;
            uint8_t * src_stage;
            size_t    nbytes;
        };

        for (size_t chunk_off = 0; chunk_off < uniq_miss.size(); chunk_off += stage_slots_) {
            const size_t chunk_n = std::min(stage_slots_, uniq_miss.size() - chunk_off);
            const int bank = cur_bank_;
            cur_bank_ ^= 1;
            if (bank_busy_[bank]) {
                (void) hipEventSynchronize(bank_event_[bank]);
                bank_busy_[bank] = false;
            }
            uint8_t * bank_base = stage_pinned_[bank];

            std::vector<IoTask>  stage_tasks;
            std::vector<H2DMove> h2d_moves;
            std::unordered_set<uint64_t> chunk_l2_pins;
            stage_tasks.reserve(chunk_n * 3);
            h2d_moves.reserve(chunk_n);
            bool has_l3 = false;

            for (size_t ci = 0; ci < chunk_n; ++ci) {
                const int32_t eid    = uniq_miss[chunk_off + ci];
                const uint64_t key   = make_key(layer_id, eid);
                const uint16_t new_f = get_freq(key);

                // Step A: Claim an L1 VRAM slot (free or TinyLFU-LRU tail victim).
                size_t l1_slot = 0;
                if (pt.l1_used < pt.l1_max_slots) {
                    l1_slot = pt.l1_used++;
                    pt.l1_lru.push_front({ key, l1_slot });
                    pt.l1_idx[key] = pt.l1_lru.begin();
                } else {
                    auto vic = pick_victim(pt.l1_lru, 24, /*skip_batch=*/true);
                    if (vic == pt.l1_lru.end()) return false;
                    l1_slot = vic->slot;
                    const uint64_t evicted_key = vic->key;
                    const uint16_t evicted_f   = get_freq(evicted_key);
                    pt.l1_idx.erase(evicted_key);
                    // Protect evicted L1 expert in L2 MRU if still mirrored there!
                    auto ev2 = pt.l2_idx.find(evicted_key);
                    if (ev2 != pt.l2_idx.end()) {
                        pt.l2_lru.splice(pt.l2_lru.begin(), pt.l2_lru, ev2->second);
                    }
                    vic->key = key;
                    pt.l1_lru.splice(pt.l1_lru.begin(), pt.l1_lru, vic);
                    pt.l1_idx[key] = pt.l1_lru.begin();
                    if (new_f < evicted_f) {
                        demote_l1_tail.push_back(key);
                    }
                }
                uint8_t * dst_l1    = pt.vram_base + l1_slot * pt.slot_bytes;
                uint8_t * dst_stage = bank_base + ci * max_slot_bytes_;
                miss_l1_ptrs[chunk_off + ci] = dst_l1;

                // Step B: Check L2 RAM (cached DDR5 -> write-only H2D staging)!
                auto it2 = (pt.l2_max_slots > 0) ? pt.l2_idx.find(key) : pt.l2_idx.end();
                if (it2 != pt.l2_idx.end()) {
                    ++stats_.l2_hits;
                    stats_.l2_to_l1_bytes += tot_bytes;
                    uint8_t * src_l2 = pt.ram_base + it2->second->slot * pt.slot_bytes;
                    stage_tasks.push_back({ 0, -1, eid, 0, src_l2, dst_stage, nullptr, tot_bytes });
                    chunk_l2_pins.insert(key);
                    // Now resident in L1 -> move duplicate L2 entry toward tail so permanently-hot L1 slots can be reclaimed!
                    pt.l2_lru.splice(pt.l2_lru.end(), pt.l2_lru, it2->second);
                } else {
                    ++stats_.l3_misses;
                    stats_.l3_nvme_bytes  += tot_bytes;
                    stats_.l2_to_l1_bytes += tot_bytes;
                    has_l3 = true;

                    // Decide L2 admission BEFORE reading NVMe so O_DIRECT lands in CACHED DDR5 RAM (`dst_l2`),
                    // then mirrors write-only to `dst_stage` while L3-cache-hot (ZERO CPU reads from WC pinned memory!).
                    uint8_t * dst_l2 = nullptr;
                    if (pt.l2_max_slots > 0) {
                        if (pt.l2_used < pt.l2_max_slots) {
                            const size_t l2_slot = pt.l2_used++;
                            pt.l2_lru.push_front({ key, l2_slot });
                            pt.l2_idx[key] = pt.l2_lru.begin();
                            dst_l2 = pt.ram_base + l2_slot * pt.slot_bytes;
                            chunk_l2_pins.insert(key);
                        } else {
                            bool is_l1_dup = false;
                            auto vic2 = pick_l2_victim(48, chunk_l2_pins, is_l1_dup);
                            if (vic2 != pt.l2_lru.end() && (is_l1_dup || new_f >= get_freq(vic2->key))) {
                                const size_t l2_slot = vic2->slot;
                                pt.l2_idx.erase(vic2->key);
                                vic2->key = key;
                                pt.l2_lru.splice(pt.l2_lru.begin(), pt.l2_lru, vic2);
                                pt.l2_idx[key] = pt.l2_lru.begin();
                                dst_l2 = pt.ram_base + l2_slot * pt.slot_bytes;
                                chunk_l2_pins.insert(key);
                            }
                        }
                    }

                    const size_t p_offs[3] = { 0, off1, off2 };
                    for (int p = 0; p < 3; ++p) {
                        if (b.exp_bytes[p] > 0) {
                            if (dst_l2) {
                                stage_tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_l2 + p_offs[p], dst_stage + p_offs[p], b.exp_bytes[p] });
                            } else {
                                stage_tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_stage + p_offs[p], nullptr, b.exp_bytes[p] });
                            }
                        }
                    }
                }
                h2d_moves.push_back({ dst_l1, dst_stage, tot_bytes });
            }

            // Single parallel work-stealing dispatch: L2->stage memcpy + 3x per-projection O_DIRECT NVMe reads!
            const auto t0 = std::chrono::steady_clock::now();
            dispatch_io_tasks(stage_tasks);
            const auto t1 = std::chrono::steady_clock::now();
            const double io_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (has_l3) stats_.l3_io_ms  += io_ms;
            else        stats_.l2_dma_ms += io_ms;

            // Launch async H2D DMAs on dma_stream_ (ZERO CPU-GPU sync stall, ZERO D2H!)
            for (const auto & mv : h2d_moves) {
                (void) hipMemcpyAsync(mv.dst_l1, mv.src_stage, mv.nbytes, hipMemcpyHostToDevice, dma_stream_);
            }
            (void) hipEventRecord(bank_event_[bank], dma_stream_);
            bank_busy_[bank] = true;
            last_dma_bank = bank;
        }

        // Demote cold one-hit scans to L1 tail so future misses reuse tail slots instead of evicting hot experts!
        for (uint64_t k : demote_l1_tail) {
            auto it = pt.l1_idx.find(k);
            if (it != pt.l1_idx.end()) {
                pt.l1_lru.splice(pt.l1_lru.end(), pt.l1_lru, it->second);
            }
        }

        // Fill resolved_base for every miss (including duplicates in the batch!)
        for (size_t i = 0; i < n_experts; ++i) {
            if (!resolved_base[i]) {
                resolved_base[i] = miss_l1_ptrs[miss_pos[expert_ids[i]]];
            }
        }
    }

    if (last_dma_bank >= 0) {
        if (compute_stream) {
            (void) hipStreamWaitEvent(compute_stream, bank_event_[last_dma_bank], 0);
        } else {
            (void) hipEventSynchronize(bank_event_[last_dma_bank]);
            bank_busy_[last_dma_bank] = false;
        }
    }

    for (size_t i = 0; i < n_experts; ++i) {
        uint8_t * base = resolved_base[i];
        out_ptrs[i].gate = base;
        out_ptrs[i].up   = base + off1;
        out_ptrs[i].down = base + off2;
    }
    return true;
}

size_t MoEExpertCache::l1_capacity_for_layer(int layer_id) const {
    if (parts_.empty() || layer_id < 0 || (size_t) layer_id >= layers_.size()) return 0;
    return parts_[per_layer_mode_ ? (size_t) layer_id : 0ULL].l1_max_slots;
}

size_t MoEExpertCache::l2_capacity_for_layer(int layer_id) const {
    if (parts_.empty() || layer_id < 0 || (size_t) layer_id >= layers_.size()) return 0;
    return parts_[per_layer_mode_ ? (size_t) layer_id : 0ULL].l2_max_slots;
}

bool MoEExpertCache::init_exclusive(int device_id,
                                    const std::vector<MoEExpertBacking> & layers,
                                    int n_experts_total,
                                    int32_t exp_start,
                                    int32_t exp_end,
                                    size_t vram_l1_bytes,
                                    size_t ram_l2_bytes,
                                    size_t stream_ring_slots,
                                    int n_io_threads) {
    destroy();
    if (layers.empty() || n_experts_total <= 0 || exp_start >= exp_end) return false;
    device_id_      = device_id;
    layers_         = layers;
    exclusive_mode_ = true;
    per_layer_mode_ = true;
    excl_n_experts_ = n_experts_total;
    excl_exp_start_ = exp_start;
    excl_exp_end_   = exp_end;

    const size_t n_layers = layers_.size();
    const size_t n_owned  = (size_t) (exp_end - exp_start);
    std::vector<size_t> layer_slot_b(n_layers, 0);
    max_slot_bytes_ = 0;
    double sum_slot_b = 0.0;
    for (size_t l = 0; l < n_layers; ++l) {
        const auto & b = layers_[l];
        const size_t sb = ((b.exp_bytes[0] + 63ULL) & ~63ULL)
                        + ((b.exp_bytes[1] + 63ULL) & ~63ULL)
                        + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
        if (sb == 0) return false;
        layer_slot_b[l] = sb;
        max_slot_bytes_ = std::max(max_slot_bytes_, sb);
        sum_slot_b += (double) sb;
    }

    excl_ring_slots_ = std::max<size_t>(16, stream_ring_slots);
    stage_slots_     = excl_ring_slots_;
    const size_t ring_bytes_total = 2ULL * excl_ring_slots_ * max_slot_bytes_;
    const size_t pin_vram_budget  = (vram_l1_bytes > ring_bytes_total) ? (vram_l1_bytes - ring_bytes_total) : 0ULL;

    parts_.resize(n_layers);
    size_t total_l1_slots = 0, total_l2_slots = 0;
    size_t total_l1_bytes = 0, total_l2_bytes = 0;

    for (size_t l = 0; l < n_layers; ++l) {
        const double w = (double) layer_slot_b[l] / std::max(1.0, sum_slot_b);
        parts_[l].slot_bytes   = layer_slot_b[l];
        const size_t l1_s = std::min(n_owned, (size_t) ((double) pin_vram_budget * w) / layer_slot_b[l]);
        const size_t rem_after_l1 = (n_owned > l1_s) ? (n_owned - l1_s) : 0ULL;
        const size_t l2_s = std::min(rem_after_l1, (size_t) ((double) ram_l2_bytes * w) / layer_slot_b[l]);
        parts_[l].l1_max_slots = l1_s;
        parts_[l].l2_max_slots = l2_s;
        const size_t part_l2_b = (l2_s * layer_slot_b[l] + 4095ull) & ~4095ull;
        parts_[l].ram_bytes    = part_l2_b;
        parts_[l].ram_dev_base = nullptr;
        total_l1_slots += l1_s;
        total_l2_slots += l2_s;
        total_l1_bytes += l1_s * layer_slot_b[l];
        total_l2_bytes += part_l2_b;
    }

    if (hipSetDevice(device_id_) != hipSuccess) return false;
    if (total_l1_bytes > 0) {
        if (hipMalloc(&vram_l1_pool_, total_l1_bytes) != hipSuccess) {
            vram_l1_pool_ = nullptr;
            destroy();
            return false;
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (hipMalloc(&vram_stream_ring_[b], excl_ring_slots_ * max_slot_bytes_) != hipSuccess ||
            hipHostMalloc(&stage_pinned_[b], excl_ring_slots_ * max_slot_bytes_, hipHostMallocDefault) != hipSuccess) {
            destroy();
            return false;
        }
        bank_busy_[b]      = false;
        ring_comp_armed_[b] = false;
    }
    if (total_l2_bytes > 0) {
        const size_t align2m = 2ull * 1024 * 1024;
        const size_t padded_l2 = (total_l2_bytes + align2m - 1ull) & ~(align2m - 1ull);
        ram_l2_pool_ = (uint8_t *) fpx::aligned_alloc_bytes(align2m, padded_l2);
        if (!ram_l2_pool_) {
            destroy();
            return false;
        }
        l2_pool_bytes_ = padded_l2;
#if defined(__linux__)
        // Avoid MADV_HUGEPAGE on large 40-92 GiB L2 pools: under Linux defrag=[madvise], synchronous 2 MiB THP
        // compaction stalls fault/DMA threads by 2-6x when RAM is fragmented; sequential 7.6 MB expert reads
        // already saturate DDR5 bandwidth cleanly on 4 KB pages with zero compaction stalls!
        (void) madvise(ram_l2_pool_, padded_l2, MADV_NOHUGEPAGE);
#endif
    }
    swap_bounce_ = (uint8_t *) fpx::aligned_alloc_bytes(4096, max_slot_bytes_);
    if (hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&comp_event_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&bank_event_[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&bank_event_[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ring_comp_ev_[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ring_comp_ev_[1], hipEventDisableTiming) != hipSuccess) {
        destroy();
        return false;
    }

    size_t v_off = 0, r_off = 0;
    for (auto & pt : parts_) {
        pt.vram_base    = (pt.l1_max_slots > 0 && vram_l1_pool_) ? (vram_l1_pool_ + v_off) : nullptr;
        v_off += pt.l1_max_slots * pt.slot_bytes;
        pt.ram_base     = (pt.l2_max_slots > 0 && ram_l2_pool_)  ? (ram_l2_pool_ + r_off)  : nullptr;
        pt.ram_dev_base = nullptr;
        r_off += pt.ram_bytes;
    }

    excl_l1_ptr_.assign(n_layers, std::vector<uint8_t *>((size_t) n_experts_total, nullptr));
    excl_l2_ptr_.assign(n_layers, std::vector<uint8_t *>((size_t) n_experts_total, nullptr));
    excl_freq_.assign(n_layers, std::vector<uint32_t>((size_t) n_experts_total, 0u));
    excl_l1_used_.assign(n_layers, 0);
    excl_l2_used_.assign(n_layers, 0);
    cur_bank_       = 0;
    last_ring_bank_ = -1;

    stats_ = MoEExpertCacheStats{};
    stats_.l1_capacity_slots = total_l1_slots;
    stats_.l2_capacity_slots = total_l2_slots;
    stats_.slot_bytes        = max_slot_bytes_;

    const int hw = (int) std::thread::hardware_concurrency();
    const int n_thr = (n_io_threads > 0) ? n_io_threads : std::min(16, std::max(4, hw > 0 ? hw : 8));
    start_io_pool(n_thr);
    return true;
}

bool MoEExpertCache::preload_layer_exclusive(int layer_id, int32_t exp_start, int32_t exp_end,
                                             const std::vector<int32_t> * priority_eids) {
    if (!exclusive_mode_ || layer_id < 0 || (size_t) layer_id >= layers_.size() || exp_start >= exp_end) return true;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const size_t tot_bytes = off2 + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
    auto & pt = parts_[(size_t) layer_id];

    std::vector<int32_t> order;
    if (priority_eids && !priority_eids->empty()) {
        order = *priority_eids;
    } else {
        order.reserve((size_t) (exp_end - exp_start));
        for (int32_t e = exp_start; e < exp_end; ++e) order.push_back(e);
    }

    const size_t p_offs[3] = { 0, off1, off2 };
    std::vector<IoTask> tasks;
    tasks.reserve(64 * 3);

    size_t idx = 0;
    // Phase 1: Load first l1_max_slots experts (hottest first when priority_eids set) EXCLUSIVELY into permanent L1 VRAM!
    (void) hipSetDevice(device_id_);
    while (idx < order.size() && excl_l1_used_[(size_t) layer_id] < pt.l1_max_slots) {
        const size_t rem_l1 = pt.l1_max_slots - excl_l1_used_[(size_t) layer_id];
        const size_t cnt = std::min({ excl_ring_slots_, rem_l1, order.size() - idx });
        const int bank = cur_bank_;
        cur_bank_ ^= 1;
        if (bank_busy_[bank]) {
            (void) hipEventSynchronize(bank_event_[bank]);
            bank_busy_[bank] = false;
        }
        uint8_t * bank_base = stage_pinned_[bank];
        tasks.clear();
        struct H2DMv { uint8_t * dst; uint8_t * src; size_t n; };
        std::vector<H2DMv> moves;
        moves.reserve(cnt);
        for (size_t ci = 0; ci < cnt; ++ci, ++idx) {
            const int32_t eid = order[idx];
            const size_t sl = excl_l1_used_[(size_t) layer_id]++;
            uint8_t * dst_vram  = pt.vram_base + sl * pt.slot_bytes;
            uint8_t * dst_stage = bank_base + ci * max_slot_bytes_;
            excl_l1_ptr_[(size_t) layer_id][(size_t) eid] = dst_vram;
            moves.push_back({ dst_vram, dst_stage, tot_bytes });
            for (int p = 0; p < 3; ++p) {
                if (b.exp_bytes[p] > 0) {
                    tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_stage + p_offs[p], nullptr, b.exp_bytes[p] });
                }
            }
        }
        if (!tasks.empty()) dispatch_io_tasks(tasks);
        for (const auto & mv : moves) {
            (void) hipMemcpyAsync(mv.dst, mv.src, mv.n, hipMemcpyHostToDevice, dma_stream_);
        }
        (void) hipEventRecord(bank_event_[bank], dma_stream_);
        bank_busy_[bank] = true;
    }
    if (dma_stream_) {
        (void) hipStreamSynchronize(dma_stream_);
        bank_busy_[0] = bank_busy_[1] = false;
    }

    // Phase 2: Load remaining experts EXCLUSIVELY into permanent L2 DDR5 RAM (ZERO mlock, ZERO L1 duplication!)
    while (idx < order.size() && excl_l2_used_[(size_t) layer_id] < pt.l2_max_slots) {
        const size_t rem_l2 = pt.l2_max_slots - excl_l2_used_[(size_t) layer_id];
        const size_t cnt = std::min({ (size_t) 32, rem_l2, order.size() - idx });
        tasks.clear();
        for (size_t ci = 0; ci < cnt; ++ci, ++idx) {
            const int32_t eid = order[idx];
            const size_t sl = excl_l2_used_[(size_t) layer_id]++;
            uint8_t * dst_ram = pt.ram_base + sl * pt.slot_bytes;
            excl_l2_ptr_[(size_t) layer_id][(size_t) eid] = dst_ram;
            for (int p = 0; p < 3; ++p) {
                if (b.exp_bytes[p] > 0) {
                    tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_ram + p_offs[p], nullptr, b.exp_bytes[p] });
                }
            }
        }
        if (!tasks.empty()) dispatch_io_tasks(tasks);
    }
    return true;
}

size_t MoEExpertCache::register_l2_layer_exclusive(int layer_id) {
    if (!exclusive_mode_ || !ram_l2_pool_ || l2_pool_bytes_ == 0) return 0;
    if (layer_id < 0 || (size_t) layer_id >= parts_.size()) return 0;
    if (const char * np = std::getenv("ROCMFPX_NO_L2_PIN"); np && std::atoi(np) != 0) {
        return 0;
    }
    auto & pt = parts_[(size_t) layer_id];
    if (!pt.ram_base || pt.ram_bytes == 0) return 0;
    if (pt.ram_dev_base) return pt.ram_bytes;
    (void) hipSetDevice(device_id_);
    if (hipHostRegister(pt.ram_base, pt.ram_bytes, hipHostRegisterMapped) != hipSuccess) {
        return 0;
    }
    void * dp = nullptr;
    if (hipHostGetDevicePointer(&dp, pt.ram_base, 0) != hipSuccess || !dp) {
        (void) hipHostUnregister(pt.ram_base);
        return 0;
    }
    pt.ram_dev_base = (uint8_t *) dp;
    l2_reg_chunks_.push_back({ pt.ram_base, (uint8_t *) dp, pt.ram_bytes });
    return pt.ram_bytes;
}

size_t MoEExpertCache::register_l2_pool_exclusive(size_t max_bytes) {
    if (!exclusive_mode_ || !ram_l2_pool_ || l2_pool_bytes_ == 0) return 0;
    if (!l2_reg_chunks_.empty()) {
        size_t tot = 0;
        for (const auto & c : l2_reg_chunks_) tot += c.bytes;
        return tot;
    }
    if (const char * np = std::getenv("ROCMFPX_NO_L2_PIN"); np && std::atoi(np) != 0) {
        return 0;
    }
    // Register ONE page-aligned hipHostRegisterMapped region PER LAYER partition so NO expert
    // (gate+up+down) can EVER straddle two separate GPU virtual-address registrations!
    size_t reg_bytes = 0;
    for (size_t l = 0; l < parts_.size(); ++l) {
        if (!parts_[l].ram_base || parts_[l].ram_bytes == 0) continue;
        if (max_bytes > 0 && reg_bytes + parts_[l].ram_bytes > max_bytes) break;
        const size_t got = register_l2_layer_exclusive((int) l);
        if (got == 0) break;
        reg_bytes += got;
    }
    return reg_bytes;
}

uint8_t * MoEExpertCache::l2_dev_ptr(int layer_id, const uint8_t * host_ptr) const {
    if (!host_ptr || layer_id < 0 || (size_t) layer_id >= parts_.size()) return nullptr;
    const auto & pt = parts_[(size_t) layer_id];
    if (!pt.ram_dev_base || !pt.ram_base || host_ptr < pt.ram_base) return nullptr;
    const size_t off = (size_t) (host_ptr - pt.ram_base);
    if (off >= pt.ram_bytes) return nullptr;
    return pt.ram_dev_base + off;
}

bool MoEExpertCache::lookup_l1_or_zc_exclusive(int layer_id,
                                               const int32_t * expert_ids,
                                               size_t n_experts,
                                               MoEExpertPtrs * out_ptrs,
                                               uint8_t * out_tier) {
    if (!exclusive_mode_ || layer_id < 0 || (size_t) layer_id >= layers_.size()) return false;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const size_t tot_bytes = off2 + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
    const auto & l1_row = excl_l1_ptr_[(size_t) layer_id];
    const auto & l2_row = excl_l2_ptr_[(size_t) layer_id];
    auto & freq_row     = excl_freq_[(size_t) layer_id];
    for (size_t i = 0; i < n_experts; ++i) {
        const int32_t eid = expert_ids[i];
        if (eid >= 0 && eid < excl_n_experts_) {
            ++freq_row[(size_t) eid];
            if (uint8_t * p1 = l1_row[(size_t) eid]) {
                ++stats_.l1_hits;
                out_ptrs[i].gate = p1;
                out_ptrs[i].up   = p1 + off1;
                out_ptrs[i].down = p1 + off2;
                out_tier[i]      = 1;
                continue;
            }
            if (uint8_t * p2 = l2_row[(size_t) eid]) {
                if (uint8_t * dp = l2_dev_ptr(layer_id, p2)) {
                    ++stats_.l2_hits;
                    stats_.l2_to_l1_bytes += tot_bytes;
                    out_ptrs[i].gate = dp;
                    out_ptrs[i].up   = dp + off1;
                    out_ptrs[i].down = dp + off2;
                    out_tier[i]      = 2;
                    continue;
                }
            }
        }
        out_ptrs[i] = {};
        out_tier[i] = 0;
    }
    return true;
}

int MoEExpertCache::prefetch_experts_exclusive(int layer_id,
                                               const int32_t * expert_ids,
                                               size_t n_experts,
                                               MoEExpertPtrs * out_ptrs) {
    if (!exclusive_mode_ || n_experts == 0 || layer_id < 0 || (size_t) layer_id >= layers_.size()) return -1;
    if (n_experts > excl_ring_slots_) return -1;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const size_t tot_bytes = off2 + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
    const auto & l1_row = excl_l1_ptr_[(size_t) layer_id];
    const auto & l2_row = excl_l2_ptr_[(size_t) layer_id];

    (void) hipSetDevice(device_id_);
    const int bank = cur_bank_;
    cur_bank_ ^= 1;
    if (bank_busy_[bank]) {
        (void) hipEventSynchronize(bank_event_[bank]);
        bank_busy_[bank] = false;
    }
    if (ring_comp_armed_[bank]) {
        (void) hipStreamWaitEvent(dma_stream_, ring_comp_ev_[bank], 0);
        ring_comp_armed_[bank] = false;
    }

    uint8_t * stage_base = stage_pinned_[bank];
    uint8_t * ring_base  = vram_stream_ring_[bank];
    std::vector<IoTask> l3_tasks;
    struct H2DItem { uint8_t * dst; const uint8_t * src; size_t nbytes; };
    std::vector<H2DItem> l3_copies;

    const auto t0 = std::chrono::steady_clock::now();
    size_t ring_idx = 0;
    for (size_t i = 0; i < n_experts; ++i) {
        const int32_t eid = expert_ids[i];
        uint8_t * p1 = (eid >= 0 && eid < excl_n_experts_) ? l1_row[(size_t) eid] : nullptr;
        if (p1) {
            ++stats_.l1_hits;
            out_ptrs[i].gate = p1;
            out_ptrs[i].up   = p1 + off1;
            out_ptrs[i].down = p1 + off2;
            continue;
        }
        uint8_t * dst_ring = ring_base + ring_idx * max_slot_bytes_;
        ++ring_idx;
        out_ptrs[i].gate = dst_ring;
        out_ptrs[i].up   = dst_ring + off1;
        out_ptrs[i].down = dst_ring + off2;

        uint8_t * p2 = (eid >= 0 && eid < excl_n_experts_) ? l2_row[(size_t) eid] : nullptr;
        if (p2) {
            ++stats_.l2_hits;
            stats_.l2_to_l1_bytes += tot_bytes;
            (void) hipMemcpyAsync(dst_ring, p2, tot_bytes, hipMemcpyHostToDevice, dma_stream_);
        } else {
            ++stats_.l3_misses;
            stats_.l3_nvme_bytes  += tot_bytes;
            stats_.l2_to_l1_bytes += tot_bytes;
            uint8_t * dst_stage = stage_base + (ring_idx - 1) * max_slot_bytes_;
            const size_t p_offs[3] = { 0, off1, off2 };
            for (int p = 0; p < 3; ++p) {
                if (b.exp_bytes[p] > 0) {
                    l3_tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_stage + p_offs[p], nullptr, b.exp_bytes[p] });
                }
            }
            l3_copies.push_back({ dst_ring, dst_stage, tot_bytes });
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.l2_dma_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!l3_tasks.empty()) {
        const auto tl0 = std::chrono::steady_clock::now();
        dispatch_io_tasks(l3_tasks);
        stats_.l3_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        for (const auto & cp : l3_copies) {
            (void) hipMemcpyAsync(cp.dst, cp.src, cp.nbytes, hipMemcpyHostToDevice, dma_stream_);
        }
    }
    (void) hipEventRecord(bank_event_[bank], dma_stream_);
    bank_busy_[bank] = true;
    return bank;
}

void MoEExpertCache::wait_prefetched_exclusive(int bank, hipStream_t compute_stream) {
    if (bank < 0 || bank > 1) return;
    (void) hipSetDevice(device_id_);
    if (compute_stream) {
        (void) hipStreamWaitEvent(compute_stream, bank_event_[bank], 0);
    } else {
        (void) hipEventSynchronize(bank_event_[bank]);
        bank_busy_[bank] = false;
    }
}

void MoEExpertCache::release_prefetched_exclusive(int bank, hipStream_t compute_stream) {
    if (bank < 0 || bank > 1 || !compute_stream) return;
    (void) hipSetDevice(device_id_);
    (void) hipEventRecord(ring_comp_ev_[bank], compute_stream);
    ring_comp_armed_[bank] = true;
    last_ring_bank_ = -1;
}

bool MoEExpertCache::lookup_l1_exclusive(int layer_id,
                                         const int32_t * expert_ids,
                                         size_t n_experts,
                                         MoEExpertPtrs * out_ptrs,
                                         uint8_t * out_is_hit) {
    if (!exclusive_mode_ || layer_id < 0 || (size_t) layer_id >= layers_.size()) return false;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const auto & l1_row = excl_l1_ptr_[(size_t) layer_id];
    auto & freq_row     = excl_freq_[(size_t) layer_id];
    for (size_t i = 0; i < n_experts; ++i) {
        const int32_t eid = expert_ids[i];
        if (eid >= 0 && eid < excl_n_experts_) {
            ++freq_row[(size_t) eid];
            uint8_t * p1 = l1_row[(size_t) eid];
            if (p1) {
                ++stats_.l1_hits;
                out_ptrs[i].gate = p1;
                out_ptrs[i].up   = p1 + off1;
                out_ptrs[i].down = p1 + off2;
                out_is_hit[i]    = 1;
                continue;
            }
        }
        out_ptrs[i]   = {};
        out_is_hit[i] = 0;
    }
    return true;
}

size_t MoEExpertCache::rebalance_l1_hot(int max_swaps_per_layer) {
    if (!exclusive_mode_ || !swap_bounce_ || max_swaps_per_layer <= 0) return 0;
    (void) hipSetDevice(device_id_);
    size_t total_swapped = 0;
    struct Cand { int32_t eid; uint32_t freq; };
    std::vector<Cand> l1_cands, l2_cands;
    l1_cands.reserve((size_t) (excl_exp_end_ - excl_exp_start_));
    l2_cands.reserve((size_t) (excl_exp_end_ - excl_exp_start_));

    for (size_t l = 0; l < layers_.size(); ++l) {
        auto & l1_row   = excl_l1_ptr_[l];
        auto & l2_row   = excl_l2_ptr_[l];
        auto & fr       = excl_freq_[l];
        l1_cands.clear();
        l2_cands.clear();
        for (int32_t eid = excl_exp_start_; eid < excl_exp_end_; ++eid) {
            if (l1_row[(size_t) eid])      l1_cands.push_back({ eid, fr[(size_t) eid] });
            else if (l2_row[(size_t) eid]) l2_cands.push_back({ eid, fr[(size_t) eid] });
        }
        if (l1_cands.empty() || l2_cands.empty()) continue;
        std::sort(l1_cands.begin(), l1_cands.end(), [](const Cand & a, const Cand & b) { return a.freq < b.freq; });
        std::sort(l2_cands.begin(), l2_cands.end(), [](const Cand & a, const Cand & b) { return a.freq > b.freq; });

        const auto & b = layers_[l];
        const size_t tot_bytes = ((b.exp_bytes[0] + 63ULL) & ~63ULL)
                               + ((b.exp_bytes[1] + 63ULL) & ~63ULL)
                               + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
        const size_t lim = std::min({ (size_t) max_swaps_per_layer, l1_cands.size(), l2_cands.size() });
        for (size_t k = 0; k < lim; ++k) {
            // Require strictly higher frequency (+max(2, 25%) hysteresis, min freq >= 3) to stop churn on hot layers!
            const uint32_t margin = std::max<uint32_t>(2u, l1_cands[k].freq >> 2u);
            if (l2_cands[k].freq < 3u || l2_cands[k].freq < l1_cands[k].freq + margin) break;
            const int32_t cold_e = l1_cands[k].eid;
            const int32_t hot_e  = l2_cands[k].eid;
            uint8_t * p_vram = l1_row[(size_t) cold_e];
            uint8_t * p_ram  = l2_row[(size_t) hot_e];
            // 1. Copy cold_e VRAM -> bounce host buffer
            (void) hipMemcpyAsync(swap_bounce_, p_vram, tot_bytes, hipMemcpyDeviceToHost, dma_stream_);
            (void) hipStreamSynchronize(dma_stream_);
            // 2. Copy hot_e RAM -> VRAM (overlapped with bounce -> RAM copy? Wait: p_ram is source of H2D!
            //    Since pageable H2D completes synchronously on dma_stream_, H2D reads p_ram BEFORE returning!)
            (void) hipMemcpyAsync(p_vram, p_ram, tot_bytes, hipMemcpyHostToDevice, dma_stream_);
            (void) hipStreamSynchronize(dma_stream_);
            std::memcpy(p_ram, swap_bounce_, tot_bytes);

            l1_row[(size_t) cold_e] = nullptr;
            l1_row[(size_t) hot_e]  = p_vram;
            l2_row[(size_t) hot_e]  = nullptr;
            l2_row[(size_t) cold_e] = p_ram;
            ++total_swapped;
        }
        // Gentle exponential recency decay (0.75x) so switching workloads (chat -> code -> tool-use) promotes smoothly!
        for (int32_t eid = excl_exp_start_; eid < excl_exp_end_; ++eid) {
            fr[(size_t) eid] = (fr[(size_t) eid] * 3u) >> 2u;
        }
    }
    return total_swapped;
}

bool MoEExpertCache::preload_layer_range(int layer_id, int32_t exp_start, int32_t exp_end, size_t max_l1_preload) {
    if (layer_id < 0 || (size_t) layer_id >= layers_.size() || exp_start >= exp_end) return true;
    const auto & b = layers_[(size_t) layer_id];
    const size_t off1 = (b.exp_bytes[0] + 63ULL) & ~63ULL;
    const size_t off2 = off1 + ((b.exp_bytes[1] + 63ULL) & ~63ULL);
    const size_t tot_bytes = off2 + ((b.exp_bytes[2] + 63ULL) & ~63ULL);
    auto & pt = parts_[per_layer_mode_ ? (size_t) layer_id : 0ULL];

    const size_t n_range = (size_t) (exp_end - exp_start);
    const size_t l1_avail = (pt.l1_max_slots > pt.l1_used) ? (pt.l1_max_slots - pt.l1_used) : 0;
    const size_t n_l1 = std::min(n_range, (max_l1_preload > 0) ? std::min(max_l1_preload, l1_avail) : l1_avail);

    // 1. Pre-populate L2 DDR5 RAM in parallel batches (Zero-WC-Read, NEVER mlocked!)
    //    For experts that also fit in L1, stream into L1 VRAM simultaneously so startup leaves BOTH L1 & L2 warm!
    std::vector<IoTask> tasks;
    tasks.reserve(64 * 3);

    size_t l1_loaded = 0;
    for (int32_t eid = exp_start; eid < exp_end; ) {
        const size_t batch_cap = (l1_loaded < n_l1) ? std::min(stage_slots_, n_l1 - l1_loaded) : 32ULL;
        const size_t cnt = std::min(batch_cap, (size_t) (exp_end - eid));
        const bool do_l1 = (l1_loaded < n_l1);
        int bank = 0;
        uint8_t * bank_base = nullptr;
        if (do_l1) {
            (void) hipSetDevice(device_id_);
            bank = cur_bank_;
            cur_bank_ ^= 1;
            if (bank_busy_[bank]) {
                (void) hipEventSynchronize(bank_event_[bank]);
                bank_busy_[bank] = false;
            }
            bank_base = stage_pinned_[bank];
        }

        tasks.clear();
        struct H2DMove { uint8_t * dst_l1; uint8_t * src_stage; size_t nbytes; };
        std::vector<H2DMove> moves;

        for (size_t ci = 0; ci < cnt; ++ci, ++eid) {
            const uint64_t key = make_key(layer_id, eid);
            uint8_t * dst_l2 = nullptr;
            if (pt.l2_used < pt.l2_max_slots && pt.l2_idx.find(key) == pt.l2_idx.end()) {
                const size_t l2_slot = pt.l2_used++;
                pt.l2_lru.push_back({ key, l2_slot });
                pt.l2_idx[key] = std::prev(pt.l2_lru.end());
                dst_l2 = pt.ram_base + l2_slot * pt.slot_bytes;
            }
            uint8_t * dst_stage = nullptr;
            if (do_l1 && pt.l1_used < pt.l1_max_slots && pt.l1_idx.find(key) == pt.l1_idx.end()) {
                const size_t l1_slot = pt.l1_used++;
                pt.l1_lru.push_back({ key, l1_slot });
                pt.l1_idx[key] = std::prev(pt.l1_lru.end());
                dst_stage = bank_base + ci * max_slot_bytes_;
                moves.push_back({ pt.vram_base + l1_slot * pt.slot_bytes, dst_stage, tot_bytes });
                ++l1_loaded;
            }
            if (!dst_l2 && !dst_stage) continue;
            const size_t p_offs[3] = { 0, off1, off2 };
            for (int p = 0; p < 3; ++p) {
                if (b.exp_bytes[p] > 0) {
                    if (dst_l2) {
                        tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_l2 + p_offs[p],
                                          dst_stage ? (dst_stage + p_offs[p]) : nullptr, b.exp_bytes[p] });
                    } else {
                        tasks.push_back({ 1, layer_id, eid, p, nullptr, dst_stage + p_offs[p], nullptr, b.exp_bytes[p] });
                    }
                }
            }
        }
        if (!tasks.empty()) dispatch_io_tasks(tasks);
        if (!moves.empty()) {
            for (const auto & mv : moves) {
                (void) hipMemcpyAsync(mv.dst_l1, mv.src_stage, mv.nbytes, hipMemcpyHostToDevice, dma_stream_);
            }
            (void) hipEventRecord(bank_event_[bank], dma_stream_);
            bank_busy_[bank] = true;
        }
    }
    if (dma_stream_) {
        (void) hipSetDevice(device_id_);
        (void) hipStreamSynchronize(dma_stream_);
        bank_busy_[0] = bank_busy_[1] = false;
    }
    return true;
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

    // For Q4_16_UNIQ (18B = 16B split-half nibbles + 2B per-16 UE4M3 scales e[2]): 16 rows x 1 K-block = 288 bytes.
    if (type == TensorType::Q4_16_UNIQ) {
        const size_t tile_blk_bytes = 16 * 18;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint16_t * e16 = (uint16_t *) (db + 256);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 18;
                        uint32_t w[4]; uint16_t ev;
                        std::memcpy(w,   sb,      16);
                        std::memcpy(&ev, sb + 16,  2);
                        q32[0 * 16 + r] = w[0];
                        q32[1 * 16 + r] = w[1];
                        q32[2 * 16 + r] = w[2];
                        q32[3 * 16 + r] = w[3];
                        e16[r] = ev;
                    } else {
                        q32[0 * 16 + r] = 0; q32[1 * 16 + r] = 0; q32[2 * 16 + r] = 0; q32[3 * 16 + r] = 0;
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

    // For MXFP4 (17B = 1B E8M0 + 16B qs): 16 rows x 1 K-block = 272B (q32[4][16] + e[16]).
    if (type == TensorType::MXFP4) {
        const size_t tile_blk_bytes = 16 * 17;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint8_t *  sc  = db + 256;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 17;
                        sc[r] = sb[0];
                        uint32_t w[4]; std::memcpy(w, sb + 1, 16);
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = w[k];
                    } else {
                        sc[r] = 0;
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q4_0 / IQ4_NL (18B = 2B fp16 d + 16B qs): 16 rows x 1 K-block = 288B (q32[4][16] + d16[16]).
    if (type == TensorType::Q4_0 || type == TensorType::IQ4_NL) {
        const size_t tile_blk_bytes = 16 * 18;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db  = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32 = (uint32_t *) db;
                uint16_t * d16 = (uint16_t *) (db + 256);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 18;
                        uint16_t d; std::memcpy(&d, sb, 2);
                        d16[r] = d;
                        uint32_t w[4]; std::memcpy(w, sb + 2, 16);
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = w[k];
                    } else {
                        d16[r] = 0;
                        for (int k = 0; k < 4; ++k) q32[k * 16 + r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q4_K (144B = 4B dm + 12B scales + 128B qs): 16 rows x 1 K-block = 2304B (q32[32][16] + sc32[3][16] + dm32[16]).
    if (type == TensorType::Q4_K) {
        const size_t tile_blk_bytes = 16 * 144;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32  = (uint32_t *) db;
                uint32_t * sc32 = (uint32_t *) (db + 2048);
                uint32_t * dm32 = (uint32_t *) (db + 2240);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 144;
                        uint32_t dm, sc[3], qs[32];
                        std::memcpy(&dm, sb,      4);
                        std::memcpy(sc,  sb + 4,  12);
                        std::memcpy(qs,  sb + 16, 128);
                        for (int k = 0; k < 32; ++k) q32[k * 16 + r] = qs[k];
                        for (int k = 0; k <  3; ++k) sc32[k * 16 + r] = sc[k];
                        dm32[r] = dm;
                    } else {
                        for (int k = 0; k < 32; ++k) q32[k * 16 + r] = 0;
                        for (int k = 0; k <  3; ++k) sc32[k * 16 + r] = 0;
                        dm32[r] = 0;
                    }
                }
            }
        }
        return;
    }

    // For Q5_K (176B = 4B dm + 12B scales + 32B qh + 128B qs): 16 rows x 1 K-block = 2816B.
    if (type == TensorType::Q5_K) {
        const size_t tile_blk_bytes = 16 * 176;
        for (int64_t t = 0; t < n_tiles; ++t) {
            uint8_t * dt = dst + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                uint8_t *  db   = dt + (size_t) bk * tile_blk_bytes;
                uint32_t * q32  = (uint32_t *) db;
                uint32_t * qh32 = (uint32_t *) (db + 2048);
                uint32_t * sc32 = (uint32_t *) (db + 2560);
                uint32_t * dm32 = (uint32_t *) (db + 2752);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        const uint8_t * sb = src + (size_t) rr * row_bytes + (size_t) bk * 176;
                        uint32_t dm, sc[3], qh[8], qs[32];
                        std::memcpy(&dm, sb,      4);
                        std::memcpy(sc,  sb + 4,  12);
                        std::memcpy(qh,  sb + 16, 32);
                        std::memcpy(qs,  sb + 48, 128);
                        for (int k = 0; k < 32; ++k) q32[k * 16 + r]  = qs[k];
                        for (int k = 0; k <  8; ++k) qh32[k * 16 + r] = qh[k];
                        for (int k = 0; k <  3; ++k) sc32[k * 16 + r] = sc[k];
                        dm32[r] = dm;
                    } else {
                        for (int k = 0; k < 32; ++k) q32[k * 16 + r]  = 0;
                        for (int k = 0; k <  8; ++k) qh32[k * 16 + r] = 0;
                        for (int k = 0; k <  3; ++k) sc32[k * 16 + r] = 0;
                        dm32[r] = 0;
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

    if (type == TensorType::Q4_16_UNIQ) {
        const size_t tile_blk_bytes = 16 * 18;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint16_t * e16 = (const uint16_t *) (sb + 256);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 18;
                        uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                        uint16_t ev = e16[r];
                        std::memcpy(db,      w,   16);
                        std::memcpy(db + 16, &ev,  2);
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

    if (type == TensorType::MXFP4) {
        const size_t tile_blk_bytes = 16 * 17;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint8_t *  sc  = sb + 256;
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 17;
                        db[0] = sc[r];
                        uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                        std::memcpy(db + 1, w, 16);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q4_0 || type == TensorType::IQ4_NL) {
        const size_t tile_blk_bytes = 16 * 18;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb  = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32 = (const uint32_t *) sb;
                const uint16_t * d16 = (const uint16_t *) (sb + 256);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 18;
                        uint16_t d = d16[r];
                        std::memcpy(db, &d, 2);
                        uint32_t w[4] = { q32[0 * 16 + r], q32[1 * 16 + r], q32[2 * 16 + r], q32[3 * 16 + r] };
                        std::memcpy(db + 2, w, 16);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q4_K) {
        const size_t tile_blk_bytes = 16 * 144;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb   = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32  = (const uint32_t *) sb;
                const uint32_t * sc32 = (const uint32_t *) (sb + 2048);
                const uint32_t * dm32 = (const uint32_t *) (sb + 2240);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 144;
                        uint32_t dm = dm32[r], sc[3], qs[32];
                        for (int k = 0; k <  3; ++k) sc[k] = sc32[k * 16 + r];
                        for (int k = 0; k < 32; ++k) qs[k] = q32[k * 16 + r];
                        std::memcpy(db,      &dm, 4);
                        std::memcpy(db + 4,  sc,  12);
                        std::memcpy(db + 16, qs,  128);
                    }
                }
            }
        }
        return;
    }

    if (type == TensorType::Q5_K) {
        const size_t tile_blk_bytes = 16 * 176;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const uint8_t * st = src + (size_t) t * (size_t) n_blocks_k * tile_blk_bytes;
            for (int64_t bk = 0; bk < n_blocks_k; ++bk) {
                const uint8_t *  sb   = st + (size_t) bk * tile_blk_bytes;
                const uint32_t * q32  = (const uint32_t *) sb;
                const uint32_t * qh32 = (const uint32_t *) (sb + 2048);
                const uint32_t * sc32 = (const uint32_t *) (sb + 2560);
                const uint32_t * dm32 = (const uint32_t *) (sb + 2752);
                for (int r = 0; r < 16; ++r) {
                    const int64_t rr = t * 16 + r;
                    if (rr < n_rows) {
                        uint8_t * db = dst + (size_t) rr * row_bytes + (size_t) bk * 176;
                        uint32_t dm = dm32[r], sc[3], qh[8], qs[32];
                        for (int k = 0; k <  3; ++k) sc[k] = sc32[k * 16 + r];
                        for (int k = 0; k <  8; ++k) qh[k] = qh32[k * 16 + r];
                        for (int k = 0; k < 32; ++k) qs[k] = q32[k * 16 + r];
                        std::memcpy(db,      &dm, 4);
                        std::memcpy(db + 4,  sc,  12);
                        std::memcpy(db + 16, qh,  32);
                        std::memcpy(db + 48, qs,  128);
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
        (ti.type == TensorType::Q1_5_ROCMFPX || ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
         ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
         ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
         ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
         ti.type == TensorType::Q6_0_ROCMFPX || ti.type == TensorType::Q4_16_UNIQ ||
         ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K || is_ggml_swiz_quant(ti.type)) &&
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
            (ti.type == TensorType::Q1_5_ROCMFPX || ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
             ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
             ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
             ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
             ti.type == TensorType::Q6_0_ROCMFPX || ti.type == TensorType::Q4_16_UNIQ ||
             ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K || is_ggml_swiz_quant(ti.type)) &&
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
        (ti.type == TensorType::Q1_5_ROCMFPX || ti.type == TensorType::Q2_T_ROCMFPX || ti.type == TensorType::Q3_T_ROCMFPX ||
         ti.type == TensorType::Q4_T_ROCMFPX || ti.type == TensorType::Q4_0_ROCMI4 ||
         ti.type == TensorType::Q4_0_ROCMFP4_FAST ||
         ti.type == TensorType::Q2_0_ROCME8 || ti.type == TensorType::Q2_0_ROCMFPX ||
         ti.type == TensorType::Q6_0_ROCMFPX || ti.type == TensorType::Q4_16_UNIQ ||
         ti.type == TensorType::Q8_0 || ti.type == TensorType::Q6_K || is_ggml_swiz_quant(ti.type));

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
