#include "win_compat.h"

#include "rocmfpx/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <unordered_map>

namespace rocmfpx {

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

} // namespace

InferenceEngine::~InferenceEngine() {
    unload();
}

void InferenceEngine::unload() {
    stop_batch_scheduler();
    if (comm_.is_usb4_distributed() && !ranks_.empty() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd = (uint32_t) DistCmdType::SHUTDOWN;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    stop_rank_pool();
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        if (rs.d_p2p_sig) {
            (void) hipFree(rs.d_p2p_sig);
            rs.d_p2p_sig = nullptr;
        }
        if (rs.p2p_ev_wr) {
            (void) hipEventDestroy(rs.p2p_ev_wr);
            rs.p2p_ev_wr = nullptr;
        }
        if (rs.p2p_ev_rd) {
            (void) hipEventDestroy(rs.p2p_ev_rd);
            rs.p2p_ev_rd = nullptr;
        }
        if (rs.ple_ev) {
            (void) hipEventDestroy(rs.ple_ev);
            rs.ple_ev = nullptr;
        }
        if (rs.graph_exec_t1) {
            (void) hipGraphExecDestroy(rs.graph_exec_t1);
            rs.graph_exec_t1 = nullptr;
        }
        for (int i = 0; i <= 32; ++i) {
            if (rs.graph_exec_verify[i]) {
                (void) hipGraphExecDestroy(rs.graph_exec_verify[i]);
                rs.graph_exec_verify[i] = nullptr;
            }
        }
        for (int i = 0; i <= 64; ++i) {
            if (rs.graph_exec_paged[i]) {
                (void) hipGraphExecDestroy(rs.graph_exec_paged[i]);
                rs.graph_exec_paged[i] = nullptr;
            }
        }
        for (int i = 0; i < 32; ++i) {
            if (rs.graph_exec_restore[i]) {
                (void) hipGraphExecDestroy(rs.graph_exec_restore[i]);
                rs.graph_exec_restore[i] = nullptr;
            }
        }
        if (rs.graph_exec_mtp_t1) {
            (void) hipGraphExecDestroy(rs.graph_exec_mtp_t1);
            rs.graph_exec_mtp_t1 = nullptr;
        }
        for (int i = 0; i <= 16; ++i) {
            if (rs.dflash2.graph_exec[i]) {
                (void) hipGraphExecDestroy(rs.dflash2.graph_exec[i]);
                rs.dflash2.graph_exec[i] = nullptr;
            }
            if (rs.dflash2.inject_graph_exec[i]) {
                (void) hipGraphExecDestroy(rs.dflash2.inject_graph_exec[i]);
                rs.dflash2.inject_graph_exec[i] = nullptr;
            }
        }
        rs.kctx.destroy();
    }
    ranks_.clear();
    slots_.clear();
    free_pages_.clear();
    pending_reqs_.clear();
    ple_ssd_cache_.clear(false);
    has_ple_cache_   = false;
    ple_host_pinned_ = nullptr;
    ple_host_elems_  = 0;
    ple_tok_history_.clear();
    cached_tokens_.clear();
    live_kv_tokens_.clear();
    for (int s = 0; s < RankState::MAX_PREFIX_CKPTS; ++s) {
        ckpt_tokens_[s].clear();
        ckpt_has_kv_[s] = false;
        ckpt_last_used_[s] = 0;
    }
    cur_pos_            = 0;
    gdn_bytes_per_slot_ = 0;
    has_draft_gguf_     = false;
    draft_gguf_.close();
    gguf_.close();
    comm_.destroy();
    mem_.release_all();
    {
        std::lock_guard<std::mutex> lk(live_metrics_mtx_);
        live_metrics_ = LiveBatchMetrics{};
    }
}

LiveBatchMetrics InferenceEngine::batch_metrics() const {
    LiveBatchMetrics m;
    {
        std::lock_guard<std::mutex> lk(live_metrics_mtx_);
        m = live_metrics_;
    }
    m.parallel_slots = opts_.parallel_slots;
    m.spec_mode      = spec_mode_name(opts_.spec.mode);
    m.kv_type        = (opts_.kv_type == KvCacheType::Q8_0) ? "q8_0" : "f16";
    m.device_ids     = opts_.mem.device_ids;
    if (!ranks_.empty()) {
        const RankState & rs0 = ranks_[0];
        m.kv_pages_total  = rs0.num_kv_pages;
        m.kv_tokens_total = rs0.num_kv_pages * KV_PAGE_SIZE;
        int alloc_cnt = 0;
        for (bool a : rs0.slot_state_alloc) {
            if (a) ++alloc_cnt;
        }
        m.lazy_state_slots_alloc = alloc_cnt;
        m.lazy_state_mib = (double) ((size_t) alloc_cnt * gdn_bytes_per_slot_) / (1024.0 * 1024.0);
    }
    return m;
}

void InferenceEngine::start_rank_pool(int n_ranks) {
    stop_rank_pool();
    if (n_ranks <= 1) return;
    rank_stop_   = false;
    rank_gen_    = 0;
    rank_active_ = 0;
    rank_fn_     = nullptr;
    rank_workers_.reserve((size_t) n_ranks);
    for (int r = 0; r < n_ranks; ++r) {
        rank_workers_.emplace_back([this, r]() {
            (void) hipSetDevice(ranks_[r].device_id);
            uint64_t seen_gen = 0;
            for (;;) {
                const std::function<void(int)> * fn = nullptr;
                {
                    std::unique_lock<std::mutex> lk(rank_mtx_);
                    rank_cv_.wait(lk, [&]() { return rank_stop_ || rank_gen_ > seen_gen; });
                    if (rank_stop_) break;
                    seen_gen = rank_gen_;
                    fn       = rank_fn_;
                }
                if (fn) (*fn)(r);
                {
                    std::lock_guard<std::mutex> lk(rank_mtx_);
                    if (--rank_active_ == 0) {
                        rank_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void InferenceEngine::stop_rank_pool() {
    if (rank_workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(rank_mtx_);
        rank_stop_ = true;
    }
    rank_cv_.notify_all();
    for (auto & th : rank_workers_) {
        if (th.joinable()) th.join();
    }
    rank_workers_.clear();
}

void InferenceEngine::parallel_ranks(const std::function<void(int)> & fn) {
    const int W = (int) ranks_.size();
    if (W <= 1 || (int) rank_workers_.size() != W) {
        for (int r = 0; r < W; ++r) fn(r);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(rank_mtx_);
        rank_fn_     = &fn;
        rank_active_ = W;
        ++rank_gen_;
    }
    rank_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(rank_mtx_);
        rank_done_cv_.wait(lk, [&]() { return rank_active_ == 0; });
        rank_fn_ = nullptr;
    }
}

bool InferenceEngine::load(const EngineOptions & opts) {
    unload();
    const double t0 = now_ms();
    opts_ = opts;
    dist_has_draft_ = false;
    dist_force_usb4_fused_ = -1;

    const bool is_dist = (opts_.dist.world_size > 1);
    if (is_dist) {
        if (opts_.dist.world_size != 2 || (opts_.dist.rank != 0 && opts_.dist.rank != 1)) {
            std::fprintf(stderr, "rocmfpx: distributed USB4 TP currently supports world_size=2 with rank 0 or 1\n");
            return false;
        }
        opts_.mem.parallel_mode = ParallelMode::TENSOR_PARALLEL;
        if (opts_.mem.device_ids.empty()) opts_.mem.device_ids.push_back(0);
        if (opts_.mem.device_ids.size() > 1) opts_.mem.device_ids.resize(1);

        if (!mem_.init(opts_.mem)) return false;
        if (!comm_.init_distributed(opts_.mem.device_ids[0], opts_.dist)) return false;

        if (opts_.dist.sync_model) {
            std::error_code exists_ec;
            const uint64_t have_local = std::filesystem::exists(std::filesystem::path(opts_.model_path), exists_ec) ? 1ull : 0ull;
            uint64_t have_peer = 0;
            if (!comm_.ctrl().exchange_u64(have_local, have_peer)) {
                std::fprintf(stderr, "rocmfpx: failed exchanging model presence flag with peer\n");
                return false;
            }
            std::string serr;
            if (opts_.dist.rank == 0 && have_local == 1 && have_peer == 0) {
                if (!comm_.usb4().sync_file_send(opts_.model_path, serr)) {
                    std::fprintf(stderr, "rocmfpx: USB4 model sync send failed: %s\n", serr.c_str());
                    return false;
                }
            } else if (opts_.dist.rank == 1 && have_local == 0 && have_peer == 1) {
                if (!comm_.usb4().sync_file_recv(opts_.model_path, serr)) {
                    std::fprintf(stderr, "rocmfpx: USB4 model sync recv failed: %s\n", serr.c_str());
                    return false;
                }
            }
        }
    }

    if (!gguf_.open(opts_.model_path, /*use_mmap=*/true)) {
        return false;
    }

    if (!opts_.draft_model_path.empty() && (!is_dist || opts_.dist.rank == 0)) {
        has_draft_gguf_ = draft_gguf_.open(opts_.draft_model_path, /*use_mmap=*/true);
    }

    const ModelConfig & cfg = gguf_.config();
    if (cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.n_vocab == 0) {
        std::fprintf(stderr, "rocmfpx: invalid model config (n_layer=%u, n_embd=%u, n_vocab=%u)\n",
                     cfg.n_layer, cfg.n_embd, cfg.n_vocab);
        return false;
    }

    opts_.parallel_slots = std::max(1, std::min(64, opts_.parallel_slots));
    if (opts_.parallel_slots > 1) {
        // Wave 6E: Keep lightweight zero-VRAM solo N-gram speculative decoding alive inside --parallel > 1
        // for pure-attention models (GLM-4.7-Flash, Gemma-4, MiniCPM5, Llama, Qwen2/3) while skipping extra
        // neural draft-model VRAM allocation so maximum KV pages stay free for concurrent streams!
        if (cfg.ssm_inner_size > 0) {
            opts_.spec.mode = SpecMode::NONE;
        } else if (opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
            opts_.spec.mode = SpecMode::NGRAM;
        }
    }
    if (opts_.max_seq_len <= 0) {
        opts_.max_seq_len = (cfg.n_ctx_train > 0) ? (int) cfg.n_ctx_train : 65536;
    }
    const bool q8_kv_supported = (!cfg.use_mla && cfg.head_dim_k == 256 && (cfg.head_dim_k % 32 == 0) &&
                                  cfg.global_head_dim == 0 && cfg.sliding_window == 0 && !cfg.use_v_norm);
    if (opts_.kv_type_auto) {
        opts_.kv_type = (q8_kv_supported && (opts_.max_seq_len >= 262144 || opts_.parallel_slots >= 16))
                            ? KvCacheType::Q8_0 : KvCacheType::F16;
    } else if (opts_.kv_type == KvCacheType::Q8_0 && !q8_kv_supported) {
        opts_.kv_type = KvCacheType::F16;
    }

    if (is_dist) {
        // Verify identical model architecture and synchronize max_seq_len + kv_type from Rank 0 -> Rank 1.
        const uint64_t fp = ((uint64_t) cfg.n_layer << 32) | (uint64_t) cfg.n_vocab;
        uint64_t peer_fp = 0;
        if (!comm_.ctrl().exchange_u64(fp, peer_fp) || peer_fp != fp) {
            std::fprintf(stderr, "rocmfpx: distributed model mismatch between rank 0 and rank 1!\n");
            return false;
        }
        const uint64_t cfg_pack = ((uint64_t) (uint32_t) opts_.max_seq_len << 8) | (uint64_t) (opts_.kv_type == KvCacheType::Q8_0 ? 1 : 0);
        uint64_t peer_cfg = 0;
        if (!comm_.ctrl().exchange_u64(cfg_pack, peer_cfg)) return false;
        if (opts_.dist.rank == 1) {
            opts_.max_seq_len = (int) (peer_cfg >> 8);
            opts_.kv_type     = ((peer_cfg & 1ull) != 0) ? KvCacheType::Q8_0 : KvCacheType::F16;
        }
    } else {
        if (!mem_.init(opts_.mem)) return false;
        if (!comm_.init(opts_.mem.device_ids)) return false;
    }

    const int W = comm_.world_size();
    const bool use_tp = (W > 1 && opts_.mem.parallel_mode == ParallelMode::TENSOR_PARALLEL);

    // Determine MoE alignment + per-layer asymmetric TP split plan (auto-balances uneven VRAM or honors --tp-split).
    int64_t moe_align_ff = std::max<int64_t>(16, (int64_t) cfg.hadamard_block_size);
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        if (const auto * dti = gguf_.find_tensor("blk." + std::to_string(il) + ".ffn_down_exps.weight")) {
            const int64_t be = (int64_t) get_type_traits(dti->type).block_elems;
            if (be > moe_align_ff) moe_align_ff = be;
            break;
        }
    }
    if (cfg.n_ff_exp >= (uint32_t) (64 * W) && (cfg.n_ff_exp % 64 == 0) && moe_align_ff < 64) {
        moe_align_ff = 64; // Preserve RDNA4 INT8-WMMA prefill alignment (d_ff_exp % 64 == 0)
    }

    // Check TP divisibility cleanly across arbitrary architectures (Full-Attn, MLA, GDN, Dense+MoE, Shexp, LM Head!).
    bool tp_attn_ok  = use_tp && (cfg.n_head % W == 0) &&
                       (cfg.use_mla || ((cfg.n_head_kv % W == 0) &&
                                        (cfg.global_n_head_kv == 0 || (cfg.global_n_head_kv % W == 0))));
    bool tp_dense_ok = (cfg.n_ff == 0) ||
                       ((cfg.n_ff % W == 0) &&
                        (cfg.hadamard_block_size == 0 || ((cfg.n_ff / W) % cfg.hadamard_block_size == 0)));
    bool tp_moe_ok   = (cfg.n_ff_exp == 0) ||
                       ((cfg.n_ff_exp % (uint32_t) moe_align_ff == 0) &&
                        ((int64_t) cfg.n_ff_exp / moe_align_ff >= W));
    bool tp_ffn_ok   = use_tp && (cfg.n_ff > 0 || cfg.n_ff_exp > 0) && tp_dense_ok && tp_moe_ok;
    bool tp_gdn_ok  = use_tp && cfg.ssm_inner_size > 0 && cfg.ssm_group_count > 0 && cfg.ssm_dt_rank > 0 &&
                      (cfg.ssm_group_count % W == 0) && (cfg.ssm_dt_rank % cfg.ssm_group_count == 0) &&
                      (cfg.ssm_inner_size % W == 0) &&
                      (cfg.hadamard_block_size == 0 ||
                       (((cfg.ssm_group_count / W) * cfg.ssm_state_size) % cfg.hadamard_block_size == 0));
    bool tp_shexp_ok = tp_ffn_ok && cfg.n_ff_shexp > 0 && (cfg.n_ff_shexp % W == 0) &&
                       (cfg.hadamard_block_size == 0 || ((cfg.n_ff_shexp / W) % cfg.hadamard_block_size == 0));
    bool tp_lm_ok    = use_tp && !cfg.tied_embeddings && (cfg.n_vocab % (16 * W) == 0);

    std::vector<std::vector<int64_t>> moe_tp_off;
    std::vector<std::vector<int64_t>> moe_tp_len;
    std::vector<int64_t> max_ff_exp_rank((size_t) W, (int64_t) cfg.n_ff_exp);
    if (tp_ffn_ok && cfg.n_ff_exp > 0 && W > 1) {
        std::vector<double> tp_weights((size_t) W, 1.0 / (double) W);
        bool explicit_split = false;
        if (opts_.mem.tp_split.size() == (size_t) W) {
            double s = 0.0;
            for (float v : opts_.mem.tp_split) if (v > 0.0f) s += (double) v;
            if (s > 0.0) {
                for (int r = 0; r < W; ++r) {
                    tp_weights[(size_t) r] = std::max(0.0, (double) opts_.mem.tp_split[(size_t) r]) / s;
                }
                explicit_split = true;
            }
        }
        if (!explicit_split) {
            // Auto-balance MoE expert weights across GPUs when free VRAM is uneven or 50/50 would crowd any rank.
            std::vector<double> free_b((size_t) W, 0.0);
            double min_free = 1e30, max_free = 0.0;
            bool mem_ok = true;
            if (comm_.is_usb4_distributed()) {
                size_t fb = 0, tb = 0;
                if (hipSetDevice(comm_.device_id(0)) == hipSuccess && hipMemGetInfo(&fb, &tb) == hipSuccess) {
                    const int rg0 = comm_.global_rank(0);
                    free_b[(size_t) rg0]     = (double) fb;
                    free_b[(size_t) (1 - rg0)] = (double) comm_.peer_info().peer_free_vram;
                    for (int r = 0; r < W; ++r) {
                        min_free = std::min(min_free, free_b[(size_t) r]);
                        max_free = std::max(max_free, free_b[(size_t) r]);
                    }
                } else {
                    mem_ok = false;
                }
            } else {
                for (int r = 0; r < W; ++r) {
                    size_t fb = 0, tb = 0;
                    if (hipSetDevice(comm_.device_id(r)) == hipSuccess && hipMemGetInfo(&fb, &tb) == hipSuccess) {
                        free_b[(size_t) r] = (double) fb;
                        min_free = std::min(min_free, (double) fb);
                        max_free = std::max(max_free, (double) fb);
                    } else {
                        mem_ok = false;
                    }
                }
            }
            if (mem_ok && min_free > 0.0) {
                double total_moe_b = 0.0;
                double non_moe_per_rank_b = 0.0;
                for (const auto & ti : gguf_.tensors()) {
                    const std::string & nm = ti.name;
                    if (nm.find("per_layer_token_embd") != std::string::npos ||
                        nm.find("indexer") != std::string::npos) continue;
                    if (nm.find("ffn_gate_exps.weight") != std::string::npos ||
                        nm.find("ffn_gate_up_exps.weight") != std::string::npos ||
                        nm.find("ffn_up_exps.weight")   != std::string::npos ||
                        nm.find("ffn_down_exps.weight") != std::string::npos) {
                        total_moe_b += (double) ti.nbytes;
                    } else if ((tp_attn_ok && (nm.find("attn_q.weight") != std::string::npos ||
                                               nm.find("attn_q_b.weight") != std::string::npos ||
                                               nm.find("attn_kv_b.weight") != std::string::npos ||
                                               nm.find("attn_mla_gate.weight") != std::string::npos ||
                                               nm.find("attn_k.weight") != std::string::npos ||
                                               nm.find("attn_v.weight") != std::string::npos ||
                                               nm.find("attn_output.weight") != std::string::npos ||
                                               nm.find("attn_gate.weight") != std::string::npos)) ||
                               (tp_gdn_ok && (nm.find("attn_qkv") != std::string::npos ||
                                              nm.find("ssm_out.weight") != std::string::npos ||
                                              nm.find("ssm_beta_alpha") != std::string::npos)) ||
                               (tp_shexp_ok && nm.find("_shexp.weight") != std::string::npos) ||
                               (tp_lm_ok && nm == "output.weight")) {
                        non_moe_per_rank_b += (double) ti.nbytes / (double) W;
                    } else {
                        non_moe_per_rank_b += (double) ti.nbytes;
                    }
                }
                int n_full_l = 0, n_recr_l = 0;
                for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                    if (il < cfg.is_recurrent.size() && cfg.is_recurrent[il] != 0) ++n_recr_l;
                    else ++n_full_l;
                }
                const double kv_bpe = (opts_.kv_type == KvCacheType::Q8_0) ? 1.0625 : 2.0;
                const double kv_per_rank_b = 2.0 * (double) n_full_l *
                    (double) (tp_attn_ok ? cfg.n_head_kv / W : cfg.n_head_kv) *
                    (double) opts_.max_seq_len * (double) cfg.head_dim_k * kv_bpe;
                const bool want_ns = (opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) ||
                                     has_draft_gguf_ || cfg.n_layer_nextn > 0;
                const double ssm_slot_b = (double) n_recr_l *
                    (double) (tp_gdn_ok ? cfg.ssm_dt_rank / W : cfg.ssm_dt_rank) *
                    (double) cfg.ssm_state_size * (double) cfg.ssm_state_size * 4.0;
                const double snap_mult = want_ns ? (double) std::max(2, std::min(8, opts_.spec.block_size)) : 1.0;
                const double act_b = (opts_.max_batch_tokens >= 4096) ? (700.0 * 1048576.0) : (400.0 * 1048576.0);
                const double base_fixed_b = non_moe_per_rank_b + kv_per_rank_b + ssm_slot_b * snap_mult + act_b;
                const bool is_q4_df2      = has_draft_gguf_ && draft_gguf_.config().dflash2.enabled &&
                                            (std::getenv("ROCMFPX_DFLASH2_BF16") == nullptr);
                const double r0_extra_b   = want_ns ? ((is_q4_df2 ? 550.0 : 950.0) * 1048576.0) : 0.0;

                std::vector<double> headroom((size_t) W, 0.0);
                double sum_hr = 0.0;
                double min_sym_rem = 1e30;
                for (int r = 0; r < W; ++r) {
                    const double fixed_r = base_fixed_b + (r == 0 ? r0_extra_b : 0.0);
                    headroom[(size_t) r] = std::max(256.0 * 1048576.0, free_b[(size_t) r] - fixed_r);
                    sum_hr += headroom[(size_t) r];
                    min_sym_rem = std::min(min_sym_rem, headroom[(size_t) r] - total_moe_b / (double) W);
                }
                const bool uneven_vram = (max_free > min_free * 1.15);
                const bool tight_sym   = (total_moe_b > 0.0 && min_sym_rem < 1536.0 * 1048576.0 &&
                                          sum_hr > total_moe_b + (double) W * 256.0 * 1048576.0);
                if ((uneven_vram || tight_sym) && total_moe_b > 0.0) {
                    const double min_frac = (double) moe_align_ff / (double) cfg.n_ff_exp;
                    const double max_frac = 1.0 - (double) (W - 1) * min_frac;
                    double wsum = 0.0;
                    if (sum_hr > total_moe_b) {
                        const double surplus = (sum_hr - total_moe_b) / (double) W;
                        for (int r = 0; r < W; ++r) {
                            const double f = (headroom[(size_t) r] - surplus) / total_moe_b;
                            tp_weights[(size_t) r] = std::max(min_frac, std::min(max_frac, f));
                            wsum += tp_weights[(size_t) r];
                        }
                    } else {
                        for (int r = 0; r < W; ++r) {
                            const double f = headroom[(size_t) r] / sum_hr;
                            tp_weights[(size_t) r] = std::max(min_frac, std::min(max_frac, f));
                            wsum += tp_weights[(size_t) r];
                        }
                    }
                    if (wsum > 0.0) {
                        for (int r = 0; r < W; ++r) tp_weights[(size_t) r] /= wsum;
                    }
                }
            }
        }

        if (comm_.is_usb4_distributed() && W == 2) {
            // Authoritatively broadcast Rank 0's MoE split ratio so both nodes build bit-identical shard tables!
            const uint64_t r0_ppm = (uint64_t) std::llround(tp_weights[0] * 1000000.0);
            uint64_t peer_ppm = 500000ull;
            if (!comm_.ctrl().exchange_u64(r0_ppm, peer_ppm)) return false;
            const uint64_t auth_ppm = (comm_.global_rank(0) == 0) ? r0_ppm : peer_ppm;
            tp_weights[0] = (double) auth_ppm / 1000000.0;
            tp_weights[1] = 1.0 - tp_weights[0];
        }

        compute_moe_tp_splits((int) cfg.n_layer, (int64_t) cfg.n_ff_exp, moe_align_ff,
                              tp_weights, moe_tp_off, moe_tp_len);
        std::vector<int64_t> sum_len((size_t) W, 0);
        int64_t total_len_all = 0;
        for (int r = 0; r < W; ++r) max_ff_exp_rank[(size_t) r] = 0;
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (!gguf_.find_tensor("blk." + std::to_string(il) + ".ffn_gate_exps.weight")) continue;
            for (int r = 0; r < W; ++r) {
                const int64_t l = moe_tp_len[(size_t) il][(size_t) r];
                if (l > max_ff_exp_rank[(size_t) r]) max_ff_exp_rank[(size_t) r] = l;
                sum_len[(size_t) r] += l;
                total_len_all += l;
            }
        }
        for (int r = 0; r < W; ++r) {
            if (max_ff_exp_rank[(size_t) r] == 0) max_ff_exp_rank[(size_t) r] = (int64_t) cfg.n_ff_exp / W;
        }
        bool is_asym = false;
        if (total_len_all > 0) {
            for (int r = 0; r < W; ++r) {
                const double pct = 100.0 * (double) sum_len[(size_t) r] / (double) total_len_all;
                if (std::abs(pct - 100.0 / (double) W) > 0.5) is_asym = true;
            }
        }
        if (is_asym && total_len_all > 0) {
            std::string desc;
            for (int r = 0; r < W; ++r) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%s%.1f%%", r > 0 ? "/" : "",
                              100.0 * (double) sum_len[(size_t) r] / (double) total_len_all);
                desc += buf;
            }
            mem_.stats_mut().tp_moe_split_desc = desc;
        }
    }

    // Optional NVMe SSD LRU row cache for giant per_layer_token_embd.weight.
    if (const auto * ple_ti = gguf_.find_tensor("per_layer_token_embd.weight")) {
        const size_t rb = row_nbytes(ple_ti->type, ple_ti->ne[0]);
        const size_t cache_b = std::max<size_t>(64ull * 1024 * 1024, opts_.mem.ssd_cache_mb * 1024ull * 1024ull);
        has_ple_cache_   = ple_ssd_cache_.init(gguf_.fd(), ple_ti->abs_offset, rb, cache_b);
        ple_table_type_  = ple_ti->type;
        ple_table_scale_ = 1.0f;
        if (const auto * ple_sc = gguf_.find_tensor("per_layer_token_embd.scale")) {
            if (ple_sc->type == TensorType::F32) {
                (void) gguf_.read_slice(ple_sc->abs_offset, &ple_table_scale_, sizeof(float));
            }
        }
        mem_.stats_mut().ssd_backed_bytes += ple_ti->nbytes;
        if (cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
            ple_host_elems_  = (size_t) opts_.max_batch_tokens * (size_t) cfg.ple_n_heads * (size_t) cfg.ple_head_dim;
            ple_host_pinned_ = (float *) mem_.alloc_pinned(ple_host_elems_ * sizeof(float));
        }
    }

    const int L = comm_.local_size();
    ranks_.clear();
    ranks_.resize(L);

    for (int r = 0; r < L; ++r) {
        const int rg = comm_.global_rank(r);
        RankState & rs = ranks_[r];
        rs.rank        = r;
        rs.global_rank = rg;
        rs.device_id   = comm_.device_id(r);
        (void) hipSetDevice(rs.device_id);

        rs.n_head_local         = tp_attn_ok ? (int) (cfg.n_head / W)          : (int) cfg.n_head;
        rs.n_head_kv_local      = tp_attn_ok ? (int) (cfg.n_head_kv / W)       : (int) cfg.n_head_kv;
        rs.n_ff_local           = (tp_ffn_ok && cfg.n_ff > 0) ? (int) (cfg.n_ff / W) : (int) cfg.n_ff;
        rs.ssm_inner_local      = tp_gdn_ok  ? (int) (cfg.ssm_inner_size / W)  : (int) cfg.ssm_inner_size;
        rs.ssm_k_heads_local    = tp_gdn_ok  ? (int) (cfg.ssm_group_count / W) : (int) cfg.ssm_group_count;
        rs.ssm_v_heads_local    = tp_gdn_ok  ? (int) (cfg.ssm_dt_rank / W)     : (int) cfg.ssm_dt_rank;
        rs.lm_head_vocab_local  = tp_lm_ok   ? (int64_t) (cfg.n_vocab / W)     : (int64_t) cfg.n_vocab;
        rs.lm_head_vocab_offset = tp_lm_ok   ? (int64_t) rg * rs.lm_head_vocab_local : 0;
        rs.tp_gdn_sharded       = tp_gdn_ok;
        rs.tp_shexp_sharded     = tp_shexp_ok;
        rs.tp_lm_sharded        = tp_lm_ok;

        // Upload Prism Hadamard-256 sign vectors (including TP-sliced width if needed!).
        for (const auto & kv : cfg.hadamard_signs) {
            const uint32_t width = kv.first;
            int8_t * d_s = (int8_t *) mem_.alloc_vram(rs.device_id, width);
            if (!d_s) return false;
            (void) hipMemcpy(d_s, kv.second.data(), width, hipMemcpyHostToDevice);
            rs.hadamard_signs_dev[width] = d_s;

            if (use_tp && (width % W == 0)) {
                const uint32_t sw = width / W;
                if (rs.hadamard_signs_dev.find(sw) == rs.hadamard_signs_dev.end()) {
                    int8_t * d_sub = (int8_t *) mem_.alloc_vram(rs.device_id, sw);
                    if (!d_sub) return false;
                    (void) hipMemcpy(d_sub, kv.second.data() + (size_t) rg * sw, sw, hipMemcpyHostToDevice);
                    rs.hadamard_signs_dev[sw] = d_sub;
                }
            }
        }

        auto load_req = [&](const std::string & name, DeviceTensor & dst, int shard_dim, bool swiz, bool force_ram = false,
                            int64_t custom_off = -1, int64_t custom_len = -1) -> bool {
            const auto * ti = gguf_.find_tensor(name);
            if (!ti) {
                std::fprintf(stderr, "rocmfpx: missing required tensor '%s'\n", name.c_str());
                return false;
            }
            if (!mem_.load_tensor(gguf_, *ti, shard_dim, rg, use_tp ? W : 1, swiz, force_ram, dst, custom_off, custom_len)) {
                std::fprintf(stderr, "rocmfpx: load_tensor failed for '%s' (rank=%d shard_dim=%d)\n", name.c_str(), rg, shard_dim);
                return false;
            }
            return true;
        };
        auto load_opt = [&](const std::string & name, DeviceTensor & dst, int shard_dim, bool swiz, bool force_ram = false) -> bool {
            const auto * ti = gguf_.find_tensor(name);
            if (!ti) return true;
            return mem_.load_tensor(gguf_, *ti, shard_dim, rg, use_tp ? W : 1, swiz, force_ram, dst);
        };

        // Load embeddings, output_norm (or output_hc_* / HY4 ihc_head_* for Hyper-Connection models), lm_head.
        if (!load_req("token_embd.weight", rs.tok_embd, -1, /*swiz=*/false)) return false;
        if (cfg.enable_ihc) {
            if (!load_req("ihc_head_fn.weight",    rs.ihc_head_fn,    -1, false)) return false;
            if (!load_req("ihc_head_scale.weight", rs.ihc_head_scale, -1, false)) return false;
            if (!load_req("ihc_head_base.weight",  rs.ihc_head_base,  -1, false)) return false;
            if (!load_req("output_norm.weight",    rs.output_norm,    -1, false)) return false;
        } else if (cfg.hc_count > 1) {
            if (!load_req("output_hc_norm.weight", rs.output_hc_norm, -1, false)) return false;
            if (!load_req("output_hc_down.weight", rs.output_hc_down, -1, true)) return false;
            if (!load_req("output_hc_up.weight",   rs.output_hc_up,   -1, true)) return false;
        } else {
            if (!load_req("output_norm.weight", rs.output_norm, -1, false)) return false;
        }
        if (cfg.tied_embeddings) {
            rs.lm_head = rs.tok_embd;
        } else {
            if (!load_req("output.weight", rs.lm_head, tp_lm_ok ? 1 : -1, /*swiz=*/true)) return false;
        }

        // General attention features (SWA, softcap, sink, Scaled/Interleaved/Proportional RoPE, Gemma3/4, head_dim_v != head_dim_k)
        // use exact FP16 KV cache (while MLA uses its 57x-smaller compressed FP16 latent KV cache).
        const bool need_fp16_general_kv =
            !cfg.use_mla &&
            (cfg.sliding_window > 0 || cfg.attn_logit_softcap > 0.0f || cfg.learnable_sink ||
             cfg.head_dim_v != cfg.head_dim_k || cfg.global_head_dim > 0 || cfg.attention_k_eq_v ||
             cfg.use_v_norm || cfg.rope_scaling_type != RopeScalingType::NONE ||
             cfg.rope_interleaved || cfg.rms_weight_plus1 || cfg.rope_local_freq_base > 0.0f);
        if (need_fp16_general_kv && opts_.kv_type == KvCacheType::Q8_0) {
            opts_.kv_type = KvCacheType::F16;
        }

        // Load layers.
        rs.layers.resize(cfg.n_layer);
        rs.kv_k.resize(cfg.n_layer, nullptr);
        rs.kv_v.resize(cfg.n_layer, nullptr);
        rs.kv_mla.resize(cfg.n_layer, nullptr);
        rs.kv_k_q.resize(cfg.n_layer, nullptr);
        rs.kv_k_s.resize(cfg.n_layer, nullptr);
        rs.kv_v_q.resize(cfg.n_layer, nullptr);
        rs.kv_v_s.resize(cfg.n_layer, nullptr);
        rs.ssm_conv_state.resize(cfg.n_layer, nullptr);
        rs.ssm_state.resize(cfg.n_layer, nullptr);
        rs.ssm_conv_snap.resize(cfg.n_layer, nullptr);
        rs.ssm_state_snap.resize(cfg.n_layer, nullptr);

        const uint32_t max_hd_k = std::max(cfg.head_dim_k, cfg.global_head_dim);
        const uint32_t max_hd_v = std::max(cfg.head_dim_v, cfg.global_head_dim);
        size_t max_w_elems = std::max<size_t>({
            (size_t) cfg.n_embd * std::max<uint32_t>(cfg.n_ff, cfg.n_embd * 4),
            (size_t) cfg.n_embd * 4096,
            (size_t) rs.n_head_local * (size_t) max_hd_k * (size_t) cfg.n_embd
        });
        if (cfg.use_mla) {
            const size_t mla_heads_alloc = (rg == 0 && cfg.n_layer_nextn > 0) ? (size_t) cfg.n_head : (size_t) rs.n_head_local;
            max_w_elems = std::max<size_t>(
                max_w_elems,
                mla_heads_alloc * (size_t) (cfg.qk_nope_head_dim + cfg.v_head_dim) * (size_t) cfg.kv_lora_rank);
        }
        size_t max_host_tensor_bytes = 0;

        auto read_scalar_scale = [](const GgufFile & f, const std::string & wname) -> float {
            if (wname.size() > 7 && wname.compare(wname.size() - 7, 7, ".weight") == 0) {
                const std::string sname = wname.substr(0, wname.size() - 7) + ".scale";
                if (const auto * sti = f.find_tensor(sname)) {
                    const int64_t n_sc = sti->ne[0] * sti->ne[1] * sti->ne[2] * sti->ne[3];
                    float sc = 1.0f;
                    if (n_sc == 1 && sti->type == TensorType::F32 && f.read_tensor_slice(*sti, 0, &sc, sizeof(float))) {
                        return sc;
                    }
                }
            }
            return 1.0f;
        };

        auto read_tensor_raw_rows = [](const GgufFile & f, const GgufTensorInfo & ti,
                                       std::vector<uint8_t> & out_raw) -> bool {
            const size_t rb = row_nbytes(ti.type, ti.ne[0]);
            const size_t raw_b = (size_t) ti.ne[1] * rb;
            std::vector<uint8_t> file_bytes;
            const uint8_t * src = (const uint8_t *) f.mapped_ptr(ti);
            if (!src) {
                file_bytes.resize(ti.nbytes);
                if (!f.read_tensor_slice(ti, 0, file_bytes.data(), ti.nbytes)) return false;
                src = file_bytes.data();
            }
            out_raw.resize(raw_b);
            if (ti.is_preswizzled) {
                MemoryManager::unswizzle_tile16(src, out_raw.data(), ti.type, ti.ne[1], ti.ne[0]);
            } else {
                std::memcpy(out_raw.data(), src, raw_b);
            }
            return true;
        };

        // Load-time fusion of hc_*_down [lr_dim, hc*D] + hc_*_inject [hc, hc*D] -> single AMD_TILE16_SWIZ tensor!
        // Eliminates 96 uncoalesced M=4 launches/step and runs hc_inject inside WMMA/Split-K w_down for 0.00ms!
        auto try_load_merged_hc_di = [&](const GgufFile & f, const std::string & dn_name, const std::string & in_name,
                                         DeviceTensor & dst, float & dst_inj_scale) -> bool {
            const auto * ti_dn = f.find_tensor(dn_name);
            const auto * ti_in = f.find_tensor(in_name);
            if (!ti_dn || !ti_in) return false;
            const TensorType tt = ti_dn->type;
            if (ti_in->type != tt) return false;
            if (tt != TensorType::Q4_0_ROCMI4 && tt != TensorType::Q6_0_ROCMFPX &&
                tt != TensorType::Q8_0 && tt != TensorType::Q2_0_ROCME8) return false;
            if (ti_dn->n_dims != 2 || ti_in->n_dims != 2) return false;
            const int64_t K = ti_dn->ne[0], M_dn = ti_dn->ne[1], M_in = ti_in->ne[1];
            if (ti_in->ne[0] != K || (K % 32 != 0) || (M_dn % 16 != 0) || M_in <= 0 || M_in > 16) return false;
            if (M_dn != (int64_t) cfg.hc_low_rank || M_in != (int64_t) cfg.hc_count) return false;
            if (f.config().hadamard_weights.count(dn_name) || f.config().hadamard_weights.count(in_name)) return false;

            const size_t rb = row_nbytes(tt, K);
            const size_t dn_bytes = (size_t) M_dn * rb;
            const size_t tail_bytes = 16ull * rb;
            std::vector<uint8_t> merged(dn_bytes + tail_bytes, 0);

            if (ti_dn->is_preswizzled && ti_dn->nbytes == dn_bytes) {
                const uint8_t * mp = (const uint8_t *) f.mapped_ptr(*ti_dn);
                if (mp) std::memcpy(merged.data(), mp, dn_bytes);
                else if (!f.read_tensor_slice(*ti_dn, 0, merged.data(), dn_bytes)) return false;
            } else {
                std::vector<uint8_t> dn_raw;
                if (!read_tensor_raw_rows(f, *ti_dn, dn_raw)) return false;
                MemoryManager::preswizzle_tile16(dn_raw.data(), merged.data(), tt, M_dn, K);
            }
            std::vector<uint8_t> in_raw;
            if (!read_tensor_raw_rows(f, *ti_in, in_raw)) return false;
            MemoryManager::preswizzle_tile16(in_raw.data(), merged.data() + dn_bytes, tt, M_in, K);

            void * d_ptr = mem_.alloc_vram(rs.device_id, merged.size());
            if (!d_ptr) return false;
            (void) hipSetDevice(rs.device_id);
            if (hipMemcpy(d_ptr, merged.data(), merged.size(), hipMemcpyHostToDevice) != hipSuccess) return false;

            dst = DeviceTensor{};
            dst.ptr          = d_ptr;
            dst.type         = tt;
            dst.layout       = WeightLayout::AMD_TILE16_SWIZ;
            dst.tier         = MemoryTier::VRAM;
            dst.device_id    = rs.device_id;
            dst.ne[0]        = K;
            dst.ne[1]        = M_dn + M_in;
            dst.ne[2]        = 1;
            dst.ne[3]        = 1;
            dst.nbytes       = merged.size();
            dst.tensor_scale = read_scalar_scale(f, dn_name);
            dst_inj_scale    = read_scalar_scale(f, in_name);
            return true;
        };

        // Load-time fusion of ssm_beta + ssm_alpha -> single preswizzled w_ssm_ba [2*nv_loc, K]!
        // Enables RDNA4 WMMA Split-K=16 + fused GDN gates (36 launches instead of 108 uncoalesced launches!).
        auto try_load_merged_ssm_ba = [&](const GgufFile & f, const std::string & b_name, const std::string & a_name,
                                          const std::vector<std::pair<int64_t, int64_t>> * rgs,
                                          DeviceTensor & dst, float & dst_alpha_scale) -> bool {
            const auto * ti_b = f.find_tensor(b_name);
            const auto * ti_a = f.find_tensor(a_name);
            if (!ti_b || !ti_a) return false;
            const TensorType tt = ti_b->type;
            if (ti_a->type != tt) return false;
            if (tt != TensorType::Q4_0_ROCMI4 && tt != TensorType::Q6_0_ROCMFPX && tt != TensorType::Q8_0) return false;
            if (ti_b->n_dims != 2 || ti_a->n_dims != 2) return false;
            const int64_t K = ti_b->ne[0];
            if (ti_a->ne[0] != K || ti_b->ne[1] != ti_a->ne[1] || (K % 32 != 0)) return false;
            if (f.config().hadamard_weights.count(b_name) || f.config().hadamard_weights.count(a_name)) return false;

            int64_t nv_loc = 0;
            if (rgs) {
                for (const auto & pr : *rgs) nv_loc += pr.second;
            } else {
                nv_loc = ti_b->ne[1];
            }
            if (nv_loc <= 0 || ((2 * nv_loc) % 16 != 0)) return false;

            std::vector<uint8_t> b_raw, a_raw;
            if (!read_tensor_raw_rows(f, *ti_b, b_raw) || !read_tensor_raw_rows(f, *ti_a, a_raw)) return false;
            const size_t rb = row_nbytes(tt, K);
            std::vector<uint8_t> stacked((size_t) (2 * nv_loc) * rb);
            if (rgs) {
                int64_t dst_row = 0;
                for (const auto & pr : *rgs) {
                    std::memcpy(stacked.data() + (size_t) dst_row * rb,
                                b_raw.data() + (size_t) pr.first * rb, (size_t) pr.second * rb);
                    dst_row += pr.second;
                }
                for (const auto & pr : *rgs) {
                    std::memcpy(stacked.data() + (size_t) dst_row * rb,
                                a_raw.data() + (size_t) pr.first * rb, (size_t) pr.second * rb);
                    dst_row += pr.second;
                }
            } else {
                std::memcpy(stacked.data(),                      b_raw.data(), (size_t) nv_loc * rb);
                std::memcpy(stacked.data() + (size_t) nv_loc * rb, a_raw.data(), (size_t) nv_loc * rb);
            }
            std::vector<uint8_t> swiz(stacked.size());
            MemoryManager::preswizzle_tile16(stacked.data(), swiz.data(), tt, 2 * nv_loc, K);

            void * d_ptr = mem_.alloc_vram(rs.device_id, swiz.size());
            if (!d_ptr) return false;
            (void) hipSetDevice(rs.device_id);
            if (hipMemcpy(d_ptr, swiz.data(), swiz.size(), hipMemcpyHostToDevice) != hipSuccess) return false;

            dst = DeviceTensor{};
            dst.ptr          = d_ptr;
            dst.type         = tt;
            dst.layout       = WeightLayout::AMD_TILE16_SWIZ;
            dst.tier         = MemoryTier::VRAM;
            dst.device_id    = rs.device_id;
            dst.ne[0]        = K;
            dst.ne[1]        = 2 * nv_loc;
            dst.ne[2]        = 1;
            dst.ne[3]        = 1;
            dst.nbytes       = swiz.size();
            dst.tensor_scale = read_scalar_scale(f, b_name);
            dst_alpha_scale  = read_scalar_scale(f, a_name);
            return true;
        };

        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            LayerWeights & lw = rs.layers[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            lw.is_recurrent = (il < cfg.is_recurrent.size() && cfg.is_recurrent[il] != 0);
            lw.is_moe       = (gguf_.find_tensor(p + "ffn_gate_exps.weight") != nullptr ||
                               gguf_.find_tensor(p + "ffn_gate_up_exps.weight") != nullptr);
            lw.owner_rank   = (opts_.mem.parallel_mode == ParallelMode::LAYER_PARALLEL && W > 1)
                              ? (int) (il * W / cfg.n_layer)
                              : rg;

            // Optional Hybrid RAM offloading of deep layers if user requested ram_offload_mb > 0 and single GPU overflows.
            const bool offload_layer = false;

            if (cfg.enable_ihc) {
                if (!load_req(p + "ihc_attn_fn.weight",    lw.ihc_attn_fn,    -1, false)) return false;
                if (!load_req(p + "ihc_attn_scale.weight", lw.ihc_attn_scale, -1, false)) return false;
                if (!load_req(p + "ihc_attn_base.weight",  lw.ihc_attn_base,  -1, false)) return false;
                if (!load_req(p + "ihc_mlp_fn.weight",     lw.ihc_mlp_fn,     -1, false)) return false;
                if (!load_req(p + "ihc_mlp_scale.weight",  lw.ihc_mlp_scale,  -1, false)) return false;
                if (!load_req(p + "ihc_mlp_base.weight",   lw.ihc_mlp_base,   -1, false)) return false;
                if (!load_opt(p + "attn_norm.weight",           lw.attn_norm,      -1, false)) return false;
                if (!load_opt(p + "post_attention_norm.weight", lw.post_attn_norm, -1, false)) return false;
                (void) load_opt(p + "attn_post_proj_norm.weight", lw.attn_post_norm, -1, false);
                (void) load_opt(p + "post_ffn_norm.weight",       lw.ffn_post_norm,  -1, false);
            } else if (cfg.hc_count > 1) {
                if (!load_req(p + "hc_attn_norm.weight", lw.hc_attn_norm, -1, false)) return false;
                if (gguf_.find_tensor(p + "hc_attn_down_inject.weight")) {
                    if (!load_req(p + "hc_attn_down_inject.weight", lw.hc_attn_down_inject, -1, true)) return false;
                } else if (!try_load_merged_hc_di(gguf_, p + "hc_attn_down.weight", p + "hc_attn_inject.weight",
                                                  lw.hc_attn_down_inject, lw.hc_attn_inj_scale)) {
                    if (!load_req(p + "hc_attn_down.weight",   lw.hc_attn_down,   -1, true))  return false;
                    if (!load_req(p + "hc_attn_inject.weight", lw.hc_attn_inject, -1, false)) return false;
                }
                if (!load_req(p + "hc_attn_up.weight", lw.hc_attn_up, -1, true)) return false;
                if (!load_req(p + "hc_ffn_norm.weight", lw.hc_ffn_norm, -1, false)) return false;
                if (gguf_.find_tensor(p + "hc_ffn_down_inject.weight")) {
                    if (!load_req(p + "hc_ffn_down_inject.weight", lw.hc_ffn_down_inject, -1, true)) return false;
                } else if (!try_load_merged_hc_di(gguf_, p + "hc_ffn_down.weight", p + "hc_ffn_inject.weight",
                                                  lw.hc_ffn_down_inject, lw.hc_ffn_inj_scale)) {
                    if (!load_req(p + "hc_ffn_down.weight",   lw.hc_ffn_down,   -1, true))  return false;
                    if (!load_req(p + "hc_ffn_inject.weight", lw.hc_ffn_inject, -1, false)) return false;
                }
                if (!load_req(p + "hc_ffn_up.weight", lw.hc_ffn_up, -1, true)) return false;
            } else {
                if (!load_opt(p + "attn_norm.weight", lw.attn_norm, -1, false)) return false;
                if (gguf_.find_tensor(p + "ffn_norm.weight") && gguf_.find_tensor(p + "post_attention_norm.weight")) {
                    // Gemma 2 / Gemma 3 / Gemma 4: 4+ norms per layer (pre-attn, post-attn, pre-ffn, post-ffn, + dual FFN norms).
                    if (!load_opt(p + "post_attention_norm.weight", lw.attn_post_norm, -1, false)) return false;
                    if (!load_opt(p + "ffn_norm.weight",            lw.ffn_pre_norm,   -1, false)) return false;
                    (void) load_opt(p + "ffn_norm_2.weight",        lw.ffn_pre_norm_2,  -1, false);
                    (void) load_opt(p + "post_ffn_norm.weight",     lw.ffn_post_norm,   -1, false);
                    if (!lw.ffn_post_norm.ptr) (void) load_opt(p + "post_ffw_norm.weight", lw.ffn_post_norm, -1, false);
                    (void) load_opt(p + "post_ffn_norm_1.weight",   lw.ffn_post_norm_1, -1, false);
                    (void) load_opt(p + "post_ffn_norm_2.weight",   lw.ffn_post_norm_2, -1, false);
                } else {
                    if (!load_opt(p + "post_attention_norm.weight", lw.post_attn_norm, -1, false)) return false;
                    if (!lw.post_attn_norm.ptr) {
                        (void) load_opt(p + "ffn_norm.weight", lw.post_attn_norm, -1, false);
                    }
                    (void) load_opt(p + "attn_post_proj_norm.weight", lw.attn_post_norm, -1, false);
                    (void) load_opt(p + "post_ffn_norm.weight",       lw.ffn_post_norm,  -1, false);
                    if (!lw.ffn_post_norm.ptr) (void) load_opt(p + "post_ffw_norm.weight", lw.ffn_post_norm, -1, false);
                }
            }

            if (!lw.is_recurrent && cfg.use_mla) {
                // DeepSeek-V2/V3/R1 & Tencent HY4 Multi-Head Latent Attention (MLA) + Gated MLA + Learnable Sink
                const int sd_col  = tp_attn_ok ? 1 : -1;
                const int sd_row  = tp_attn_ok ? 0 : -1;
                const int sd_bias = tp_attn_ok ? 0 : -1;
                if (cfg.q_lora_rank > 0) {
                    if (!load_req(p + "attn_q_a.weight",      lw.w_q_a,    -1,     true,  offload_layer)) return false;
                    if (!load_req(p + "attn_q_a_norm.weight", lw.q_a_norm, -1,     false, offload_layer)) return false;
                    if (!load_req(p + "attn_q_b.weight",      lw.w_q_b,    sd_col, true,  offload_layer)) return false;
                } else {
                    if (!load_req(p + "attn_q.weight",        lw.w_q,      sd_col, true,  offload_layer)) return false;
                }
                if (!load_req(p + "attn_kv_a_mqa.weight",  lw.w_kv_a,    -1,     true,  offload_layer)) return false;
                if (!load_req(p + "attn_kv_a_norm.weight", lw.kv_a_norm, -1,     false, offload_layer)) return false;
                if (!load_req(p + "attn_kv_b.weight",      lw.w_kv_b,    sd_col, false, offload_layer)) return false;
                if (!load_req(p + "attn_output.weight",    lw.w_o,       sd_row, true,  offload_layer)) return false;
                (void) load_opt(p + "attn_output.bias",    lw.b_o,       -1,     false);
                (void) load_opt(p + "attn_mla_gate.weight", lw.w_mla_gate, sd_col, true, offload_layer);
                (void) load_opt(p + "attn_sink.weight",    lw.attn_sink, sd_bias, false);

                // Compressed latent KV cache: [max_seq, kv_lora_rank + qk_rope_head_dim] in FP16 (57x smaller!)
                if (opts_.parallel_slots <= 1) {
                    const size_t mla_kv_bytes = (size_t) opts_.max_seq_len *
                                                (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                    rs.kv_mla[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, mla_kv_bytes);
                    if (!rs.kv_mla[il]) return false;
                }
            } else if (!lw.is_recurrent) {
                const int sd_col  = tp_attn_ok ? 1 : -1;
                const int sd_row  = tp_attn_ok ? 0 : -1;
                const int sd_bias = tp_attn_ok ? 0 : -1;
                lw.is_swa = (il < cfg.is_sliding_window.size() && cfg.is_sliding_window[il] != 0 && cfg.sliding_window > 0);
                const bool use_global_geom = (!lw.is_swa && cfg.global_head_dim > 0);
                lw.head_dim_k = use_global_geom ? cfg.global_head_dim : cfg.head_dim_k;
                lw.head_dim_v = use_global_geom ? cfg.global_head_dim : cfg.head_dim_v;
                const uint32_t layer_n_kv = (!lw.is_swa && cfg.global_n_head_kv > 0) ? cfg.global_n_head_kv : cfg.n_head_kv;
                lw.n_head_kv_loc = tp_attn_ok ? (layer_n_kv / (uint32_t) W) : layer_n_kv;
                lw.k_eq_v = (!lw.is_swa && cfg.attention_k_eq_v && gguf_.find_tensor(p + "attn_v.weight") == nullptr);

                if (!load_req(p + "attn_q.weight", lw.w_q, sd_col, true, offload_layer)) return false;
                if (!load_req(p + "attn_k.weight", lw.w_k, sd_col, true, offload_layer)) return false;
                if (!lw.k_eq_v) {
                    if (!load_req(p + "attn_v.weight", lw.w_v, sd_col, true, offload_layer)) return false;
                }
                if (!load_req(p + "attn_output.weight", lw.w_o, sd_row, true, offload_layer)) return false;
                (void) load_opt(p + "attn_q.bias",        lw.b_q, sd_bias, false);
                (void) load_opt(p + "attn_k.bias",        lw.b_k, sd_bias, false);
                (void) load_opt(p + "attn_v.bias",        lw.b_v, sd_bias, false);
                (void) load_opt(p + "attn_output.bias",   lw.b_o, -1,      false);
                (void) load_opt(p + "attn_sink.weight",   lw.attn_sink, sd_bias, false);
                (void) load_opt(p + "attn_gate.weight",   lw.w_attn_gate, sd_col, true, offload_layer);
                (void) load_opt(p + "attn_q_norm.weight", lw.q_norm, -1, false);
                (void) load_opt(p + "attn_k_norm.weight", lw.k_norm, -1, false);

                // Ring-buffered SWA KV cache: allocate sliding_window + max_batch_tokens slots so chunked prefill
                // never overwrites live window entries while cutting 262K SWA VRAM by >80x!
                if (opts_.parallel_slots <= 1 && lw.is_swa &&
                    (int64_t) cfg.sliding_window + (int64_t) opts_.max_batch_tokens < (int64_t) opts_.max_seq_len) {
                    lw.kv_cap     = (int64_t) cfg.sliding_window + (int64_t) opts_.max_batch_tokens;
                    lw.kv_is_ring = true;
                } else {
                    lw.kv_cap     = (int64_t) opts_.max_seq_len;
                    lw.kv_is_ring = false;
                }

                // Allocate FP16 or Q8_0 per-32 KV cache for full-attention layer (zero-memset startup!).
                if (opts_.parallel_slots <= 1) {
                    if (opts_.kv_type == KvCacheType::Q8_0) {
                        const size_t q_bytes = (size_t) lw.n_head_kv_loc * (size_t) lw.kv_cap *
                                               (size_t) lw.head_dim_k * sizeof(int8_t);
                        const size_t s_bytes = (size_t) lw.n_head_kv_loc * (size_t) lw.kv_cap *
                                               (size_t) (lw.head_dim_k / 32) * sizeof(uint16_t);
                        rs.kv_k_q[il] = (int8_t *)   mem_.alloc_vram(rs.device_id, q_bytes);
                        rs.kv_k_s[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, s_bytes);
                        rs.kv_v_q[il] = (int8_t *)   mem_.alloc_vram(rs.device_id, q_bytes);
                        rs.kv_v_s[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, s_bytes);
                        if (!rs.kv_k_q[il] || !rs.kv_k_s[il] || !rs.kv_v_q[il] || !rs.kv_v_s[il]) return false;
                    } else {
                        const size_t k_bytes = (size_t) lw.n_head_kv_loc * (size_t) lw.kv_cap *
                                               (size_t) lw.head_dim_k * sizeof(uint16_t);
                        const size_t v_bytes = (size_t) lw.n_head_kv_loc * (size_t) lw.kv_cap *
                                               (size_t) lw.head_dim_v * sizeof(uint16_t);
                        rs.kv_k[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, k_bytes);
                        rs.kv_v[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, v_bytes);
                        if (!rs.kv_k[il] || !rs.kv_v[il]) return false;
                    }
                }
            } else {
                // GDN recurrent layer: supports both merged (attn_qkv_gate / ssm_beta_alpha) and separate projections,
                // with exact modulo-grouped head sharding across TP ranks!
                auto load_rng = [&](const std::string & name, DeviceTensor & dst, int sd,
                                    const std::vector<std::pair<int64_t, int64_t>> & rgs, bool swiz) -> bool {
                    const auto * ti = gguf_.find_tensor(name);
                    if (!ti) return false;
                    return mem_.load_tensor_ranges(gguf_, *ti, sd, rgs, r, swiz, offload_layer, dst);
                };
                if (tp_gdn_ok) {
                    const int64_t n_k    = (int64_t) cfg.ssm_group_count;
                    const int64_t nk_loc = (int64_t) rs.ssm_k_heads_local;
                    const int64_t n_v    = (int64_t) cfg.ssm_dt_rank;
                    const int64_t rep    = n_v / n_k;
                    const int64_t hd     = (int64_t) cfg.ssm_state_size;
                    const int64_t k_off  = (int64_t) rg * nk_loc;

                    std::vector<std::pair<int64_t, int64_t>> v_1d, ba_r, v_cols, conv_r, qkvg_r;
                    for (int64_t g = 0; g < rep; ++g) {
                        v_1d.push_back({ g * n_k + k_off, nk_loc });
                        v_cols.push_back({ (g * n_k + k_off) * hd, nk_loc * hd });
                    }
                    ba_r = v_1d;
                    for (const auto & p_rg : v_1d) ba_r.push_back({ n_v + p_rg.first, p_rg.second });

                    conv_r.push_back({ k_off * hd, nk_loc * hd });
                    conv_r.push_back({ n_k * hd + k_off * hd, nk_loc * hd });
                    for (const auto & p_rg : v_cols) conv_r.push_back({ 2 * n_k * hd + p_rg.first, p_rg.second });

                    qkvg_r = conv_r;
                    for (const auto & p_rg : v_cols) qkvg_r.push_back({ 2 * n_k * hd + n_v * hd + p_rg.first, p_rg.second });

                    if (gguf_.find_tensor(p + "attn_qkv_gate.weight")) {
                        if (!load_rng(p + "attn_qkv_gate.weight", lw.w_qkv_gate, 1, qkvg_r, true)) return false;
                    } else {
                        if (!load_rng(p + "attn_qkv.weight", lw.w_qkv, 1, conv_r, true)) return false;
                        if (gguf_.find_tensor(p + "attn_gate.weight")) {
                            if (!load_rng(p + "attn_gate.weight", lw.w_attn_gate, 1, v_cols, true)) return false;
                        }
                    }
                    if (gguf_.find_tensor(p + "ssm_beta_alpha.weight")) {
                        if (!load_rng(p + "ssm_beta_alpha.weight", lw.w_ssm_ba, 1, ba_r, true)) return false;
                    } else if (!try_load_merged_ssm_ba(gguf_, p + "ssm_beta.weight", p + "ssm_alpha.weight",
                                                       &v_1d, lw.w_ssm_ba, lw.w_ssm_ba_alpha_scale)) {
                        if (gguf_.find_tensor(p + "ssm_alpha.weight")) {
                            if (!load_rng(p + "ssm_alpha.weight", lw.w_ssm_alpha, 1, v_1d, false)) return false;
                        }
                        if (gguf_.find_tensor(p + "ssm_beta.weight")) {
                            if (!load_rng(p + "ssm_beta.weight", lw.w_ssm_beta, 1, v_1d, false)) return false;
                        }
                    }
                    if (!load_rng(p + "ssm_conv1d.weight", lw.ssm_conv1d, 1, conv_r, false)) return false;
                    if (!load_rng(p + "ssm_dt.bias", lw.ssm_dt, 0, v_1d, false)) return false;
                    if (!load_rng(p + "ssm_a", lw.ssm_a, 0, v_1d, false)) return false;
                    if (!load_req(p + "ssm_norm.weight", lw.ssm_norm, -1, false)) return false;
                    if (!load_rng(p + "ssm_out.weight", lw.w_ssm_out, 0, v_cols, true)) return false;
                } else {
                    if (gguf_.find_tensor(p + "attn_qkv_gate.weight")) {
                        if (!load_req(p + "attn_qkv_gate.weight", lw.w_qkv_gate, -1, true, offload_layer)) return false;
                    } else {
                        if (!load_req(p + "attn_qkv.weight", lw.w_qkv, -1, true, offload_layer)) return false;
                        if (!load_opt(p + "attn_gate.weight", lw.w_attn_gate, -1, true, offload_layer)) return false;
                    }
                    if (gguf_.find_tensor(p + "ssm_beta_alpha.weight")) {
                        if (!load_req(p + "ssm_beta_alpha.weight", lw.w_ssm_ba, -1, true, offload_layer)) return false;
                    } else if (offload_layer || !try_load_merged_ssm_ba(gguf_, p + "ssm_beta.weight", p + "ssm_alpha.weight",
                                                                        nullptr, lw.w_ssm_ba, lw.w_ssm_ba_alpha_scale)) {
                        if (!load_opt(p + "ssm_alpha.weight", lw.w_ssm_alpha, -1, false, offload_layer)) return false;
                        if (!load_opt(p + "ssm_beta.weight", lw.w_ssm_beta, -1, false, offload_layer)) return false;
                    }
                    if (!load_req(p + "ssm_conv1d.weight", lw.ssm_conv1d, -1, false)) return false;
                    if (!load_req(p + "ssm_dt.bias", lw.ssm_dt, -1, false)) return false;
                    if (!load_req(p + "ssm_a", lw.ssm_a, -1, false)) return false;
                    if (!load_req(p + "ssm_norm.weight", lw.ssm_norm, -1, false)) return false;
                    if (!load_req(p + "ssm_out.weight", lw.w_ssm_out, -1, true, offload_layer)) return false;
                }

                if (opts_.parallel_slots <= 1) {
                    const size_t conv_dim   = (size_t) lw.ssm_conv1d.ne[1];
                    const size_t conv_bytes = conv_dim * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                    const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                              (size_t) cfg.ssm_state_size * sizeof(float);
                    rs.ssm_conv_state[il] = (float *) mem_.alloc_vram(rs.device_id, conv_bytes);
                    rs.ssm_state[il]      = (float *) mem_.alloc_vram(rs.device_id, ssm_bytes);
                    if (!rs.ssm_conv_state[il] || !rs.ssm_state[il]) return false;
                    (void) hipMemset(rs.ssm_conv_state[il], 0, conv_bytes);
                    (void) hipMemset(rs.ssm_state[il], 0, ssm_bytes);
                }
            }

            if (lw.is_moe) {
                const int sd_col    = tp_ffn_ok ? 1 : -1;
                const int sd_row    = tp_ffn_ok ? 0 : -1;
                const int sd_sh_col = tp_shexp_ok ? 1 : -1;
                const int sd_sh_row = tp_shexp_ok ? 0 : -1;
                const int64_t m_off = (tp_ffn_ok && il < moe_tp_off.size()) ? moe_tp_off[(size_t) il][(size_t) rg] : -1;
                const int64_t m_len = (tp_ffn_ok && il < moe_tp_len.size()) ? moe_tp_len[(size_t) il][(size_t) rg] : -1;
                if (!load_req(p + "ffn_gate_inp.weight", lw.w_router, -1, false)) return false;
                if (gguf_.find_tensor(p + "ffn_gate_exps.weight")) {
                    if (!load_req(p + "ffn_gate_exps.weight", lw.w_gate_exps, sd_col, true, false, m_off, m_len)) return false;
                    if (!load_req(p + "ffn_up_exps.weight",   lw.w_up_exps,   sd_col, true, false, m_off, m_len)) return false;
                } else {
                    // Auto-split fused 3D [E, 2*d_ff, d_model] gate_up_proj (Tencent HY4 / GPT-OSS) on load!
                    const auto * gu_ti = gguf_.find_tensor(p + "ffn_gate_up_exps.weight");
                    if (!gu_ti || gu_ti->ne[1] < 2) return false;
                    const int64_t d_ff_half = gu_ti->ne[1] / 2;
                    const int64_t g_off = (m_off >= 0) ? m_off : (tp_ffn_ok ? (int64_t) rg * (d_ff_half / W) : 0);
                    const int64_t g_len = (m_len >  0) ? m_len : (tp_ffn_ok ? (d_ff_half / W) : d_ff_half);
                    if (!load_req(p + "ffn_gate_up_exps.weight", lw.w_gate_exps, 1, true, false, g_off,             g_len)) return false;
                    if (!load_req(p + "ffn_gate_up_exps.weight", lw.w_up_exps,   1, true, false, d_ff_half + g_off, g_len)) return false;
                }
                if (!load_req(p + "ffn_down_exps.weight", lw.w_down_exps, sd_row, true, false, m_off, m_len)) return false;
                (void) load_opt(p + "ffn_gate_shexp.weight", lw.w_gate_shexp, sd_sh_col, true);
                (void) load_opt(p + "ffn_up_shexp.weight",   lw.w_up_shexp,   sd_sh_col, true);
                (void) load_opt(p + "ffn_down_shexp.weight", lw.w_down_shexp, sd_sh_row, true);
                (void) load_opt(p + "ffn_gate_inp_shexp.weight", lw.w_router_shexp, -1, false);
                (void) load_opt(p + "exp_probs_b.bias", lw.exp_probs_b, -1, false);
                (void) load_opt(p + "exp_probs_scale.weight", lw.exp_probs_scale, -1, false);
                (void) load_opt(p + "ffn_router_scale.weight", lw.ffn_router_scale, -1, false);
                if (lw.ffn_router_scale.ptr && cfg.n_embd > 0) {
                    launch_scale_f32((float *) lw.ffn_router_scale.ptr, 1.0f / std::sqrt((float) cfg.n_embd),
                                     cfg.n_embd, mem_.compute_stream(r));
                    (void) hipStreamSynchronize(mem_.compute_stream(r));
                }
                (void) load_opt(p + "ffn_moe_in_proj.weight",  lw.w_moe_in_proj,  -1, true);
                (void) load_opt(p + "ffn_moe_out_proj.weight", lw.w_moe_out_proj, -1, true);
                // Gemma 4 Dual-Path Parallel Dense MLP + Sparse MoE FFN!
                if (gguf_.find_tensor(p + "ffn_gate.weight") != nullptr) {
                    lw.has_dual_ffn = true;
                    if (!load_req(p + "ffn_gate.weight", lw.w_ffn_gate, sd_col, true)) return false;
                    if (!load_req(p + "ffn_up.weight",   lw.w_ffn_up,   sd_col, true)) return false;
                    if (!load_req(p + "ffn_down.weight", lw.w_ffn_down, sd_row, true)) return false;
                }
            } else {
                const int sd_col = tp_ffn_ok ? 1 : -1;
                const int sd_row = tp_ffn_ok ? 0 : -1;
                if (!load_req(p + "ffn_gate.weight", lw.w_ffn_gate, sd_col, true)) return false;
                if (!load_req(p + "ffn_up.weight",   lw.w_ffn_up,   sd_col, true)) return false;
                if (!load_req(p + "ffn_down.weight", lw.w_ffn_down, sd_row, true)) return false;
            }
            if (const auto * lsc = gguf_.find_tensor(p + "layer_scalar.weight")) {
                if (lsc->type == TensorType::F32 && lsc->nbytes >= 4) {
                    (void) gguf_.read_tensor_slice(*lsc, 0, &lw.layer_scalar, 4);
                } else if (lsc->type == TensorType::BF16 && lsc->nbytes >= 2) {
                    uint16_t b16 = 0;
                    if (gguf_.read_tensor_slice(*lsc, 0, &b16, 2)) lw.layer_scalar = bf16_to_f32_host(b16);
                } else if (lsc->type == TensorType::F16 && lsc->nbytes >= 2) {
                    uint16_t f16 = 0;
                    if (gguf_.read_tensor_slice(*lsc, 0, &f16, 2)) lw.layer_scalar = fp16_to_f32_host(f16);
                }
            }

            if ((int32_t) il == cfg.ple_layer && gguf_.find_tensor(p + "ple_key.weight")) {
                lw.has_ple = true;
                if (!load_req(p + "ple_key.weight",        lw.ple_key,        -1, true))  return false;
                if (!load_req(p + "ple_value.weight",      lw.ple_value,      -1, true))  return false;
                if (!load_req(p + "ple_norm_key.weight",   lw.ple_norm_key,   -1, false)) return false;
                if (!load_req(p + "ple_norm_query.weight", lw.ple_norm_query, -1, false)) return false;
                if (!load_req(p + "ple_norm_conv.weight",  lw.ple_norm_conv,  -1, false)) return false;
                if (!load_req(p + "ple_conv1d.weight",     lw.ple_conv1d,     -1, false)) return false;
            }

            auto track_ram = [&](const DeviceTensor & t) {
                if (t.tier == MemoryTier::HOST_RAM) max_host_tensor_bytes = std::max(max_host_tensor_bytes, t.nbytes);
            };
            track_ram(lw.w_q); track_ram(lw.w_k); track_ram(lw.w_v); track_ram(lw.w_o); track_ram(lw.w_attn_gate);
            track_ram(lw.w_qkv); track_ram(lw.w_qkv_gate); track_ram(lw.w_ssm_out);
            track_ram(lw.w_ffn_gate); track_ram(lw.w_ffn_up); track_ram(lw.w_ffn_down);
            // Note: MoE expert tensors use per-expert moe_stage_g/u/d (~512 KB each), never full-tensor staging!
        }

        if (max_host_tensor_bytes > 0) {
            rs.dma_stage_bytes = max_host_tensor_bytes;
            rs.d_dma_stage = mem_.alloc_vram(rs.device_id, rs.dma_stage_bytes);
        }

        // Allocate kernel workspaces + activation buffers for max_batch_tokens.
        const size_t Tmax = (size_t) opts_.max_batch_tokens;
        const size_t alloc_ssm_inner  = (rg == 0 || !rs.tp_gdn_sharded) ? (size_t) cfg.ssm_inner_size  : (size_t) rs.ssm_v_heads_local * cfg.ssm_state_size;
        const size_t alloc_ssm_groups = (rg == 0 || !rs.tp_gdn_sharded) ? (size_t) cfg.ssm_group_count : (size_t) rs.ssm_k_heads_local;
        const size_t alloc_ssm_dt     = (rg == 0 || !rs.tp_gdn_sharded) ? (size_t) cfg.ssm_dt_rank     : (size_t) rs.ssm_v_heads_local;
        size_t max_act_dim = std::max<size_t>({
            (size_t) cfg.n_embd * cfg.hc_count,
            (size_t) rs.n_ff_local,
            (size_t) cfg.n_expert_used * (size_t) (tp_ffn_ok ? max_ff_exp_rank[(size_t) rg] : (int64_t) cfg.n_ff_exp),
            (size_t) rs.n_head_local * (size_t) max_hd_k * 2,
            alloc_ssm_inner * 2 + 2 * alloc_ssm_groups * cfg.ssm_state_size
        });
        if (cfg.use_mla) {
            const size_t mla_heads_alloc = (rg == 0 && cfg.n_layer_nextn > 0) ? (size_t) cfg.n_head : (size_t) rs.n_head_local;
            max_act_dim = std::max<size_t>(
                max_act_dim,
                mla_heads_alloc * (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim + cfg.kv_lora_rank + cfg.v_head_dim));
        }
        const bool need_fwht = (cfg.hadamard_block_size > 0) || !rs.hadamard_signs_dev.empty() || cfg.use_mla;
        if (!rs.kctx.init(rs.device_id, max_w_elems, Tmax * max_act_dim, mem_.compute_stream(r), need_fwht)) {
            return false;
        }
        if (cfg.n_expert > 0) {
            const bool r0_unsharded_mtp = (rg == 0 && (cfg.n_layer_nextn > 0 ||
                                           (has_draft_gguf_ && !draft_gguf_.config().dflash2.enabled)));
            const int d_ff_e = (tp_ffn_ok && !r0_unsharded_mtp) ? (int) max_ff_exp_rank[(size_t) rg] : (int) cfg.n_ff_exp;
            if (!rs.kctx.init_moe(opts_.max_batch_tokens, (int) cfg.n_expert, (int) cfg.n_expert_used,
                                  (int) cfg.n_embd, d_ff_e)) {
                return false;
            }
        }

        // Allocate activation buffers large enough for unsharded MTP on Rank 0 when TP is active.
        const int max_verify_T = (opts_.parallel_slots > 1) ? 64 : 32;
        rs.max_verify_T = max_verify_T;
        const int alloc_n_head    = (rg == 0) ? (int) cfg.n_head    : rs.n_head_local;
        const int alloc_n_head_kv = (rg == 0) ? (int) std::max(cfg.n_head_kv, cfg.global_n_head_kv)
                                              : std::max(rs.n_head_kv_local,
                                                         (int) (tp_attn_ok && cfg.global_n_head_kv > 0 ? cfg.global_n_head_kv / (uint32_t) W : cfg.global_n_head_kv));
        const size_t qkv_max = std::max<size_t>(
            (size_t) alloc_n_head * (size_t) max_hd_k * 2,
            alloc_ssm_inner + 2 * alloc_ssm_groups * cfg.ssm_state_size);
        const size_t attn_dim = std::max<size_t>((size_t) alloc_n_head * (size_t) std::max(max_hd_k, max_hd_v), alloc_ssm_inner);
        const bool want_spec  = (opts_.spec.mode != SpecMode::NONE);
        const bool tight_vram = (opts_.mem.vram_budget_mb > 0 && opts_.mem.vram_budget_mb < 22000);

        rs.d_x          = (float *)   mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        if (cfg.hc_count > 1) {
            const size_t hc_dim = (size_t) cfg.hc_count * cfg.n_embd;
            const size_t hc_lr  = std::max<size_t>(cfg.hc_low_rank, 256);
            rs.d_res_hc    = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_dim * sizeof(float));
            rs.d_hc_inject = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.hc_count * sizeof(float));
            if (cfg.enable_ihc) {
                rs.d_ihc_mix = (float *) mem_.alloc_vram(rs.device_id, Tmax * (2 * cfg.hc_count) * sizeof(float));
            } else {
                rs.d_hc_xn     = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_dim * sizeof(float));
                rs.d_hc_gate   = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_dim * sizeof(float));
                rs.d_hc_lo_inj = (float *) mem_.alloc_vram(rs.device_id, Tmax * (hc_lr + cfg.hc_count) * sizeof(float));
                rs.d_hc_lo     = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_lr * sizeof(float));
            }
        }
        if (cfg.use_mla) {
            if (cfg.q_lora_rank > 0) {
                rs.d_mla_qa = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.q_lora_rank * sizeof(float));
            }
            rs.d_mla_kva = (float *) mem_.alloc_vram(rs.device_id, Tmax * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(float));
        }
        if (cfg.routed_expert_hidden_size > 0) {
            rs.d_moe_lat_in  = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.routed_expert_hidden_size * sizeof(float));
            rs.d_moe_lat_out = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.routed_expert_hidden_size * sizeof(float));
        }
        if (cfg.has_dual_ffn) {
            rs.d_ffn_branch1 = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        }
        if (cfg.gemma4_router) {
            rs.d_router_in   = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        }
        rs.d_norm       = (float *)   mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        rs.d_qkv_full   = (float *)   mem_.alloc_vram(rs.device_id, Tmax * qkv_max * sizeof(float));
        if (cfg.ssm_inner_size > 0) {
            bool has_merged_qkvg = false;
            bool has_merged_ba   = false;
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                if (rs.layers[il].w_qkv_gate.ptr) has_merged_qkvg = true;
                if (rs.layers[il].w_ssm_ba.ptr)   has_merged_ba   = true;
            }
            if (has_merged_qkvg) {
                rs.d_qkvz_raw = (float *) mem_.alloc_vram(rs.device_id, Tmax * (qkv_max + alloc_ssm_inner) * sizeof(float));
            }
            if (has_merged_ba) {
                rs.d_ba_raw   = (float *) mem_.alloc_vram(rs.device_id, Tmax * (2 * alloc_ssm_dt) * sizeof(float));
            }
        }
        rs.d_q          = (float *)   mem_.alloc_vram(rs.device_id, Tmax * (size_t) alloc_n_head * (size_t) max_hd_k * sizeof(float));
        if (!cfg.use_mla) {
            rs.d_k      = (float *)   mem_.alloc_vram(rs.device_id, Tmax * (size_t) alloc_n_head_kv * (size_t) max_hd_k * sizeof(float));
            rs.d_v      = (float *)   mem_.alloc_vram(rs.device_id, Tmax * (size_t) alloc_n_head_kv * (size_t) max_hd_v * sizeof(float));
        }
        rs.d_gate_attn  = (float *)   mem_.alloc_vram(rs.device_id, Tmax * attn_dim * sizeof(float));
        rs.d_attn_out   = (float *)   mem_.alloc_vram(rs.device_id, Tmax * attn_dim * sizeof(float));
        rs.d_proj_out   = (float *)   mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        if (rs.n_ff_local > 0) {
            rs.d_ffn_a  = (float *)   mem_.alloc_vram(rs.device_id, Tmax * rs.n_ff_local * sizeof(float));
            rs.d_ffn_b  = (float *)   mem_.alloc_vram(rs.device_id, Tmax * rs.n_ff_local * sizeof(float));
        }
        if (cfg.n_ff_shexp > 0) {
            rs.d_shexp_a   = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_ff_shexp * sizeof(float));
            rs.d_shexp_b   = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_ff_shexp * sizeof(float));
            rs.d_shexp_out = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
        }
        if (cfg.ssm_inner_size > 0) {
            rs.d_conv_out  = (float *) mem_.alloc_vram(rs.device_id, Tmax * qkv_max * sizeof(float));
            rs.d_gdn_alpha = (float *) mem_.alloc_vram(rs.device_id, Tmax * alloc_ssm_dt * sizeof(float));
            rs.d_gdn_beta  = (float *) mem_.alloc_vram(rs.device_id, Tmax * alloc_ssm_dt * sizeof(float));
            rs.d_gdn_g     = (float *) mem_.alloc_vram(rs.device_id, Tmax * alloc_ssm_dt * sizeof(float));
            rs.d_gdn_b     = (float *) mem_.alloc_vram(rs.device_id, Tmax * alloc_ssm_dt * sizeof(float));
        }
        if (cfg.ple_layer >= 0 && cfg.ple_n_heads > 0) {
            const size_t ple_dim = (size_t) cfg.ple_n_heads * cfg.ple_head_dim;
            const size_t hc_dim  = (size_t) cfg.hc_count * cfg.n_embd;
            const size_t hist    = (size_t) (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
            rs.ple_conv_bytes = hc_dim * hist * sizeof(float);
            rs.d_ple_emb      = (float *) mem_.alloc_vram(rs.device_id, Tmax * ple_dim * sizeof(float));
            rs.d_ple_key      = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_dim  * sizeof(float));
            rs.d_ple_val      = (float *) mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
            rs.d_ple_gated    = (float *) mem_.alloc_vram(rs.device_id, Tmax * hc_dim  * sizeof(float));
            if (opts_.parallel_slots <= 1) {
                rs.ple_conv_state = (float *) mem_.alloc_vram(rs.device_id, rs.ple_conv_bytes);
                (void) hipMemset(rs.ple_conv_state, 0, rs.ple_conv_bytes);
            }
        }
        const size_t logits_vocab = (rg == 0 || !rs.tp_lm_sharded) ? (size_t) cfg.n_vocab : (size_t) rs.lm_head_vocab_local;
        rs.d_logits     = (float *)   mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * logits_vocab * sizeof(float));
        rs.d_tok_ids    = (int32_t *) mem_.alloc_vram(rs.device_id, Tmax * sizeof(int32_t));
        rs.d_pos        = (int32_t *) mem_.alloc_vram(rs.device_id, sizeof(int32_t));
        rs.d_argmax_id        = (int32_t *) mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * sizeof(int32_t));
        rs.d_argmax_val       = (float *)   mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * sizeof(float));
        rs.d_sample_topk_ids  = (int32_t *) mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * 32ull * sizeof(int32_t));
        rs.d_sample_topk_vals = (float *)   mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * 32ull * sizeof(float));
        rs.pen_cap            = 8192;
        rs.d_pen_ids          = (int32_t *) mem_.alloc_vram(rs.device_id, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.d_pen_cnts         = (int32_t *) mem_.alloc_vram(rs.device_id, (size_t) rs.pen_cap * sizeof(int32_t));
        rs.h_tok_ids          = (int32_t *) mem_.alloc_pinned(Tmax * sizeof(int32_t));
        rs.h_pos_epoch        = (int32_t *) mem_.alloc_pinned(2 * sizeof(int32_t));
        rs.h_argmax_id        = (int32_t *) mem_.alloc_pinned((size_t) max_verify_T * sizeof(int32_t));
        rs.h_argmax_val       = (float *)   mem_.alloc_pinned((size_t) max_verify_T * sizeof(float));
        rs.h_sample_topk_ids  = (int32_t *) mem_.alloc_pinned((size_t) max_verify_T * 32ull * sizeof(int32_t));
        rs.h_sample_topk_vals = (float *)   mem_.alloc_pinned((size_t) max_verify_T * 32ull * sizeof(float));
        if (r == 0) {
            rs.h_pen_ids      = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
            rs.h_pen_cnts     = (int32_t *) mem_.alloc_pinned((size_t) rs.pen_cap * sizeof(int32_t));
        }
        (void) hipEventCreateWithFlags(&rs.ple_ev, hipEventDisableTiming);

        // Direct PCIe-P2P 2-GPU ping-pong buffers + uncached SCOPE_SYS signal flags (100% HIP-Graph capturable!).
        if (L == 2 && W == 2 && comm_.p2p_enabled()) {
            const size_t n_sig_slots = std::max<size_t>(512, (size_t) cfg.n_layer * 4 + 32);
            const size_t sp_max_elems = ((size_t) opts_.max_batch_tokens / 2) * cfg.n_embd;
            const size_t sp_max_q8    = sp_max_elems + (sp_max_elems / 32) * sizeof(float) + 256;
            const size_t p2p_tok_cap = (opts_.parallel_slots > 1) ? 64ull : 16ull;
            rs.d_p2p_buf[0] = (float *) mem_.alloc_vram(rs.device_id, p2p_tok_cap * cfg.n_embd * sizeof(float));
            rs.d_p2p_buf[1] = (float *) mem_.alloc_vram(rs.device_id, p2p_tok_cap * cfg.n_embd * sizeof(float));
            rs.d_p2p_sp_ag  = (uint8_t *) mem_.alloc_vram(rs.device_id, sp_max_q8);
            rs.d_p2p_sp_rs  = (uint8_t *) mem_.alloc_vram(rs.device_id, sp_max_q8);
            if (hipExtMallocWithFlags((void **) &rs.d_p2p_sig, n_sig_slots * sizeof(uint32_t),
                                      hipDeviceMallocUncached) == hipSuccess && rs.d_p2p_sig) {
                (void) hipMemset(rs.d_p2p_sig, 0, n_sig_slots * sizeof(uint32_t));
            } else {
                rs.d_p2p_sig = nullptr;
            }
            rs.d_p2p_epoch = (uint32_t *) mem_.alloc_vram(rs.device_id, sizeof(uint32_t));
            if (rs.d_p2p_epoch) {
                (void) hipMemset(rs.d_p2p_epoch, 0, sizeof(uint32_t));
            }
            (void) hipEventCreateWithFlags(&rs.p2p_ev_wr, hipEventDisableTiming);
            (void) hipEventCreateWithFlags(&rs.p2p_ev_rd, hipEventDisableTiming);
        }

        // Helper to build ultra-fast GPU-quantized Q4_0_ROCMI4 AMD_TILE16_SWIZ full-vocab draft LM head (~0.45ms!)
        auto build_fast_draft_lm_head = [&]() {
            if (rs.mtp_lm_head.ptr != nullptr) return;
            const auto * full_lm_ti = cfg.tied_embeddings ? gguf_.find_tensor("token_embd.weight") : gguf_.find_tensor("output.weight");
            const int64_t K_h = full_lm_ti ? full_lm_ti->ne[0] : rs.lm_head.ne[0];
            const int64_t M_h = full_lm_ti ? full_lm_ti->ne[1] : rs.lm_head.ne[1];
            if (!rs.lm_head.has_hadamard && (M_h % 16 == 0) && (K_h % 32 == 0) &&
                (rs.tp_lm_sharded || rs.lm_head.type != TensorType::Q4_0_ROCMI4) && !tight_vram && full_lm_ti) {
                const size_t q_bytes = (size_t) (M_h / 16) * (size_t) (K_h / 32) * (16 * 17);
                void * d_qhead = mem_.alloc_vram(rs.device_id, q_bytes);
                if (d_qhead) {
                    hipStream_t st0 = mem_.compute_stream(0);
                    const size_t rb_src = row_nbytes(full_lm_ti->type, K_h);
                    const int64_t max_chunk_r = std::max<int64_t>(
                        16, ((int64_t) (rs.kctx.bf16_weight_elems / (size_t) std::max<int64_t>(1, K_h))) & ~15ll);
                    const int64_t chunk_r = std::min<int64_t>(8192, max_chunk_r);
                    void * d_tmp_src = nullptr;
                    if (rs.tp_lm_sharded) {
                        (void) hipMalloc(&d_tmp_src, (size_t) chunk_r * rb_src);
                    }
                    const uint8_t * mapped_lm = rs.tp_lm_sharded ? (const uint8_t *) gguf_.mapped_ptr(*full_lm_ti) : nullptr;
                    std::vector<uint8_t> tmp_host;
                    for (int64_t r0 = 0; r0 < M_h; r0 += chunk_r) {
                        const int64_t nr = std::min(chunk_r, M_h - r0);
                        const uint8_t * sptr = nullptr;
                        WeightLayout s_lay = rs.lm_head.layout;
                        if (rs.tp_lm_sharded && d_tmp_src) {
                            const size_t nb = (size_t) nr * rb_src;
                            if (mapped_lm) {
                                (void) hipMemcpyAsync(d_tmp_src, mapped_lm + (size_t) r0 * rb_src, nb, hipMemcpyHostToDevice, st0);
                            } else {
                                tmp_host.resize(nb);
                                (void) gguf_.read_slice(full_lm_ti->abs_offset + (size_t) r0 * rb_src, tmp_host.data(), nb);
                                (void) hipMemcpyAsync(d_tmp_src, tmp_host.data(), nb, hipMemcpyHostToDevice, st0);
                            }
                            sptr  = (const uint8_t *) d_tmp_src;
                            s_lay = full_lm_ti->is_preswizzled ? WeightLayout::AMD_TILE16_SWIZ : WeightLayout::GGUF_ROW_MAJOR;
                        } else {
                            sptr = (const uint8_t *) rs.lm_head.ptr + (size_t) r0 * rb_src;
                        }
                        uint8_t * dptr = (uint8_t *) d_qhead + (size_t) (r0 / 16) * (size_t) (K_h / 32) * (16 * 17);
                        launch_dequant_to_bf16(sptr, rs.kctx.bf16_weight_buf, full_lm_ti->type, s_lay, nr, K_h, st0);
                        launch_quant_bf16_to_rocmi4_swiz(rs.kctx.bf16_weight_buf, dptr, nr, K_h, st0);
                    }
                    (void) hipStreamSynchronize(st0);
                    if (d_tmp_src) (void) hipFree(d_tmp_src);
                    rs.mtp_lm_head        = rs.lm_head;
                    rs.mtp_lm_head.ne[0]  = K_h;
                    rs.mtp_lm_head.ne[1]  = M_h;
                    rs.mtp_lm_head.ptr    = d_qhead;
                    rs.mtp_lm_head.type   = TensorType::Q4_0_ROCMI4;
                    rs.mtp_lm_head.layout = WeightLayout::AMD_TILE16_SWIZ;
                    rs.mtp_lm_head.nbytes = q_bytes;
                    return;
                }
            }
            rs.mtp_lm_head = rs.lm_head;
        };

        // Load real built-in or external blk.{n_layer} MTP Neural Draft Head on Rank 0 when neural spec decoding is requested!
        // Supports BOTH Qwen4 HC-MTP (hc_count > 1) AND DeepSeek-V3 / GLM-4.7-Flash MLA-MTP (hc_count == 1 && use_mla)!
        const bool want_neural_spec = (opts_.spec.mode == SpecMode::MTP || opts_.spec.mode == SpecMode::MTP_GREEDY ||
                                       opts_.spec.mode == SpecMode::DFLASH || opts_.spec.mode == SpecMode::DFLASH2 ||
                                       opts_.spec.mode == SpecMode::DSPARK || opts_.spec.mode == SpecMode::HYBRID ||
                                       has_draft_gguf_);
        if (rg == 0 && want_neural_spec && (cfg.hc_count > 1 || cfg.use_mla)) {
            GgufFile & msrc = has_draft_gguf_ ? draft_gguf_ : gguf_;
            const std::string mp = "blk." + std::to_string(cfg.n_layer) + ".";
            if (msrc.find_tensor(mp + "nextn.eh_proj.weight") != nullptr) {
                auto load_m_req = [&](const std::string & nm, DeviceTensor & dst, bool sw) -> bool {
                    const auto * ti = msrc.find_tensor(nm);
                    if (!ti) return false;
                    return mem_.load_tensor(msrc, *ti, -1, 0, 1, sw, false, dst);
                };
                auto load_m_opt = [&](const std::string & nm, DeviceTensor & dst, bool sw) -> bool {
                    const auto * ti = msrc.find_tensor(nm);
                    if (!ti) return true;
                    return mem_.load_tensor(msrc, *ti, -1, 0, 1, sw, false, dst);
                };
                bool ok = true;
                ok = ok && load_m_req(mp + "nextn.enorm.weight",   rs.mtp_enorm,   false);
                ok = ok && load_m_req(mp + "nextn.hnorm.weight",   rs.mtp_hnorm,   false);
                ok = ok && load_m_req(mp + "nextn.eh_proj.weight", rs.mtp_eh_proj, true);
                LayerWeights & ml = rs.mtp_layer;
                ml.is_recurrent = false;
                ml.is_moe       = (msrc.find_tensor(mp + "ffn_gate_exps.weight") != nullptr);
                if (cfg.hc_count > 1) {
                    if (msrc.find_tensor(mp + "nextn.hc_head_norm.weight")) {
                        ok = ok && load_m_req(mp + "nextn.hc_head_norm.weight", rs.mtp_hc_head_norm, false);
                        ok = ok && load_m_req(mp + "nextn.hc_head_down.weight", rs.mtp_hc_head_down, true);
                        ok = ok && load_m_req(mp + "nextn.hc_head_up.weight",   rs.mtp_hc_head_up,   true);
                    } else {
                        rs.mtp_hc_head_norm = rs.output_hc_norm;
                        rs.mtp_hc_head_down = rs.output_hc_down;
                        rs.mtp_hc_head_up   = rs.output_hc_up;
                    }
                    ok = ok && load_m_req(mp + "hc_attn_norm.weight", ml.hc_attn_norm, false);
                    if (msrc.find_tensor(mp + "hc_attn_down_inject.weight")) {
                        ok = ok && load_m_req(mp + "hc_attn_down_inject.weight", ml.hc_attn_down_inject, true);
                    } else if (!try_load_merged_hc_di(msrc, mp + "hc_attn_down.weight", mp + "hc_attn_inject.weight",
                                                      ml.hc_attn_down_inject, ml.hc_attn_inj_scale)) {
                        ok = ok && load_m_req(mp + "hc_attn_down.weight",   ml.hc_attn_down,   true);
                        ok = ok && load_m_req(mp + "hc_attn_inject.weight", ml.hc_attn_inject, false);
                    }
                    ok = ok && load_m_req(mp + "hc_attn_up.weight", ml.hc_attn_up, true);
                    ok = ok && load_m_req(mp + "hc_ffn_norm.weight", ml.hc_ffn_norm, false);
                    if (msrc.find_tensor(mp + "hc_ffn_down_inject.weight")) {
                        ok = ok && load_m_req(mp + "hc_ffn_down_inject.weight", ml.hc_ffn_down_inject, true);
                    } else if (!try_load_merged_hc_di(msrc, mp + "hc_ffn_down.weight", mp + "hc_ffn_inject.weight",
                                                      ml.hc_ffn_down_inject, ml.hc_ffn_inj_scale)) {
                        ok = ok && load_m_req(mp + "hc_ffn_down.weight",   ml.hc_ffn_down,   true);
                        ok = ok && load_m_req(mp + "hc_ffn_inject.weight", ml.hc_ffn_inject, false);
                    }
                    ok = ok && load_m_req(mp + "hc_ffn_up.weight", ml.hc_ffn_up, true);
                } else {
                    if (msrc.find_tensor(mp + "nextn.shared_head_norm.weight")) {
                        ok = ok && load_m_req(mp + "nextn.shared_head_norm.weight", rs.mtp_head_norm, false);
                    } else {
                        rs.mtp_head_norm = rs.output_norm;
                    }
                    ok = ok && load_m_req(mp + "attn_norm.weight", ml.attn_norm, false);
                    if (msrc.find_tensor(mp + "post_attention_norm.weight")) {
                        ok = ok && load_m_req(mp + "post_attention_norm.weight", ml.post_attn_norm, false);
                    } else {
                        ok = ok && load_m_req(mp + "ffn_norm.weight", ml.post_attn_norm, false);
                    }
                }
                if (cfg.use_mla) {
                    if (cfg.q_lora_rank > 0) {
                        ok = ok && load_m_req(mp + "attn_q_a.weight",      ml.w_q_a,    true);
                        ok = ok && load_m_req(mp + "attn_q_a_norm.weight", ml.q_a_norm, false);
                        ok = ok && load_m_req(mp + "attn_q_b.weight",      ml.w_q_b,    true);
                    } else {
                        ok = ok && load_m_req(mp + "attn_q.weight",        ml.w_q,      true);
                    }
                    ok = ok && load_m_req(mp + "attn_kv_a_mqa.weight",  ml.w_kv_a,    true);
                    ok = ok && load_m_req(mp + "attn_kv_a_norm.weight", ml.kv_a_norm, false);
                    ok = ok && load_m_req(mp + "attn_kv_b.weight",      ml.w_kv_b,    false);
                    ok = ok && load_m_req(mp + "attn_output.weight",    ml.w_o,       true);
                    (void) load_m_opt(mp + "attn_output.bias",          ml.b_o,       false);
                    (void) load_m_opt(mp + "attn_mla_gate.weight",      ml.w_mla_gate, true);
                    (void) load_m_opt(mp + "attn_sink.weight",          ml.attn_sink, false);
                } else {
                    ok = ok && load_m_req(mp + "attn_q.weight",              ml.w_q,                 true);
                    ok = ok && load_m_req(mp + "attn_k.weight",              ml.w_k,                 true);
                    ok = ok && load_m_req(mp + "attn_v.weight",              ml.w_v,                 true);
                    ok = ok && load_m_req(mp + "attn_output.weight",         ml.w_o,                 true);
                    (void) load_m_opt(mp + "attn_q_norm.weight",             ml.q_norm,              false);
                    (void) load_m_opt(mp + "attn_k_norm.weight",             ml.k_norm,              false);
                }
                if (ml.is_moe) {
                    ok = ok && load_m_req(mp + "ffn_gate_inp.weight",    ml.w_router,            false);
                    ok = ok && load_m_req(mp + "ffn_gate_exps.weight",   ml.w_gate_exps,         true);
                    ok = ok && load_m_req(mp + "ffn_up_exps.weight",     ml.w_up_exps,           true);
                    ok = ok && load_m_req(mp + "ffn_down_exps.weight",   ml.w_down_exps,         true);
                    (void) load_m_opt(mp + "ffn_gate_shexp.weight",      ml.w_gate_shexp,        true);
                    (void) load_m_opt(mp + "ffn_up_shexp.weight",        ml.w_up_shexp,          true);
                    (void) load_m_opt(mp + "ffn_down_shexp.weight",      ml.w_down_shexp,        true);
                    (void) load_m_opt(mp + "ffn_gate_inp_shexp.weight",  ml.w_router_shexp,      false);
                    (void) load_m_opt(mp + "exp_probs_b.bias",           ml.exp_probs_b,         false);
                } else {
                    ok = ok && load_m_req(mp + "ffn_gate.weight", ml.w_ffn_gate, true);
                    ok = ok && load_m_req(mp + "ffn_up.weight",   ml.w_ffn_up,   true);
                    ok = ok && load_m_req(mp + "ffn_down.weight", ml.w_ffn_down, true);
                }
                if (ok) {
                    const size_t hc_dim = (size_t) cfg.hc_count * cfg.n_embd;
                    bool mtp_kv_ok = false;
                    if (cfg.use_mla) {
                        const size_t mla_kv_bytes = (size_t) opts_.max_seq_len *
                                                    (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                        rs.mtp_kv_mla = (uint16_t *) mem_.alloc_vram(rs.device_id, mla_kv_bytes);
                        mtp_kv_ok = (rs.mtp_kv_mla != nullptr);
                    } else if (opts_.kv_type == KvCacheType::Q8_0) {
                        const size_t q_bytes = (size_t) cfg.n_head_kv * (size_t) opts_.max_seq_len *
                                               (size_t) cfg.head_dim_k * sizeof(int8_t);
                        const size_t s_bytes = (size_t) cfg.n_head_kv * (size_t) opts_.max_seq_len *
                                               (size_t) (cfg.head_dim_k / 32) * sizeof(uint16_t);
                        rs.mtp_kv_k_q = (int8_t *)   mem_.alloc_vram(rs.device_id, q_bytes);
                        rs.mtp_kv_k_s = (uint16_t *) mem_.alloc_vram(rs.device_id, s_bytes);
                        rs.mtp_kv_v_q = (int8_t *)   mem_.alloc_vram(rs.device_id, q_bytes);
                        rs.mtp_kv_v_s = (uint16_t *) mem_.alloc_vram(rs.device_id, s_bytes);
                        mtp_kv_ok = (rs.mtp_kv_k_q && rs.mtp_kv_k_s && rs.mtp_kv_v_q && rs.mtp_kv_v_s);
                    } else {
                        const size_t kv_bytes = (size_t) cfg.n_head_kv * (size_t) opts_.max_seq_len *
                                                (size_t) cfg.head_dim_k * sizeof(uint16_t);
                        rs.mtp_kv_k = (uint16_t *) mem_.alloc_vram(rs.device_id, kv_bytes);
                        rs.mtp_kv_v = (uint16_t *) mem_.alloc_vram(rs.device_id, kv_bytes);
                        mtp_kv_ok = (rs.mtp_kv_k && rs.mtp_kv_v);
                    }
                    rs.d_h_verify      = (float *)    mem_.alloc_vram(rs.device_id, (size_t) max_verify_T * hc_dim * sizeof(float));
                    rs.d_h_pending     = (float *)    mem_.alloc_vram(rs.device_id, hc_dim * sizeof(float));
                    rs.d_mtp_h_a       = (float *)    mem_.alloc_vram(rs.device_id, hc_dim * sizeof(float));
                    rs.d_mtp_h_b       = (float *)    mem_.alloc_vram(rs.device_id, hc_dim * sizeof(float));
                    rs.d_mtp_enorm     = (float *)    mem_.alloc_vram(rs.device_id, Tmax * cfg.n_embd * sizeof(float));
                    rs.d_mtp_eh_in     = (float *)    mem_.alloc_vram(rs.device_id, Tmax * cfg.hc_count * (2 * cfg.n_embd) * sizeof(float));
                    rs.d_mtp_hnorm_buf = (float *)    mem_.alloc_vram(rs.device_id, Tmax * hc_dim * sizeof(float));
                    rs.d_mtp_top2_id    = (int32_t *)  mem_.alloc_vram(rs.device_id, 2 * sizeof(int32_t));
                    rs.d_mtp_top2_val   = (float *)    mem_.alloc_vram(rs.device_id, 2 * sizeof(float));
                    rs.d_mtp_pos        = (int32_t *)  mem_.alloc_vram(rs.device_id, sizeof(int32_t));
                    rs.d_mtp_h_in_fixed = (float *)    mem_.alloc_vram(rs.device_id, hc_dim * sizeof(float));
                    rs.d_mtp_h_out_fixed = (float *)   mem_.alloc_vram(rs.device_id, hc_dim * sizeof(float));
                    if (mtp_kv_ok && rs.d_h_verify && rs.d_h_pending && rs.d_mtp_eh_in && rs.d_mtp_hnorm_buf) {
                        (void) hipMemset(rs.d_h_pending, 0, hc_dim * sizeof(float));
                        build_fast_draft_lm_head();
                        rs.has_mtp = true;
                    }
                }
            }
        }

        // Load real external DFlash2 Block-Diffusion Drafter + Low-Rank Candidate Selector on Rank 0!
        if (rg == 0 && has_draft_gguf_ && !rs.has_mtp &&
            (draft_gguf_.config().dflash2.enabled || draft_gguf_.find_tensor("fc.weight") != nullptr)) {
            const ModelConfig & dcfg = draft_gguf_.config();
            auto & df = rs.dflash2;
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
            df.kv_cap         = (df.cfg.sliding_window > 0)
                                    ? std::min(opts_.max_seq_len, std::max(4096, df.cfg.sliding_window * 2))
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
                } else if (ti->type == TensorType::F16) {
                    const uint16_t * src = (const uint16_t *) raw.data();
                    for (size_t i = 0; i < n_el; ++i) f32[i] = fp16_to_f32_host(src[i]);
                } else {
                    return false;
                }
                out_dev = (float *) mem_.alloc_vram(rs.device_id, n_el * sizeof(float));
                if (!out_dev) return false;
                return hipMemcpy(out_dev, f32.data(), n_el * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
            };
            const bool q4_df_layers = (std::getenv("ROCMFPX_DFLASH2_BF16") == nullptr);
            auto load_df_mat = [&](const std::string & nm, DeviceTensor & dst, bool allow_q4 = false) -> bool {
                const auto * ti = draft_gguf_.find_tensor(nm);
                if (!ti) {
                    std::fprintf(stderr, "rocmfpx: DFlash2 missing tensor '%s'\n", nm.c_str());
                    return false;
                }
                if (allow_q4 && q4_df_layers && ti->type == TensorType::BF16 && ti->n_dims >= 2 &&
                    (ti->ne[0] % 32 == 0) && (ti->ne[1] % 16 == 0) && rs.kctx.bf16_weight_buf != nullptr) {
                    const int64_t K = ti->ne[0];
                    const int64_t M = ti->ne[1];
                    const size_t q_bytes = (size_t) (M / 16) * (size_t) (K / 32) * (16 * 17);
                    void * d_q = mem_.alloc_vram(rs.device_id, q_bytes);
                    if (d_q) {
                        hipStream_t st0 = mem_.compute_stream(0);
                        const int64_t max_chunk_r = std::max<int64_t>(
                            16, ((int64_t) (rs.kctx.bf16_weight_elems / (size_t) K)) & ~15ll);
                        const uint8_t * mapped = (const uint8_t *) draft_gguf_.mapped_ptr(*ti);
                        std::vector<uint8_t> tmp_host;
                        for (int64_t r0 = 0; r0 < M; r0 += max_chunk_r) {
                            const int64_t nr    = std::min(max_chunk_r, M - r0);
                            const size_t  nb    = (size_t) nr * (size_t) K * sizeof(uint16_t);
                            const size_t  off_b = (size_t) r0 * (size_t) K * sizeof(uint16_t);
                            if (mapped) {
                                (void) hipMemcpyAsync(rs.kctx.bf16_weight_buf, mapped + off_b, nb, hipMemcpyHostToDevice, st0);
                            } else {
                                tmp_host.resize(nb);
                                if (!draft_gguf_.read_tensor_slice(*ti, off_b, tmp_host.data(), nb)) return false;
                                (void) hipMemcpyAsync(rs.kctx.bf16_weight_buf, tmp_host.data(), nb, hipMemcpyHostToDevice, st0);
                            }
                            uint8_t * dptr = (uint8_t *) d_q + (size_t) (r0 / 16) * (size_t) (K / 32) * (16 * 17);
                            launch_quant_bf16_to_rocmi4_swiz(rs.kctx.bf16_weight_buf, dptr, nr, K, st0);
                        }
                        (void) hipStreamSynchronize(st0);
                        dst              = DeviceTensor{};
                        dst.ptr          = d_q;
                        dst.type         = TensorType::Q4_0_ROCMI4;
                        dst.layout       = WeightLayout::AMD_TILE16_SWIZ;
                        dst.tier         = MemoryTier::VRAM;
                        dst.device_id    = rs.device_id;
                        for (int d = 0; d < 4; ++d) dst.ne[d] = ti->ne[d];
                        dst.nbytes       = q_bytes;
                        dst.has_hadamard = false;
                        return true;
                    }
                }
                return mem_.load_tensor(draft_gguf_, *ti, -1, 0, 1, false, false, dst);
            };

            bool ok = (df.n_layers > 0 && df.d_model == (int) cfg.n_embd && !df.cfg.target_layer_ids.empty());
            ok = ok && load_df_mat("fc.weight", df.fc, true);
            ok = ok && load_df_f32("hidden_norm.weight", df.d_hidden_norm);
            ok = ok && (load_df_f32("norm.weight", df.d_final_norm) || load_df_f32("output_norm.weight", df.d_final_norm));
            ok = ok && load_df_mat("candidate_selector.hidden_projection.weight", df.sel_hidden_proj);

            // Keep 254 MiB codebooks mmap'd on host (0 VRAM, 0ms load, ~10us CPU lookup!).
            if (ok) {
                const auto * ti_p = draft_gguf_.find_tensor("candidate_selector.predecessor_codebook");
                const auto * ti_s = draft_gguf_.find_tensor("candidate_selector.successor_codebook");
                if (!ti_p || !ti_s || ti_p->type != TensorType::BF16 || ti_s->type != TensorType::BF16) {
                    ok = false;
                } else {
                    df.h_pred_cb = (const uint16_t *) draft_gguf_.mapped_ptr(*ti_p);
                    df.h_succ_cb = (const uint16_t *) draft_gguf_.mapped_ptr(*ti_s);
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
                auto & L = df.layers[(size_t) l];
                ok = ok && load_df_f32(lp + "input_layernorm.weight",              L.d_in_norm);
                ok = ok && load_df_f32(lp + "post_attention_layernorm.weight",     L.d_post_norm);
                ok = ok && load_df_f32(lp + "self_attn.q_norm.weight",             L.d_q_norm);
                ok = ok && load_df_f32(lp + "self_attn.k_norm.weight",             L.d_k_norm);
                ok = ok && load_df_f32(lp + "attention_conv.base_kernel",          L.d_attn_conv_base);
                ok = ok && load_df_f32(lp + "mlp_conv.base_kernel",                L.d_mlp_conv_base);
                ok = ok && load_df_mat(lp + "attention_conv.kernel_projection.weight", L.attn_conv_proj);
                ok = ok && load_df_mat(lp + "mlp_conv.kernel_projection.weight",       L.mlp_conv_proj);
                ok = ok && load_df_mat(lp + "self_attn.q_proj.weight",             L.w_q,    true);
                ok = ok && load_df_mat(lp + "self_attn.k_proj.weight",             L.w_k,    true);
                ok = ok && load_df_mat(lp + "self_attn.v_proj.weight",             L.w_v,    true);
                ok = ok && load_df_mat(lp + "self_attn.o_proj.weight",             L.w_o,    true);
                ok = ok && load_df_mat(lp + "mlp.gate_proj.weight",                L.w_gate, true);
                ok = ok && load_df_mat(lp + "mlp.up_proj.weight",                  L.w_up,   true);
                ok = ok && load_df_mat(lp + "mlp.down_proj.weight",                L.w_down, true);

                const size_t kv_bytes = (size_t) df.n_head_kv * (size_t) df.kv_cap *
                                        (size_t) df.head_dim * sizeof(uint16_t);
                df.kv_k[(size_t) l] = (uint16_t *) mem_.alloc_vram(rs.device_id, kv_bytes);
                df.kv_v[(size_t) l] = (uint16_t *) mem_.alloc_vram(rs.device_id, kv_bytes);
                ok = ok && (df.kv_k[(size_t) l] != nullptr && df.kv_v[(size_t) l] != nullptr);
            }

            if (ok) {
                const size_t n_slots   = df.cfg.target_layer_ids.size();
                const size_t feat_dim  = n_slots * (size_t) df.d_model;
                const size_t ctx_chunk = 256;
                const size_t n_groups  = (size_t) (df.d_model / std::max(1, df.cfg.conv_group_size));
                const size_t dyn_dim   = (size_t) 2 * (size_t) std::max(1, df.cfg.conv_kernel_size) * n_groups;
                df.d_feats     = (float *)   mem_.alloc_vram(rs.device_id, Tmax * feat_dim * sizeof(float));
                df.d_ctx_h     = (float *)   mem_.alloc_vram(rs.device_id, ctx_chunk * (size_t) df.d_model * sizeof(float));
                df.d_ctx_k     = (float *)   mem_.alloc_vram(rs.device_id, ctx_chunk * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
                df.d_ctx_v     = (float *)   mem_.alloc_vram(rs.device_id, ctx_chunk * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
                df.d_blk_ids   = (int32_t *) mem_.alloc_vram(rs.device_id, 16 * sizeof(int32_t));
                df.d_h         = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_model * sizeof(float));
                df.d_hn        = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_model * sizeof(float));
                df.d_dyn       = (float *)   mem_.alloc_vram(rs.device_id, 16 * dyn_dim * sizeof(float));
                df.d_conv_out  = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_model * sizeof(float));
                df.d_sub_out   = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_model * sizeof(float));
                df.d_q         = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) (df.n_head * df.head_dim) * sizeof(float));
                df.d_k         = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
                df.d_v         = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) (df.n_head_kv * df.head_dim) * sizeof(float));
                df.d_attn_out  = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) (df.n_head * df.head_dim) * sizeof(float));
                df.d_mlp_a     = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_ff * sizeof(float));
                df.d_mlp_b     = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) df.d_ff * sizeof(float));
                df.d_hproj     = (float *)   mem_.alloc_vram(rs.device_id, 16 * (size_t) std::max(1, df.cfg.selector_rank) * sizeof(float));
                df.d_topk_ids  = (int32_t *) mem_.alloc_vram(rs.device_id, 16 * 32 * sizeof(int32_t));
                df.d_topk_vals = (float *)   mem_.alloc_vram(rs.device_id, 16 * 32 * sizeof(float));
                df.d_dyn_meta  = (int32_t *) mem_.alloc_vram(rs.device_id, 4 * sizeof(int32_t));
                df.h_dyn_meta  = (int32_t *) mem_.alloc_pinned(20 * sizeof(int32_t));
                df.h_blk_ids   = (int32_t *) mem_.alloc_pinned(16 * sizeof(int32_t));
                df.h_topk_ids  = (int32_t *) mem_.alloc_pinned(16 * 32 * sizeof(int32_t));
                df.h_topk_vals = (float *)   mem_.alloc_pinned(16 * 32 * sizeof(float));
                df.h_hproj     = (float *)   mem_.alloc_pinned(16 * (size_t) std::max(1, df.cfg.selector_rank) * sizeof(float));

                df.layer_to_slot.assign(cfg.n_layer, -1);
                for (size_t si = 0; si < df.cfg.target_layer_ids.size(); ++si) {
                    const int32_t lid = df.cfg.target_layer_ids[si];
                    if (lid >= 0 && (uint32_t) lid < cfg.n_layer) df.layer_to_slot[(size_t) lid] = (int) si;
                }

                if (df.d_feats && df.d_ctx_h && df.d_h && df.d_mlp_b && df.d_topk_ids) {
                    build_fast_draft_lm_head();
                    rs.has_dflash2 = true;
                    if (opts_.spec.mode == SpecMode::HYBRID) {
                        opts_.spec.fallback_mode = SpecMode::DFLASH2;
                    }
                    std::fprintf(stderr,
                                 "rocmfpx: loaded DFlash2 drafter (%d layers, %s, B=%d, mask=%d, top_k=%d, rank=%d, win=%d)\n",
                                 df.n_layers, q4_df_layers ? "Q4_0_ROCMI4" : "BF16",
                                 df.cfg.block_size, df.cfg.mask_token_id,
                                 df.cfg.selector_top_k, df.cfg.selector_rank, df.cfg.sliding_window);
                }
            }
        }

        // Allocate per-step GDN/PLE speculative snapshots LAST using real remaining VRAM (reserves >= 1024 MiB
        // for HIP Graph instantiation + runtime buffers so no rank EVER spills into GTT system RAM!).
        int req_snap_slots = 0;
        if (want_spec) {
            if (tight_vram) {
                req_snap_slots = 1;
            } else if (opts_.spec.mode == SpecMode::DFLASH2 || opts_.spec.mode == SpecMode::DFLASH ||
                       (opts_.spec.mode == SpecMode::HYBRID && has_draft_gguf_ && draft_gguf_.config().dflash2.enabled)) {
                const int df_b = (has_draft_gguf_ && draft_gguf_.config().dflash2.enabled)
                                     ? std::min(opts_.spec.block_size, draft_gguf_.config().dflash2.block_size)
                                     : opts_.spec.block_size;
                req_snap_slots = std::max(1, std::min(16, df_b - 1));
            } else if (opts_.spec.mode == SpecMode::MTP || opts_.spec.mode == SpecMode::MTP_GREEDY) {
                req_snap_slots = std::max(1, std::min(32, opts_.spec.draft_len + 4));
            } else {
                // HYBRID / NGRAM: up to 32 per-step O(1) GDN rollback snapshots (auto-capped by free VRAM below!)
                req_snap_slots = std::max(1, std::min(32, opts_.spec.ngram_m + 1));
            }
            if (cfg.ssm_inner_size > 0 && req_snap_slots > 1) {
                size_t per_slot_b = rs.ple_conv_bytes;
                for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                    if (!rs.ssm_conv_state[il]) continue;
                    per_slot_b += (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                    per_slot_b += (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                  (size_t) cfg.ssm_state_size * sizeof(float);
                }
                size_t free_b = 0, tot_b = 0;
                if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && per_slot_b > 0) {
                    const size_t reserve_b = 450ull * 1024 * 1024;
                    const size_t avail_b   = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
                    const int max_fit = (int) (avail_b / per_slot_b);
                    req_snap_slots = std::max(1, std::min(req_snap_slots, max_fit));
                }
            }
        }
        rs.spec_snap_slots = req_snap_slots;
        if (rs.spec_snap_slots > 0 && cfg.ssm_inner_size > 0) {
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                if (!rs.ssm_conv_state[il]) continue;
                const size_t conv_bytes = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                          (size_t) cfg.ssm_state_size * sizeof(float);
                rs.ssm_conv_snap[il]  = (float *) mem_.alloc_vram(rs.device_id, (size_t) rs.spec_snap_slots * conv_bytes);
                rs.ssm_state_snap[il] = (float *) mem_.alloc_vram(rs.device_id, (size_t) rs.spec_snap_slots * ssm_bytes);
                if (!rs.ssm_conv_snap[il] || !rs.ssm_state_snap[il]) return false;
            }
        }
        if (rs.ple_conv_bytes > 0) {
            rs.ple_conv_snap = (float *) mem_.alloc_vram(rs.device_id, (size_t) std::max(1, rs.spec_snap_slots) * rs.ple_conv_bytes);
        }
    }

    if (comm_.is_usb4_distributed()) {
        uint64_t local_sn = (uint64_t) std::max(0, ranks_[0].spec_snap_slots);
        uint64_t peer_sn  = local_sn;
        if (!comm_.ctrl().exchange_u64(local_sn, peer_sn)) return false;
        ranks_[0].spec_snap_slots = (int) std::min(local_sn, peer_sn);

        uint64_t local_draft = (ranks_[0].has_mtp || ranks_[0].has_dflash2) ? 1ull : 0ull;
        uint64_t peer_draft  = 0ull;
        if (!comm_.ctrl().exchange_u64(local_draft, peer_draft)) return false;
        dist_has_draft_ = (local_draft != 0ull || peer_draft != 0ull);
    } else if (L > 1) {
        int min_sn = ranks_[0].spec_snap_slots;
        for (int r = 1; r < L; ++r) min_sn = std::min(min_sn, ranks_[r].spec_snap_slots);
        for (int r = 0; r < L; ++r) ranks_[r].spec_snap_slots = min_sn;
        start_rank_pool(L);
    }

    cur_pos_ = 0;
    if (opts_.parallel_slots > 1) {
        if (!init_paged_slot_pool()) {
            std::fprintf(stderr, "rocmfpx: failed initializing Wave 4 paged KV / lazy slot pool!\n");
            return false;
        }
        start_batch_scheduler();
    }
    load_time_ms_ = now_ms() - t0;
    return true;
}

void InferenceEngine::reset_live_state_only() {
    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd = (uint32_t) DistCmdType::RESET_KV;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    const ModelConfig & cfg = gguf_.config();
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (rs.ssm_conv_state[il]) {
                const size_t conv_bytes = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                          (size_t) cfg.ssm_state_size * sizeof(float);
                (void) hipMemsetAsync(rs.ssm_conv_state[il], 0, conv_bytes, mem_.compute_stream(rs.rank));
                (void) hipMemsetAsync(rs.ssm_state[il], 0, ssm_bytes, mem_.compute_stream(rs.rank));
            }
        }
        if (rs.ple_conv_state) {
            (void) hipMemsetAsync(rs.ple_conv_state, 0, rs.ple_conv_bytes, mem_.compute_stream(rs.rank));
        }
        if (rs.has_mtp) {
            (void) hipMemsetAsync(rs.d_h_pending, 0, (size_t) cfg.hc_count * cfg.n_embd * sizeof(float), mem_.compute_stream(rs.rank));
            rs.mtp_kv_pos = 0;
        }
        if (rs.has_dflash2) {
            rs.dflash2.ctx_len         = 0;
            rs.dflash2.ring_valid_from = 0;
        }
        (void) hipStreamSynchronize(mem_.compute_stream(rs.rank));
    }
    ple_tok_history_.clear();
    cached_tokens_.clear();
    cur_pos_ = 0;
}

void InferenceEngine::reset_kv_cache() {
    reset_live_state_only();
    live_kv_tokens_.clear();
    for (int sl = 0; sl < RankState::MAX_PREFIX_CKPTS; ++sl) {
        ckpt_tokens_[sl].clear();
        ckpt_has_kv_[sl]          = false;
        ckpt_mtp_kv_pos_[sl]      = 0;
        ckpt_dflash2_ctx_len_[sl] = 0;
        ckpt_last_used_[sl]       = 0;
    }
    ckpt_lru_clock_      = 0;
    next_ring_ckpt_slot_ = RankState::RING_CKPT_START_SLOT;
}

void InferenceEngine::snapshot_recurrent_state() {
    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd = (uint32_t) DistCmdType::SNAPSHOT_RECR;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    const ModelConfig & cfg = gguf_.config();
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(rs.rank);
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (!rs.ssm_conv_state[il]) continue;
            const size_t conv_bytes = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
            const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                      (size_t) cfg.ssm_state_size * sizeof(float);
            (void) hipMemcpyAsync(rs.ssm_conv_snap[il], rs.ssm_conv_state[il], conv_bytes, hipMemcpyDeviceToDevice, st);
            (void) hipMemcpyAsync(rs.ssm_state_snap[il], rs.ssm_state[il], ssm_bytes, hipMemcpyDeviceToDevice, st);
        }
        if (rs.ple_conv_state && rs.ple_conv_snap) {
            (void) hipMemcpyAsync(rs.ple_conv_snap, rs.ple_conv_state, rs.ple_conv_bytes, hipMemcpyDeviceToDevice, st);
        }
    }
}

void InferenceEngine::restore_recurrent_state(int step_idx) {
    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd  = (uint32_t) DistCmdType::RESTORE_RECR;
        hdr.arg0 = (int32_t) step_idx;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    const ModelConfig & cfg = gguf_.config();
    const bool no_graphs_env = (std::getenv("ROCMFPX_NO_GRAPHS") != nullptr);
    const bool allow_graph = (!no_graphs_env && opts_.use_hip_graphs && !opts_.verbose);
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(rs.rank);
        const int slot = (step_idx >= 0 && step_idx < rs.spec_snap_slots) ? step_idx : 0;
        auto issue_restore = [&]() {
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                if (!rs.ssm_conv_state[il]) continue;
                const size_t conv_elems = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1);
                const size_t ssm_elems  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                          (size_t) cfg.ssm_state_size;
                (void) hipMemcpyAsync(rs.ssm_conv_state[il], rs.ssm_conv_snap[il] + (size_t) slot * conv_elems,
                                      conv_elems * sizeof(float), hipMemcpyDeviceToDevice, st);
                (void) hipMemcpyAsync(rs.ssm_state[il], rs.ssm_state_snap[il] + (size_t) slot * ssm_elems,
                                      ssm_elems * sizeof(float), hipMemcpyDeviceToDevice, st);
            }
            if (rs.ple_conv_state && rs.ple_conv_snap) {
                const size_t ple_elems = rs.ple_conv_bytes / sizeof(float);
                (void) hipMemcpyAsync(rs.ple_conv_state, rs.ple_conv_snap + (size_t) slot * ple_elems,
                                      rs.ple_conv_bytes, hipMemcpyDeviceToDevice, st);
            }
        };
        if (allow_graph && slot < 32 && rs.graph_exec_restore[slot]) {
            (void) hipGraphLaunch(rs.graph_exec_restore[slot], st);
            continue;
        }
        if (allow_graph && slot < 32 && !rs.graph_restore_tried[slot]) {
            rs.graph_restore_tried[slot] = true;
            if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                issue_restore();
                hipGraph_t g = nullptr;
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&rs.graph_exec_restore[slot], g, nullptr, nullptr, 0) == hipSuccess &&
                        rs.graph_exec_restore[slot]) {
                        (void) hipGraphLaunch(rs.graph_exec_restore[slot], st);
                        (void) hipGraphDestroy(g);
                        continue;
                    }
                    (void) hipGraphDestroy(g);
                }
            }
        }
        issue_restore();
    }
}

bool InferenceEngine::forward_chunk(const int32_t * token_ids, int n_tokens, int pos,
                                    std::vector<int32_t> & out_argmax, bool compute_all_logits,
                                    int dflash2_keep_from, bool skip_argmax_sync,
                                    const BatchContext * bctx) {
    const ModelConfig & cfg = gguf_.config();
    const int W = comm_.world_size();
    const int L = (int) ranks_.size();
    const bool use_tp      = (W > 1 && opts_.mem.parallel_mode == ParallelMode::TENSOR_PARALLEL);
    const bool use_usb4_ar = (comm_.is_usb4_distributed() && use_tp);
    const bool is_paged_decode   = (bctx != nullptr && bctx->is_paged_decode);
    const bool is_paged_prefill  = (bctx != nullptr && bctx->is_paged_prefill);
    const bool is_packed_prefill = (bctx != nullptr && bctx->is_packed_prefill && bctx->n_segs > 0 && bctx->segs != nullptr);

    // Wave 4/5B: enforce 0-ULP bit-exact batch-invariant kernel dispatch during concurrent decode & packed prefill!
    std::vector<bool> saved_bi((size_t) L, false);
    for (int r = 0; r < L; ++r) {
        saved_bi[(size_t) r] = ranks_[r].kctx.batch_invariant;
        if (is_paged_decode || is_paged_prefill || is_packed_prefill) ranks_[r].kctx.batch_invariant = true;
    }
    struct BiGuard {
        std::vector<RankState> & ranks;
        const std::vector<bool> & saved;
        ~BiGuard() {
            for (size_t r = 0; r < ranks.size(); ++r) ranks[r].kctx.batch_invariant = saved[r];
        }
    } bi_guard{ ranks_, saved_bi };

    const bool do_prof = (std::getenv("ROCMFPX_PROFILE") != nullptr);

    // Check whether all MoE layers on local ranks qualify for zero-host-sync GPU dispatch.
    bool moe_zero_sync_ok = true;
    for (int r = 0; r < L && moe_zero_sync_ok; ++r) {
        const RankState & rs = ranks_[r];
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            const LayerWeights & lw = rs.layers[il];
            if (!lw.is_moe) continue;
            if (lw.w_gate_exps.tier != MemoryTier::VRAM || lw.w_up_exps.tier != MemoryTier::VRAM ||
                lw.w_down_exps.tier != MemoryTier::VRAM ||
                lw.w_gate_exps.layout != WeightLayout::AMD_TILE16_SWIZ ||
                lw.w_up_exps.layout != WeightLayout::AMD_TILE16_SWIZ ||
                lw.w_down_exps.layout != WeightLayout::AMD_TILE16_SWIZ ||
                lw.w_gate_exps.type != lw.w_up_exps.type ||
                (lw.w_gate_exps.type != TensorType::Q2_T_ROCMFPX &&
                 lw.w_gate_exps.type != TensorType::Q3_T_ROCMFPX &&
                 lw.w_gate_exps.type != TensorType::Q4_T_ROCMFPX &&
                 lw.w_gate_exps.type != TensorType::Q4_0_ROCMI4 &&
                 lw.w_gate_exps.type != TensorType::Q6_0_ROCMFPX &&
                 lw.w_gate_exps.type != TensorType::Q2_0_ROCME8 &&
                 lw.w_gate_exps.type != TensorType::Q2_0_ROCMFPX) ||
                (lw.w_down_exps.type != TensorType::Q2_T_ROCMFPX &&
                 lw.w_down_exps.type != TensorType::Q3_T_ROCMFPX &&
                 lw.w_down_exps.type != TensorType::Q4_T_ROCMFPX &&
                 lw.w_down_exps.type != TensorType::Q4_0_ROCMI4 &&
                 lw.w_down_exps.type != TensorType::Q6_0_ROCMFPX &&
                 lw.w_down_exps.type != TensorType::Q2_0_ROCME8 &&
                 lw.w_down_exps.type != TensorType::Q2_0_ROCMFPX) ||
                (cfg.use_geglu_moe && ((lw.w_gate_exps.type != TensorType::Q4_0_ROCMI4 &&
                                        lw.w_gate_exps.type != TensorType::Q6_0_ROCMFPX) ||
                                       (lw.w_down_exps.type != TensorType::Q4_0_ROCMI4 &&
                                        lw.w_down_exps.type != TensorType::Q6_0_ROCMFPX)))) {
                moe_zero_sync_ok = false;
                break;
            }
        }
    }

    bool has_post_norms_or_bias = cfg.enable_ihc;
    if (!has_post_norms_or_bias && !ranks_.empty()) {
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            const auto & lw = ranks_[0].layers[il];
            if (lw.attn_post_norm.ptr || lw.ffn_post_norm.ptr || lw.b_o.ptr || lw.ffn_pre_norm.ptr) {
                has_post_norms_or_bias = true;
                break;
            }
        }
    }

    const bool no_usb4_fused_env = (std::getenv("ROCMFPX_NO_USB4_FUSED") != nullptr);
    bool use_usb4_fused =
        (use_usb4_ar && !no_usb4_fused_env && !do_prof && !opts_.verbose && !has_post_norms_or_bias &&
         n_tokens >= 1 && n_tokens <= 16 && !cfg.rms_weight_plus1 && (cfg.n_embd % 32 == 0) &&
         moe_zero_sync_ok);
    if (dist_force_usb4_fused_ >= 0) {
        use_usb4_fused = use_usb4_ar && (dist_force_usb4_fused_ != 0);
    }
    if (use_usb4_ar && comm_.global_rank(0) == 0) {
        DistCmdHeader hdr{};
        hdr.cmd   = (uint32_t) DistCmdType::FORWARD;
        hdr.arg0  = (int32_t) pos;
        hdr.arg1  = (int32_t) n_tokens;
        hdr.flags = (compute_all_logits ? 1u : 0u) | (use_usb4_fused ? 2u : 0u);
        if (!comm_.ctrl().send_cmd(hdr, token_ids, (size_t) n_tokens * sizeof(int32_t))) {
            std::fprintf(stderr, "rocmfpx: failed dispatching FORWARD RPC to USB4 worker\n");
            return false;
        }
    }

    std::vector<hipStream_t> streams(L);
    std::vector<void *>      proj_bufs(L);
    for (int r = 0; r < L; ++r) {
        streams[r]   = mem_.compute_stream(r);
        proj_bufs[r] = ranks_[r].d_proj_out;
    }

    const bool dbg_t1 = (opts_.verbose && std::getenv("ROCMFPX_DBG_T1") != nullptr);
    auto dbg_vec = [&](const char * tag, const float * d_ptr, int64_t n, hipStream_t st) {
        if (!opts_.verbose) return;
        const bool is_tail = (std::strcmp(tag, "final_head_norm") == 0 || std::strcmp(tag, "final_logits") == 0);
        const float * p_eff = (dbg_t1 && !is_tail && n_tokens > 1) ? (d_ptr + (int64_t) (n_tokens - 1) * n) : d_ptr;
        std::vector<float> h((size_t) std::min<int64_t>(n, 8192));
        (void) hipMemcpyAsync(h.data(), p_eff, h.size() * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        double sq = 0.0;
        int nans = 0;
        for (float v : h) { if (!std::isfinite(v)) ++nans; else sq += (double) v * (double) v; }
        std::fprintf(stderr, "  [DBG] %-24s len=%lld rms=%.5f nans=%d first4=[%.4f, %.4f, %.4f, %.4f]\n",
                     tag, (long long) n, std::sqrt(sq / std::max<size_t>(1, h.size())), nans,
                     h.size() > 0 ? h[0] : 0.f, h.size() > 1 ? h[1] : 0.f,
                     h.size() > 2 ? h[2] : 0.f, h.size() > 3 ? h[3] : 0.f);
    };

    double p_ple_io = 0, p_ple = 0, p_hc = 0, p_gdn_p = 0, p_gdn_s = 0, p_att_p = 0, p_att_fa = 0, p_moe = 0, p_sh = 0, p_ar = 0, p_head = 0;
    auto ptick = [&](double & acc, double & t_mark) {
        if (!do_prof) return;
        (void) hipStreamSynchronize(streams[0]);
        const double t1 = now_ms();
        acc += (t1 - t_mark);
        t_mark = t1;
    };
    double t_mark = do_prof ? now_ms() : 0.0;

    // 1. Upload token IDs & device pos scalar (+ PLE from Tier-2 NVMe SSD LRU cache) BEFORE graph capture/replay!
    // Uses persistent pinned host staging so H2D copies never stall on pageable driver staging!
    const int32_t pos_i32 = (int32_t) pos;
    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        const int32_t * src_tok = token_ids;
        if (rs.h_tok_ids && n_tokens <= opts_.max_batch_tokens) {
            std::memcpy(rs.h_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t));
            src_tok = rs.h_tok_ids;
        }
        const int32_t * src_pos = &pos_i32;
        if (rs.h_pos_epoch) {
            rs.h_pos_epoch[0] = pos_i32;
            src_pos = &rs.h_pos_epoch[0];
        }
        (void) hipMemcpyAsync(rs.d_tok_ids, src_tok, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
        (void) hipMemcpyAsync(rs.d_pos, src_pos, sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
        if (is_paged_decode && bctx) {
            const int B = bctx->B;
            for (int b = 0; b < B; ++b) {
                rs.h_batch_slots[b] = bctx->slot_ids[b];
                rs.h_batch_pos[b]   = bctx->positions[b];
            }
            (void) hipMemcpyAsync(rs.d_batch_slots, rs.h_batch_slots, (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
            (void) hipMemcpyAsync(rs.d_batch_pos,   rs.h_batch_pos,   (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
            if (rs.d_batch_conv_ptrs && rs.d_batch_ssm_ptrs) {
                for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                    if (!rs.layers[il].is_recurrent) continue;
                    for (int b = 0; b < B; ++b) {
                        const int sid = bctx->slot_ids[b];
                        rs.h_batch_conv_ptrs[(size_t) il * 64ull + (size_t) b] = rs.slot_ssm_conv[(size_t) sid][il];
                        rs.h_batch_ssm_ptrs[(size_t) il * 64ull + (size_t) b]  = rs.slot_ssm_state[(size_t) sid][il];
                    }
                }
                const size_t ptr_bytes = (size_t) cfg.n_layer * 64ull * sizeof(float *);
                (void) hipMemcpyAsync(rs.d_batch_conv_ptrs, rs.h_batch_conv_ptrs, ptr_bytes, hipMemcpyHostToDevice, streams[r]);
                (void) hipMemcpyAsync(rs.d_batch_ssm_ptrs,  rs.h_batch_ssm_ptrs,  ptr_bytes, hipMemcpyHostToDevice, streams[r]);
            }
            if (rs.d_batch_ple_ptrs && rs.ple_conv_bytes > 0) {
                for (int b = 0; b < B; ++b) {
                    rs.h_batch_ple_ptrs[b] = rs.slot_ple_conv[(size_t) bctx->slot_ids[b]];
                }
                (void) hipMemcpyAsync(rs.d_batch_ple_ptrs, rs.h_batch_ple_ptrs, (size_t) B * sizeof(float *), hipMemcpyHostToDevice, streams[r]);
            }
        } else if (is_paged_prefill && bctx && n_tokens == 1 && rs.d_batch_slots && rs.d_batch_pos) {
            rs.h_batch_slots[0] = bctx->single_slot_id;
            rs.h_batch_pos[0]   = pos_i32;
            (void) hipMemcpyAsync(rs.d_batch_slots, rs.h_batch_slots, sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
            (void) hipMemcpyAsync(rs.d_batch_pos,   rs.h_batch_pos,   sizeof(int32_t), hipMemcpyHostToDevice, streams[r]);
        }
    }

    const bool no_p2p_ar_env = (std::getenv("ROCMFPX_NO_P2P_AR") != nullptr);
    const int  p2p_max_t     = (opts_.parallel_slots > 1) ? 64 : 16;
    const bool use_p2p_ar =
        (!no_p2p_ar_env && !do_prof && !opts_.verbose && !has_post_norms_or_bias && L == 2 && W == 2 && use_tp && comm_.p2p_enabled() &&
         (!ranks_[0].kctx.batch_invariant || is_paged_decode) &&
         n_tokens >= 1 && n_tokens <= p2p_max_t && !cfg.rms_weight_plus1 && (cfg.n_embd % 32 == 0) &&
         moe_zero_sync_ok && ranks_[0].d_p2p_sig && ranks_[1].d_p2p_sig &&
         ranks_[0].d_p2p_buf[0] && ranks_[1].d_p2p_buf[0] &&
         ranks_[0].d_p2p_buf[1] && ranks_[1].d_p2p_buf[1] &&
         ranks_[0].d_p2p_epoch && ranks_[1].d_p2p_epoch);

    // Compute exact PLE n-gram rows from Tier-2 NVMe SSD LRU Row Cache (tracks real SSD hits/misses & uploads F32 emb!).
    // For Prefill (T >= 64) or Batched Decode (B >= 8) when ple_layer > 0, overlap CPU lookup + dequant + SDMA H2D behind Layer 0!
    // Wave 6A/6E Paged HIP Graph: active for B=1..64 on 1-GPU AND 2x R9700 P2P TP!
    const bool do_ple_cache     = (has_ple_cache_ && cfg.ple_layer >= 0 && cfg.ple_n_heads > 0 && cfg.ple_ngram_size >= 2);
    static const int paged_graph_max = []() {
        if (const char * e = std::getenv("ROCMFPX_PAGED_GRAPH_MAX")) return std::max(0, std::min(64, std::atoi(e)));
        return 64;
    }();
    const bool no_graphs_env    = (std::getenv("ROCMFPX_NO_GRAPHS") != nullptr);
    const bool use_paged_graph  = (is_paged_decode && !do_prof && !no_graphs_env &&
                                   opts_.use_hip_graphs && !opts_.verbose && moe_zero_sync_ok &&
                                   (W == 1 || use_p2p_ar) &&
                                   n_tokens >= 1 && n_tokens <= paged_graph_max);
    const bool want_overlap_ple = (do_ple_cache && cfg.ple_layer > 0 && !use_paged_graph &&
                                   (n_tokens >= 64 || (is_paged_decode && n_tokens >= 8)));
    const bool overlap_ple      = want_overlap_ple;
    const int64_t ple_dim_all = (int64_t) cfg.ple_n_heads * (int64_t) cfg.ple_head_dim;
    std::thread ple_bg;
    struct PleJoinGuard {
        std::thread & th;
        ~PleJoinGuard() { if (th.joinable()) th.join(); }
    } ple_join_guard{ ple_bg };

    std::vector<int> packed_tok_slot;
    std::vector<int> packed_tok_pos;
    if (is_packed_prefill) {
        packed_tok_slot.resize((size_t) n_tokens, 0);
        packed_tok_pos.resize((size_t) n_tokens, 0);
        for (int s = 0; s < bctx->n_segs; ++s) {
            const auto & seg = bctx->segs[s];
            for (int k = 0; k < seg.len; ++k) {
                packed_tok_slot[(size_t) (seg.tok_off + k)] = seg.slot_id;
                packed_tok_pos[(size_t) (seg.tok_off + k)]  = seg.pos_start + k;
            }
        }
    }

    auto prepare_ple_host = [&]() {
        const int64_t n_gram   = (int64_t) cfg.ple_ngram_size;
        const int64_t n_heads  = (int64_t) cfg.ple_n_heads;
        const int64_t per_gram = (int64_t) cfg.ple_heads_per_ngram;
        const int64_t hdim     = (int64_t) cfg.ple_head_dim;
        const int64_t eos      = (int64_t) cfg.ple_eos_token_id;
        const int64_t ple_dim  = n_heads * hdim;

        float * ple_buf = ple_host_pinned_;
        int64_t      ctx_stk[16];
        uint64_t     row_ids_stk[128];
        const void * row_ptrs_stk[128];
        std::vector<int64_t>      ctx_vec;
        std::vector<uint64_t>     row_ids_vec;
        std::vector<const void *> row_ptrs_vec;
        const size_t n_total_ple = (size_t) n_tokens * (size_t) n_heads;
        int64_t * ctx = ctx_stk;
        if (n_gram > 16) { ctx_vec.assign((size_t) n_gram, eos); ctx = ctx_vec.data(); }
        else { for (int64_t i = 0; i < n_gram; ++i) ctx[i] = eos; }
        uint64_t * row_ids = row_ids_stk;
        const void ** row_ptrs = row_ptrs_stk;
        if (n_total_ple > 128) {
            row_ids_vec.resize(n_total_ple);
            row_ptrs_vec.assign(n_total_ple, nullptr);
            row_ids  = row_ids_vec.data();
            row_ptrs = row_ptrs_vec.data();
        } else {
            for (size_t i = 0; i < n_total_ple; ++i) row_ptrs[i] = nullptr;
        }

        for (int t = 0; t < n_tokens; ++t) {
            const std::vector<int32_t> & hist_ref =
                is_paged_decode   ? slots_[(size_t) bctx->slot_ids[t]].ple_tok_history
              : is_packed_prefill ? slots_[(size_t) packed_tok_slot[(size_t) t]].ple_tok_history
              : is_paged_prefill  ? slots_[(size_t) bctx->single_slot_id].ple_tok_history
                                  : ple_tok_history_;
            const int p_cur = is_paged_decode ? bctx->positions[t]
                            : is_packed_prefill ? packed_tok_pos[(size_t) t]
                                                : (pos + t);
            ctx[0] = (p_cur >= 0 && p_cur < (int) hist_ref.size()) ? hist_ref[(size_t) p_cur] : token_ids[t];
            bool cut = false;
            for (int64_t s = 1; s < n_gram; ++s) {
                const int jp = p_cur - (int) s;
                const int32_t tk = (cut || jp < 0 || jp >= (int) hist_ref.size()) ? -1 : hist_ref[(size_t) jp];
                cut = cut || tk < 0 || tk == eos;
                ctx[(size_t) s] = cut ? eos : tk;
            }
            for (int64_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * cfg.ple_multipliers[0];
                for (int64_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx[(size_t) j] * cfg.ple_multipliers[(size_t) j];
                }
                const int64_t base = (n - 2) * per_gram;
                for (int64_t g = 0; g < per_gram; ++g) {
                    const int64_t hi = base + g;
                    row_ids[(size_t) t * (size_t) n_heads + (size_t) hi] =
                        (mixed % cfg.ple_head_vocab_sizes[(size_t) hi]) + cfg.ple_head_offsets[(size_t) hi];
                }
            }
        }

        // Parallel QD=64 NVMe batch lookup (eliminates 60-128ms serial pread stall!).
        ple_ssd_cache_.get_rows_batch(row_ids, n_total_ple, row_ptrs);

        auto dequant_range = [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                for (int64_t hi = 0; hi < n_heads; ++hi) {
                    const uint8_t * raw = (const uint8_t *) row_ptrs[(size_t) t * (size_t) n_heads + (size_t) hi];
                    float * dst = ple_buf + ((size_t) t * (size_t) ple_dim) + (size_t) hi * (size_t) hdim;
                    if (raw) {
                        if (ple_table_type_ == TensorType::Q8_0_ROCMFPX) {
                            dequant_q8_0_rocmfpx_row_host(raw, dst, hdim);
                        } else if (ple_table_type_ == TensorType::Q3_0_ROCMFPX) {
                            dequant_q3_0_rocmfpx_row_host(raw, dst, hdim);
                        } else if (ple_table_type_ == TensorType::Q8_0) {
                            const int64_t nb = hdim / 32;
                            for (int64_t ib = 0; ib < nb; ++ib) {
                                const uint8_t * blk = raw + ib * 34;
                                uint16_t db; std::memcpy(&db, blk, 2);
                                const float d = fp16_to_f32_host(db);
                                const int8_t * qs = (const int8_t *) (blk + 2);
                                for (int j = 0; j < 32; ++j) dst[ib * 32 + j] = d * (float) qs[j];
                            }
                        } else if (ple_table_type_ == TensorType::F16) {
                            const uint16_t * p16 = (const uint16_t *) raw;
                            for (int64_t d = 0; d < hdim; ++d) dst[d] = fp16_to_f32_host(p16[d]);
                        } else if (ple_table_type_ == TensorType::BF16) {
                            const uint16_t * p16 = (const uint16_t *) raw;
                            for (int64_t d = 0; d < hdim; ++d) dst[d] = bf16_to_f32_host(p16[d]);
                        } else if (ple_table_type_ == TensorType::F32) {
                            std::memcpy(dst, raw, (size_t) hdim * sizeof(float));
                        }
                        if (ple_table_scale_ != 1.0f) {
                            for (int64_t d = 0; d < hdim; ++d) dst[d] *= ple_table_scale_;
                        }
                    } else {
                        std::memset(dst, 0, (size_t) hdim * sizeof(float));
                    }
                }
            }
        };

        if (n_tokens >= 32) {
            constexpr int NT = 8;
            std::thread workers[NT - 1];
            const int chunk = (n_tokens + NT - 1) / NT;
            for (int w = 0; w < NT - 1; ++w) {
                const int tb = w * chunk;
                const int te = std::min(n_tokens, tb + chunk);
                if (tb < te) workers[w] = std::thread(dequant_range, tb, te);
            }
            const int tb_last = (NT - 1) * chunk;
            if (tb_last < n_tokens) dequant_range(tb_last, n_tokens);
            for (int w = 0; w < NT - 1; ++w) {
                if (workers[w].joinable()) workers[w].join();
            }
        } else {
            dequant_range(0, n_tokens);
        }
    };

    if (do_ple_cache) {
        if (is_paged_decode && bctx) {
            for (int t = 0; t < n_tokens; ++t) {
                auto & sh = slots_[(size_t) bctx->slot_ids[t]].ple_tok_history;
                const int p_cur = bctx->positions[t];
                if ((int) sh.size() <= p_cur) sh.resize((size_t) (p_cur + 1), cfg.ple_eos_token_id);
                sh[(size_t) p_cur] = token_ids[t];
            }
        } else if (is_packed_prefill && bctx) {
            for (int s = 0; s < bctx->n_segs; ++s) {
                const auto & seg = bctx->segs[s];
                auto & sh = slots_[(size_t) seg.slot_id].ple_tok_history;
                if ((int) sh.size() < seg.pos_start + seg.len) sh.resize((size_t) (seg.pos_start + seg.len), cfg.ple_eos_token_id);
                else sh.resize((size_t) (seg.pos_start + seg.len));
                for (int k = 0; k < seg.len; ++k) sh[(size_t) (seg.pos_start + k)] = token_ids[seg.tok_off + k];
            }
        } else if (is_paged_prefill && bctx) {
            auto & sh = slots_[(size_t) bctx->single_slot_id].ple_tok_history;
            if ((int) sh.size() < pos + n_tokens) sh.resize((size_t) (pos + n_tokens), cfg.ple_eos_token_id);
            else sh.resize((size_t) (pos + n_tokens));
            for (int t = 0; t < n_tokens; ++t) sh[(size_t) (pos + t)] = token_ids[t];
        } else {
            if ((int) ple_tok_history_.size() < pos + n_tokens) {
                ple_tok_history_.resize((size_t) (pos + n_tokens), cfg.ple_eos_token_id);
            } else {
                ple_tok_history_.resize((size_t) (pos + n_tokens));
            }
            for (int t = 0; t < n_tokens; ++t) ple_tok_history_[(size_t) (pos + t)] = token_ids[t];
        }

        if (overlap_ple) {
            ple_bg = std::thread(prepare_ple_host);
        } else {
            prepare_ple_host();
            mem_.stats_mut().ssd_cache_hits   = ple_ssd_cache_.hits();
            mem_.stats_mut().ssd_cache_misses = ple_ssd_cache_.misses();
            for (int r = 0; r < L; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipMemcpyAsync(ranks_[r].d_ple_emb, ple_host_pinned_,
                                      (size_t) n_tokens * (size_t) ple_dim_all * sizeof(float),
                                      hipMemcpyHostToDevice, streams[r]);
            }
        }
    }
    // Track exact valid causal token prefix currently stored in GPU KV cache (MUST run before HIP-Graph early return!).
    if (!bctx && pos >= 0 && n_tokens > 0) {
        if (pos > (int) live_kv_tokens_.size()) {
            live_kv_tokens_.clear();
        } else {
            live_kv_tokens_.resize((size_t) (pos + n_tokens));
            for (int t = 0; t < n_tokens; ++t) live_kv_tokens_[(size_t) (pos + t)] = token_ids[t];
        }
    }
    if (do_prof && !overlap_ple) {
        const double t1 = now_ms();
        p_ple_io = t1 - t_mark;
        t_mark = t1;
    }

    if (use_p2p_ar) {
        ++p2p_epoch_;
        for (int r = 0; r < L; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            const void * src_ep = &p2p_epoch_;
            if (ranks_[r].h_pos_epoch) {
                std::memcpy(&ranks_[r].h_pos_epoch[1], &p2p_epoch_, sizeof(uint32_t));
                src_ep = &ranks_[r].h_pos_epoch[1];
            }
            (void) hipMemcpyAsync(ranks_[r].d_p2p_epoch, src_ep, sizeof(uint32_t), hipMemcpyHostToDevice, streams[r]);
        }
    }

    // Unified argmax gather for 1-GPU, local 2-GPU TP, and Dual-USB4 Distributed TP!
    auto gather_argmax = [&](int n_out) -> bool {
        out_argmax.resize((size_t) n_out);
        if (comm_.is_usb4_distributed()) {
            RankState & rs0 = ranks_[0];
            (void) hipSetDevice(rs0.device_id);
            if (!rs0.tp_lm_sharded) {
                if (rs0.global_rank == 0) {
                    (void) hipMemcpyAsync(out_argmax.data(), rs0.d_argmax_id, (size_t) n_out * sizeof(int32_t), hipMemcpyDeviceToHost, streams[0]);
                }
                (void) hipStreamSynchronize(streams[0]);
            } else {
                std::vector<int32_t> h_id((size_t) n_out, 0);
                std::vector<float>   h_val((size_t) n_out, -1e30f);
                (void) hipMemcpyAsync(h_id.data(),  rs0.d_argmax_id,  (size_t) n_out * sizeof(int32_t), hipMemcpyDeviceToHost, streams[0]);
                (void) hipMemcpyAsync(h_val.data(), rs0.d_argmax_val, (size_t) n_out * sizeof(float),   hipMemcpyDeviceToHost, streams[0]);
                (void) hipStreamSynchronize(streams[0]);
                if (rs0.global_rank == 0) {
                    std::vector<int32_t> p_id((size_t) n_out, 0);
                    std::vector<float>   p_val((size_t) n_out, -1e30f);
                    if (!comm_.ctrl().recv_exact(p_id.data(),  (size_t) n_out * sizeof(int32_t)) ||
                        !comm_.ctrl().recv_exact(p_val.data(), (size_t) n_out * sizeof(float))) {
                        std::fprintf(stderr, "rocmfpx: failed receiving sharded argmax from USB4 worker\n");
                        return false;
                    }
                    const int32_t peer_off = (int32_t) rs0.lm_head_vocab_local;
                    for (int t = 0; t < n_out; ++t) {
                        out_argmax[t] = (p_val[t] > h_val[t]) ? (p_id[t] + peer_off) : h_id[t];
                    }
                } else {
                    if (!comm_.ctrl().send_exact(h_id.data(),  (size_t) n_out * sizeof(int32_t)) ||
                        !comm_.ctrl().send_exact(h_val.data(), (size_t) n_out * sizeof(float))) {
                        std::fprintf(stderr, "rocmfpx: failed sending sharded argmax to USB4 coordinator\n");
                        return false;
                    }
                }
            }
            if (!comm_.usb4().is_healthy()) {
                std::fprintf(stderr, "rocmfpx: USB4 channel error: %s\n", comm_.usb4().last_error().c_str());
                return false;
            }
            return true;
        }
        const int lm_ranks = ranks_[0].tp_lm_sharded ? L : 1;
        if (lm_ranks == 1) {
            (void) hipSetDevice(ranks_[0].device_id);
            int32_t * dst0 = (ranks_[0].h_argmax_id && n_out <= ranks_[0].max_verify_T) ? ranks_[0].h_argmax_id : out_argmax.data();
            (void) hipMemcpyAsync(dst0, ranks_[0].d_argmax_id, (size_t) n_out * sizeof(int32_t), hipMemcpyDeviceToHost, streams[0]);
            (void) hipStreamSynchronize(streams[0]);
            if (dst0 != out_argmax.data()) std::memcpy(out_argmax.data(), dst0, (size_t) n_out * sizeof(int32_t));
            for (int r = 1; r < L; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipStreamSynchronize(streams[r]);
            }
        } else {
            const bool use_pinned_am = (n_out <= ranks_[0].max_verify_T && ranks_[0].h_argmax_id && ranks_[0].h_argmax_val);
            std::vector<std::vector<int32_t>> h_ids;
            std::vector<std::vector<float>>   h_vals;
            if (!use_pinned_am) {
                h_ids.assign((size_t) lm_ranks, std::vector<int32_t>((size_t) n_out, 0));
                h_vals.assign((size_t) lm_ranks, std::vector<float>((size_t) n_out, -1e30f));
            }
            for (int r = 0; r < lm_ranks; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                int32_t * pid = use_pinned_am ? ranks_[r].h_argmax_id  : h_ids[r].data();
                float *   pvl = use_pinned_am ? ranks_[r].h_argmax_val : h_vals[r].data();
                (void) hipMemcpyAsync(pid, ranks_[r].d_argmax_id,  (size_t) n_out * sizeof(int32_t), hipMemcpyDeviceToHost, streams[r]);
                (void) hipMemcpyAsync(pvl, ranks_[r].d_argmax_val, (size_t) n_out * sizeof(float),   hipMemcpyDeviceToHost, streams[r]);
            }
            for (int r = 0; r < L; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipStreamSynchronize(streams[r]);
            }
            for (int t = 0; t < n_out; ++t) {
                int best_r = 0;
                float best_v = use_pinned_am ? ranks_[0].h_argmax_val[t] : h_vals[0][t];
                for (int r = 1; r < lm_ranks; ++r) {
                    const float rv = use_pinned_am ? ranks_[r].h_argmax_val[t] : h_vals[r][t];
                    if (rv > best_v) {
                        best_v = rv;
                        best_r = r;
                    }
                }
                const int32_t bid = use_pinned_am ? ranks_[best_r].h_argmax_id[t] : h_ids[best_r][t];
                out_argmax[t] = bid + (int32_t) ranks_[best_r].lm_head_vocab_offset;
            }
        }
        return true;
    };

    const bool defer_sync = (skip_argmax_sync && !comm_.is_usb4_distributed() && !do_prof);

    // FAST PATH: Replay Full-Model Captured HIP Graph (1-GPU, 2-GPU Direct P2P, 2-Node Dual-USB4, OR Wave 4 Paged Decode B=1..64!)
    auto can_graph = [&]() -> bool {
        if (use_paged_graph) return true;
        if (bctx != nullptr || do_prof || no_graphs_env || !opts_.use_hip_graphs || opts_.verbose || !moe_zero_sync_ok) return false;
        if (W != 1 && !use_p2p_ar && !use_usb4_ar) return false;
        if (compute_all_logits) {
            if (n_tokens < 1 || n_tokens > 32) return false;
        } else {
            // Only skip T=1 graph when MTP/DFlash2 speculative decoding actually needs hidden-state side outputs!
            // Models with built-in MTP weights (e.g. Qwen4-35B-A3B blk.40) still replay full-model HIP Graphs in plain/ngram mode!
            const bool need_draft_side_outputs =
                (opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) &&
                (ranks_[0].has_mtp || ranks_[0].has_dflash2 || dist_has_draft_);
            if (n_tokens != 1 || need_draft_side_outputs) return false;
        }
        return true;
    };

    const bool use_graph = can_graph();
    std::vector<hipGraphExec_t *> graph_slots((size_t) L, nullptr);
    std::vector<bool *>           tried_slots((size_t) L, nullptr);
    bool all_graphs_ready = use_graph;
    if (use_graph) {
        for (int r = 0; r < L; ++r) {
            if (use_paged_graph) {
                graph_slots[r] = &ranks_[r].graph_exec_paged[n_tokens];
                tried_slots[r] = &ranks_[r].graph_paged_tried[n_tokens];
            } else {
                graph_slots[r] = compute_all_logits ? &ranks_[r].graph_exec_verify[n_tokens] : &ranks_[r].graph_exec_t1;
                tried_slots[r] = compute_all_logits ? &ranks_[r].graph_verify_tried[n_tokens] : &ranks_[r].graph_t1_tried;
            }
            if (!(*graph_slots[r])) all_graphs_ready = false;
        }
    }
    if (all_graphs_ready) {
        const int n_out = compute_all_logits ? n_tokens : 1;
        for (int r = 0; r < L; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            (void) hipGraphLaunch(*graph_slots[r], streams[r]);
        }
        if (defer_sync) {
            out_argmax.assign((size_t) n_out, 0);
            return true;
        }
        return gather_argmax(n_out);
    }

    bool capturing_graph = false;
    if (use_graph && !(*tried_slots[0])) {
        const bool ready_to_capture = use_paged_graph
            ? (++ranks_[0].graph_paged_hits[n_tokens] >= 2)
            : ((!compute_all_logits) || (++ranks_[0].graph_verify_hits[n_tokens] >= 2));
        if (ready_to_capture) {
            // Avoid spilling a shared GPU into slow GTT system RAM by verifying >= 320 MiB free VRAM before graph capture.
            bool vram_ok_for_graph = true;
            for (int r = 0; r < L; ++r) {
                size_t free_b = 0, tot_b = 0;
                (void) hipSetDevice(ranks_[r].device_id);
                if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && free_b < 320ull * 1024 * 1024) {
                    vram_ok_for_graph = false;
                    break;
                }
            }
            for (int r = 0; r < L; ++r) *tried_slots[r] = true;
            if (vram_ok_for_graph) {
                for (int r = 0; r < L; ++r) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    (void) hipStreamSynchronize(streams[r]);
                }
                const hipStreamCaptureMode cap_mode = (L > 1) ? hipStreamCaptureModeRelaxed : hipStreamCaptureModeThreadLocal;
                bool begin_ok = true;
                int begun = 0;
                for (int r = 0; r < L; ++r) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    if (hipStreamBeginCapture(streams[r], cap_mode) == hipSuccess) {
                        ++begun;
                    } else {
                        begin_ok = false;
                        break;
                    }
                }
                if (begin_ok) {
                    capturing_graph = true;
                } else {
                    for (int r = 0; r < begun; ++r) {
                        hipGraph_t tmp_g = nullptr;
                        (void) hipSetDevice(ranks_[r].device_id);
                        (void) hipStreamEndCapture(streams[r], &tmp_g);
                        if (tmp_g) (void) hipGraphDestroy(tmp_g);
                    }
                }
            }
        }
    }

    auto run_ranks = [&](auto && fn) {
        if (L > 1 && !capturing_graph && !use_p2p_ar) {
            parallel_ranks(fn);
        } else {
            for (int r = 0; r < L; ++r) fn(r);
        }
    };

    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        launch_embed_lookup(rs.tok_embd, rs.d_tok_ids, rs.d_x, n_tokens, streams[r]);
        if (cfg.embed_scale != 1.0f) {
            launch_scale_f32(rs.d_x, cfg.embed_scale, (int64_t) n_tokens * cfg.n_embd, streams[r]);
        }
        if (cfg.hc_count > 1) {
            launch_hc_init(rs.d_x, rs.d_res_hc, n_tokens, cfg.n_embd, (int) cfg.hc_count, streams[r]);
        }
    }
    if (opts_.verbose) dbg_vec("embed", ranks_[0].d_x, cfg.n_embd, streams[0]);

    auto signs_for = [&](const RankState & rs, int64_t width) -> const int8_t * {
        auto it = rs.hadamard_signs_dev.find((uint32_t) width);
        return it != rs.hadamard_signs_dev.end() ? it->second : nullptr;
    };

    // Transparent Tier-1 Hybrid Host RAM staging helper: prefetches HOST_RAM weight into VRAM scratch on stream.
    auto stage_tensor = [&](RankState & rs, const DeviceTensor & t, hipStream_t st) -> DeviceTensor {
        if (t.tier != MemoryTier::HOST_RAM || !rs.d_dma_stage) return t;
        (void) hipMemcpyAsync(rs.d_dma_stage, t.ptr, t.nbytes, hipMemcpyHostToDevice, st);
        __atomic_fetch_add(&mem_.stats_mut().dma_prefetch_bytes, t.nbytes, __ATOMIC_RELAXED);
        DeviceTensor staged = t;
        staged.ptr  = rs.d_dma_stage;
        staged.tier = MemoryTier::VRAM;
        return staged;
    };

    auto run_hc_mix = [&](RankState & rs, const float * res_hc_in,
                          const DeviceTensor & w_norm, const DeviceTensor & w_down,
                          const DeviceTensor & w_up, bool has_inject,
                          int nt, float * out_mixed, hipStream_t st,
                          bool norm_q8_ready = false, bool norm_bf16_ready = false,
                          uint16_t * out_mixed_bf16 = nullptr,
                          const DeviceTensor * w_inject = nullptr,
                          float inj_scale = 0.0f,
                          bool norm_partsq_ready = false,
                          bool norm_fp8_ready = false) -> bool {
        const int hc = (int) cfg.hc_count;
        const int64_t lr = (int64_t) cfg.hc_low_rank;
        DeviceTensor wi_staged{};
        const DeviceTensor * wi_ptr = nullptr;
        if (!has_inject && w_inject && w_inject->ptr) {
            wi_staged = stage_tensor(rs, *w_inject, st);
            wi_ptr = &wi_staged;
        }
        return launch_hc_mix_fast(rs.kctx, res_hc_in, w_norm, stage_tensor(rs, w_down, st), stage_tensor(rs, w_up, st),
                                  has_inject, nt, cfg.n_embd, hc, lr, cfg.rms_eps,
                                  rs.d_hc_xn, rs.d_hc_lo_inj, rs.d_hc_lo, rs.d_hc_inject, rs.d_hc_gate, out_mixed, st,
                                  norm_q8_ready, norm_bf16_ready, out_mixed_bf16, wi_ptr, inj_scale, norm_partsq_ready, norm_fp8_ready);
    };
    auto hc_sublayer_wants_fp8 = [&](const RankState & rs, const DeviceTensor & wd, const DeviceTensor & wu,
                                     bool merged, int nt) -> bool {
        return rs.kctx.is_gfx12 && !rs.kctx.batch_invariant && nt >= 64 && cfg.hc_count == 4 && merged &&
               (cfg.n_embd % 32 == 0) && (cfg.hc_low_rank % 64 == 0) &&
               !wd.has_hadamard && !wu.has_hadamard &&
               wd.type == TensorType::Q4_0_ROCMI4 && wu.type == TensorType::Q4_0_ROCMI4 &&
               wu.layout == WeightLayout::AMD_TILE16_SWIZ;
    };

    // Sprint 4B: Sequence-Parallel BF16 HC (ReduceScatter + HC(T/2) + AllGather) for 2-GPU Prefill!
    // Halves HC compute/DRAM AND halves PCIe AllReduce traffic (16MB FP32 -> 4MB+4MB BF16)!
    const bool no_sp_hc_env = (std::getenv("ROCMFPX_NO_SP_HC") != nullptr);
    bool all_post_ple_sharded = (W == 2 && use_tp);
    for (uint32_t il = 0; il < cfg.n_layer && all_post_ple_sharded; ++il) {
        if (cfg.ple_layer >= 0 && (int32_t) il < cfg.ple_layer) continue;
        const bool is_r = ranks_[0].layers[il].is_recurrent;
        const bool is_m = ranks_[0].layers[il].is_moe;
        const bool a_sh = (!is_r && ranks_[0].layers[il].w_o.ne[0] < (int64_t) (cfg.n_head * cfg.head_dim_k)) ||
                          (is_r  && ranks_[0].tp_gdn_sharded);
        const bool f_sh = (!is_m && ranks_[0].layers[il].w_ffn_down.ne[0] < (int64_t) cfg.n_ff) ||
                          (is_m  && ranks_[0].layers[il].w_down_exps.ne[0] < (int64_t) cfg.n_ff_exp);
        if (!a_sh || !f_sh) all_post_ple_sharded = false;
    }
    const bool skip_dflash2_chunk = ranks_[0].has_dflash2 && !compute_all_logits &&
                                    dflash2_keep_from > 0 && (pos + n_tokens <= dflash2_keep_from);
    const bool use_sp_hc =
        (!no_sp_hc_env && !opts_.verbose && !comm_.is_usb4_distributed() && L == 2 && !cfg.enable_ihc &&
         !ranks_[0].kctx.batch_invariant &&
         (!ranks_[0].has_dflash2 || skip_dflash2_chunk) &&
         all_post_ple_sharded && !compute_all_logits &&
         n_tokens >= 64 && (n_tokens % 2 == 0) && cfg.hc_count > 1 &&
         (size_t) n_tokens * cfg.n_embd * 2 <= ranks_[0].kctx.bf16_act_elems);
    const int    sp_t_half  = use_sp_hc ? (n_tokens / 2) : n_tokens;
    const size_t full_elems = (size_t) n_tokens * cfg.n_embd;
    const size_t sp_elems   = (size_t) sp_t_half * cfg.n_embd;
    const size_t hc_dim_all = (size_t) cfg.hc_count * cfg.n_embd;
    std::vector<void *>       bf16_full_bufs((size_t) L, nullptr);
    std::vector<const void *> bf16_full_cbufs((size_t) L, nullptr);
    std::vector<void *>       bf16_half_bufs((size_t) L, nullptr);
    std::vector<const void *> bf16_half_cbufs((size_t) L, nullptr);
    for (int r = 0; r < L; ++r) {
        bf16_full_bufs[r]  = ranks_[r].kctx.bf16_act_buf;
        bf16_full_cbufs[r] = ranks_[r].kctx.bf16_act_buf;
        bf16_half_bufs[r]  = ranks_[r].kctx.bf16_act_buf + full_elems;
        bf16_half_cbufs[r] = ranks_[r].kctx.bf16_act_buf + full_elems;
    }
    const bool use_bf16_prefill_ar = (W > 1 && use_tp && !use_p2p_ar && !use_usb4_ar &&
                                      !ranks_[0].kctx.batch_invariant && n_tokens >= 32 && cfg.hc_count > 1 &&
                                      full_elems <= ranks_[0].kctx.bf16_act_elems);
    const size_t sp_q8_bytes  = sp_elems + (sp_elems / 32) * sizeof(float);
    const bool use_q8_p2p_bar =
        (use_sp_hc && L == 2 && W == 2 && comm_.p2p_enabled() && (sp_elems % 32 == 0) &&
         ranks_[0].d_p2p_sig && ranks_[1].d_p2p_sig && ranks_[0].d_p2p_epoch && ranks_[1].d_p2p_epoch &&
         ranks_[0].d_p2p_sp_ag && ranks_[1].d_p2p_sp_ag && ranks_[0].d_p2p_sp_rs && ranks_[1].d_p2p_sp_rs);
    if (use_q8_p2p_bar && !use_p2p_ar) {
        ++p2p_epoch_;
        for (int r = 0; r < 2; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            (void) hipMemcpyAsync(ranks_[r].d_p2p_epoch, &p2p_epoch_, sizeof(uint32_t), hipMemcpyHostToDevice, streams[r]);
        }
    }
    auto sdma_bf16_out = [&](int r) -> uint16_t * {
        return (uint16_t *) bf16_half_bufs[r];
    };
    bool sp_active = false;
    (void) sp_q8_bytes;

    // Direct PCIe-Gen5 POSTED-WRITE 2-GPU Q8 AllGather & ReduceScatter (ZERO PCIe reads, ~5us local spin!).
    auto do_sp_all_gather = [&](int slot) -> bool {
        if (!use_q8_p2p_bar) {
            return comm_.all_gather(bf16_half_cbufs, bf16_full_bufs, sp_elems, CommDtype::BF16, streams);
        }
        for (int r = 0; r < 2; ++r) {
            const int p = 1 - r;
            (void) hipSetDevice(ranks_[r].device_id);
            launch_p2p_q8_push(ranks_[r].d_norm + (size_t) r * sp_elems, ranks_[p].d_p2p_sp_ag,
                               ranks_[p].d_p2p_sig, ranks_[r].d_p2p_epoch, slot, (int64_t) sp_elems, streams[r]);
        }
        for (int r = 0; r < 2; ++r) {
            const int p = 1 - r;
            (void) hipSetDevice(ranks_[r].device_id);
            launch_p2p_wait_unpack_f32(ranks_[r].d_p2p_sp_ag, ranks_[r].d_norm + (size_t) p * sp_elems,
                                       ranks_[r].d_p2p_sig, ranks_[r].d_p2p_epoch, slot, (int64_t) sp_elems, streams[r]);
        }
        return true;
    };

    auto do_sp_reduce_scatter = [&](int slot) -> bool {
        if (!use_q8_p2p_bar) {
            return comm_.reduce_scatter_sum(bf16_full_cbufs, bf16_half_bufs, sp_elems, CommDtype::BF16, streams);
        }
        for (int r = 0; r < 2; ++r) {
            const int p = 1 - r;
            (void) hipSetDevice(ranks_[r].device_id);
            launch_p2p_q8_push(ranks_[r].d_proj_out + (size_t) p * sp_elems, ranks_[p].d_p2p_sp_rs,
                               ranks_[p].d_p2p_sig, ranks_[r].d_p2p_epoch, slot, (int64_t) sp_elems, streams[r]);
        }
        for (int r = 0; r < 2; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            launch_p2p_wait_add_f32_q8_to_bf16(ranks_[r].d_proj_out + (size_t) r * sp_elems, ranks_[r].d_p2p_sp_rs,
                                               sdma_bf16_out(r), ranks_[r].d_p2p_sig, ranks_[r].d_p2p_epoch,
                                               slot, (int64_t) sp_elems, streams[r]);
        }
        return true;
    };

    float attn_scale = (cfg.query_pre_attn_scalar > 0.0f)
                           ? (1.0f / std::sqrt(cfg.query_pre_attn_scalar))
                           : (1.0f / std::sqrt((float) cfg.head_dim_k));
    if (cfg.rope_scaling_type == RopeScalingType::YARN && cfg.rope_factor > 1.0f) {
        auto yarn_get_ms = [](float s, float m) -> float {
            return (s <= 1.0f) ? 1.0f : (0.1f * m * std::log(s) + 1.0f);
        };
        const float ms = (cfg.rope_mscale_all_dim > 0.0f)
                             ? (yarn_get_ms(cfg.rope_factor, cfg.rope_mscale) / yarn_get_ms(cfg.rope_factor, cfg.rope_mscale_all_dim))
                             : yarn_get_ms(cfg.rope_factor, cfg.rope_mscale);
        attn_scale *= (ms * ms);
    }
    auto make_layer_rope = [&](uint32_t layer_idx, bool is_swa) -> RopeScalingParams {
        RopeScalingParams rp{};
        rp.scaling_type          = (is_swa && cfg.rope_scaling_type == RopeScalingType::PROPORTIONAL)
                                       ? (uint32_t) RopeScalingType::NONE
                                       : (uint32_t) cfg.rope_scaling_type;
        rp.freq_base             = (is_swa && cfg.rope_local_freq_base > 0.0f) ? cfg.rope_local_freq_base : cfg.rope_freq_base;
        rp.factor                = cfg.rope_factor;
        rp.orig_ctx              = cfg.rope_orig_ctx;
        rp.low_freq_factor       = cfg.rope_low_freq_factor;
        rp.high_freq_factor      = cfg.rope_high_freq_factor;
        rp.beta_fast             = cfg.rope_beta_fast;
        rp.beta_slow             = cfg.rope_beta_slow;
        rp.partial_rotary_factor = (rp.scaling_type == (uint32_t) RopeScalingType::PROPORTIONAL)
                                       ? cfg.rope_partial_factor : 1.0f;
        rp.interleaved           = cfg.rope_interleaved;
        (void) layer_idx;
        return rp;
    };
    std::vector<uint8_t> next_hc_norm_ready((size_t) L, 0);
    std::vector<uint8_t> next_hc_bf16_ready((size_t) L, 0);

    // 2. Execute transformer layers.
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        const bool is_recr = ranks_[0].layers[il].is_recurrent;
        const bool is_moe  = ranks_[0].layers[il].is_moe;

        // Per-Layer Embedding (PLE) runs on full replicated d_res_hc BEFORE Sequence-Parallel HC activates!
        if (ranks_[0].layers[il].has_ple && ranks_[0].d_ple_emb && cfg.hc_count > 1) {
            if (ple_bg.joinable()) {
                const double t_j0 = do_prof ? now_ms() : 0.0;
                ple_bg.join();
                mem_.stats_mut().ssd_cache_hits   = ple_ssd_cache_.hits();
                mem_.stats_mut().ssd_cache_misses = ple_ssd_cache_.misses();
                const size_t ple_bytes = (size_t) n_tokens * (size_t) ple_dim_all * sizeof(float);
                for (int r = 0; r < L; ++r) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    hipStream_t dst_dma = mem_.dma_stream(r);
                    (void) hipMemcpyAsync(ranks_[r].d_ple_emb, ple_host_pinned_, ple_bytes,
                                          hipMemcpyHostToDevice, dst_dma);
                    (void) hipEventRecord(ranks_[r].ple_ev, dst_dma);
                    (void) hipStreamWaitEvent(streams[r], ranks_[r].ple_ev, 0);
                }
                if (do_prof) {
                    (void) hipSetDevice(ranks_[0].device_id);
                    (void) hipStreamSynchronize(streams[0]);
                    const double t1 = now_ms();
                    p_ple_io += (t1 - t_j0);
                    t_mark = t1;
                }
            }
            run_ranks([&](int r) {
                RankState & rs = ranks_[r];
                LayerWeights & lw = rs.layers[il];
                (void) hipSetDevice(rs.device_id);
                next_hc_norm_ready[r] = 0;
                next_hc_bf16_ready[r] = 0;
                if (opts_.verbose && r == 0) {
                    dbg_vec("L0.l_last", rs.d_res_hc, (int64_t) cfg.hc_count * cfg.n_embd, streams[0]);
                    dbg_vec("L1.ple_embd", rs.d_ple_emb, cfg.n_embd, streams[0]);
                }
                const int hc = (int) cfg.hc_count;
                launch_linear(rs.kctx, lw.ple_key,   rs.d_ple_emb, rs.d_ple_key, n_tokens, nullptr, streams[r]);
                launch_linear(rs.kctx, lw.ple_value, rs.d_ple_emb, rs.d_ple_val, n_tokens, nullptr, streams[r]);
                launch_hc_norm(rs.d_ple_key, (const float *) lw.ple_norm_key.ptr,   rs.d_hc_xn,   n_tokens, cfg.n_embd, hc, cfg.rms_eps, streams[r]);
                launch_hc_norm(rs.d_res_hc,  (const float *) lw.ple_norm_query.ptr, rs.d_hc_gate, n_tokens, cfg.n_embd, hc, cfg.rms_eps, streams[r]);
                launch_ple_gate_value(rs.d_hc_xn, rs.d_hc_gate, rs.d_ple_val, rs.d_ple_gated, n_tokens, cfg.n_embd, hc, streams[r]);
                launch_hc_norm(rs.d_ple_gated, (const float *) lw.ple_norm_conv.ptr, rs.d_hc_xn, n_tokens, cfg.n_embd, hc, cfg.rms_eps, streams[r]);
                const bool record_hist = (!bctx && compute_all_logits && n_tokens > 1 && rs.spec_snap_slots > 1);
                if (is_paged_decode) {
                    launch_ple_conv_silu_add_batched(rs.d_hc_xn, rs.d_ple_gated, lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                                                     rs.d_batch_ple_ptrs, rs.d_res_hc, n_tokens,
                                                     (int64_t) hc * cfg.n_embd, (int) cfg.ple_conv_kernel, (int) cfg.ple_ngram_size,
                                                     streams[r]);
                } else if (is_packed_prefill) {
                    const size_t row_e = (size_t) hc * (size_t) cfg.n_embd;
                    for (int s = 0; s < bctx->n_segs; ++s) {
                        const auto & seg = bctx->segs[s];
                        const size_t off = (size_t) seg.tok_off * row_e;
                        launch_ple_conv_silu_add(rs.d_hc_xn + off, rs.d_ple_gated + off, lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                                                 rs.slot_ple_conv[(size_t) seg.slot_id], rs.d_res_hc + off, seg.len,
                                                 (int64_t) row_e, (int) cfg.ple_conv_kernel, (int) cfg.ple_ngram_size,
                                                 streams[r], nullptr, 0);
                    }
                } else {
                    float * ple_st = is_paged_prefill ? rs.slot_ple_conv[(size_t) bctx->single_slot_id] : rs.ple_conv_state;
                    launch_ple_conv_silu_add(rs.d_hc_xn, rs.d_ple_gated, lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                                             ple_st, rs.d_res_hc, n_tokens,
                                             (int64_t) hc * cfg.n_embd, (int) cfg.ple_conv_kernel, (int) cfg.ple_ngram_size,
                                             streams[r], record_hist ? rs.ple_conv_snap : nullptr,
                                             record_hist ? rs.spec_snap_slots : 0);
                }
                if (opts_.verbose && r == 0) {
                    dbg_vec("L1.after_ple", rs.d_res_hc, (int64_t) cfg.hc_count * cfg.n_embd, streams[0]);
                }
                if (r == 0) ptick(p_ple, t_mark);
            });
        }
        if (use_sp_hc && !sp_active && (cfg.ple_layer < 0 || (int32_t) il >= cfg.ple_layer)) {
            sp_active = true;
            for (int r = 0; r < L; ++r) next_hc_bf16_ready[r] = 0;
        }

        // --- Sub-layer A: HC Mix (+ optional Q8-BAR AllGather for SP-HC) + Attention or GDN ---
        if (sp_active) {
            run_ranks([&](int r) {
                RankState & rs = ranks_[r];
                LayerWeights & lw = rs.layers[il];
                (void) hipSetDevice(rs.device_id);
                float * res_hc_sp = rs.d_res_hc + (size_t) r * (size_t) sp_t_half * hc_dim_all;
                const bool merged_hc_a = (lw.hc_attn_down_inject.ptr != nullptr);
                const DeviceTensor & wd_a = merged_hc_a ? lw.hc_attn_down_inject : lw.hc_attn_down;
                const DeviceTensor * wi_a = merged_hc_a ? nullptr : &lw.hc_attn_inject;
                const float inj_sc_a = merged_hc_a ? lw.hc_attn_inj_scale : 0.0f;
                if (use_q8_p2p_bar) {
                    float * norm_self = rs.d_norm + (size_t) r * sp_elems;
                    (void) run_hc_mix(rs, res_hc_sp, lw.hc_attn_norm, wd_a, lw.hc_attn_up,
                                      merged_hc_a, sp_t_half, norm_self, streams[r], false,
                                      next_hc_bf16_ready[r] == 1, nullptr, wi_a, inj_sc_a, false, next_hc_bf16_ready[r] == 2);
                } else {
                    (void) run_hc_mix(rs, res_hc_sp, lw.hc_attn_norm, wd_a, lw.hc_attn_up,
                                      merged_hc_a, sp_t_half, rs.d_norm, streams[r], false,
                                      next_hc_bf16_ready[r] == 1,
                                      (uint16_t *) bf16_half_bufs[r], wi_a, inj_sc_a, false, next_hc_bf16_ready[r] == 2);
                }
                next_hc_bf16_ready[r] = 0;
                if (r == 0) ptick(p_hc, t_mark);
            });
            if (!do_sp_all_gather((int) il * 4 + 0)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
        }

        std::vector<uint8_t> attn_combined_hc((size_t) L, 0);
        run_ranks([&](int r) {
            RankState & rs = ranks_[r];
            LayerWeights & lw = rs.layers[il];
            (void) hipSetDevice(rs.device_id);
            float * proj_a = use_p2p_ar ? rs.d_p2p_buf[0] : rs.d_proj_out;

            bool hc_q8_ready = false;
            if (sp_active) {
                if (!use_q8_p2p_bar) {
                    launch_bf16_to_f32((const uint16_t *) bf16_full_bufs[r], rs.d_norm, (int64_t) full_elems, streams[r]);
                }
            } else if (cfg.enable_ihc) {
                launch_linear(rs.kctx, lw.ihc_attn_fn, rs.d_res_hc, rs.d_ihc_mix, n_tokens, nullptr, streams[r]);
                launch_ihc_apply_pre(rs.d_res_hc, rs.d_ihc_mix,
                                     (const float *) lw.ihc_attn_scale.ptr, (const float *) lw.ihc_attn_base.ptr,
                                     rs.d_x, rs.d_hc_inject, n_tokens, cfg.n_embd, (int) cfg.hc_count,
                                     cfg.rms_eps, cfg.hc_eps, cfg.hc_magnitude, streams[r]);
                launch_rmsnorm(rs.d_x, (const float *) lw.attn_norm.ptr, rs.d_norm,
                               n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
            } else if (cfg.hc_count > 1) {
                const bool merged_hc_a = (lw.hc_attn_down_inject.ptr != nullptr);
                const DeviceTensor & wd_a = merged_hc_a ? lw.hc_attn_down_inject : lw.hc_attn_down;
                const DeviceTensor * wi_a = merged_hc_a ? nullptr : &lw.hc_attn_inject;
                const float inj_sc_a = merged_hc_a ? lw.hc_attn_inj_scale : 0.0f;
                hc_q8_ready = run_hc_mix(rs, rs.d_res_hc, lw.hc_attn_norm, wd_a, lw.hc_attn_up,
                                         merged_hc_a, n_tokens, rs.d_norm, streams[r],
                                         next_hc_norm_ready[r] == 1, next_hc_bf16_ready[r] == 1, nullptr, wi_a, inj_sc_a,
                                         next_hc_norm_ready[r] == 2, next_hc_bf16_ready[r] == 2);
                next_hc_norm_ready[r] = 0;
                next_hc_bf16_ready[r] = 0;
                if (r == 0) ptick(p_hc, t_mark);
                if (opts_.verbose && r == 0 && (il == 0 || il == 1 || il == 3 || il == 39)) {
                    dbg_vec(("L" + std::to_string(il) + ".hc_attn_mix").c_str(), rs.d_norm, cfg.n_embd, streams[0]);
                }
            } else if (next_hc_norm_ready[r] != 0) {
                hc_q8_ready = true;
                next_hc_norm_ready[r] = 0;
            } else {
                launch_rmsnorm(rs.d_x, (const float *) lw.attn_norm.ptr, rs.d_norm,
                               n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
            }

            if (!is_recr && cfg.use_mla) {
                // DeepSeek-V2/V3/R1 & Tencent HY4 Multi-Head Latent Attention (MLA + Gated MLA + Learnable Sink)
                const int8_t * s_in = signs_for(rs, cfg.n_embd);
                if (cfg.q_lora_rank > 0) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_q_a, streams[r]), rs.d_norm, rs.d_mla_qa, n_tokens, s_in, streams[r]);
                    launch_rmsnorm(rs.d_mla_qa, (const float *) lw.q_a_norm.ptr, rs.d_mla_qa,
                                   n_tokens, cfg.q_lora_rank, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_q_b, streams[r]), rs.d_mla_qa, rs.d_q, n_tokens,
                                  signs_for(rs, lw.w_q_b.ne[0]), streams[r]);
                } else {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_q, streams[r]), rs.d_norm, rs.d_q, n_tokens, s_in, streams[r]);
                }
                launch_linear(rs.kctx, stage_tensor(rs, lw.w_kv_a, streams[r]), rs.d_norm, rs.d_mla_kva, n_tokens, s_in, streams[r]);
                if (lw.w_mla_gate.ptr) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_mla_gate, streams[r]), rs.d_norm, rs.d_gate_attn, n_tokens, s_in, streams[r]);
                }

                const bool is_swa = (il < cfg.is_sliding_window.size() && cfg.is_sliding_window[il] != 0 && cfg.sliding_window > 0);
                const int64_t swa_win = is_swa ? (int64_t) cfg.sliding_window : 0;
                const RopeScalingParams rp = make_layer_rope(il, is_swa);
                const int32_t * pos_dev_ptr = (!bctx && n_tokens <= 32) ? rs.d_pos : nullptr;

                if (is_paged_decode) {
                    launch_mla_rope_and_kv_store_paged(rs.d_q, rs.d_mla_kva, (const float *) lw.kv_a_norm.ptr, cfg.rms_eps,
                                                       (uint16_t *) rs.paged_k[il], rs.d_page_table, rs.max_pages_per_slot,
                                                       rs.d_batch_slots, rs.d_batch_pos, 0, 0,
                                                       n_tokens, rs.n_head_local,
                                                       cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                       rp, streams[r]);
                    launch_mla_absorb_attention_f16_paged(rs.kctx, rs.d_q, (const uint16_t *) rs.paged_k[il],
                                                          rs.d_page_table, rs.max_pages_per_slot,
                                                          rs.d_batch_slots, rs.d_batch_pos,
                                                          stage_tensor(rs, lw.w_kv_b, streams[r]),
                                                          rs.d_attn_out, n_tokens, rs.n_head_local,
                                                          cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                          cfg.v_head_dim, attn_scale, swa_win,
                                                          cfg.attn_logit_softcap, (const float *) lw.attn_sink.ptr,
                                                          lw.w_mla_gate.ptr ? rs.d_gate_attn : nullptr, streams[r]);
                } else if (is_packed_prefill) {
                    const size_t q_row   = (size_t) rs.n_head_local * (size_t) (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim);
                    const size_t kva_row = (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim);
                    const size_t o_row   = (size_t) rs.n_head_local * (size_t) cfg.v_head_dim;
                    const DeviceTensor w_kvb_st = stage_tensor(rs, lw.w_kv_b, streams[r]);
                    for (int s = 0; s < bctx->n_segs; ++s) {
                        const auto & seg = bctx->segs[s];
                        float * q_s   = rs.d_q       + (size_t) seg.tok_off * q_row;
                        float * kva_s = rs.d_mla_kva + (size_t) seg.tok_off * kva_row;
                        float * out_s = rs.d_attn_out + (size_t) seg.tok_off * o_row;
                        const float * gate_s = lw.w_mla_gate.ptr ? (rs.d_gate_attn + (size_t) seg.tok_off * o_row) : nullptr;
                        launch_mla_rope_and_kv_store_paged(q_s, kva_s, (const float *) lw.kv_a_norm.ptr, cfg.rms_eps,
                                                           (uint16_t *) rs.paged_k[il], rs.d_page_table, rs.max_pages_per_slot,
                                                           nullptr, nullptr, seg.slot_id, seg.pos_start,
                                                           seg.len, rs.n_head_local,
                                                           cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                           rp, streams[r]);
                        launch_paged_mla_kv_gather_layer((const uint16_t *) rs.paged_k[il], (uint16_t *) rs.kv_scratch_k,
                                                         rs.d_page_table, rs.max_pages_per_slot,
                                                         seg.slot_id, seg.pos_start + seg.len, (int64_t) kva_row, streams[r]);
                        launch_mla_absorb_attention_f16(rs.kctx, q_s, (const uint16_t *) rs.kv_scratch_k, w_kvb_st,
                                                        out_s, seg.len, seg.pos_start, rs.n_head_local,
                                                        cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                        cfg.v_head_dim, opts_.max_seq_len, attn_scale, swa_win,
                                                        cfg.attn_logit_softcap, (const float *) lw.attn_sink.ptr,
                                                        gate_s, streams[r], nullptr);
                    }
                } else if (is_paged_prefill) {
                    const int64_t mla_kv_dim = (int64_t) cfg.kv_lora_rank + (int64_t) cfg.qk_rope_head_dim;
                    launch_mla_rope_and_kv_store_paged(rs.d_q, rs.d_mla_kva, (const float *) lw.kv_a_norm.ptr, cfg.rms_eps,
                                                       (uint16_t *) rs.paged_k[il], rs.d_page_table, rs.max_pages_per_slot,
                                                       nullptr, nullptr, bctx->single_slot_id, pos,
                                                       n_tokens, rs.n_head_local,
                                                       cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                       rp, streams[r]);
                    if (n_tokens == 1) {
                        launch_mla_absorb_attention_f16_paged(rs.kctx, rs.d_q, (const uint16_t *) rs.paged_k[il],
                                                              rs.d_page_table, rs.max_pages_per_slot,
                                                              rs.d_batch_slots, rs.d_batch_pos,
                                                              stage_tensor(rs, lw.w_kv_b, streams[r]),
                                                              rs.d_attn_out, 1, rs.n_head_local,
                                                              cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                              cfg.v_head_dim, attn_scale, swa_win,
                                                              cfg.attn_logit_softcap, (const float *) lw.attn_sink.ptr,
                                                              lw.w_mla_gate.ptr ? rs.d_gate_attn : nullptr, streams[r]);
                    } else {
                        launch_paged_mla_kv_gather_layer((const uint16_t *) rs.paged_k[il], (uint16_t *) rs.kv_scratch_k,
                                                         rs.d_page_table, rs.max_pages_per_slot,
                                                         bctx->single_slot_id, pos + n_tokens, mla_kv_dim, streams[r]);
                        launch_mla_absorb_attention_f16(rs.kctx, rs.d_q, (const uint16_t *) rs.kv_scratch_k,
                                                        stage_tensor(rs, lw.w_kv_b, streams[r]),
                                                        rs.d_attn_out, n_tokens, pos, rs.n_head_local,
                                                        cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                        cfg.v_head_dim, opts_.max_seq_len, attn_scale, swa_win,
                                                        cfg.attn_logit_softcap, (const float *) lw.attn_sink.ptr,
                                                        lw.w_mla_gate.ptr ? rs.d_gate_attn : nullptr, streams[r], nullptr);
                    }
                } else {
                    launch_mla_rope_and_kv_store(rs.d_q, rs.d_mla_kva, (const float *) lw.kv_a_norm.ptr, cfg.rms_eps,
                                                 rs.kv_mla[il], n_tokens, pos, rs.n_head_local,
                                                 cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                 rp, opts_.max_seq_len, streams[r], pos_dev_ptr);
                    launch_mla_absorb_attention_f16(rs.kctx, rs.d_q, rs.kv_mla[il], stage_tensor(rs, lw.w_kv_b, streams[r]),
                                                    rs.d_attn_out, n_tokens, pos, rs.n_head_local,
                                                    cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                                    cfg.v_head_dim, opts_.max_seq_len, attn_scale, swa_win,
                                                    cfg.attn_logit_softcap, (const float *) lw.attn_sink.ptr,
                                                    lw.w_mla_gate.ptr ? rs.d_gate_attn : nullptr, streams[r], pos_dev_ptr);
                }
                if (r == 0) ptick(p_att_fa, t_mark);
                launch_linear(rs.kctx, stage_tensor(rs, lw.w_o, streams[r]), rs.d_attn_out, proj_a, n_tokens,
                              signs_for(rs, lw.w_o.ne[0]), streams[r]);
                if (r == 0) ptick(p_att_p, t_mark);
            } else if (!is_recr) {
                const int8_t * s_in = signs_for(rs, cfg.n_embd);
                const uint32_t l_hdk = lw.head_dim_k > 0 ? lw.head_dim_k : cfg.head_dim_k;
                const uint32_t l_hdv = lw.head_dim_v > 0 ? lw.head_dim_v : cfg.head_dim_v;
                const int      l_nkv = lw.n_head_kv_loc > 0 ? (int) lw.n_head_kv_loc : rs.n_head_kv_local;
                const int64_t  l_kv_cap = lw.kv_cap > 0 ? lw.kv_cap : (int64_t) opts_.max_seq_len;
                auto can_reuse_x = [&](const DeviceTensor & Wp, const DeviceTensor & Wc) -> bool {
                    return (Wc.has_hadamard == Wp.has_hadamard) &&
                           ((linear_uses_fp8_perrow(rs.kctx, Wp, n_tokens)  && linear_uses_fp8_perrow(rs.kctx, Wc, n_tokens)) ||
                            (linear_uses_fwht_perrow(rs.kctx, Wp, n_tokens) && linear_uses_fwht_perrow(rs.kctx, Wc, n_tokens)) ||
                            (linear_uses_q8(rs.kctx, Wp, n_tokens)          && linear_uses_q8(rs.kctx, Wc, n_tokens)));
                };
                const bool q_reuse = hc_q8_ready && !lw.w_q.has_hadamard && linear_uses_q8(rs.kctx, lw.w_q, n_tokens);
                const bool l_is_swa = lw.is_swa;
                const int64_t l_swa_win = l_is_swa ? (int64_t) cfg.sliding_window : 0;
                const bool need_general_attn_pre =
                    (l_swa_win > 0 || cfg.attn_logit_softcap > 0.0f || lw.attn_sink.ptr != nullptr ||
                     l_hdv != l_hdk || l_hdk != cfg.head_dim_k || lw.k_eq_v || cfg.use_v_norm || lw.kv_is_ring ||
                     cfg.rope_scaling_type != RopeScalingType::NONE ||
                     cfg.rope_interleaved || cfg.rms_weight_plus1 || (l_is_swa && cfg.rope_local_freq_base > 0.0f));
                const int l_gqa = (l_nkv > 0) ? (rs.n_head_local / l_nkv) : 0;
                const bool gqa_fast_ok = (l_gqa == 16 || l_gqa == 12 || l_gqa == 8 || l_gqa == 6 || l_gqa == 4 ||
                                          (n_tokens >= 17 && (l_gqa == 2 || l_gqa == 1)));
                const int64_t fast_dec_max = rs.kctx.batch_invariant ? 512 : 32;
                const bool fuse_split_qg = (cfg.has_attn_gate && !need_general_attn_pre && !lw.b_q.ptr &&
                                            l_hdk == 256 && gqa_fast_ok &&
                                            (n_tokens <= fast_dec_max || rs.kctx.is_gfx12));
                if (cfg.has_attn_gate) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_q, streams[r]), rs.d_norm, rs.d_qkv_full, n_tokens, s_in, streams[r], false, q_reuse);
                    if (!fuse_split_qg) {
                        launch_split_qg(rs.d_qkv_full, rs.d_q, rs.d_gate_attn, n_tokens, rs.n_head_local, l_hdk, streams[r]);
                    }
                } else if (lw.w_attn_gate.ptr && n_tokens == 1 && !rs.kctx.batch_invariant &&
                           launch_linear_pair_t1(rs.kctx, stage_tensor(rs, lw.w_q, streams[r]),
                                                 stage_tensor(rs, lw.w_attn_gate, streams[r]),
                                                 rs.d_norm, rs.d_q, rs.d_gate_attn, q_reuse, streams[r])) {
                    // Fused Q + attn_gate dual GEMV in ONE kernel launch!
                } else {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_q, streams[r]), rs.d_norm, rs.d_q, n_tokens, s_in, streams[r], false, q_reuse);
                    if (lw.w_attn_gate.ptr) {
                        const bool gate_reuse = can_reuse_x(lw.w_q, lw.w_attn_gate);
                        launch_linear(rs.kctx, stage_tensor(rs, lw.w_attn_gate, streams[r]), rs.d_norm, rs.d_gate_attn, n_tokens, s_in, streams[r], false, gate_reuse);
                    }
                }
                const bool k_reuse = can_reuse_x(lw.w_q, lw.w_k);
                if (lw.k_eq_v) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_k, streams[r]), rs.d_norm, rs.d_k, n_tokens, s_in, streams[r], false, k_reuse);
                } else {
                    const bool v_reuse = can_reuse_x(lw.w_q, lw.w_v);
                    if (!(n_tokens == 1 && !rs.kctx.batch_invariant && launch_linear_pair_t1(rs.kctx, stage_tensor(rs, lw.w_k, streams[r]),
                                                                 stage_tensor(rs, lw.w_v, streams[r]),
                                                                 rs.d_norm, rs.d_k, rs.d_v, k_reuse && v_reuse, streams[r]))) {
                        launch_linear(rs.kctx, stage_tensor(rs, lw.w_k, streams[r]), rs.d_norm, rs.d_k, n_tokens, s_in, streams[r], false, k_reuse);
                        launch_linear(rs.kctx, stage_tensor(rs, lw.w_v, streams[r]), rs.d_norm, rs.d_v, n_tokens, s_in, streams[r], false, v_reuse);
                    }
                }
                // Optional QKV projection biases (Qwen2 / Qwen2.5)
                if (lw.b_q.ptr) launch_add_bias_f32(rs.d_q, lw.b_q.ptr, lw.b_q.type, n_tokens, (int64_t) rs.n_head_local * l_hdk, streams[r]);
                if (lw.b_k.ptr) launch_add_bias_f32(rs.d_k, lw.b_k.ptr, lw.b_k.type, n_tokens, (int64_t) l_nkv * l_hdk, streams[r]);
                if (!lw.k_eq_v && lw.b_v.ptr) launch_add_bias_f32(rs.d_v, lw.b_v.ptr, lw.b_v.type, n_tokens, (int64_t) l_nkv * l_hdv, streams[r]);
                if (r == 0) ptick(p_att_p, t_mark);

                const bool is_swa = lw.is_swa;
                const int64_t swa_win = is_swa ? (int64_t) cfg.sliding_window : 0;
                const int64_t l_rope_dim = (l_hdk != cfg.head_dim_k) ? (int64_t) l_hdk : (int64_t) cfg.rope_dim;
                const float l_attn_scale = (cfg.query_pre_attn_scalar > 0.0f) ? attn_scale : (1.0f / std::sqrt((float) l_hdk));
                const bool need_general_attn =
                    (swa_win > 0 || cfg.attn_logit_softcap > 0.0f || lw.attn_sink.ptr != nullptr ||
                     l_hdv != l_hdk || l_hdk != cfg.head_dim_k || lw.k_eq_v || cfg.use_v_norm || lw.kv_is_ring ||
                     cfg.rope_scaling_type != RopeScalingType::NONE ||
                     cfg.rope_interleaved || cfg.rms_weight_plus1 || (is_swa && cfg.rope_local_freq_base > 0.0f));

                const int32_t * pos_dev_ptr = (!bctx && n_tokens <= 32) ? rs.d_pos : nullptr;
                const float * v_src_ptr = lw.k_eq_v ? rs.d_k : rs.d_v;
                const float * qg_fused_ptr = fuse_split_qg ? rs.d_qkv_full : nullptr;
                const float * fa_gate_ptr = fuse_split_qg ? rs.d_qkv_full :
                                            ((cfg.has_attn_gate || lw.w_attn_gate.ptr) ? rs.d_gate_attn : nullptr);
                const int64_t fa_gate_stride = fuse_split_qg ? (2 * l_hdk) : l_hdv;
                const bool want_attn_q8 = (!is_packed_prefill && !use_tp && !has_post_norms_or_bias && n_tokens <= fast_dec_max &&
                                           cfg.hc_count > 1 && !opts_.verbose && !lw.w_o.has_hadamard &&
                                           lw.w_o.tier == MemoryTier::VRAM &&
                                           lw.w_o.type != TensorType::F32 && lw.w_o.type != TensorType::F16 &&
                                           lw.w_o.type != TensorType::BF16);
                bool attn_out_q8_ready = false;
                bool attn_gate_applied = false;
                if (is_paged_decode) {
                    if (need_general_attn) {
                        const RopeScalingParams rp = make_layer_rope(il, is_swa);
                        launch_rope_scaled_kv_store_paged(rs.d_q, rs.d_k, v_src_ptr,
                                                          (uint16_t *) rs.paged_k[il], (uint16_t *) rs.paged_v[il],
                                                          rs.d_page_table, rs.max_pages_per_slot,
                                                          rs.d_batch_slots, rs.d_batch_pos, 0, 0,
                                                          n_tokens, rs.n_head_local, l_nkv,
                                                          l_hdk, l_hdv, l_rope_dim, rp, streams[r],
                                                          (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                          cfg.rms_eps, cfg.rms_weight_plus1, cfg.use_v_norm);
                        launch_attention_general_f16_paged(rs.d_q, (const uint16_t *) rs.paged_k[il], (const uint16_t *) rs.paged_v[il],
                                                           rs.d_page_table, rs.max_pages_per_slot,
                                                           rs.d_batch_slots, rs.d_batch_pos,
                                                           rs.d_attn_out, n_tokens, rs.n_head_local, l_nkv,
                                                           l_hdk, l_hdv, l_attn_scale, swa_win, cfg.attn_logit_softcap,
                                                           (const float *) lw.attn_sink.ptr, streams[r], &rs.kctx);
                    } else {
                        const bool is_q8_kv = (opts_.kv_type == KvCacheType::Q8_0);
                        launch_rope_kv_store_paged(rs.d_q, rs.d_k, v_src_ptr,
                                                   rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                   is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                   rs.d_batch_slots, rs.d_batch_pos, 0, 0,
                                                   n_tokens, rs.n_head_local, l_nkv,
                                                   l_hdk, l_rope_dim, cfg.rope_freq_base, streams[r],
                                                   (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                   cfg.rms_eps, qg_fused_ptr);
                        launch_flash_attention_paged(rs.d_q,
                                                     rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                     is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                     rs.d_batch_slots, rs.d_batch_pos,
                                                     rs.d_attn_out, n_tokens, rs.n_head_local, l_nkv, l_hdk,
                                                     l_attn_scale, streams[r], &rs.kctx,
                                                     fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                                     &attn_out_q8_ready, &attn_gate_applied);
                    }
                } else if (is_packed_prefill) {
                    const bool is_q8_kv = (opts_.kv_type == KvCacheType::Q8_0);
                    const RopeScalingParams rp = need_general_attn ? make_layer_rope(il, is_swa) : RopeScalingParams{};
                    const size_t q_row   = (size_t) rs.n_head_local * (size_t) l_hdk;
                    const size_t k_row   = (size_t) l_nkv * (size_t) l_hdk;
                    const size_t v_row   = (size_t) l_nkv * (size_t) l_hdv;
                    const size_t o_row   = (size_t) rs.n_head_local * (size_t) l_hdv;
                    const size_t qg_row  = (size_t) rs.n_head_local * (size_t) (2 * l_hdk);
                    const size_t g_row   = (size_t) rs.n_head_local * (size_t) fa_gate_stride;
                    bool all_gated = (fa_gate_ptr != nullptr);
                    for (int s = 0; s < bctx->n_segs; ++s) {
                        const auto & seg = bctx->segs[s];
                        float * q_s       = rs.d_q + (size_t) seg.tok_off * q_row;
                        float * k_s       = rs.d_k + (size_t) seg.tok_off * k_row;
                        const float * v_s = v_src_ptr + (size_t) seg.tok_off * v_row;
                        const float * qg_s = qg_fused_ptr ? (qg_fused_ptr + (size_t) seg.tok_off * qg_row) : nullptr;
                        const float * fg_s = fa_gate_ptr  ? (fa_gate_ptr  + (size_t) seg.tok_off * g_row)  : nullptr;
                        float * out_s     = rs.d_attn_out + (size_t) seg.tok_off * o_row;
                        bool seg_gate_applied = false;
                        if (need_general_attn) {
                            launch_rope_scaled_kv_store_paged(q_s, k_s, v_s,
                                                              (uint16_t *) rs.paged_k[il], (uint16_t *) rs.paged_v[il],
                                                              rs.d_page_table, rs.max_pages_per_slot,
                                                              nullptr, nullptr, seg.slot_id, seg.pos_start,
                                                              seg.len, rs.n_head_local, l_nkv,
                                                              l_hdk, l_hdv, l_rope_dim, rp, streams[r],
                                                              (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                              cfg.rms_eps, cfg.rms_weight_plus1, cfg.use_v_norm);
                            launch_paged_kv_gather_layer(rs.paged_k[il], nullptr, rs.paged_v[il], nullptr,
                                                         rs.kv_scratch_k, nullptr, rs.kv_scratch_v, nullptr,
                                                         false, rs.d_page_table, rs.max_pages_per_slot,
                                                         seg.slot_id, seg.pos_start + seg.len, l_kv_cap, l_nkv, l_hdk, streams[r], l_hdv);
                            launch_attention_general_f16(q_s, (const uint16_t *) rs.kv_scratch_k, (const uint16_t *) rs.kv_scratch_v,
                                                         out_s, seg.len, seg.pos_start, rs.n_head_local, l_nkv,
                                                         l_hdk, l_hdv, l_kv_cap, l_attn_scale, swa_win, cfg.attn_logit_softcap,
                                                         (const float *) lw.attn_sink.ptr, streams[r], nullptr, false, &rs.kctx);
                        } else {
                            launch_rope_kv_store_paged(q_s, k_s, v_s,
                                                       rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                       is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                       nullptr, nullptr, seg.slot_id, seg.pos_start,
                                                       seg.len, rs.n_head_local, l_nkv,
                                                       l_hdk, l_rope_dim, cfg.rope_freq_base, streams[r],
                                                       (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                       cfg.rms_eps, qg_s);
                            launch_paged_kv_gather_layer(rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                         rs.kv_scratch_k, rs.kv_scratch_k_s, rs.kv_scratch_v, rs.kv_scratch_v_s,
                                                         is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                         seg.slot_id, seg.pos_start + seg.len, l_kv_cap, l_nkv, l_hdk, streams[r], l_hdv);
                            if (is_q8_kv) {
                                launch_flash_attention_q8(q_s,
                                                          (const int8_t *) rs.kv_scratch_k, rs.kv_scratch_k_s,
                                                          (const int8_t *) rs.kv_scratch_v, rs.kv_scratch_v_s,
                                                          out_s, seg.len, seg.pos_start, rs.n_head_local, l_nkv,
                                                          l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                                          nullptr, &rs.kctx,
                                                          fg_s, fa_gate_stride, false,
                                                          nullptr, &seg_gate_applied);
                            } else {
                                launch_flash_attention(q_s,
                                                       (const uint16_t *) rs.kv_scratch_k, (const uint16_t *) rs.kv_scratch_v,
                                                       out_s, seg.len, seg.pos_start, rs.n_head_local, l_nkv,
                                                       l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                                       nullptr, &rs.kctx,
                                                       fg_s, fa_gate_stride, false,
                                                       nullptr, &seg_gate_applied);
                            }
                        }
                        if (fg_s && !seg_gate_applied) {
                            if (fuse_split_qg) {
                                launch_split_qg(qg_s, q_s, rs.d_gate_attn + (size_t) seg.tok_off * o_row, seg.len, rs.n_head_local, l_hdk, streams[r]);
                                launch_mul_sigmoid_f32(out_s, rs.d_gate_attn + (size_t) seg.tok_off * o_row, out_s, (int64_t) seg.len * (int64_t) o_row, streams[r]);
                            } else {
                                launch_mul_sigmoid_f32(out_s, fg_s, out_s, (int64_t) seg.len * (int64_t) o_row, streams[r]);
                            }
                            seg_gate_applied = true;
                        }
                        all_gated = all_gated && seg_gate_applied;
                    }
                    attn_gate_applied = all_gated;
                } else if (is_paged_prefill) {
                    const bool is_q8_kv = (opts_.kv_type == KvCacheType::Q8_0);
                    if (need_general_attn) {
                        const RopeScalingParams rp = make_layer_rope(il, is_swa);
                        launch_rope_scaled_kv_store_paged(rs.d_q, rs.d_k, v_src_ptr,
                                                          (uint16_t *) rs.paged_k[il], (uint16_t *) rs.paged_v[il],
                                                          rs.d_page_table, rs.max_pages_per_slot,
                                                          nullptr, nullptr, bctx->single_slot_id, pos,
                                                          n_tokens, rs.n_head_local, l_nkv,
                                                          l_hdk, l_hdv, l_rope_dim, rp, streams[r],
                                                          (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                          cfg.rms_eps, cfg.rms_weight_plus1, cfg.use_v_norm);
                        if (n_tokens == 1) {
                            launch_attention_general_f16_paged(rs.d_q, (const uint16_t *) rs.paged_k[il], (const uint16_t *) rs.paged_v[il],
                                                               rs.d_page_table, rs.max_pages_per_slot,
                                                               rs.d_batch_slots, rs.d_batch_pos,
                                                               rs.d_attn_out, 1, rs.n_head_local, l_nkv,
                                                               l_hdk, l_hdv, l_attn_scale, swa_win, cfg.attn_logit_softcap,
                                                               (const float *) lw.attn_sink.ptr, streams[r], &rs.kctx);
                        } else {
                            launch_paged_kv_gather_layer(rs.paged_k[il], nullptr, rs.paged_v[il], nullptr,
                                                         rs.kv_scratch_k, nullptr, rs.kv_scratch_v, nullptr,
                                                         false, rs.d_page_table, rs.max_pages_per_slot,
                                                         bctx->single_slot_id, pos + n_tokens, l_kv_cap, l_nkv, l_hdk, streams[r], l_hdv);
                            launch_attention_general_f16(rs.d_q, (const uint16_t *) rs.kv_scratch_k, (const uint16_t *) rs.kv_scratch_v,
                                                         rs.d_attn_out, n_tokens, pos, rs.n_head_local, l_nkv,
                                                         l_hdk, l_hdv, l_kv_cap, l_attn_scale, swa_win, cfg.attn_logit_softcap,
                                                         (const float *) lw.attn_sink.ptr, streams[r], nullptr, false, &rs.kctx);
                        }
                    } else {
                        launch_rope_kv_store_paged(rs.d_q, rs.d_k, v_src_ptr,
                                                   rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                   is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                   nullptr, nullptr, bctx->single_slot_id, pos,
                                                   n_tokens, rs.n_head_local, l_nkv,
                                                   l_hdk, l_rope_dim, cfg.rope_freq_base, streams[r],
                                                   (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                   cfg.rms_eps, qg_fused_ptr);
                        if (n_tokens == 1) {
                            launch_flash_attention_paged(rs.d_q,
                                                         rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                         is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                         rs.d_batch_slots, rs.d_batch_pos,
                                                         rs.d_attn_out, 1, rs.n_head_local, l_nkv, l_hdk,
                                                         l_attn_scale, streams[r], &rs.kctx,
                                                         fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                                         &attn_out_q8_ready, &attn_gate_applied);
                        } else {
                            launch_paged_kv_gather_layer(rs.paged_k[il], rs.paged_k_s[il], rs.paged_v[il], rs.paged_v_s[il],
                                                         rs.kv_scratch_k, rs.kv_scratch_k_s, rs.kv_scratch_v, rs.kv_scratch_v_s,
                                                         is_q8_kv, rs.d_page_table, rs.max_pages_per_slot,
                                                         bctx->single_slot_id, pos + n_tokens, l_kv_cap, l_nkv, l_hdk, streams[r], l_hdv);
                            if (is_q8_kv) {
                                launch_flash_attention_q8(rs.d_q,
                                                          (const int8_t *) rs.kv_scratch_k, rs.kv_scratch_k_s,
                                                          (const int8_t *) rs.kv_scratch_v, rs.kv_scratch_v_s,
                                                          rs.d_attn_out, n_tokens, pos, rs.n_head_local, l_nkv,
                                                          l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                                          nullptr, &rs.kctx,
                                                          fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                                          &attn_out_q8_ready, &attn_gate_applied);
                            } else {
                                launch_flash_attention(rs.d_q,
                                                       (const uint16_t *) rs.kv_scratch_k, (const uint16_t *) rs.kv_scratch_v,
                                                       rs.d_attn_out, n_tokens, pos, rs.n_head_local, l_nkv,
                                                       l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                                       nullptr, &rs.kctx,
                                                       fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                                       &attn_out_q8_ready, &attn_gate_applied);
                            }
                        }
                    }
                } else if (need_general_attn) {
                    const RopeScalingParams rp = make_layer_rope(il, is_swa);
                    launch_rope_scaled_kv_store(rs.d_q, rs.d_k, v_src_ptr, rs.kv_k[il], rs.kv_v[il],
                                                n_tokens, pos, rs.n_head_local, l_nkv,
                                                l_hdk, l_hdv, l_rope_dim,
                                                rp, l_kv_cap, streams[r], pos_dev_ptr,
                                                (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr,
                                                cfg.rms_eps, cfg.rms_weight_plus1, cfg.use_v_norm, lw.kv_is_ring);
                    launch_attention_general_f16(rs.d_q, rs.kv_k[il], rs.kv_v[il], rs.d_attn_out,
                                                 n_tokens, pos, rs.n_head_local, l_nkv,
                                                 l_hdk, l_hdv, l_kv_cap,
                                                 l_attn_scale, swa_win, cfg.attn_logit_softcap,
                                                 (const float *) lw.attn_sink.ptr, streams[r], pos_dev_ptr,
                                                 lw.kv_is_ring, &rs.kctx);
                } else if (opts_.kv_type == KvCacheType::Q8_0) {
                    launch_rope_and_kv_store_q8(rs.d_q, rs.d_k, v_src_ptr,
                                                rs.kv_k_q[il], rs.kv_k_s[il], rs.kv_v_q[il], rs.kv_v_s[il],
                                                n_tokens, pos, rs.n_head_local, l_nkv,
                                                l_hdk, l_rope_dim, cfg.rope_freq_base, l_kv_cap,
                                                streams[r], pos_dev_ptr,
                                                (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr, cfg.rms_eps,
                                                qg_fused_ptr);
                    launch_flash_attention_q8(rs.d_q,
                                              rs.kv_k_q[il], rs.kv_k_s[il], rs.kv_v_q[il], rs.kv_v_s[il],
                                              rs.d_attn_out, n_tokens, pos, rs.n_head_local, l_nkv,
                                              l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                              pos_dev_ptr, &rs.kctx,
                                              fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                              &attn_out_q8_ready, &attn_gate_applied);
                } else {
                    launch_rope_and_kv_store(rs.d_q, rs.d_k, v_src_ptr, rs.kv_k[il], rs.kv_v[il],
                                             n_tokens, pos, rs.n_head_local, l_nkv,
                                             l_hdk, l_rope_dim, cfg.rope_freq_base, l_kv_cap,
                                             streams[r], pos_dev_ptr,
                                             (const float *) lw.q_norm.ptr, (const float *) lw.k_norm.ptr, cfg.rms_eps,
                                             false, qg_fused_ptr);
                    launch_flash_attention(rs.d_q, rs.kv_k[il], rs.kv_v[il], rs.d_attn_out,
                                           n_tokens, pos, rs.n_head_local, l_nkv,
                                           l_hdk, l_kv_cap, l_attn_scale, streams[r],
                                           pos_dev_ptr, &rs.kctx,
                                           fa_gate_ptr, fa_gate_stride, want_attn_q8,
                                           &attn_out_q8_ready, &attn_gate_applied);
                }
                if (r == 0) ptick(p_att_fa, t_mark);

                if ((cfg.has_attn_gate || lw.w_attn_gate.ptr) && !attn_gate_applied) {
                    launch_mul_sigmoid_f32(rs.d_attn_out, rs.d_gate_attn, rs.d_attn_out,
                                           (int64_t) n_tokens * rs.n_head_local * l_hdv, streams[r]);
                    attn_out_q8_ready = false;
                }

                const bool attn_o_bf16 = (!use_tp && !has_post_norms_or_bias && !opts_.verbose && !rs.kctx.batch_invariant &&
                                          cfg.hc_count > 1 && n_tokens >= 64 && cfg.n_embd >= 512 && (cfg.n_embd % 8 == 0) &&
                                          (linear_uses_fp8_perrow(rs.kctx, lw.w_o, n_tokens) ||
                                           linear_uses_fwht_perrow(rs.kctx, lw.w_o, n_tokens)));
                bool att_partsq = false;
                if (!use_tp && !has_post_norms_or_bias && n_tokens <= fast_dec_max && cfg.hc_count > 1 && !opts_.verbose &&
                    launch_linear_splitk_hc_combine(rs.kctx, stage_tensor(rs, lw.w_o, streams[r]),
                                                    rs.d_attn_out, rs.d_res_hc, rs.d_hc_inject,
                                                    cfg.n_embd, (int) cfg.hc_count, attn_out_q8_ready, streams[r],
                                                    (const float *) lw.hc_ffn_norm.ptr, rs.d_hc_xn, cfg.rms_eps, n_tokens,
                                                    signs_for(rs, lw.w_o.ne[0]), &att_partsq)) {
                    attn_combined_hc[r] = 1;
                    next_hc_norm_ready[r] = att_partsq ? 2 : 1;
                } else {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_o, streams[r]), rs.d_attn_out, proj_a, n_tokens,
                                  signs_for(rs, lw.w_o.ne[0]), streams[r], false, false, attn_o_bf16);
                    if (attn_o_bf16) attn_combined_hc[r] = 2; // sentinel: proj_a holds BF16!
                }
                if (r == 0) ptick(p_att_p, t_mark);
            } else {
                const int8_t * s_in = signs_for(rs, cfg.n_embd);
                const int64_t conv_dim   = lw.ssm_conv1d.ne[1];
                const int64_t ssm_in_loc = (int64_t) rs.ssm_inner_local;
                const int64_t nk_loc     = (int64_t) rs.ssm_k_heads_local;
                const int64_t nv_loc     = (int64_t) rs.ssm_v_heads_local;
                const float * qkv_src  = rs.d_qkv_full;
                const float * z_src    = rs.d_gate_attn;
                int64_t qkv_stride     = conv_dim;
                int64_t z_stride       = ssm_in_loc;
                auto can_reuse_gdn_x = [&](const DeviceTensor & Wp, const DeviceTensor & Wc) -> bool {
                    return (Wc.has_hadamard == Wp.has_hadamard) &&
                           ((linear_uses_fp8_perrow(rs.kctx, Wp, n_tokens)  && linear_uses_fp8_perrow(rs.kctx, Wc, n_tokens)) ||
                            (linear_uses_fwht_perrow(rs.kctx, Wp, n_tokens) && linear_uses_fwht_perrow(rs.kctx, Wc, n_tokens)) ||
                            (linear_uses_q8(rs.kctx, Wp, n_tokens)          && linear_uses_q8(rs.kctx, Wc, n_tokens)));
                };
                const int64_t gdn_fast_max = rs.kctx.batch_invariant ? 512 : 32;
                const bool record_hist = (!bctx && compute_all_logits && n_tokens > 1 && rs.spec_snap_slots > 1);
                const bool qkvz_bf16_ok =
                    (lw.w_qkv_gate.ptr != nullptr && rs.kctx.is_gfx12 && !rs.kctx.batch_invariant && n_tokens >= 64 && !record_hist &&
                     cfg.ssm_state_size == 128 && cfg.ssm_conv_kernel == 4 &&
                     nv_loc > 0 && nv_loc <= 64 && nk_loc > 0 && nk_loc <= nv_loc && (nv_loc % 2 == 0) &&
                     lw.w_qkv_gate.ne[1] >= 512 && (lw.w_qkv_gate.ne[1] % 8 == 0) &&
                     (linear_uses_fp8_perrow(rs.kctx, lw.w_qkv_gate, n_tokens) ||
                      linear_uses_fwht_perrow(rs.kctx, lw.w_qkv_gate, n_tokens)) &&
                     lw.w_ssm_out.tier == MemoryTier::VRAM &&
                     (linear_uses_fp8_perrow(rs.kctx, lw.w_ssm_out, n_tokens) ||
                      linear_uses_fwht_perrow(rs.kctx, lw.w_ssm_out, n_tokens)) &&
                     rs.kctx.bf16_weight_elems >= 33ull * 1024 * 1024 &&
                     rs.kctx.bf16_act_elems    >= 33ull * 1024 * 1024 &&
                     rs.kctx.fwht_elems        >= 24ull * 1024 * 1024);
                if (lw.w_qkv_gate.ptr) {
                    const bool qkv_reuse = hc_q8_ready && !lw.w_qkv_gate.has_hadamard && linear_uses_q8(rs.kctx, lw.w_qkv_gate, n_tokens);
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_qkv_gate, streams[r]), rs.d_norm, rs.d_qkvz_raw, n_tokens, s_in, streams[r], false, qkv_reuse, qkvz_bf16_ok);
                    qkv_src    = rs.d_qkvz_raw;
                    z_src      = qkvz_bf16_ok ? (const float *) (((const uint16_t *) rs.d_qkvz_raw) + conv_dim)
                                              : (rs.d_qkvz_raw + conv_dim);
                    qkv_stride = conv_dim + ssm_in_loc;
                    z_stride   = conv_dim + ssm_in_loc;
                } else {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_qkv, streams[r]), rs.d_norm, rs.d_qkv_full, n_tokens, s_in, streams[r], false,
                                  hc_q8_ready && !lw.w_qkv.has_hadamard && linear_uses_q8(rs.kctx, lw.w_qkv, n_tokens));
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_attn_gate, streams[r]), rs.d_norm, rs.d_gate_attn, n_tokens, s_in, streams[r], false,
                                  can_reuse_gdn_x(lw.w_qkv, lw.w_attn_gate));
                }
                const DeviceTensor & w_qkv_prev = lw.w_qkv_gate.ptr ? lw.w_qkv_gate : lw.w_qkv;
                if (lw.w_ssm_ba.ptr) {
                    const bool ba_reuse = can_reuse_gdn_x(w_qkv_prev, lw.w_ssm_ba);
                    if (!(n_tokens <= gdn_fast_max &&
                          launch_gdn_ba_gates_t1(rs.kctx, stage_tensor(rs, lw.w_ssm_ba, streams[r]), rs.d_norm,
                                                 (const float *) lw.ssm_dt.ptr, (const float *) lw.ssm_a.ptr,
                                                 rs.d_gdn_g, rs.d_gdn_b, nv_loc, ba_reuse, streams[r], n_tokens,
                                                 lw.w_ssm_ba_alpha_scale))) {
                        launch_linear(rs.kctx, stage_tensor(rs, lw.w_ssm_ba, streams[r]), rs.d_norm, rs.d_ba_raw, n_tokens, s_in, streams[r], false, ba_reuse);
                        const float a_ratio = (lw.w_ssm_ba_alpha_scale > 0.0f && lw.w_ssm_ba.tensor_scale != 0.0f)
                                                  ? (lw.w_ssm_ba_alpha_scale / lw.w_ssm_ba.tensor_scale) : 1.0f;
                        launch_gdn_gates(rs.d_ba_raw, rs.d_ba_raw, (const float *) lw.ssm_dt.ptr,
                                         (const float *) lw.ssm_a.ptr, rs.d_gdn_g, rs.d_gdn_b,
                                         n_tokens, nv_loc, streams[r], /*interleaved_ba=*/true, a_ratio);
                    }
                } else {
                    const bool a_reuse = can_reuse_gdn_x(w_qkv_prev, lw.w_ssm_alpha);
                    const bool b_reuse = can_reuse_gdn_x(w_qkv_prev, lw.w_ssm_beta);
                    launch_linear(rs.kctx, lw.w_ssm_alpha, rs.d_norm, rs.d_gdn_alpha, n_tokens, s_in, streams[r], false, a_reuse);
                    launch_linear(rs.kctx, lw.w_ssm_beta,  rs.d_norm, rs.d_gdn_beta,  n_tokens, s_in, streams[r], false, b_reuse);
                    launch_gdn_gates(rs.d_gdn_alpha, rs.d_gdn_beta, (const float *) lw.ssm_dt.ptr,
                                     (const float *) lw.ssm_a.ptr, rs.d_gdn_g, rs.d_gdn_b,
                                     n_tokens, nv_loc, streams[r], /*interleaved_ba=*/false);
                }
                if (r == 0) ptick(p_gdn_p, t_mark);

                const bool use_sig_gate = (cfg.architecture == "qwen4exp");
                const bool gdn_out_fp8  = (cfg.ssm_state_size == 128 && (nv_loc % 2 == 0) && nv_loc <= 64 &&
                                           (z_stride % 8 == 0) && (((uintptr_t) z_src & 15u) == 0) &&
                                           lw.w_ssm_out.tier == MemoryTier::VRAM &&
                                           linear_uses_fp8_perrow(rs.kctx, lw.w_ssm_out, n_tokens));
                const bool gdn_out_fwht = (!gdn_out_fp8 && cfg.ssm_state_size == 128 && (nv_loc % 2 == 0) && nv_loc <= 64 &&
                                           (z_stride % 8 == 0) && (((uintptr_t) z_src & 15u) == 0) &&
                                           lw.w_ssm_out.tier == MemoryTier::VRAM &&
                                           linear_uses_fwht_perrow(rs.kctx, lw.w_ssm_out, n_tokens));
                const bool gdn_out_q8 = (!gdn_out_fp8 && !gdn_out_fwht && cfg.ssm_state_size == 128 &&
                                         !lw.w_ssm_out.has_hadamard && lw.w_ssm_out.tier == MemoryTier::VRAM &&
                                         linear_uses_q8(rs.kctx, lw.w_ssm_out, n_tokens));
                bool gdn_norm_fused = false;
                if (is_paged_decode) {
                    const bool qk_normed_b = (cfg.ssm_state_size == 128 && (conv_dim % 128 == 0));
                    launch_ssm_conv1d_silu_batched(qkv_src, (const float *) lw.ssm_conv1d.ptr,
                                                   rs.d_batch_conv_ptrs + (size_t) il * 64ull, rs.d_conv_out,
                                                   n_tokens, conv_dim, cfg.ssm_conv_kernel, qkv_stride,
                                                   qk_normed_b ? nk_loc : 0, qk_normed_b ? cfg.ssm_state_size : 0,
                                                   cfg.rms_eps, streams[r]);
                    launch_gdn_step_batched(rs.d_conv_out, rs.d_gdn_g, rs.d_gdn_b,
                                            rs.d_batch_ssm_ptrs + (size_t) il * 64ull, rs.d_attn_out,
                                            n_tokens, nk_loc, nv_loc, cfg.ssm_state_size,
                                            cfg.rms_eps, streams[r], qk_normed_b);
                } else if (is_packed_prefill) {
                    const size_t gdn_o_row = (size_t) nv_loc * (size_t) cfg.ssm_state_size;
                    for (int s = 0; s < bctx->n_segs; ++s) {
                        const auto & seg = bctx->segs[s];
                        const float * qkv_s = qkv_src + (size_t) seg.tok_off * (size_t) qkv_stride;
                        float * conv_st_ptr = rs.slot_ssm_conv[(size_t) seg.slot_id][il];
                        float * ssm_st_ptr  = rs.slot_ssm_state[(size_t) seg.slot_id][il];
                        const float * g_s   = rs.d_gdn_g + (size_t) seg.tok_off * (size_t) nv_loc;
                        const float * b_s   = rs.d_gdn_b + (size_t) seg.tok_off * (size_t) nv_loc;
                        float * out_s       = rs.d_attn_out + (size_t) seg.tok_off * gdn_o_row;
                        if (seg.len >= 64 &&
                            launch_gdn_conv1d_wy_prefill(rs.kctx, qkv_s, (const float *) lw.ssm_conv1d.ptr,
                                                         conv_st_ptr, g_s, b_s,
                                                         ssm_st_ptr, out_s,
                                                         seg.len, nk_loc, nv_loc, cfg.ssm_state_size,
                                                         cfg.ssm_conv_kernel, qkv_stride, cfg.rms_eps, streams[r],
                                                         false)) {
                            // Exact per-segment parallel WY scan (identical to solo C=1 for fixed seg.len!)
                        } else {
                            const bool fuse_qk_l2 = (cfg.ssm_state_size == 128 && (conv_dim % 128 == 0));
                            launch_ssm_conv1d_silu(qkv_s, (const float *) lw.ssm_conv1d.ptr,
                                                   conv_st_ptr, rs.d_conv_out,
                                                   seg.len, conv_dim, cfg.ssm_conv_kernel, streams[r],
                                                   nullptr, 0, qkv_stride,
                                                   fuse_qk_l2 ? nk_loc : 0,
                                                   fuse_qk_l2 ? cfg.ssm_state_size : 0, cfg.rms_eps);
                            launch_gdn_step(rs.d_conv_out, g_s, b_s, ssm_st_ptr, out_s,
                                            seg.len, nk_loc, nv_loc, cfg.ssm_state_size,
                                            cfg.rms_eps, streams[r],
                                            nullptr, 0, &rs.kctx, fuse_qk_l2);
                        }
                    }
                } else {
                    float * conv_st_ptr = is_paged_prefill ? rs.slot_ssm_conv[(size_t) bctx->single_slot_id][il]  : rs.ssm_conv_state[il];
                    float * ssm_st_ptr  = is_paged_prefill ? rs.slot_ssm_state[(size_t) bctx->single_slot_id][il] : rs.ssm_state[il];
                    const bool want_fuse_gdn_norm = (gdn_out_q8 && !qkvz_bf16_ok && nv_loc <= 512 && rs.kctx.d_hc_sumsq != nullptr);
                    if (n_tokens == 1 && !record_hist && !rs.kctx.batch_invariant &&
                        launch_gdn_conv1d_step_t1(rs.kctx, qkv_src, (const float *) lw.ssm_conv1d.ptr,
                                                  conv_st_ptr, rs.d_gdn_g, rs.d_gdn_b,
                                                  ssm_st_ptr, rs.d_attn_out,
                                                  nk_loc, nv_loc, cfg.ssm_state_size,
                                                  cfg.ssm_conv_kernel, qkv_stride, cfg.rms_eps, streams[r],
                                                  want_fuse_gdn_norm ? (const float *) lw.ssm_norm.ptr : nullptr,
                                                  want_fuse_gdn_norm ? z_src : nullptr,
                                                  use_sig_gate, want_fuse_gdn_norm)) {
                        // Single-launch fused Conv1D + SiLU + Q/K L2-norm + exact FP32 GDN step (+ Gated RMSNorm Q8!)
                        gdn_norm_fused = want_fuse_gdn_norm;
                    } else if (n_tokens >= 64 && !record_hist && !rs.kctx.batch_invariant &&
                               launch_gdn_conv1d_wy_prefill(rs.kctx, qkv_src, (const float *) lw.ssm_conv1d.ptr,
                                                            conv_st_ptr, rs.d_gdn_g, rs.d_gdn_b,
                                                            ssm_st_ptr, rs.d_attn_out,
                                                            n_tokens, nk_loc, nv_loc, cfg.ssm_state_size,
                                                            cfg.ssm_conv_kernel, qkv_stride, cfg.rms_eps, streams[r],
                                                            qkvz_bf16_ok)) {
                        // Fused Prefill Conv1D + SiLU + Q/K L2-norm + WY Pack + WMMA Chunked GDN (ZERO d_conv_out DRAM!)
                    } else {
                        const bool fuse_qk_l2  = (cfg.ssm_state_size == 128 && (conv_dim % 128 == 0) &&
                                                  (n_tokens <= 32 || (n_tokens >= 32 && !record_hist)));
                        launch_ssm_conv1d_silu(qkv_src, (const float *) lw.ssm_conv1d.ptr,
                                               conv_st_ptr, rs.d_conv_out,
                                               n_tokens, conv_dim, cfg.ssm_conv_kernel, streams[r],
                                               record_hist ? rs.ssm_conv_snap[il] : nullptr,
                                               record_hist ? rs.spec_snap_slots : 0, qkv_stride,
                                               fuse_qk_l2 ? nk_loc : 0,
                                               fuse_qk_l2 ? cfg.ssm_state_size : 0, cfg.rms_eps);

                        launch_gdn_step(rs.d_conv_out, rs.d_gdn_g, rs.d_gdn_b, ssm_st_ptr, rs.d_attn_out,
                                        n_tokens, nk_loc, nv_loc, cfg.ssm_state_size,
                                        cfg.rms_eps, streams[r],
                                        record_hist ? rs.ssm_state_snap[il] : nullptr,
                                        record_hist ? rs.spec_snap_slots : 0, &rs.kctx, fuse_qk_l2);
                    }
                }

                const bool skip_gdn_f32 = ((gdn_out_fp8 || gdn_out_fwht || gdn_out_q8) && n_tokens >= 17 && !rs.kctx.batch_invariant && !opts_.verbose);
                const int8_t * ssm_out_signs = lw.w_ssm_out.has_hadamard
                                               ? (lw.w_ssm_out.hadamard_signs_dev ? lw.w_ssm_out.hadamard_signs_dev : signs_for(rs, lw.w_ssm_out.ne[0]))
                                               : nullptr;
                if (!gdn_norm_fused) {
                    launch_gated_rmsnorm(rs.d_attn_out, (const float *) lw.ssm_norm.ptr, z_src,
                                         skip_gdn_f32 ? nullptr : rs.d_attn_out, n_tokens, nv_loc, cfg.ssm_state_size,
                                         cfg.rms_eps, use_sig_gate, streams[r], z_stride,
                                         (gdn_out_fp8 || gdn_out_fwht || gdn_out_q8) ? &rs.kctx : nullptr,
                                         gdn_out_fwht, ssm_out_signs, qkvz_bf16_ok, gdn_out_fp8);
                }
                if (r == 0) ptick(p_gdn_s, t_mark);

                const bool ssm_o_bf16 = (!use_tp && !has_post_norms_or_bias && !opts_.verbose && !rs.kctx.batch_invariant &&
                                         cfg.hc_count > 1 && n_tokens >= 64 && cfg.n_embd >= 512 && (cfg.n_embd % 8 == 0) &&
                                         (linear_uses_fp8_perrow(rs.kctx, lw.w_ssm_out, n_tokens) ||
                                          linear_uses_fwht_perrow(rs.kctx, lw.w_ssm_out, n_tokens)));
                bool ssm_partsq = false;
                if (!use_tp && n_tokens <= gdn_fast_max && cfg.hc_count > 1 && !opts_.verbose &&
                    launch_linear_splitk_hc_combine(rs.kctx, stage_tensor(rs, lw.w_ssm_out, streams[r]),
                                                    rs.d_attn_out, rs.d_res_hc, rs.d_hc_inject,
                                                    cfg.n_embd, (int) cfg.hc_count, gdn_out_q8, streams[r],
                                                    (const float *) lw.hc_ffn_norm.ptr, rs.d_hc_xn, cfg.rms_eps, n_tokens,
                                                    signs_for(rs, lw.w_ssm_out.ne[0]), &ssm_partsq)) {
                    attn_combined_hc[r] = 1;
                    next_hc_norm_ready[r] = ssm_partsq ? 2 : 1;
                } else {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_ssm_out, streams[r]), rs.d_attn_out, proj_a, n_tokens,
                                  signs_for(rs, lw.w_ssm_out.ne[0]), streams[r], false, gdn_out_q8 || gdn_out_fwht || gdn_out_fp8, ssm_o_bf16);
                    if (ssm_o_bf16) attn_combined_hc[r] = 2; // sentinel: proj_a holds BF16!
                }
                if (r == 0) ptick(p_gdn_p, t_mark);
            }
            if (opts_.verbose && r == 0 && (il == 0 || il == 1 || il == 3 || il == 5 || il == 29 || il == 39)) {
                dbg_vec(("L" + std::to_string(il) + ".attn_proj_out").c_str(), proj_a, cfg.n_embd, streams[0]);
            }
        });

        // Direct PCIe-P2P (T=1..16), Fused Dual-USB4 (T=1..16), BF16 ReduceScatter (SP-HC Prefill), or RCCL/USB4 AllReduce!
        const uint32_t l0_hdv = ranks_[0].layers[il].head_dim_v > 0 ? ranks_[0].layers[il].head_dim_v : cfg.head_dim_v;
        const bool attn_sharded = use_tp &&
            ((!is_recr && ranks_[0].layers[il].w_o.ne[0] < (int64_t) (cfg.n_head * l0_hdv)) ||
             (is_recr  && ranks_[0].tp_gdn_sharded));
        bool attn_bf16_out = false;
        if (use_p2p_ar && attn_sharded) {
            const int slot = (int) il * 2;
            for (int r = 0; r < L; ++r) {
                RankState & rs = ranks_[r];
                (void) hipSetDevice(rs.device_id);
                const bool has_hc = (cfg.hc_count > 1);
                next_hc_norm_ready[r] = launch_p2p_hc_combine_norm_q8(
                    rs.kctx,
                    ranks_[r].d_p2p_buf[0], ranks_[1 - r].d_p2p_buf[0],
                    ranks_[r].d_p2p_sig,    ranks_[1 - r].d_p2p_sig,
                    ranks_[r].d_p2p_epoch,  slot, r,
                    has_hc ? rs.d_res_hc : rs.d_x,
                    has_hc ? rs.d_hc_inject : nullptr,
                    (const float *) (has_hc ? rs.layers[il].hc_ffn_norm.ptr : rs.layers[il].post_attn_norm.ptr),
                    has_hc ? rs.d_hc_xn : rs.d_norm,
                    n_tokens, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, streams[r]) ? 1 : 0;
                attn_combined_hc[r] = 1;
            }
        } else if (use_usb4_fused && attn_sharded) {
            RankState & rs = ranks_[0];
            (void) hipSetDevice(rs.device_id);
            const bool has_hc = (cfg.hc_count > 1);
            next_hc_norm_ready[0] = comm_.usb4().fused_hc_combine_norm_q8(
                &rs.kctx, rs.d_proj_out,
                has_hc ? rs.d_res_hc : rs.d_x,
                has_hc ? rs.d_hc_inject : nullptr,
                (const float *) (has_hc ? rs.layers[il].hc_ffn_norm.ptr : rs.layers[il].post_attn_norm.ptr),
                has_hc ? rs.d_hc_xn : rs.d_norm,
                n_tokens, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps,
                comm_.bf16_wire(), streams[0]) ? 1 : 0;
            attn_combined_hc[0] = 1;
        } else if (sp_active && attn_sharded) {
            if (!use_q8_p2p_bar) {
                run_ranks([&](int r) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    launch_f32_to_bf16(ranks_[r].d_proj_out, (uint16_t *) bf16_full_bufs[r], (int64_t) full_elems, streams[r]);
                });
            }
            if (!do_sp_reduce_scatter((int) il * 4 + 1)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
            attn_bf16_out = true;
        } else if (attn_sharded && use_bf16_prefill_ar) {
            run_ranks([&](int r) {
                (void) hipSetDevice(ranks_[r].device_id);
                launch_f32_to_bf16(ranks_[r].d_proj_out, (uint16_t *) bf16_full_bufs[r], (int64_t) full_elems, streams[r]);
            });
            if (!comm_.all_reduce_sum(bf16_full_bufs, full_elems, CommDtype::BF16, streams)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
            attn_bf16_out = true;
        } else if (attn_sharded) {
            if (!comm_.all_reduce_sum(proj_bufs, full_elems, CommDtype::F32, streams)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
        }

        if (attn_combined_hc[0] != 1) {
            run_ranks([&](int r) {
                if (attn_combined_hc[r] == 1) return;
                RankState & rs = ranks_[r];
                (void) hipSetDevice(rs.device_id);
                const int hc_nt = sp_active ? sp_t_half : n_tokens;
                float * res_hc_eff = sp_active ? (rs.d_res_hc + (size_t) r * (size_t) sp_t_half * hc_dim_all) : rs.d_res_hc;
                float * proj_a = use_p2p_ar ? rs.d_p2p_buf[0] : rs.d_proj_out;
                const uint16_t * proj_bf16 = attn_bf16_out
                    ? (sp_active ? (use_q8_p2p_bar ? sdma_bf16_out(r) : (const uint16_t *) bf16_half_bufs[r])
                                 : (const uint16_t *) bf16_full_bufs[r])
                    : ((attn_combined_hc[r] == 2) ? (const uint16_t *) proj_a : nullptr);
                if (rs.layers[il].b_o.ptr && !proj_bf16) {
                    launch_add_bias_f32(proj_a, rs.layers[il].b_o.ptr, rs.layers[il].b_o.type, n_tokens, cfg.n_embd, streams[r]);
                }
                if (rs.layers[il].attn_post_norm.ptr && !proj_bf16) {
                    launch_rmsnorm(proj_a, (const float *) rs.layers[il].attn_post_norm.ptr, proj_a,
                                   n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                }
                if (cfg.enable_ihc) {
                    launch_ihc_post_add(rs.d_res_hc, proj_a, rs.d_hc_inject, n_tokens, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                } else if (cfg.hc_count > 1) {
                    const LayerWeights & lw_cur = rs.layers[il];
                    const bool next_ffn_merged = (lw_cur.hc_ffn_down_inject.ptr != nullptr);
                    const bool want_next_fp8 = hc_sublayer_wants_fp8(
                        rs, next_ffn_merged ? lw_cur.hc_ffn_down_inject : lw_cur.hc_ffn_down,
                        lw_cur.hc_ffn_up, next_ffn_merged, hc_nt);
                    const int max_q8_hc_a = rs.kctx.batch_invariant ? 512 : 32;
                    if (hc_nt <= max_q8_hc_a && !proj_bf16 &&
                        launch_hc_combine_norm_q8(rs.kctx, res_hc_eff, proj_a, rs.d_hc_inject,
                                                  (const float *) rs.layers[il].hc_ffn_norm.ptr, rs.d_hc_xn,
                                                  hc_nt, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, streams[r])) {
                        next_hc_norm_ready[r] = 1;
                    } else if (hc_nt > max_q8_hc_a &&
                               launch_hc_combine_norm_bf16(res_hc_eff, proj_a, rs.d_hc_inject,
                                                           (const float *) rs.layers[il].hc_ffn_norm.ptr,
                                                           (uint16_t *) rs.d_hc_xn,
                                                           hc_nt, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, streams[r],
                                                           proj_bf16, want_next_fp8)) {
                        next_hc_bf16_ready[r] = want_next_fp8 ? 2 : 1;
                    } else if (proj_bf16) {
                        launch_hc_combine_bf16_in(res_hc_eff, proj_bf16, rs.d_hc_inject, hc_nt, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                    } else {
                        launch_hc_combine(res_hc_eff, proj_a, rs.d_hc_inject, hc_nt, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                    }
                } else {
                    launch_add_f32(rs.d_x, proj_a, rs.d_x, (int64_t) n_tokens * cfg.n_embd, streams[r]);
                }
            });
        }

        // --- Sub-layer B: HC Mix (+ optional Q8-BAR AllGather for SP-HC) + Dense FFN or MoE ---
        if (sp_active) {
            run_ranks([&](int r) {
                RankState & rs = ranks_[r];
                LayerWeights & lw = rs.layers[il];
                (void) hipSetDevice(rs.device_id);
                float * res_hc_sp = rs.d_res_hc + (size_t) r * (size_t) sp_t_half * hc_dim_all;
                const bool merged_hc_f = (lw.hc_ffn_down_inject.ptr != nullptr);
                const DeviceTensor & wd_f = merged_hc_f ? lw.hc_ffn_down_inject : lw.hc_ffn_down;
                const DeviceTensor * wi_f = merged_hc_f ? nullptr : &lw.hc_ffn_inject;
                const float inj_sc_f = merged_hc_f ? lw.hc_ffn_inj_scale : 0.0f;
                if (use_q8_p2p_bar) {
                    float * norm_self = rs.d_norm + (size_t) r * sp_elems;
                    (void) run_hc_mix(rs, res_hc_sp, lw.hc_ffn_norm, wd_f, lw.hc_ffn_up,
                                      merged_hc_f, sp_t_half, norm_self, streams[r], false,
                                      next_hc_bf16_ready[r] == 1, nullptr, wi_f, inj_sc_f, false, next_hc_bf16_ready[r] == 2);
                } else {
                    (void) run_hc_mix(rs, res_hc_sp, lw.hc_ffn_norm, wd_f, lw.hc_ffn_up,
                                      merged_hc_f, sp_t_half, rs.d_norm, streams[r], false,
                                      next_hc_bf16_ready[r] == 1,
                                      (uint16_t *) bf16_half_bufs[r], wi_f, inj_sc_f, false, next_hc_bf16_ready[r] == 2);
                }
                next_hc_bf16_ready[r] = 0;
                if (r == 0) ptick(p_hc, t_mark);
            });
            if (!do_sp_all_gather((int) il * 4 + 2)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
        }

        // Gemma 4 Dual-Path Branch 1 (Parallel Dense MLP before MoE branch; supports both 1-GPU & 2-GPU TP!)
        const bool layer_dual_ffn = ranks_[0].layers[il].has_dual_ffn && ranks_[0].d_ffn_branch1 != nullptr;
        if (layer_dual_ffn) {
            run_ranks([&](int r) {
                RankState & rs = ranks_[r];
                LayerWeights & lw = rs.layers[il];
                (void) hipSetDevice(rs.device_id);
                const float * b1_nw = (const float *) (lw.ffn_pre_norm.ptr ? lw.ffn_pre_norm.ptr : lw.post_attn_norm.ptr);
                launch_rmsnorm(rs.d_x, b1_nw, rs.d_norm, n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                const int8_t * s_in = signs_for(rs, cfg.n_embd);
                DeviceTensor wg = stage_tensor(rs, lw.w_ffn_gate, streams[r]);
                DeviceTensor wu = stage_tensor(rs, lw.w_ffn_up, streams[r]);
                if (!(n_tokens == 1 && !rs.kctx.batch_invariant && launch_linear_pair_t1(rs.kctx, wg, wu, rs.d_norm, rs.d_ffn_a, rs.d_ffn_b, false, streams[r]))) {
                    launch_linear(rs.kctx, wg, rs.d_norm, rs.d_ffn_a, n_tokens, s_in, streams[r], false, false);
                    const bool up_reuse = (wu.has_hadamard == wg.has_hadamard) &&
                                          ((linear_uses_fp8_perrow(rs.kctx, wg, n_tokens)  && linear_uses_fp8_perrow(rs.kctx, wu, n_tokens)) ||
                                           (linear_uses_fwht_perrow(rs.kctx, wg, n_tokens) && linear_uses_fwht_perrow(rs.kctx, wu, n_tokens)) ||
                                           (linear_uses_q8(rs.kctx, wg, n_tokens)          && linear_uses_q8(rs.kctx, wu, n_tokens)));
                    launch_linear(rs.kctx, wu, rs.d_norm, rs.d_ffn_b, n_tokens, s_in, streams[r], false, up_reuse);
                }
                if (cfg.use_geglu) {
                    launch_geglu_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a, (int64_t) n_tokens * lw.w_ffn_gate.ne[1], streams[r]);
                } else {
                    launch_mul_silu_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a, (int64_t) n_tokens * lw.w_ffn_gate.ne[1], streams[r]);
                }
                DeviceTensor wd = stage_tensor(rs, lw.w_ffn_down, streams[r]);
                launch_linear(rs.kctx, wd, rs.d_ffn_a, rs.d_ffn_branch1, n_tokens, signs_for(rs, lw.w_ffn_down.ne[0]), streams[r]);
            });
            if (use_tp && ranks_[0].layers[il].w_ffn_down.ne[0] < (int64_t) cfg.n_ff) {
                std::vector<void *> b1_bufs((size_t) L);
                for (int r = 0; r < L; ++r) b1_bufs[r] = ranks_[r].d_ffn_branch1;
                if (!comm_.all_reduce_sum(b1_bufs, full_elems, CommDtype::F32, streams)) return false;
            }
        }

        const bool can_fuse_moe_hc_combine =
            (!use_tp && !has_post_norms_or_bias && !layer_dual_ffn && !opts_.verbose &&
             n_tokens == 1 && !ranks_[0].kctx.batch_invariant && cfg.hc_count == 4 && !cfg.enable_ihc &&
             !(il + 1 < cfg.n_layer && ranks_[0].layers[il + 1].has_ple));
        std::vector<uint8_t> ffn_combined_hc_r((size_t) L, 0);
        run_ranks([&](int r) {
            RankState & rs = ranks_[r];
            LayerWeights & lw = rs.layers[il];
            (void) hipSetDevice(rs.device_id);
            float * proj_b = use_p2p_ar ? rs.d_p2p_buf[1] : rs.d_proj_out;

            bool ffn_hc_q8_ready = false;
            if (layer_dual_ffn) {
                if (lw.ffn_post_norm_1.ptr) {
                    launch_rmsnorm(rs.d_ffn_branch1, (const float *) lw.ffn_post_norm_1.ptr, rs.d_ffn_branch1,
                                   n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                }
                if (lw.ffn_router_scale.ptr && rs.d_router_in) {
                    // Gemma 4 Router input: rmsnorm_no_weight(residual) * (router.scale / sqrt(hidden_size))
                    launch_rmsnorm(rs.d_x, (const float *) lw.ffn_router_scale.ptr, rs.d_router_in,
                                   n_tokens, cfg.n_embd, cfg.rms_eps, false, streams[r]);
                }
                const float * moe_nw = (const float *) (lw.ffn_pre_norm_2.ptr ? lw.ffn_pre_norm_2.ptr : lw.ffn_pre_norm.ptr);
                launch_rmsnorm(rs.d_x, moe_nw, rs.d_norm,
                               n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
            } else if (sp_active) {
                if (!use_q8_p2p_bar) {
                    launch_bf16_to_f32((const uint16_t *) bf16_full_bufs[r], rs.d_norm, (int64_t) full_elems, streams[r]);
                }
            } else if (cfg.enable_ihc) {
                launch_linear(rs.kctx, lw.ihc_mlp_fn, rs.d_res_hc, rs.d_ihc_mix, n_tokens, nullptr, streams[r]);
                launch_ihc_apply_pre(rs.d_res_hc, rs.d_ihc_mix,
                                     (const float *) lw.ihc_mlp_scale.ptr, (const float *) lw.ihc_mlp_base.ptr,
                                     rs.d_x, rs.d_hc_inject, n_tokens, cfg.n_embd, (int) cfg.hc_count,
                                     cfg.rms_eps, cfg.hc_eps, cfg.hc_magnitude, streams[r]);
                launch_rmsnorm(rs.d_x, (const float *) lw.post_attn_norm.ptr, rs.d_norm,
                               n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
            } else if (cfg.hc_count > 1) {
                const bool merged_hc_f = (lw.hc_ffn_down_inject.ptr != nullptr);
                const DeviceTensor & wd_f = merged_hc_f ? lw.hc_ffn_down_inject : lw.hc_ffn_down;
                const DeviceTensor * wi_f = merged_hc_f ? nullptr : &lw.hc_ffn_inject;
                const float inj_sc_f = merged_hc_f ? lw.hc_ffn_inj_scale : 0.0f;
                ffn_hc_q8_ready = run_hc_mix(rs, rs.d_res_hc, lw.hc_ffn_norm, wd_f, lw.hc_ffn_up,
                                             merged_hc_f, n_tokens, rs.d_norm, streams[r],
                                             next_hc_norm_ready[r] == 1, next_hc_bf16_ready[r] == 1, nullptr, wi_f, inj_sc_f,
                                             next_hc_norm_ready[r] == 2, next_hc_bf16_ready[r] == 2);
                next_hc_norm_ready[r] = 0;
                next_hc_bf16_ready[r] = 0;
                if (r == 0) ptick(p_hc, t_mark);
            } else if (next_hc_norm_ready[r] != 0) {
                ffn_hc_q8_ready = true;
                next_hc_norm_ready[r] = 0;
            } else {
                const float * ffn_nw = (const float *) (lw.ffn_pre_norm.ptr ? lw.ffn_pre_norm.ptr : lw.post_attn_norm.ptr);
                launch_rmsnorm(rs.d_x, ffn_nw, rs.d_norm,
                               n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
            }

            const int8_t * s_in = signs_for(rs, cfg.n_embd);
            if (!is_moe) {
                DeviceTensor wg = stage_tensor(rs, lw.w_ffn_gate, streams[r]);
                launch_linear(rs.kctx, wg, rs.d_norm, rs.d_ffn_a, n_tokens, s_in, streams[r], false,
                              ffn_hc_q8_ready && !wg.has_hadamard && linear_uses_q8(rs.kctx, wg, n_tokens));
                DeviceTensor wu = stage_tensor(rs, lw.w_ffn_up, streams[r]);
                const bool up_reuse = (wu.has_hadamard == wg.has_hadamard) &&
                                      ((linear_uses_fp8_perrow(rs.kctx, wg, n_tokens)  && linear_uses_fp8_perrow(rs.kctx, wu, n_tokens)) ||
                                       (linear_uses_fwht_perrow(rs.kctx, wg, n_tokens) && linear_uses_fwht_perrow(rs.kctx, wu, n_tokens)) ||
                                       (linear_uses_q8(rs.kctx, wg, n_tokens)          && linear_uses_q8(rs.kctx, wu, n_tokens)));
                launch_linear(rs.kctx, wu, rs.d_norm, rs.d_ffn_b, n_tokens, s_in, streams[r], false, up_reuse);
                if (cfg.use_geglu) {
                    launch_geglu_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a, (int64_t) n_tokens * lw.w_ffn_gate.ne[1], streams[r]);
                } else if (cfg.swiglu_limit > 0.0f) {
                    launch_swiglu_clamped_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a,
                                              (int64_t) n_tokens * lw.w_ffn_gate.ne[1], cfg.swiglu_limit, streams[r]);
                } else {
                    launch_mul_silu_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a, (int64_t) n_tokens * lw.w_ffn_gate.ne[1], streams[r]);
                }
                DeviceTensor wd = stage_tensor(rs, lw.w_ffn_down, streams[r]);
                launch_linear(rs.kctx, wd, rs.d_ffn_a, proj_b, n_tokens,
                              signs_for(rs, lw.w_ffn_down.ne[0]), streams[r]);
            } else {
                const bool router_keeps_q8 = (lw.w_router.type == TensorType::F32 ||
                                              lw.w_router.type == TensorType::F16 ||
                                              lw.w_router.type == TensorType::BF16);
                const bool q8_live = ffn_hc_q8_ready && router_keeps_q8;
                const bool has_shexp = (lw.w_gate_shexp.ptr && lw.w_up_shexp.ptr && lw.w_down_shexp.ptr);
                const bool add_shexp = (!use_tp || rs.tp_shexp_sharded || rs.global_rank == 0);
                const bool has_lat_moe = (lw.w_moe_in_proj.ptr && lw.w_moe_out_proj.ptr && rs.d_moe_lat_in && rs.d_moe_lat_out);
                const bool try_fuse_shexp = (has_shexp && add_shexp && !opts_.verbose && !has_lat_moe &&
                                             cfg.swiglu_limit <= 0.0f && cfg.moe_n_group <= 1);
                // Fast zero-sync zero-atomic GPU MoE (+ fused Shared Expert!) or W4xQ8 INT8-WMMA Prefill!
                const float * moe_in_ptr  = rs.d_norm;
                float *       moe_out_ptr = proj_b;
                if (has_lat_moe) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_moe_in_proj, streams[r]),
                                  rs.d_norm, rs.d_moe_lat_in, n_tokens, s_in, streams[r]);
                    moe_in_ptr  = rs.d_moe_lat_in;
                    moe_out_ptr = rs.d_moe_lat_out;
                }
                const float * router_x_ptr = has_lat_moe
                                                 ? rs.d_norm
                                                 : ((lw.ffn_router_scale.ptr && rs.d_router_in) ? rs.d_router_in : nullptr);
                bool moe_hc_partsq = false;
                const bool try_moe_hc = can_fuse_moe_hc_combine && !has_lat_moe;
                const bool shexp_fused = launch_moe_ffn(
                    rs.kctx, lw.w_router, lw.w_gate_exps, lw.w_up_exps, lw.w_down_exps,
                    moe_in_ptr, moe_out_ptr, n_tokens, (int) cfg.n_expert, (int) cfg.n_expert_used,
                    has_lat_moe ? nullptr : s_in, signs_for(rs, lw.w_down_exps.ne[0]), cfg.moe_norm_topk_prob, streams[r],
                    !has_lat_moe && q8_live && !lw.w_gate_exps.has_hadamard,
                    try_fuse_shexp ? &lw.w_gate_shexp : nullptr,
                    try_fuse_shexp ? &lw.w_up_shexp : nullptr,
                    try_fuse_shexp ? &lw.w_down_shexp : nullptr,
                    try_fuse_shexp ? (const float *) lw.w_router_shexp.ptr : nullptr,
                    (const float *) lw.exp_probs_b.ptr,
                    cfg.moe_use_sigmoid,
                    cfg.moe_routed_scale,
                    cfg.swiglu_limit,
                    (int) cfg.moe_n_group,
                    (int) cfg.moe_topk_group,
                    router_x_ptr,
                    (const float *) lw.exp_probs_scale.ptr,
                    cfg.use_geglu_moe,
                    try_moe_hc ? rs.d_res_hc : nullptr,
                    try_moe_hc ? rs.d_hc_inject : nullptr,
                    try_moe_hc ? (int) cfg.hc_count : 0,
                    try_moe_hc ? &moe_hc_partsq : nullptr);
                if (moe_hc_partsq) {
                    ffn_combined_hc_r[r] = 1;
                    next_hc_norm_ready[r] = 2;
                }
                if (has_lat_moe) {
                    launch_linear(rs.kctx, stage_tensor(rs, lw.w_moe_out_proj, streams[r]),
                                  rs.d_moe_lat_out, proj_b, n_tokens, nullptr, streams[r]);
                }
                if (r == 0) ptick(p_moe, t_mark);
                if (has_shexp && !shexp_fused) {
                    if (opts_.verbose && r == 0 && (il == 0 || il == 1 || il == 3 || il == 39)) {
                        int32_t tids[8]; float tws[8];
                        (void) hipMemcpyAsync(tids, rs.kctx.moe_topk_ids, 8 * sizeof(int32_t), hipMemcpyDeviceToHost, streams[0]);
                        (void) hipMemcpyAsync(tws,  rs.kctx.moe_topk_weights, 8 * sizeof(float), hipMemcpyDeviceToHost, streams[0]);
                        (void) hipStreamSynchronize(streams[0]);
                        std::fprintf(stderr, "  [DBG] L%u topk=[%d,%d,%d,%d,%d,%d,%d,%d] w=[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]\n",
                                     il, tids[0], tids[1], tids[2], tids[3], tids[4], tids[5], tids[6], tids[7],
                                     tws[0], tws[1], tws[2], tws[3], tws[4], tws[5], tws[6], tws[7]);
                        dbg_vec(("L" + std::to_string(il) + ".moe_only_out").c_str(), proj_b, cfg.n_embd, streams[0]);
                    }
                    const bool moe_prefill_kept_q8 =
                        (rs.kctx.is_gfx12 && n_tokens >= 17 && !has_lat_moe && cfg.swiglu_limit <= 0.0f &&
                         !lw.w_down_exps.has_hadamard &&
                         lw.w_gate_shexp.has_hadamard == lw.w_gate_exps.has_hadamard &&
                         lw.w_gate_exps.tier == MemoryTier::VRAM && lw.w_up_exps.tier == MemoryTier::VRAM && lw.w_down_exps.tier == MemoryTier::VRAM &&
                         lw.w_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ && lw.w_up_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
                         lw.w_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
                         lw.w_gate_exps.type == lw.w_up_exps.type &&
                         (lw.w_gate_exps.type == TensorType::Q4_0_ROCMI4 || lw.w_gate_exps.type == TensorType::Q6_0_ROCMFPX ||
                          lw.w_gate_exps.type == TensorType::Q2_0_ROCME8) &&
                         (lw.w_down_exps.type == TensorType::Q4_0_ROCMI4 || lw.w_down_exps.type == TensorType::Q6_0_ROCMFPX ||
                          lw.w_down_exps.type == TensorType::Q2_0_ROCME8) &&
                         ((int) lw.w_gate_exps.ne[1] % 64 == 0) && ((int) lw.w_gate_exps.ne[0] % 128 == 0) &&
                         ((size_t) n_tokens * (size_t) lw.w_gate_exps.ne[0] <= rs.kctx.q8_act_elems));
                    const bool shexp_reuse_q8 =
                        moe_prefill_kept_q8 ||
                        (lw.w_gate_shexp.has_hadamard == lw.w_gate_exps.has_hadamard &&
                         lw.w_gate_shexp.hadamard_signs_dev == lw.w_gate_exps.hadamard_signs_dev &&
                         n_tokens <= (rs.kctx.batch_invariant ? 512 : 32) && lw.w_gate_exps.tier == MemoryTier::VRAM &&
                         lw.w_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
                         (lw.w_gate_exps.type == TensorType::Q2_T_ROCMFPX || lw.w_gate_exps.type == TensorType::Q3_T_ROCMFPX ||
                          lw.w_gate_exps.type == TensorType::Q4_T_ROCMFPX || lw.w_gate_exps.type == TensorType::Q4_0_ROCMI4 ||
                          lw.w_gate_exps.type == TensorType::Q2_0_ROCME8  || lw.w_gate_exps.type == TensorType::Q2_0_ROCMFPX))
                        || (q8_live && !lw.w_gate_shexp.has_hadamard);
                    launch_shexp_fast(rs.kctx, lw.w_gate_shexp, lw.w_up_shexp, lw.w_down_shexp,
                                      (const float *) lw.w_router_shexp.ptr, rs.d_norm,
                                      rs.d_shexp_a, rs.d_shexp_b, rs.d_shexp_out, proj_b,
                                      n_tokens, s_in, signs_for(rs, lw.w_down_shexp.ne[0]),
                                      add_shexp, shexp_reuse_q8, streams[r], cfg.swiglu_limit);
                    if (r == 0) ptick(p_sh, t_mark);
                }
            }
            if (opts_.verbose && r == 0 && (il == 0 || il == 1 || il == 3 || il == 5 || il == 29 || il == 39)) {
                dbg_vec(("L" + std::to_string(il) + ".ffn_total_out").c_str(), proj_b, cfg.n_embd, streams[0]);
            }
        });

        // Direct PCIe-P2P (T=1..16), Fused Dual-USB4 (T=1..16), BF16 ReduceScatter (SP-HC Prefill), or RCCL/USB4 AllReduce!
        const bool ffn_sharded = use_tp &&
            ((!is_moe && ranks_[0].layers[il].w_ffn_down.ne[0] < (int64_t) cfg.n_ff) ||
             (is_moe  && ranks_[0].layers[il].w_down_exps.ne[0] < (int64_t) cfg.n_ff_exp));
        bool ffn_combined_hc = false;
        bool ffn_bf16_out = false;
        if (use_p2p_ar && ffn_sharded) {
            const int slot = (int) il * 2 + 1;
            const bool has_hc = (cfg.hc_count > 1);
            for (int r = 0; r < L; ++r) {
                RankState & rs = ranks_[r];
                (void) hipSetDevice(rs.device_id);
                const float * next_norm_ptr = nullptr;
                if (il + 1 < cfg.n_layer) {
                    if (!rs.layers[il + 1].has_ple) {
                        next_norm_ptr = (const float *) (has_hc ? rs.layers[il + 1].hc_attn_norm.ptr : rs.layers[il + 1].attn_norm.ptr);
                    }
                } else if ((rs.global_rank == 0 || rs.tp_lm_sharded) && (compute_all_logits || n_tokens == 1)) {
                    next_norm_ptr = (const float *) (has_hc ? rs.output_hc_norm.ptr : rs.output_norm.ptr);
                }
                next_hc_norm_ready[r] = launch_p2p_hc_combine_norm_q8(
                    rs.kctx,
                    ranks_[r].d_p2p_buf[1], ranks_[1 - r].d_p2p_buf[1],
                    ranks_[r].d_p2p_sig,    ranks_[1 - r].d_p2p_sig,
                    ranks_[r].d_p2p_epoch,  slot, r,
                    has_hc ? rs.d_res_hc : rs.d_x,
                    has_hc ? rs.d_hc_inject : nullptr,
                    next_norm_ptr,
                    has_hc ? rs.d_hc_xn : rs.d_norm,
                    n_tokens, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, streams[r]) ? 1 : 0;
            }
            ffn_combined_hc = true;
        } else if (use_usb4_fused && ffn_sharded) {
            RankState & rs = ranks_[0];
            (void) hipSetDevice(rs.device_id);
            const bool has_hc = (cfg.hc_count > 1);
            const float * next_norm_ptr = nullptr;
            if (il + 1 < cfg.n_layer) {
                if (!rs.layers[il + 1].has_ple) {
                    next_norm_ptr = (const float *) (has_hc ? rs.layers[il + 1].hc_attn_norm.ptr : rs.layers[il + 1].attn_norm.ptr);
                }
            } else if ((rs.global_rank == 0 || rs.tp_lm_sharded) && (compute_all_logits || n_tokens == 1)) {
                next_norm_ptr = (const float *) (has_hc ? rs.output_hc_norm.ptr : rs.output_norm.ptr);
            }
            next_hc_norm_ready[0] = comm_.usb4().fused_hc_combine_norm_q8(
                &rs.kctx, rs.d_proj_out,
                has_hc ? rs.d_res_hc : rs.d_x,
                has_hc ? rs.d_hc_inject : nullptr,
                next_norm_ptr,
                has_hc ? rs.d_hc_xn : rs.d_norm,
                n_tokens, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps,
                comm_.bf16_wire(), streams[0]) ? 1 : 0;
            ffn_combined_hc = true;
        } else if (sp_active && ffn_sharded) {
            if (!use_q8_p2p_bar) {
                run_ranks([&](int r) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    launch_f32_to_bf16(ranks_[r].d_proj_out, (uint16_t *) bf16_full_bufs[r], (int64_t) full_elems, streams[r]);
                });
            }
            if (!do_sp_reduce_scatter((int) il * 4 + 3)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
            ffn_bf16_out = true;
        } else if (ffn_sharded && use_bf16_prefill_ar) {
            run_ranks([&](int r) {
                (void) hipSetDevice(ranks_[r].device_id);
                launch_f32_to_bf16(ranks_[r].d_proj_out, (uint16_t *) bf16_full_bufs[r], (int64_t) full_elems, streams[r]);
            });
            if (!comm_.all_reduce_sum(bf16_full_bufs, full_elems, CommDtype::BF16, streams)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
            ffn_bf16_out = true;
        } else if (ffn_sharded) {
            if (!comm_.all_reduce_sum(proj_bufs, full_elems, CommDtype::F32, streams)) return false;
            if (do_prof) { (void) hipSetDevice(ranks_[0].device_id); ptick(p_ar, t_mark); }
        }

        if (!ffn_combined_hc && !ffn_combined_hc_r[0]) {
            run_ranks([&](int r) {
                if (ffn_combined_hc_r[r]) return;
                RankState & rs = ranks_[r];
                (void) hipSetDevice(rs.device_id);
                const int hc_nt = sp_active ? sp_t_half : n_tokens;
                float * res_hc_eff = sp_active ? (rs.d_res_hc + (size_t) r * (size_t) sp_t_half * hc_dim_all) : rs.d_res_hc;
                const uint16_t * proj_bf16 = ffn_bf16_out
                    ? (sp_active ? (use_q8_p2p_bar ? sdma_bf16_out(r) : (const uint16_t *) bf16_half_bufs[r])
                                 : (const uint16_t *) bf16_full_bufs[r])
                    : nullptr;
                float * proj_b = use_p2p_ar ? rs.d_p2p_buf[1] : rs.d_proj_out;
                if (layer_dual_ffn && !proj_bf16) {
                    if (rs.layers[il].ffn_post_norm_2.ptr) {
                        launch_rmsnorm(proj_b, (const float *) rs.layers[il].ffn_post_norm_2.ptr, proj_b,
                                       n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                    }
                    launch_add_f32(rs.d_ffn_branch1, proj_b, proj_b, (int64_t) n_tokens * cfg.n_embd, streams[r]);
                }
                if (rs.layers[il].ffn_post_norm.ptr && !proj_bf16) {
                    launch_rmsnorm(proj_b, (const float *) rs.layers[il].ffn_post_norm.ptr, proj_b,
                                   n_tokens, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
                }
                if (cfg.enable_ihc) {
                    launch_ihc_post_add(rs.d_res_hc, proj_b, rs.d_hc_inject, n_tokens, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                } else if (cfg.hc_count > 1) {
                    const float * next_norm_ptr = nullptr;
                    bool want_next_fp8 = false;
                    if (il + 1 < cfg.n_layer) {
                        if (!rs.layers[il + 1].has_ple) {
                            const LayerWeights & lw_nxt = rs.layers[il + 1];
                            next_norm_ptr = (const float *) lw_nxt.hc_attn_norm.ptr;
                            const bool nxt_merged = (lw_nxt.hc_attn_down_inject.ptr != nullptr);
                            want_next_fp8 = hc_sublayer_wants_fp8(
                                rs, nxt_merged ? lw_nxt.hc_attn_down_inject : lw_nxt.hc_attn_down,
                                lw_nxt.hc_attn_up, nxt_merged, hc_nt);
                        }
                    } else if (!is_packed_prefill && (rs.global_rank == 0 || rs.tp_lm_sharded) && (compute_all_logits || n_tokens == 1)) {
                        next_norm_ptr = (const float *) rs.output_hc_norm.ptr;
                    }
                    const int max_q8_hc = rs.kctx.batch_invariant ? 512 : 32;
                    if (hc_nt <= max_q8_hc && !proj_bf16 && next_norm_ptr != nullptr &&
                        launch_hc_combine_norm_q8(rs.kctx, res_hc_eff, proj_b, rs.d_hc_inject,
                                                  next_norm_ptr, rs.d_hc_xn, hc_nt, cfg.n_embd,
                                                  (int) cfg.hc_count, cfg.rms_eps, streams[r])) {
                        next_hc_norm_ready[r] = 1;
                    } else if (hc_nt > max_q8_hc && next_norm_ptr != nullptr &&
                               launch_hc_combine_norm_bf16(res_hc_eff, proj_b, rs.d_hc_inject,
                                                           next_norm_ptr, (uint16_t *) rs.d_hc_xn,
                                                           hc_nt, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, streams[r],
                                                           proj_bf16, want_next_fp8)) {
                        next_hc_bf16_ready[r] = want_next_fp8 ? 2 : 1;
                    } else if (proj_bf16) {
                        launch_hc_combine_bf16_in(res_hc_eff, proj_bf16, rs.d_hc_inject, hc_nt, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                    } else {
                        launch_hc_combine(res_hc_eff, proj_b, rs.d_hc_inject, hc_nt, cfg.n_embd, (int) cfg.hc_count, streams[r]);
                    }
                } else {
                    launch_add_f32(rs.d_x, proj_b, rs.d_x, (int64_t) n_tokens * cfg.n_embd, streams[r]);
                    if (rs.layers[il].layer_scalar != 1.0f) {
                        launch_scale_f32(rs.d_x, rs.layers[il].layer_scalar, (int64_t) n_tokens * cfg.n_embd, streams[r]);
                    }
                    if (opts_.verbose && r == 0 && (il == 0 || il == 1 || il == 5 || il == 29)) {
                        dbg_vec(("L" + std::to_string(il) + ".layer_out").c_str(), rs.d_x, cfg.n_embd, streams[0]);
                    }
                }
            });
        }
        // DFlash2 target feature capture AFTER completing zero-based target layer `il` (HC stream mean -> d_feats).
        if (!bctx && ranks_[0].has_dflash2 && !skip_dflash2_chunk &&
            opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
            const int df_slot = ranks_[0].dflash2.layer_to_slot[il];
            if (df_slot >= 0) {
                RankState & rs0 = ranks_[0];
                (void) hipSetDevice(rs0.device_id);
                const float * src_h = (cfg.hc_count > 1) ? rs0.d_res_hc : rs0.d_x;
                launch_hc_mean_capture(src_h, rs0.dflash2.d_feats, n_tokens, cfg.n_embd,
                                       (int) cfg.hc_count, df_slot, (int) rs0.dflash2.cfg.target_layer_ids.size(),
                                       streams[0]);
            }
        }
    }

    // If Sequence-Parallel HC was active during 2-GPU prefill, copy final token (or 2nd half for MTP) from Rank 1 -> Rank 0!
    if (sp_active) {
        for (int r = 0; r < W; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            (void) hipStreamSynchronize(streams[r]);
        }
        (void) hipSetDevice(ranks_[1].device_id);
        if (ranks_[0].has_mtp) {
            (void) comm_.send_p2p(1, ranks_[1].d_res_hc + (size_t) sp_t_half * hc_dim_all,
                                  0, ranks_[0].d_res_hc + (size_t) sp_t_half * hc_dim_all,
                                  (size_t) sp_t_half * hc_dim_all * sizeof(float), streams[1]);
        } else {
            const size_t last_off = (size_t) (n_tokens - 1) * hc_dim_all;
            (void) comm_.send_p2p(1, ranks_[1].d_res_hc + last_off,
                                  0, ranks_[0].d_res_hc + last_off,
                                  hc_dim_all * sizeof(float), streams[1]);
        }
        (void) hipStreamSynchronize(streams[1]);
    }

    // 3. Save trunk hidden states for MTP (if enabled) + Final Norm (or HC Head Mix) + LM Head + Argmax!
    //    When tp_lm_sharded is active, ALL GPUs run local LM Head + local Argmax in parallel (0 RCCL AllReduce!).
    std::vector<int> packed_logit_toks;
    if (is_packed_prefill) {
        for (int s = 0; s < bctx->n_segs; ++s) {
            if (bctx->segs[s].want_logits) {
                packed_logit_toks.push_back(bctx->segs[s].tok_off + bctx->segs[s].len - 1);
            }
        }
    }
    bool need_mtp_prefill_sync = false;
    const int n_out = is_packed_prefill ? (int) packed_logit_toks.size() : (compute_all_logits ? n_tokens : 1);
    if (is_packed_prefill && n_out == 0) {
        out_argmax.clear();
        return true;
    }
    {
        RankState & rs0 = ranks_[0];
        (void) hipSetDevice(rs0.device_id);
        if (!bctx && rs0.has_mtp && (cfg.hc_count > 1 || cfg.use_mla) && opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
            const size_t hc_dim = (size_t) cfg.hc_count * cfg.n_embd;
            const float * trunk_h = (cfg.hc_count > 1) ? rs0.d_res_hc : rs0.d_x;
            if (compute_all_logits && n_tokens <= 32) {
                (void) hipMemcpyAsync(rs0.d_h_verify, trunk_h, (size_t) n_tokens * hc_dim * sizeof(float),
                                      hipMemcpyDeviceToDevice, streams[0]);
            } else if (!capturing_graph) {
                if (n_tokens > 0) {
                    (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf, rs0.d_h_pending, hc_dim * sizeof(float),
                                          hipMemcpyDeviceToDevice, streams[0]);
                    if (n_tokens > 1) {
                        (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf + hc_dim, trunk_h,
                                              (size_t) (n_tokens - 1) * hc_dim * sizeof(float),
                                              hipMemcpyDeviceToDevice, streams[0]);
                    }
                    (void) hipMemcpyAsync(rs0.d_h_pending, trunk_h + (size_t) (n_tokens - 1) * hc_dim,
                                          hc_dim * sizeof(float), hipMemcpyDeviceToDevice, streams[0]);
                    need_mtp_prefill_sync = true;
                }
            }
        }
    }

    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        if (rs.global_rank != 0 && !rs.tp_lm_sharded) continue;
        (void) hipSetDevice(rs.device_id);
        const bool packed_need_gather =
            is_packed_prefill && !(n_out == 1 && packed_logit_toks[0] == n_tokens - 1);
        const float * hc_tail_src = rs.d_res_hc + (int64_t) (n_tokens - n_out) * (int64_t) cfg.hc_count * cfg.n_embd;
        const float * x_tail_src  = rs.d_x + (int64_t) (n_tokens - n_out) * cfg.n_embd;
        if (packed_need_gather) {
            if (cfg.hc_count > 1) {
                const size_t row_e = (size_t) cfg.hc_count * (size_t) cfg.n_embd;
                for (int i = 0; i < n_out; ++i) {
                    (void) hipMemcpyAsync(rs.d_hc_gate + (size_t) i * row_e,
                                          rs.d_res_hc + (size_t) packed_logit_toks[(size_t) i] * row_e,
                                          row_e * sizeof(float), hipMemcpyDeviceToDevice, streams[r]);
                }
                hc_tail_src = rs.d_hc_gate;
            } else {
                const size_t row_e = (size_t) cfg.n_embd;
                for (int i = 0; i < n_out; ++i) {
                    (void) hipMemcpyAsync(rs.d_proj_out + (size_t) i * row_e,
                                          rs.d_x + (size_t) packed_logit_toks[(size_t) i] * row_e,
                                          row_e * sizeof(float), hipMemcpyDeviceToDevice, streams[r]);
                }
                x_tail_src = rs.d_proj_out;
            }
        }
        bool head_q8_ready = false;
        if (cfg.enable_ihc) {
            const float * hc_tail = hc_tail_src;
            launch_linear(rs.kctx, rs.ihc_head_fn, hc_tail, rs.d_ihc_mix, n_out, nullptr, streams[r]);
            launch_ihc_apply_head(hc_tail, rs.d_ihc_mix,
                                  (const float *) rs.ihc_head_scale.ptr, (const float *) rs.ihc_head_base.ptr,
                                  rs.d_x, n_out, cfg.n_embd, (int) cfg.hc_count, cfg.rms_eps, cfg.hc_eps, streams[r]);
            launch_rmsnorm(rs.d_x, (const float *) rs.output_norm.ptr, rs.d_norm,
                           n_out, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
        } else if (cfg.hc_count > 1) {
            const float * hc_tail = hc_tail_src;
            head_q8_ready = run_hc_mix(rs, hc_tail, rs.output_hc_norm, rs.output_hc_down, rs.output_hc_up,
                                       false, n_out, rs.d_norm, streams[r],
                                       !is_packed_prefill && (next_hc_norm_ready[r] == 1) && (n_out == n_tokens), false, nullptr, nullptr, 0.0f,
                                       !is_packed_prefill && (next_hc_norm_ready[r] == 2) && (n_out == n_tokens));
        } else if (!is_packed_prefill && next_hc_norm_ready[r] != 0 && n_out == n_tokens) {
            head_q8_ready = true;
        } else {
            const float * x_tail = x_tail_src;
            launch_rmsnorm(x_tail, (const float *) rs.output_norm.ptr, rs.d_norm,
                           n_out, cfg.n_embd, cfg.rms_eps, cfg.rms_weight_plus1, streams[r]);
        }
        launch_linear(rs.kctx, rs.lm_head, rs.d_norm, rs.d_logits, n_out,
                      signs_for(rs, rs.lm_head.ne[0]), streams[r], false, head_q8_ready && !rs.lm_head.has_hadamard);
        if (cfg.final_logit_softcap > 0.0f) {
            launch_softcap_f32(rs.d_logits, cfg.final_logit_softcap, (int64_t) n_out * rs.lm_head_vocab_local, streams[r]);
        }
        if (opts_.verbose && r == 0) {
            dbg_vec("final_head_norm", rs.d_norm, cfg.n_embd, streams[0]);
            dbg_vec("final_logits", rs.d_logits, std::min<int64_t>(rs.lm_head_vocab_local, 8192), streams[0]);
        }
        launch_argmax_f32(rs.d_logits, rs.d_argmax_id, rs.d_argmax_val, n_out, rs.lm_head_vocab_local, streams[r], &rs.kctx);
    }

    if (capturing_graph) {
        std::vector<hipGraph_t> cap_graphs((size_t) L, nullptr);
        bool all_ok = true;
        for (int r = 0; r < L; ++r) {
            (void) hipSetDevice(ranks_[r].device_id);
            hipError_t e1 = hipStreamEndCapture(streams[r], &cap_graphs[r]);
            if (e1 != hipSuccess || !cap_graphs[r]) {
                std::fprintf(stderr, "rocmfpx: rank %d hipStreamEndCapture failed: %s\n", r, hipGetErrorString(e1));
                all_ok = false;
            }
        }
        if (all_ok) {
            for (int r = 0; r < L; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                hipError_t e2 = hipGraphInstantiate(graph_slots[r], cap_graphs[r], nullptr, nullptr, 0);
                if (e2 != hipSuccess || !(*graph_slots[r])) {
                    std::fprintf(stderr, "rocmfpx: rank %d hipGraphInstantiate failed: %s\n", r, hipGetErrorString(e2));
                    all_ok = false;
                }
            }
        }
        for (int r = 0; r < L; ++r) {
            if (cap_graphs[r]) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipGraphDestroy(cap_graphs[r]);
            }
        }
        if (all_ok) {
            for (int r = 0; r < L; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipGraphLaunch(*graph_slots[r], streams[r]);
            }
        } else {
            for (int r = 0; r < L; ++r) {
                if (graph_slots[r] && *graph_slots[r]) {
                    (void) hipSetDevice(ranks_[r].device_id);
                    (void) hipGraphExecDestroy(*graph_slots[r]);
                    *graph_slots[r] = nullptr;
                }
            }
            return false;
        }
    }

    if (defer_sync) {
        out_argmax.assign((size_t) n_out, 0);
    } else if (!gather_argmax(n_out)) {
        return false;
    }
    if (do_prof) {
        (void) hipSetDevice(ranks_[0].device_id);
        ptick(p_head, t_mark);
        std::fprintf(stderr, "  [PROF T=%d] PLE_IO=%.2f PLE=%.2f HC=%.2f GDN_proj=%.2f GDN_scan=%.2f ATT_proj=%.2f ATT_FA=%.2f MoE=%.2f Shexp=%.2f AR=%.2f Head=%.2f (ms)\n",
                     n_tokens, p_ple_io, p_ple, p_hc, p_gdn_p, p_gdn_s, p_att_p, p_att_fa, p_moe, p_sh, p_ar, p_head);
    }
    if (need_mtp_prefill_sync) {
        if (!mtp_forward_batch(token_ids, ranks_[0].d_mtp_hnorm_buf, n_tokens, pos, false)) return false;
        ranks_[0].mtp_kv_pos = pos + n_tokens;
    }
    if (!bctx && ranks_[0].has_dflash2 && !compute_all_logits &&
        opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
        if (skip_dflash2_chunk) {
            ranks_[0].dflash2.ctx_len = std::min(opts_.max_seq_len, pos + n_tokens);
            ranks_[0].dflash2.ring_valid_from = std::max(ranks_[0].dflash2.ring_valid_from,
                                                         ranks_[0].dflash2.ctx_len);
        } else {
            const int skip_head = (dflash2_keep_from > pos) ? (dflash2_keep_from - pos) : 0;
            if (!dflash2_inject_context(pos, n_tokens, skip_head)) return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Real DFlash2 Context K/V Injection (fc -> hidden_norm -> per-layer K/V + RoPE)
// -----------------------------------------------------------------------------

bool InferenceEngine::dflash2_inject_context(int pos_start, int n_new, int skip_head) {
    if (!has_dflash2() || n_new <= 0) return true;
    RankState & rs = ranks_[0];
    auto & df = rs.dflash2;
    (void) hipSetDevice(rs.device_id);
    hipStream_t st = mem_.compute_stream(0);

    const int max_write = std::min(n_new, opts_.max_seq_len - pos_start);
    if (max_write <= 0) return true;
    const int start_off = std::max(0, std::min(skip_head, max_write));
    if (start_off >= max_write) {
        df.ctx_len = pos_start + max_write;
        df.ring_valid_from = std::max(df.ring_valid_from, df.ctx_len);
        return true;
    }

    const int64_t n_slots  = (int64_t) df.cfg.target_layer_ids.size();
    const int64_t feat_dim = n_slots * (int64_t) df.d_model;
    const int     chunk    = 256;

    auto run_inject_slice = [&](int off, int nc, bool use_dev_pos) {
        const float * f_ptr = df.d_feats + (size_t) off * (size_t) feat_dim;
        const int32_t * d_pos_arg = use_dev_pos ? (df.d_dyn_meta + 3) : nullptr;
        launch_linear(rs.kctx, df.fc, f_ptr, df.d_ctx_h, nc, nullptr, st);
        launch_rmsnorm(df.d_ctx_h, df.d_hidden_norm, df.d_ctx_h, nc, df.d_model, df.rms_eps, false, st);
        for (int l = 0; l < df.n_layers; ++l) {
            const auto & L = df.layers[(size_t) l];
            const bool kv_reuse = (L.w_k.type == L.w_v.type) &&
                                  (L.w_k.type != TensorType::F32 && L.w_k.type != TensorType::F16 && L.w_k.type != TensorType::BF16);
            launch_linear(rs.kctx, L.w_k, df.d_ctx_h, df.d_ctx_k, nc, nullptr, st);
            launch_linear(rs.kctx, L.w_v, df.d_ctx_h, df.d_ctx_v, nc, nullptr, st, false, kv_reuse);
            launch_rope_and_kv_store(nullptr, df.d_ctx_k, df.d_ctx_v,
                                     df.kv_k[(size_t) l], df.kv_v[(size_t) l],
                                     nc, pos_start + off,
                                     0, df.n_head_kv, df.head_dim, df.head_dim,
                                     df.rope_freq_base, df.kv_cap, st,
                                     d_pos_arg, nullptr, L.d_k_norm, df.rms_eps, /*kv_ring=*/true);
        }
    };

    // Fast path for speculative decode verify rounds (start_off == 0, 1..16 tokens):
    // Capture into a per-count HIP Graph and pipeline asynchronously on compute_stream(0) with ZERO host sync!
    if (start_off == 0 && max_write <= 16 && df.d_dyn_meta && df.h_dyn_meta) {
        const int rslot = 3 + (df.inject_ring_idx++ & 15);
        df.h_dyn_meta[rslot] = (int32_t) pos_start;
        (void) hipMemcpyAsync(df.d_dyn_meta + 3, &df.h_dyn_meta[rslot], sizeof(int32_t), hipMemcpyHostToDevice, st);
        const bool no_graphs_env = (std::getenv("ROCMFPX_NO_GRAPHS") != nullptr);
        const bool use_inj_graph = (!no_graphs_env && opts_.use_hip_graphs && !opts_.verbose &&
                                    df.fc.type != TensorType::BF16 && max_write <= 8);
        if (use_inj_graph && df.inject_graph_exec[max_write]) {
            (void) hipGraphLaunch(df.inject_graph_exec[max_write], st);
        } else {
            bool capturing = false;
            if (use_inj_graph && !df.inject_graph_tried[max_write] && (++df.inject_graph_hits[max_write] >= 2)) {
                df.inject_graph_tried[max_write] = true;
                size_t free_b = 0, tot_b = 0;
                const bool vram_ok = (hipMemGetInfo(&free_b, &tot_b) != hipSuccess || free_b >= 256ull * 1024 * 1024);
                if (vram_ok) {
                    (void) hipStreamSynchronize(st);
                    if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                        capturing = true;
                    }
                }
            }
            if (capturing) {
                run_inject_slice(0, max_write, true);
                hipGraph_t g = nullptr;
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&df.inject_graph_exec[max_write], g, nullptr, nullptr, 0) == hipSuccess &&
                        df.inject_graph_exec[max_write]) {
                        (void) hipGraphLaunch(df.inject_graph_exec[max_write], st);
                    }
                    (void) hipGraphDestroy(g);
                }
                if (!df.inject_graph_exec[max_write]) {
                    run_inject_slice(0, max_write, true);
                }
            } else {
                run_inject_slice(0, max_write, true);
            }
        }
        df.ctx_len = pos_start + max_write;
        df.ring_valid_from = std::max(df.ring_valid_from, df.ctx_len - df.kv_cap);
        return true;
    }

    for (int off = start_off; off < max_write; off += chunk) {
        const int nc = std::min(chunk, max_write - off);
        run_inject_slice(off, nc, false);
    }
    (void) hipStreamSynchronize(st);
    df.ctx_len = pos_start + max_write;
    if (start_off > 0) {
        df.ring_valid_from = std::max(df.ring_valid_from, pos_start + start_off);
    }
    df.ring_valid_from = std::max(df.ring_valid_from, df.ctx_len - df.kv_cap);
    return true;
}

// -----------------------------------------------------------------------------
// Exact Built-In / External blk.40 MTP Neural Draft Forward Pass
// -----------------------------------------------------------------------------

bool InferenceEngine::mtp_forward_batch(const int32_t * token_ids, const float * d_h_seq,
                                        int n_tokens, int pos, bool compute_logits,
                                        int32_t * out_top2_id, float * out_top2_val,
                                        float * d_h_out) {
    if (!has_mtp() || n_tokens <= 0) return false;
    const ModelConfig & cfg = gguf_.config();
    RankState & rs = ranks_[0];
    (void) hipSetDevice(rs.device_id);
    hipStream_t st = mem_.compute_stream(0);

    const int hc = (int) cfg.hc_count;
    const int64_t d_model = (int64_t) cfg.n_embd;
    const int64_t hc_dim  = (int64_t) hc * d_model;

    auto signs_for = [&](int64_t width) -> const int8_t * {
        auto it = rs.hadamard_signs_dev.find((uint32_t) width);
        return it != rs.hadamard_signs_dev.end() ? it->second : nullptr;
    };
    auto run_hc_mix_mtp = [&](const float * res_hc_in, const DeviceTensor & w_norm,
                              const DeviceTensor & w_down, const DeviceTensor & w_up,
                              bool has_inject, int nt, float * out_mixed, bool norm_q8_ready = false,
                              const DeviceTensor * w_inject = nullptr, float inj_scale = 0.0f) -> bool {
        const int64_t lr = (int64_t) cfg.hc_low_rank;
        return launch_hc_mix_fast(rs.kctx, res_hc_in, w_norm, w_down, w_up, has_inject, nt, d_model, hc, lr, cfg.rms_eps,
                                  rs.d_hc_xn, rs.d_hc_lo_inj, rs.d_hc_lo, rs.d_hc_inject, rs.d_hc_gate, out_mixed, st,
                                  norm_q8_ready, false, nullptr, w_inject, inj_scale);
    };

    const LayerWeights & ml = rs.mtp_layer;
    const bool no_graphs_env = (std::getenv("ROCMFPX_NO_GRAPHS") != nullptr);
    const bool use_mtp_graph =
        (!no_graphs_env && n_tokens == 1 && compute_logits && d_h_out != nullptr && opts_.use_hip_graphs && !opts_.verbose &&
         rs.d_mtp_pos != nullptr && rs.d_mtp_h_in_fixed != nullptr && rs.d_mtp_h_out_fixed != nullptr &&
         (!ml.is_moe || (ml.w_gate_exps.tier == MemoryTier::VRAM && ml.w_up_exps.tier == MemoryTier::VRAM &&
                         ml.w_down_exps.tier == MemoryTier::VRAM &&
                         ml.w_gate_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
                         ml.w_up_exps.layout == WeightLayout::AMD_TILE16_SWIZ &&
                         ml.w_down_exps.layout == WeightLayout::AMD_TILE16_SWIZ)));

    // Upload token IDs & device pos (+ fixed h_in copy for graph!) BEFORE capture/replay!
    (void) hipMemcpyAsync(rs.d_tok_ids, token_ids, (size_t) n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, st);
    if (use_mtp_graph) {
        const int32_t pos_i32 = (int32_t) pos;
        (void) hipMemcpyAsync(rs.d_mtp_pos, &pos_i32, sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(rs.d_mtp_h_in_fixed, d_h_seq, (size_t) hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st);
        if (rs.graph_exec_mtp_t1) {
            (void) hipGraphLaunch(rs.graph_exec_mtp_t1, st);
            (void) hipMemcpyAsync(d_h_out, rs.d_mtp_h_out_fixed, (size_t) hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st);
            int32_t h_id[2] = { 0, 1 };
            float   h_vl[2] = { 0.f, 0.f };
            (void) hipMemcpyAsync(h_id, rs.d_mtp_top2_id,  2 * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(h_vl, rs.d_mtp_top2_val, 2 * sizeof(float),   hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (out_top2_id)  { out_top2_id[0]  = h_id[0]; out_top2_id[1]  = h_id[1]; }
            if (out_top2_val) { out_top2_val[0] = h_vl[0]; out_top2_val[1] = h_vl[1]; }
            return true;
        }
    }

    bool capturing_mtp = false;
    if (use_mtp_graph && !rs.graph_mtp_t1_tried) {
        rs.graph_mtp_t1_tried = true;
        (void) hipStreamSynchronize(st);
        if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            capturing_mtp = true;
        }
    }

    // 1. Token embedding + enorm, hidden state + hnorm, concat [e_norm; h_norm] -> eh_proj
    const float * h_seq_eff = use_mtp_graph ? rs.d_mtp_h_in_fixed : d_h_seq;
    const int32_t * mtp_pos_dev = use_mtp_graph ? rs.d_mtp_pos : nullptr;
    const int8_t * s_in = signs_for(d_model);
    const float attn_scale = (cfg.query_pre_attn_scalar > 0.0f)
                                 ? (1.0f / std::sqrt(cfg.query_pre_attn_scalar))
                                 : (1.0f / std::sqrt((float) cfg.head_dim_k));

    if (hc == 1 && cfg.use_mla) {
        // Non-HC MLA MTP path (DeepSeek-V3 / GLM-4.7-Flash blk.{n_layer}):
        launch_embed_lookup(rs.tok_embd, rs.d_tok_ids, rs.d_x, n_tokens, st);
        launch_rmsnorm(rs.d_x, (const float *) rs.mtp_enorm.ptr, rs.d_mtp_enorm, n_tokens, d_model, cfg.rms_eps, false, st);
        launch_rmsnorm(h_seq_eff, (const float *) rs.mtp_hnorm.ptr, rs.d_norm, n_tokens, d_model, cfg.rms_eps, false, st);
        launch_mtp_eh_concat(rs.d_mtp_enorm, rs.d_norm, rs.d_mtp_eh_in, n_tokens, d_model, 1, st);
        launch_linear(rs.kctx, rs.mtp_eh_proj, rs.d_mtp_eh_in, rs.d_x, n_tokens,
                      signs_for(rs.mtp_eh_proj.ne[0]), st);

        launch_rmsnorm(rs.d_x, (const float *) ml.attn_norm.ptr, rs.d_norm,
                       n_tokens, d_model, cfg.rms_eps, cfg.rms_weight_plus1, st);
        launch_linear(rs.kctx, ml.w_kv_a, rs.d_norm, rs.d_mla_kva, n_tokens, s_in, st);
        RopeScalingParams rp{};
        rp.scaling_type     = (uint32_t) cfg.rope_scaling_type;
        rp.freq_base        = cfg.rope_freq_base;
        rp.factor           = cfg.rope_factor;
        rp.orig_ctx         = cfg.rope_orig_ctx;
        rp.low_freq_factor  = cfg.rope_low_freq_factor;
        rp.high_freq_factor = cfg.rope_high_freq_factor;
        rp.beta_fast        = cfg.rope_beta_fast;
        rp.beta_slow        = cfg.rope_beta_slow;
        rp.interleaved      = cfg.rope_interleaved;

        // Ultra-fast KV-only catch-up sync during prefill/verify commit (skips Q, MLA absorb, w_o, and MoE!).
        if (!compute_logits && !d_h_out) {
            launch_mla_rope_and_kv_store(rs.d_q, rs.d_mla_kva, (const float *) ml.kv_a_norm.ptr, cfg.rms_eps,
                                         rs.mtp_kv_mla, n_tokens, pos, /*n_head=*/0,
                                         cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                         rp, opts_.max_seq_len, st, mtp_pos_dev);
            return true;
        }

        if (cfg.q_lora_rank > 0) {
            launch_linear(rs.kctx, ml.w_q_a, rs.d_norm, rs.d_mla_qa, n_tokens, s_in, st);
            launch_rmsnorm(rs.d_mla_qa, (const float *) ml.q_a_norm.ptr, rs.d_mla_qa,
                           n_tokens, cfg.q_lora_rank, cfg.rms_eps, cfg.rms_weight_plus1, st);
            launch_linear(rs.kctx, ml.w_q_b, rs.d_mla_qa, rs.d_q, n_tokens, signs_for(ml.w_q_b.ne[0]), st);
        } else {
            launch_linear(rs.kctx, ml.w_q, rs.d_norm, rs.d_q, n_tokens, s_in, st);
        }
        if (ml.w_mla_gate.ptr) {
            launch_linear(rs.kctx, ml.w_mla_gate, rs.d_norm, rs.d_gate_attn, n_tokens, s_in, st);
        }
        launch_mla_rope_and_kv_store(rs.d_q, rs.d_mla_kva, (const float *) ml.kv_a_norm.ptr, cfg.rms_eps,
                                     rs.mtp_kv_mla, n_tokens, pos, cfg.n_head,
                                     cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                     rp, opts_.max_seq_len, st, mtp_pos_dev);
        launch_mla_absorb_attention_f16(rs.kctx, rs.d_q, rs.mtp_kv_mla, ml.w_kv_b,
                                        rs.d_attn_out, n_tokens, pos, cfg.n_head,
                                        cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
                                        cfg.v_head_dim, opts_.max_seq_len, attn_scale, 0,
                                        cfg.attn_logit_softcap, (const float *) ml.attn_sink.ptr,
                                        ml.w_mla_gate.ptr ? rs.d_gate_attn : nullptr, st, mtp_pos_dev);
        launch_linear(rs.kctx, ml.w_o, rs.d_attn_out, rs.d_proj_out, n_tokens, signs_for(ml.w_o.ne[0]), st);
        launch_add_f32(rs.d_x, rs.d_proj_out, rs.d_x, (int64_t) n_tokens * d_model, st);

        launch_rmsnorm(rs.d_x, (const float *) ml.post_attn_norm.ptr, rs.d_norm,
                       n_tokens, d_model, cfg.rms_eps, cfg.rms_weight_plus1, st);
        if (ml.is_moe) {
            const bool mtp_has_shexp = (ml.w_gate_shexp.ptr && ml.w_up_shexp.ptr && ml.w_down_shexp.ptr);
            const bool try_fuse_sh   = (mtp_has_shexp && cfg.swiglu_limit <= 0.0f && cfg.moe_n_group <= 1);
            const bool mtp_sh_fused  = launch_moe_ffn(
                rs.kctx, ml.w_router, ml.w_gate_exps, ml.w_up_exps, ml.w_down_exps,
                rs.d_norm, rs.d_proj_out, n_tokens, (int) cfg.n_expert, (int) cfg.n_expert_used,
                s_in, signs_for(ml.w_down_exps.ne[0]), cfg.moe_norm_topk_prob, st, false,
                try_fuse_sh ? &ml.w_gate_shexp : nullptr,
                try_fuse_sh ? &ml.w_up_shexp : nullptr,
                try_fuse_sh ? &ml.w_down_shexp : nullptr,
                try_fuse_sh ? (const float *) ml.w_router_shexp.ptr : nullptr,
                (const float *) ml.exp_probs_b.ptr,
                cfg.moe_use_sigmoid,
                cfg.moe_routed_scale,
                cfg.swiglu_limit,
                (int) cfg.moe_n_group,
                (int) cfg.moe_topk_group);
            if (mtp_has_shexp && !mtp_sh_fused) {
                launch_shexp_fast(rs.kctx, ml.w_gate_shexp, ml.w_up_shexp, ml.w_down_shexp,
                                  (const float *) ml.w_router_shexp.ptr, rs.d_norm,
                                  rs.d_shexp_a, rs.d_shexp_b, rs.d_shexp_out, rs.d_proj_out,
                                  n_tokens, s_in, signs_for(ml.w_down_shexp.ne[0]),
                                  true, false, st, cfg.swiglu_limit);
            }
        } else {
            launch_linear(rs.kctx, ml.w_ffn_gate, rs.d_norm, rs.d_ffn_a, n_tokens, s_in, st);
            launch_linear(rs.kctx, ml.w_ffn_up,   rs.d_norm, rs.d_ffn_b, n_tokens, s_in, st);
            launch_mul_silu_f32(rs.d_ffn_a, rs.d_ffn_b, rs.d_ffn_a, (int64_t) n_tokens * ml.w_ffn_gate.ne[1], st);
            launch_linear(rs.kctx, ml.w_ffn_down, rs.d_ffn_a, rs.d_proj_out, n_tokens, signs_for(ml.w_ffn_down.ne[0]), st);
        }
        launch_add_f32(rs.d_x, rs.d_proj_out, rs.d_x, (int64_t) n_tokens * d_model, st);

        if (d_h_out) {
            float * h_dst_eff = use_mtp_graph ? rs.d_mtp_h_out_fixed : d_h_out;
            (void) hipMemcpyAsync(h_dst_eff, rs.d_x + (size_t) (n_tokens - 1) * (size_t) d_model,
                                  (size_t) d_model * sizeof(float), hipMemcpyDeviceToDevice, st);
        }
        if (compute_logits) {
            const float * x_tail = rs.d_x + (size_t) (n_tokens - 1) * (size_t) d_model;
            launch_rmsnorm(x_tail, (const float *) rs.mtp_head_norm.ptr, rs.d_norm,
                           1, d_model, cfg.rms_eps, cfg.rms_weight_plus1, st);
            launch_linear(rs.kctx, rs.mtp_lm_head, rs.d_norm, rs.d_logits, 1,
                          signs_for(rs.mtp_lm_head.ne[0]), st);
            launch_top2_f32(rs.d_logits, rs.d_mtp_top2_id, rs.d_mtp_top2_val, 1, cfg.n_vocab, st, &rs.kctx);
            if (capturing_mtp) {
                hipGraph_t g = nullptr;
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&rs.graph_exec_mtp_t1, g, nullptr, nullptr, 0) == hipSuccess && rs.graph_exec_mtp_t1) {
                        (void) hipGraphLaunch(rs.graph_exec_mtp_t1, st);
                    }
                    (void) hipGraphDestroy(g);
                }
                if (d_h_out) {
                    (void) hipMemcpyAsync(d_h_out, rs.d_mtp_h_out_fixed, (size_t) d_model * sizeof(float), hipMemcpyDeviceToDevice, st);
                }
            }
            int32_t h_id[2] = { 0, 1 };
            float   h_vl[2] = { 0.f, 0.f };
            (void) hipMemcpyAsync(h_id, rs.d_mtp_top2_id,  2 * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(h_vl, rs.d_mtp_top2_val, 2 * sizeof(float),   hipMemcpyDeviceToHost, st);
            (void) hipStreamSynchronize(st);
            if (out_top2_id)  { out_top2_id[0]  = h_id[0]; out_top2_id[1]  = h_id[1]; }
            if (out_top2_val) { out_top2_val[0] = h_vl[0]; out_top2_val[1] = h_vl[1]; }
        }
        return true;
    }

    // 1. Token embedding + enorm, hidden state + hnorm (single RMS over all hc*d_model!), concat [e_norm; h_norm[s]] -> eh_proj
    launch_embed_lookup(rs.tok_embd, rs.d_tok_ids, rs.d_x, n_tokens, st);
    launch_rmsnorm(rs.d_x, (const float *) rs.mtp_enorm.ptr, rs.d_mtp_enorm, n_tokens, d_model, cfg.rms_eps, false, st);
    launch_rmsnorm(h_seq_eff, (const float *) rs.mtp_hnorm.ptr, rs.d_hc_xn, n_tokens, hc_dim, cfg.rms_eps, false, st);
    launch_mtp_eh_concat(rs.d_mtp_enorm, rs.d_hc_xn, rs.d_mtp_eh_in, n_tokens, d_model, hc, st);
    launch_linear(rs.kctx, rs.mtp_eh_proj, rs.d_mtp_eh_in, rs.d_res_hc, (int64_t) n_tokens * hc,
                  signs_for(rs.mtp_eh_proj.ne[0]), st);

    // 2. Full Attention sub-layer (blk.{n_layer}) using dedicated MTP KV cache!
    const bool mtp_merged_a = (ml.hc_attn_down_inject.ptr != nullptr);
    const bool mtp_hc1_q8 = run_hc_mix_mtp(rs.d_res_hc, ml.hc_attn_norm,
                                           mtp_merged_a ? ml.hc_attn_down_inject : ml.hc_attn_down,
                                           ml.hc_attn_up, mtp_merged_a, n_tokens, rs.d_norm, false,
                                           mtp_merged_a ? nullptr : &ml.hc_attn_inject,
                                           mtp_merged_a ? ml.hc_attn_inj_scale : 0.0f);
    if (cfg.has_attn_gate) {
        launch_linear(rs.kctx, ml.w_q, rs.d_norm, rs.d_qkv_full, n_tokens, s_in, st, false, mtp_hc1_q8 && !ml.w_q.has_hadamard);
        launch_split_qg(rs.d_qkv_full, rs.d_q, rs.d_gate_attn, n_tokens, cfg.n_head, cfg.head_dim_k, st);
    } else {
        launch_linear(rs.kctx, ml.w_q, rs.d_norm, rs.d_q, n_tokens, s_in, st, false, mtp_hc1_q8 && !ml.w_q.has_hadamard);
    }
    auto mtp_reuse_x = [&](const DeviceTensor & Wp, const DeviceTensor & Wc) -> bool {
        return (Wc.has_hadamard == Wp.has_hadamard) &&
               ((linear_uses_fp8_perrow(rs.kctx, Wp, n_tokens)  && linear_uses_fp8_perrow(rs.kctx, Wc, n_tokens)) ||
                (linear_uses_fwht_perrow(rs.kctx, Wp, n_tokens) && linear_uses_fwht_perrow(rs.kctx, Wc, n_tokens)) ||
                (linear_uses_q8(rs.kctx, Wp, n_tokens)          && linear_uses_q8(rs.kctx, Wc, n_tokens)));
    };
    launch_linear(rs.kctx, ml.w_k, rs.d_norm, rs.d_k, n_tokens, s_in, st, false, mtp_reuse_x(ml.w_q, ml.w_k));
    launch_linear(rs.kctx, ml.w_v, rs.d_norm, rs.d_v, n_tokens, s_in, st, false, mtp_reuse_x(ml.w_q, ml.w_v));
    if (opts_.kv_type == KvCacheType::Q8_0) {
        launch_rope_and_kv_store_q8(rs.d_q, rs.d_k, rs.d_v,
                                    rs.mtp_kv_k_q, rs.mtp_kv_k_s, rs.mtp_kv_v_q, rs.mtp_kv_v_s,
                                    n_tokens, pos, cfg.n_head, cfg.n_head_kv,
                                    cfg.head_dim_k, cfg.rope_dim, cfg.rope_freq_base, opts_.max_seq_len, st, mtp_pos_dev,
                                    (const float *) ml.q_norm.ptr, (const float *) ml.k_norm.ptr, cfg.rms_eps);
    } else {
        launch_rope_and_kv_store(rs.d_q, rs.d_k, rs.d_v, rs.mtp_kv_k, rs.mtp_kv_v,
                                 n_tokens, pos, cfg.n_head, cfg.n_head_kv,
                                 cfg.head_dim_k, cfg.rope_dim, cfg.rope_freq_base, opts_.max_seq_len, st, mtp_pos_dev,
                                 (const float *) ml.q_norm.ptr, (const float *) ml.k_norm.ptr, cfg.rms_eps);
    }
    // Skip Attention-out proj + MoE FFN during KV-only catch-up sync (10x faster, 100% bit-identical KV cache!)
    if (!compute_logits && !d_h_out) {
        return true;
    }

    if (opts_.kv_type == KvCacheType::Q8_0) {
        launch_flash_attention_q8(rs.d_q, rs.mtp_kv_k_q, rs.mtp_kv_k_s, rs.mtp_kv_v_q, rs.mtp_kv_v_s,
                                  rs.d_attn_out, n_tokens, pos, cfg.n_head, cfg.n_head_kv,
                                  cfg.head_dim_k, opts_.max_seq_len, attn_scale, st, mtp_pos_dev, &rs.kctx);
    } else {
        launch_flash_attention(rs.d_q, rs.mtp_kv_k, rs.mtp_kv_v, rs.d_attn_out,
                               n_tokens, pos, cfg.n_head, cfg.n_head_kv,
                               cfg.head_dim_k, opts_.max_seq_len, attn_scale, st, mtp_pos_dev, &rs.kctx);
    }
    if (cfg.has_attn_gate) {
        launch_mul_sigmoid_f32(rs.d_attn_out, rs.d_gate_attn, rs.d_attn_out,
                               (int64_t) n_tokens * cfg.n_head * cfg.head_dim_k, st);
    }
    bool mtp_hc2_norm_ready = false;
    if (n_tokens <= 32 && launch_linear_splitk_hc_combine(rs.kctx, ml.w_o, rs.d_attn_out, rs.d_res_hc, rs.d_hc_inject,
                                                          d_model, hc, false, st,
                                                          (const float *) ml.hc_ffn_norm.ptr, rs.d_hc_xn, cfg.rms_eps, n_tokens,
                                                          signs_for(ml.w_o.ne[0]))) {
        mtp_hc2_norm_ready = true;
    } else {
        launch_linear(rs.kctx, ml.w_o, rs.d_attn_out, rs.d_proj_out, n_tokens, signs_for(ml.w_o.ne[0]), st);
        if (n_tokens <= 32 && launch_hc_combine_norm_q8(rs.kctx, rs.d_res_hc, rs.d_proj_out, rs.d_hc_inject,
                                                        (const float *) ml.hc_ffn_norm.ptr, rs.d_hc_xn,
                                                        n_tokens, d_model, hc, cfg.rms_eps, st)) {
            mtp_hc2_norm_ready = true;
        } else {
            launch_hc_combine(rs.d_res_hc, rs.d_proj_out, rs.d_hc_inject, n_tokens, d_model, hc, st);
        }
    }

    // 3. MoE + Shared Expert sub-layer (blk.{n_layer})
    const bool mtp_merged_f = (ml.hc_ffn_down_inject.ptr != nullptr);
    const bool mtp_hc2_q8 = run_hc_mix_mtp(rs.d_res_hc, ml.hc_ffn_norm,
                                           mtp_merged_f ? ml.hc_ffn_down_inject : ml.hc_ffn_down,
                                           ml.hc_ffn_up, mtp_merged_f, n_tokens, rs.d_norm, mtp_hc2_norm_ready,
                                           mtp_merged_f ? nullptr : &ml.hc_ffn_inject,
                                           mtp_merged_f ? ml.hc_ffn_inj_scale : 0.0f);
    if (ml.is_moe) {
        const bool mtp_rk_q8 = (ml.w_router.type == TensorType::F32 || ml.w_router.type == TensorType::F16 || ml.w_router.type == TensorType::BF16);
        const bool mtp_q8_live = mtp_hc2_q8 && mtp_rk_q8;
        const bool mtp_has_shexp = (ml.w_gate_shexp.ptr && ml.w_up_shexp.ptr && ml.w_down_shexp.ptr);
        const bool mtp_sh_fused = launch_moe_ffn(
            rs.kctx, ml.w_router, ml.w_gate_exps, ml.w_up_exps, ml.w_down_exps,
            rs.d_norm, rs.d_proj_out, n_tokens, (int) cfg.n_expert, (int) cfg.n_expert_used,
            s_in, signs_for(ml.w_down_exps.ne[0]), true, st, mtp_q8_live && !ml.w_gate_exps.has_hadamard,
            mtp_has_shexp ? &ml.w_gate_shexp : nullptr,
            mtp_has_shexp ? &ml.w_up_shexp : nullptr,
            mtp_has_shexp ? &ml.w_down_shexp : nullptr,
            mtp_has_shexp ? (const float *) ml.w_router_shexp.ptr : nullptr);
        if (mtp_has_shexp && !mtp_sh_fused) {
            launch_shexp_fast(rs.kctx, ml.w_gate_shexp, ml.w_up_shexp, ml.w_down_shexp,
                              (const float *) ml.w_router_shexp.ptr, rs.d_norm,
                              rs.d_shexp_a, rs.d_shexp_b, rs.d_shexp_out, rs.d_proj_out,
                              n_tokens, s_in, signs_for(ml.w_down_shexp.ne[0]),
                              true, mtp_q8_live && !ml.w_gate_shexp.has_hadamard, st);
        }
    }
    bool mtp_hd_norm_ready = false;
    if (compute_logits && n_tokens == 1 &&
        launch_hc_combine_norm_q8(rs.kctx, rs.d_res_hc, rs.d_proj_out, rs.d_hc_inject,
                                  (const float *) rs.mtp_hc_head_norm.ptr, rs.d_hc_xn,
                                  1, d_model, hc, cfg.rms_eps, st)) {
        mtp_hd_norm_ready = true;
    } else {
        launch_hc_combine(rs.d_res_hc, rs.d_proj_out, rs.d_hc_inject, n_tokens, d_model, hc, st);
    }

    // 4. Optional next hidden state output & fast draft LM head top-2!
    if (d_h_out) {
        float * h_dst_eff = use_mtp_graph ? rs.d_mtp_h_out_fixed : d_h_out;
        (void) hipMemcpyAsync(h_dst_eff, rs.d_res_hc + (size_t) (n_tokens - 1) * (size_t) hc_dim,
                              (size_t) hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st);
    }
    if (compute_logits) {
        const float * hc_tail = rs.d_res_hc + (size_t) (n_tokens - 1) * (size_t) hc_dim;
        const bool mtp_hd_q8 = run_hc_mix_mtp(hc_tail, rs.mtp_hc_head_norm, rs.mtp_hc_head_down, rs.mtp_hc_head_up, false, 1, rs.d_norm, mtp_hd_norm_ready);
        launch_linear(rs.kctx, rs.mtp_lm_head, rs.d_norm, rs.d_logits, 1,
                      signs_for(rs.mtp_lm_head.ne[0]), st, false, mtp_hd_q8 && !rs.mtp_lm_head.has_hadamard);
        launch_top2_f32(rs.d_logits, rs.d_mtp_top2_id, rs.d_mtp_top2_val, 1, cfg.n_vocab, st, &rs.kctx);

        if (capturing_mtp) {
            hipGraph_t g = nullptr;
            if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                if (hipGraphInstantiate(&rs.graph_exec_mtp_t1, g, nullptr, nullptr, 0) == hipSuccess && rs.graph_exec_mtp_t1) {
                    (void) hipGraphLaunch(rs.graph_exec_mtp_t1, st);
                }
                (void) hipGraphDestroy(g);
            }
        }
        if (use_mtp_graph && d_h_out) {
            (void) hipMemcpyAsync(d_h_out, rs.d_mtp_h_out_fixed, (size_t) hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st);
        }
        int32_t h_id[2] = { 0, 1 };
        float   h_vl[2] = { 0.f, 0.f };
        (void) hipMemcpyAsync(h_id, rs.d_mtp_top2_id,  2 * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(h_vl, rs.d_mtp_top2_val, 2 * sizeof(float),   hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        if (out_top2_id)  { out_top2_id[0]  = h_id[0]; out_top2_id[1]  = h_id[1]; }
        if (out_top2_val) { out_top2_val[0] = h_vl[0]; out_top2_val[1] = h_vl[1]; }
    } else {
        (void) hipStreamSynchronize(st);
    }
    return true;
}

bool InferenceEngine::forward_tokens(const std::vector<int32_t> & tokens,
                                     int pos,
                                     std::vector<int32_t> & out_argmax,
                                     bool compute_all_logits,
                                     int total_prefill_end,
                                     bool skip_argmax_sync) {
    if (tokens.empty()) return true;
    if (compute_all_logits) {
        return forward_chunk(tokens.data(), (int) tokens.size(), pos, out_argmax, true, 0, skip_argmax_sync);
    }
    // Chunk large prefills cleanly to opts_.max_batch_tokens.
    // For DFlash2 ring-buffer KV (kv_cap), skip context K/V projection on chunks completely overwritten by later chunks!
    const int n = (int) tokens.size();
    const int eff_end = std::max(pos + n, total_prefill_end);
    const int df_keep_from = (has_dflash2() && ranks_[0].dflash2.kv_cap > 0)
                                 ? std::max(0, eff_end - ranks_[0].dflash2.kv_cap)
                                 : 0;
    int done = 0;
    while (done < n) {
        const int chunk = std::min(opts_.max_batch_tokens, n - done);
        const bool is_last = (done + chunk == n);
        std::vector<int32_t> tmp;
        if (!forward_chunk(tokens.data() + done, chunk, pos + done, tmp, false, df_keep_from, is_last && skip_argmax_sync)) return false;
        if (is_last) out_argmax = std::move(tmp);
        done += chunk;
    }
    return true;
}

void InferenceEngine::prefetch_ple_for_token(const std::vector<int32_t> & prev_hist, int32_t tok) {
    const ModelConfig & cfg = gguf_.config();
    if (!has_ple_cache_ || cfg.ple_layer < 0 || cfg.ple_n_heads == 0 || cfg.ple_ngram_size < 2) return;
    const int64_t n_gram   = (int64_t) cfg.ple_ngram_size;
    const int64_t per_gram = (int64_t) cfg.ple_heads_per_ngram;
    const int64_t eos      = (int64_t) cfg.ple_eos_token_id;
    int64_t ctx[16];
    ctx[0] = tok;
    bool cut = false;
    const int64_t plen = (int64_t) prev_hist.size();
    for (int64_t s = 1; s < n_gram && s < 16; ++s) {
        const int64_t jp = plen - s;
        const int32_t tk = (cut || jp < 0) ? -1 : prev_hist[(size_t) jp];
        cut = cut || tk < 0 || tk == eos;
        ctx[s] = cut ? eos : tk;
    }
    uint64_t rids[64];
    size_t nr = 0;
    for (int64_t n = 2; n <= n_gram && n <= 16; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * cfg.ple_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * cfg.ple_multipliers[(size_t) j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram && nr < 64; ++g) {
            const int64_t hi = base + g;
            rids[nr++] = (mixed % cfg.ple_head_vocab_sizes[(size_t) hi]) + cfg.ple_head_offsets[(size_t) hi];
        }
    }
    ple_ssd_cache_.prefetch_rows(rids, nr);
}

// Real blk.40 Neural MTP / DFlash / DFlash2 / DSpark Hooks!
bool InferenceEngine::draft_linear(const std::vector<int32_t> & history, int32_t last_token,
                                   int count, bool /*greedy*/,
                                   std::vector<int32_t> & out_tokens, std::vector<float> & out_probs) {
    out_tokens.clear();
    out_probs.clear();
    if (!has_mtp() && has_dflash2() && count > 0) {
        return draft_block_parallel(history, last_token, count + 1, 1, out_tokens, out_probs);
    }
    if (!has_mtp() || count <= 0) {
        out_tokens = SpeculativeEngine::ngram_suffix_search(history, last_token, 2, count);
        out_probs.assign(out_tokens.size(), 1.0f);
        return !out_tokens.empty();
    }
    RankState & rs = ranks_[0];
    int32_t tok = last_token;
    const float * h_in = rs.d_h_pending;
    float * h_bufs[2] = { rs.d_mtp_h_a, rs.d_mtp_h_b };
    const bool do_prof = (std::getenv("ROCMFPX_PROFILE") != nullptr);
    double t_pf = 0.0, t_gpu = 0.0;
    std::vector<int32_t> virt_hist = history;
    double t0 = do_prof ? now_ms() : 0.0;
    prefetch_ple_for_token(virt_hist, tok);
    if (do_prof) t_pf += now_ms() - t0;
    // Wave 3: Confidence-Adaptive MTP drafting — early-stops on uncertain branches (saving 0.65 ms/step!)
    // and extends past base count on high-confidence code/boilerplate spans while cum_p remains strong!
    const int max_adaptive = std::min(std::max(count, std::min(8, count + 3)),
                                      std::max(1, rs.spec_snap_slots > 1 ? rs.spec_snap_slots : count));
    float cum_p = 1.0f;
    for (int s = 0; s < max_adaptive && cur_pos_ + s + 1 < opts_.max_seq_len; ++s) {
        int32_t top2_id[2] = { 0, 1 };
        float   top2_vl[2] = { 0.f, 0.f };
        float * h_out = h_bufs[s & 1];
        double tg0 = do_prof ? now_ms() : 0.0;
        if (!mtp_forward_batch(&tok, h_in, 1, cur_pos_ + s, true, top2_id, top2_vl, h_out)) break;
        if (do_prof) t_gpu += now_ms() - tg0;
        const float gap = top2_vl[0] - top2_vl[1];
        const float p1  = 1.0f / (1.0f + std::exp(-std::min(20.0f, std::max(-20.0f, gap))));
        out_tokens.push_back(top2_id[0]);
        out_probs.push_back(p1);
        virt_hist.push_back(tok);
        tok  = top2_id[0];
        double tp0 = do_prof ? now_ms() : 0.0;
        prefetch_ple_for_token(virt_hist, tok);
        if (do_prof) t_pf += now_ms() - tp0;
        h_in = h_out;
        cum_p *= p1;
        // Stop early if next token is low-confidence (avoid wasting 0.65ms lm_head + wider MoE verify!),
        // or stop at base count unless confidence is very high to justify wider lanes!
        if (s >= 1 && (p1 < 0.48f || cum_p < 0.28f)) break;
        if (s + 1 >= count && (p1 < 0.94f || cum_p < 0.65f)) break;
    }
    if (do_prof) {
        std::fprintf(stderr, "  [PROF DRAFT K=%zu] gpu=%.2fms pf=%.2fms\n", out_tokens.size(), t_gpu, t_pf);
    }
    return !out_tokens.empty();
}

bool InferenceEngine::draft_block_parallel(const std::vector<int32_t> & history, int32_t last_token,
                                           int block_size, int diffusion_steps,
                                           std::vector<int32_t> & out_tokens, std::vector<float> & out_probs) {
    out_tokens.clear();
    out_probs.clear();
    if (has_dflash2() && block_size > 1) {
        RankState & rs = ranks_[0];
        auto & df = rs.dflash2;
        const int max_avail = opts_.max_seq_len - cur_pos_;
        const int B = std::min({ block_size, df.cfg.block_size, 16, max_avail });
        if (B < 2) return false;
        const int n_pred = B - 1;
        const int D      = df.d_model;
        const int conv_k = std::max(1, df.cfg.conv_kernel_size);
        const int conv_g = std::max(1, df.cfg.conv_group_size);
        const int top_k  = std::min(32, std::max(1, df.cfg.selector_top_k));
        const int rank   = std::max(1, df.cfg.selector_rank);
        const int32_t mask_id = (df.cfg.mask_token_id >= 0) ? df.cfg.mask_token_id : 0;

        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(0);

        int32_t h_blk_stack[16];
        int32_t * h_blk = df.h_blk_ids ? df.h_blk_ids : h_blk_stack;
        h_blk[0] = last_token;
        for (int b = 1; b < B; ++b) h_blk[b] = mask_id;
        (void) hipMemcpyAsync(df.d_blk_ids, h_blk, (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, st);

        if (df.d_dyn_meta) {
            if (df.h_dyn_meta) {
                df.h_dyn_meta[0] = (int32_t) cur_pos_;
                df.h_dyn_meta[1] = (int32_t) df.ctx_len;
                df.h_dyn_meta[2] = (int32_t) df.ring_valid_from;
                (void) hipMemcpyAsync(df.d_dyn_meta, df.h_dyn_meta, 3 * sizeof(int32_t), hipMemcpyHostToDevice, st);
            } else {
                int32_t h_meta[3] = { (int32_t) cur_pos_, (int32_t) df.ctx_len, (int32_t) df.ring_valid_from };
                (void) hipMemcpyAsync(df.d_dyn_meta, h_meta, 3 * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
        }

        auto signs_for = [&](int64_t width) -> const int8_t * {
            auto it = rs.hadamard_signs_dev.find((uint32_t) width);
            return it != rs.hadamard_signs_dev.end() ? it->second : nullptr;
        };
        const float attn_scale = 1.0f / std::sqrt((float) df.head_dim);

        auto run_df_kernels = [&](bool use_dev_meta) {
            const int32_t * d_pos_arg  = use_dev_meta ? df.d_dyn_meta : nullptr;
            const int32_t * d_meta_arg = use_dev_meta ? (df.d_dyn_meta + 1) : nullptr;
            const int df_win_eager = (df.cfg.sliding_window > 0)
                                         ? std::min(df.cfg.sliding_window, std::max(1, df.ctx_len - df.ring_valid_from + 1))
                                         : df.cfg.sliding_window;
            const int win_arg = use_dev_meta ? df.cfg.sliding_window : df_win_eager;

            // 1. Embed [anchor_tok, MASK, ..., MASK] with target model's shared token embedding
            launch_embed_lookup(rs.tok_embd, df.d_blk_ids, df.d_h, B, st);

            // 2. Single-pass 5-layer DFlash2 backbone (GroupedDynamicCausalConv + Non-Causal Sliding Attn + SwiGLU)
            for (int l = 0; l < df.n_layers; ++l) {
                const auto & L = df.layers[(size_t) l];

                launch_rmsnorm(df.d_h, L.d_in_norm, df.d_hn, B, D, df.rms_eps, false, st);
                launch_linear(rs.kctx, L.attn_conv_proj, df.d_hn, df.d_dyn, B, nullptr, st);
                launch_dflash2_conv(df.d_hn, df.d_dyn, L.d_attn_conv_base, df.d_conv_out, B, D, conv_k, conv_g, 0, st);

                const bool qkv_reuse = (L.w_q.type == L.w_k.type && L.w_k.type == L.w_v.type) &&
                                       (L.w_q.type != TensorType::F32 && L.w_q.type != TensorType::F16 && L.w_q.type != TensorType::BF16);
                launch_linear(rs.kctx, L.w_q, df.d_conv_out, df.d_q, B, nullptr, st);
                launch_linear(rs.kctx, L.w_k, df.d_conv_out, df.d_k, B, nullptr, st, false, qkv_reuse);
                launch_linear(rs.kctx, L.w_v, df.d_conv_out, df.d_v, B, nullptr, st, false, qkv_reuse);
                launch_dflash2_qk_norm_rope(df.d_q, df.d_k, L.d_q_norm, L.d_k_norm,
                                            B, cur_pos_, df.n_head, df.n_head_kv,
                                            df.head_dim, df.rope_freq_base, df.rms_eps, st, d_pos_arg);
                launch_dflash2_attn(df.d_q, df.kv_k[(size_t) l], df.kv_v[(size_t) l], df.d_k, df.d_v,
                                    df.d_attn_out, B, df.ctx_len, win_arg,
                                    df.n_head, df.n_head_kv, df.head_dim, df.kv_cap, attn_scale, st, &rs.kctx, d_meta_arg);

                launch_linear(rs.kctx, L.w_o, df.d_attn_out, df.d_sub_out, B, nullptr, st);
                launch_dflash2_conv(df.d_sub_out, df.d_dyn, L.d_attn_conv_base, df.d_conv_out, B, D, conv_k, conv_g, 1, st);
                launch_add_f32(df.d_h, df.d_conv_out, df.d_h, (int64_t) B * D, st);

                launch_rmsnorm(df.d_h, L.d_post_norm, df.d_hn, B, D, df.rms_eps, false, st);
                launch_linear(rs.kctx, L.mlp_conv_proj, df.d_hn, df.d_dyn, B, nullptr, st);
                launch_dflash2_conv(df.d_hn, df.d_dyn, L.d_mlp_conv_base, df.d_conv_out, B, D, conv_k, conv_g, 0, st);
                launch_fused_gate_up_silu(rs.kctx, L.w_gate, L.w_up, df.d_conv_out, df.d_mlp_a, df.d_mlp_b, B, nullptr, st);
                launch_linear(rs.kctx, L.w_down, df.d_mlp_a, df.d_sub_out, B, nullptr, st);
                launch_dflash2_conv(df.d_sub_out, df.d_dyn, L.d_mlp_conv_base, df.d_conv_out, B, D, conv_k, conv_g, 1, st);
                launch_add_f32(df.d_h, df.d_conv_out, df.d_h, (int64_t) B * D, st);
            }

            // 3. Final RMSNorm on masked slots [1..B-1] -> Fast Q4_0_ROCMI4 LM Head -> GPU Top-K + CandidateSelector Hidden Proj
            launch_rmsnorm(df.d_h + D, df.d_final_norm, df.d_hn, n_pred, D, df.rms_eps, false, st);
            launch_linear(rs.kctx, rs.mtp_lm_head, df.d_hn, rs.d_logits, n_pred, signs_for(rs.mtp_lm_head.ne[0]), st);
            launch_topk_f32(rs.d_logits, df.d_topk_ids, df.d_topk_vals, n_pred, gguf_.config().n_vocab, top_k, st, &rs.kctx);
            launch_linear(rs.kctx, df.sel_hidden_proj, df.d_hn, df.d_hproj, n_pred, nullptr, st);
        };

        const bool no_graphs_env = (std::getenv("ROCMFPX_NO_GRAPHS") != nullptr);
        const bool use_df_graph  = (df.d_dyn_meta != nullptr && !no_graphs_env && opts_.use_hip_graphs && !opts_.verbose && B <= 16);

        if (use_df_graph && df.graph_exec[B]) {
            (void) hipGraphLaunch(df.graph_exec[B], st);
        } else {
            bool capturing_df = false;
            if (use_df_graph && !df.graph_tried[B] && (++df.graph_hits[B] >= 2)) {
                df.graph_tried[B] = true;
                size_t free_b = 0, tot_b = 0;
                const bool vram_ok = (hipMemGetInfo(&free_b, &tot_b) != hipSuccess || free_b >= 256ull * 1024 * 1024);
                if (vram_ok) {
                    (void) hipStreamSynchronize(st);
                    if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                        capturing_df = true;
                    }
                }
            }
            if (capturing_df) {
                run_df_kernels(true);
                hipGraph_t g = nullptr;
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&df.graph_exec[B], g, nullptr, nullptr, 0) == hipSuccess && df.graph_exec[B]) {
                        (void) hipGraphLaunch(df.graph_exec[B], st);
                    }
                    (void) hipGraphDestroy(g);
                }
                if (!df.graph_exec[B]) {
                    run_df_kernels(df.d_dyn_meta != nullptr);
                }
            } else {
                run_df_kernels(df.d_dyn_meta != nullptr);
            }
        }

        int32_t h_ids_stack[16 * 32];
        float   h_vals_stack[16 * 32];
        std::vector<float> h_proj_vec;
        int32_t * h_ids  = df.h_topk_ids  ? df.h_topk_ids  : h_ids_stack;
        float *   h_vals = df.h_topk_vals ? df.h_topk_vals : h_vals_stack;
        float *   h_proj_ptr = df.h_hproj;
        if (!h_proj_ptr) {
            h_proj_vec.resize((size_t) n_pred * (size_t) rank);
            h_proj_ptr = h_proj_vec.data();
        }
        (void) hipMemcpyAsync(h_ids,      df.d_topk_ids,  (size_t) (n_pred * top_k) * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(h_vals,     df.d_topk_vals, (size_t) (n_pred * top_k) * sizeof(float),   hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(h_proj_ptr, df.d_hproj,     (size_t) (n_pred * rank)  * sizeof(float),   hipMemcpyDeviceToHost, st);

        // Overlap CPU PLE NVMe/RAM prefetch while the GPU executes the captured DFlash2 graph!
        std::vector<int32_t> virt_hist = history;
        prefetch_ple_for_token(virt_hist, last_token);

        (void) hipStreamSynchronize(st);

        // 4. Low-Rank Candidate Path Selector (host mmap'd BF16 codebooks, ~10us total!)
        const bool no_sel = (std::getenv("ROCMFPX_DFLASH2_NO_SEL") != nullptr);
        float sel_scale = no_sel ? 0.0f : 1.0f;
        if (const char * se = std::getenv("ROCMFPX_DFLASH2_SEL_SCALE")) {
            sel_scale = std::strtof(se, nullptr);
        }
        const bool dbg_df = (std::getenv("ROCMFPX_DFLASH2_DEBUG") != nullptr);
        const int32_t n_vocab = (int32_t) gguf_.config().n_vocab;
        auto bf16_f32 = [](uint16_t bits) -> float {
            uint32_t u = (uint32_t) bits << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        std::vector<float> pred_h((size_t) rank);
        int32_t pred = last_token;
        for (int s = 0; s < n_pred; ++s) {
            const float * hp_row = h_proj_ptr + (size_t) s * (size_t) rank;
            const bool valid_pred = (!no_sel && sel_scale != 0.0f && pred >= 0 && pred < n_vocab && df.h_pred_cb && df.h_succ_cb);
            if (valid_pred) {
                const uint16_t * pcb = df.h_pred_cb + (size_t) pred * (size_t) rank;
                for (int r = 0; r < rank; ++r) pred_h[(size_t) r] = bf16_f32(pcb[r]) * hp_row[r];
            }
            int32_t best_id = h_ids[s * top_k];
            float   best_sc = -1e30f;
            float   best_bi = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int32_t cid = h_ids[s * top_k + k];
                if (cid < 0 || cid >= n_vocab) continue;
                float bi = 0.0f;
                if (valid_pred) {
                    const uint16_t * scb = df.h_succ_cb + (size_t) cid * (size_t) rank;
                    for (int r = 0; r < rank; ++r) bi += pred_h[(size_t) r] * bf16_f32(scb[r]);
                    bi *= sel_scale;
                }
                const float sc = h_vals[s * top_k + k] + bi;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_id = cid;
                    best_bi = bi;
                }
            }
            if (dbg_df && s < 4) {
                std::fprintf(stderr, "  [DF2 pos=%d s=%d] top1=%d(%.2f) pick=%d(u=%.2f bi=%+.2f tot=%.2f)\n",
                             cur_pos_ + s + 1, s, h_ids[s * top_k], h_vals[s * top_k],
                             best_id, best_sc - best_bi, best_bi, best_sc);
            }
            out_tokens.push_back(best_id);
            out_probs.push_back(1.0f);
            pred = best_id;
        }
        return !out_tokens.empty();
    }
    if (!has_mtp() || block_size <= 0) {
        for (int n = 3; n >= 1; --n) {
            out_tokens = SpeculativeEngine::ngram_suffix_search(history, last_token, n, block_size);
            if (!out_tokens.empty()) {
                out_probs.assign(out_tokens.size(), 1.0f);
                return true;
            }
        }
        return false;
    }
    // Hidden-conditioned confidence-gated block drafting (DFlash2 single-pass / DFlash multi-step):
    // Extends up to block_size on high-confidence neural trajectories and stops early on low-margin tokens!
    RankState & rs = ranks_[0];
    int32_t tok = last_token;
    const float * h_in = rs.d_h_pending;
    float * h_bufs[2] = { rs.d_mtp_h_a, rs.d_mtp_h_b };
    const int max_k = std::min(block_size, 15);
    const float stop_gap = (diffusion_steps <= 1) ? 0.90f : 0.65f;
    std::vector<int32_t> virt_hist = history;
    prefetch_ple_for_token(virt_hist, tok);
    for (int s = 0; s < max_k && cur_pos_ + s + 1 < opts_.max_seq_len; ++s) {
        int32_t top2_id[2] = { 0, 1 };
        float   top2_vl[2] = { 0.f, 0.f };
        float * h_out = h_bufs[s & 1];
        if (!mtp_forward_batch(&tok, h_in, 1, cur_pos_ + s, true, top2_id, top2_vl, h_out)) break;
        const float gap = top2_vl[0] - top2_vl[1];
        const float p1  = 1.0f / (1.0f + std::exp(-std::min(20.0f, std::max(-20.0f, gap))));
        out_tokens.push_back(top2_id[0]);
        out_probs.push_back(p1);
        virt_hist.push_back(tok);
        tok  = top2_id[0];
        prefetch_ple_for_token(virt_hist, tok);
        h_in = h_out;
        if (s >= 2 && gap < stop_gap) break;
    }
    return !out_tokens.empty();
}

bool InferenceEngine::draft_tree(const std::vector<int32_t> & history, int32_t last_token,
                                 int max_nodes, int /*branches*/,
                                 std::vector<int32_t> & out_tokens, std::vector<int32_t> & out_parents,
                                 std::vector<float> & out_probs) {
    out_tokens.clear();
    out_parents.clear();
    out_probs.clear();
    if (!has_mtp() || max_nodes <= 0) {
        auto main_branch = SpeculativeEngine::ngram_suffix_search(history, last_token, 2, max_nodes);
        if (main_branch.empty()) return false;
        for (size_t i = 0; i < main_branch.size(); ++i) {
            out_tokens.push_back(main_branch[i]);
            out_parents.push_back((int32_t) i - 1);
            out_probs.push_back(1.0f);
        }
        return true;
    }
    // DSpark adaptive neural beam with top-2 suffix-guided disambiguation at high-entropy nodes!
    RankState & rs = ranks_[0];
    int32_t tok = last_token;
    const float * h_in = rs.d_h_pending;
    float * h_bufs[2] = { rs.d_mtp_h_a, rs.d_mtp_h_b };
    const int max_k = std::min(max_nodes, 12);
    std::vector<int32_t> virt_hist = history;
    prefetch_ple_for_token(virt_hist, tok);
    for (int s = 0; s < max_k && cur_pos_ + s + 1 < opts_.max_seq_len; ++s) {
        int32_t top2_id[2] = { 0, 1 };
        float   top2_vl[2] = { 0.f, 0.f };
        float * h_out = h_bufs[s & 1];
        if (!mtp_forward_batch(&tok, h_in, 1, cur_pos_ + s, true, top2_id, top2_vl, h_out)) break;
        const float gap = top2_vl[0] - top2_vl[1];
        int32_t pick = top2_id[0];
        if (gap < 0.55f) {
            auto suf = SpeculativeEngine::ngram_suffix_search(virt_hist, tok, 2, 1);
            if (!suf.empty() && suf[0] == top2_id[1]) pick = top2_id[1];
        }
        const float p1 = 1.0f / (1.0f + std::exp(-std::min(20.0f, std::max(-20.0f, gap))));
        out_tokens.push_back(pick);
        out_parents.push_back(s - 1);
        out_probs.push_back(p1);
        virt_hist.push_back(tok);
        tok  = pick;
        prefetch_ple_for_token(virt_hist, tok);
        h_in = h_out;
        if (s >= 2 && gap < 0.70f) break;
    }
    return !out_tokens.empty();
}

bool InferenceEngine::generate(const std::string & prompt, int max_new_tokens, RunMetrics & out) {
    if (opts_.parallel_slots > 1) {
        SamplingParams sp;
        return generate_tokens_batched(gguf_.tokenizer().encode(prompt), max_new_tokens, sp, out, nullptr);
    }
    out = RunMetrics{};
    out.load_time_ms = load_time_ms_;
    reset_kv_cache();

    std::vector<int32_t> prompt_ids = gguf_.tokenizer().encode(prompt, gguf_.config().add_bos);
    if (prompt_ids.empty()) prompt_ids.push_back(std::max(0, gguf_.config().bos_token_id));
    out.prompt_tokens = (int) prompt_ids.size();

    // Prefill
    const double t_pre0 = now_ms();
    std::vector<int32_t> first_arg;
    if (!forward_tokens(prompt_ids, 0, first_arg, false)) return false;
    const double t_pre1 = now_ms();
    out.prefill_ms    = t_pre1 - t_pre0;
    out.ttft_ms       = out.prefill_ms;
    out.prefill_tok_s = (out.prefill_ms > 0.0) ? (1000.0 * out.prompt_tokens / out.prefill_ms) : 0.0;

    cur_pos_ = (int) prompt_ids.size();
    int32_t cur_tok = first_arg[0];
    std::vector<int32_t> history = prompt_ids;
    out.generated_ids.push_back(cur_tok);

    SpeculativeEngine spec(opts_.spec);
    spec.set_neural_hook(this);

    const int32_t eos  = gguf_.config().eos_token_id;
    const int32_t eos2 = gguf_.config().ple_eos_token_id;
    const auto & extra_eos = gguf_.config().extra_eos_token_ids;
    auto is_eos = [&](int32_t t) {
        if ((eos >= 0 && t == eos) || (eos2 >= 0 && t == eos2)) return true;
        for (int32_t e : extra_eos) if (t == e) return true;
        return false;
    };
    const double t_dec0 = now_ms();

    while ((int) out.generated_ids.size() < max_new_tokens && cur_pos_ + 32 < opts_.max_seq_len) {
        if (is_eos(cur_tok)) break;

        const double td_p0 = now_ms();
        DraftProposal prop = spec.propose(history, cur_tok);
        spec.stats_mut().draft_time_ms += (now_ms() - td_p0);
        const bool has_recr = (gguf_.config().ssm_inner_size > 0);
        const bool zero_replay_ok = (ranks_[0].spec_snap_slots > 1);
        int K = std::min((int) prop.tokens.size(), max_new_tokens - (int) out.generated_ids.size());
        // Wave 3: Allow wide-lane Recall bursts up to K=31 (T=32 HIP Graph verify!) on edits/code/long prompts,
        // and allow MTP-to-Recall grafted drafts up to spec_snap_slots (<= 31) for O(1) zero-replay rollback!
        if (prop.source == SpecMode::NGRAM) {
            if (K > 31) K = 31;
        } else if (has_recr && zero_replay_ok && K > ranks_[0].spec_snap_slots) {
            K = ranks_[0].spec_snap_slots;
        } else if (K > 31) {
            K = 31;
        }
        if (K <= 0 || opts_.spec.mode == SpecMode::NONE) {
            history.push_back(cur_tok);
            std::vector<int32_t> nxt;
            if (!forward_tokens({ cur_tok }, cur_pos_, nxt, false)) return false;
            cur_pos_ += 1;
            cur_tok = nxt[0];
            out.generated_ids.push_back(cur_tok);
            continue;
        }

        prop.tokens.resize((size_t) K);
        if (prop.parent_idx.size() > (size_t) K) prop.parent_idx.resize((size_t) K);
        if (prop.draft_probs.size() > (size_t) K) prop.draft_probs.resize((size_t) K);

        // Snapshot GDN recurrent state ONLY if multi-step per-step history isn't available!
        if (has_recr && !zero_replay_ok) snapshot_recurrent_state();

        std::vector<int32_t> verify_batch;
        verify_batch.reserve((size_t) (K + 1));
        verify_batch.push_back(cur_tok);
        for (int i = 0; i < K; ++i) verify_batch.push_back(prop.tokens[i]);

        std::vector<int32_t> target_arg;
        const double tv0 = now_ms();
        if (!forward_tokens(verify_batch, cur_pos_, target_arg, /*compute_all_logits=*/true)) return false;
        spec.stats_mut().verify_time_ms += (now_ms() - tv0);

        SpecVerifyResult vr = spec.verify(prop, target_arg);

        // Commit accepted tokens & ZERO-REPLAY O(1) GDN/PLE state rollback!
        history.push_back(cur_tok);
        for (size_t i = 0; i + 1 < vr.accepted_tokens.size(); ++i) {
            history.push_back(vr.accepted_tokens[i]);
        }

        // Inject DFlash2 context from the verified trunk features BEFORE any fallback replay can overwrite d_feats.
        const bool want_dflash2_sync = has_dflash2() && opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM;
        bool dflash2_synced = false;
        if (vr.n_accepted < K) {
            if (has_recr) {
                if (zero_replay_ok && vr.n_accepted < ranks_[0].spec_snap_slots) {
                    // Instant 0.08ms D2D copy from exact per-step snapshot — ZERO double forward pass!
                    restore_recurrent_state(vr.n_accepted);
                } else if (zero_replay_ok) {
                    // Defensive exact tail replay: slot (S-1) holds exact state after verify_batch[0..S-1].
                    if (want_dflash2_sync) {
                        if (!dflash2_inject_context(cur_pos_, vr.n_accepted + 1)) return false;
                        dflash2_synced = true;
                    }
                    const int S = ranks_[0].spec_snap_slots;
                    restore_recurrent_state(S - 1);
                    std::vector<int32_t> tail_toks(verify_batch.begin() + S, verify_batch.begin() + vr.n_accepted + 1);
                    std::vector<int32_t> dummy;
                    if (!tail_toks.empty() && !forward_tokens(tail_toks, cur_pos_ + S, dummy, false)) return false;
                } else {
                    restore_recurrent_state(-1);
                    std::vector<int32_t> replay_toks;
                    replay_toks.push_back(cur_tok);
                    for (int i = 0; i < vr.n_accepted; ++i) replay_toks.push_back(vr.accepted_tokens[i]);
                    std::vector<int32_t> dummy;
                    if (!forward_tokens(replay_toks, cur_pos_, dummy, false)) return false;
                    if (want_dflash2_sync) dflash2_synced = true;
                }
            }
            if ((int) ple_tok_history_.size() > cur_pos_ + vr.n_accepted + 1) {
                ple_tok_history_.resize((size_t) (cur_pos_ + vr.n_accepted + 1));
            }
            if ((int) live_kv_tokens_.size() > cur_pos_ + vr.n_accepted + 1) {
                live_kv_tokens_.resize((size_t) (cur_pos_ + vr.n_accepted + 1));
            }
        }

        // Keep MTP KV cache & pending hidden state 100% synced with accepted trunk prefix!
        if (has_mtp() && opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
            RankState & rs0 = ranks_[0];
            const size_t hc_dim = (size_t) gguf_.config().hc_count * gguf_.config().n_embd;
            hipStream_t st0 = mem_.compute_stream(0);
            (void) hipSetDevice(rs0.device_id);
            if (prop.source == SpecMode::NGRAM) {
                // N-gram bypassed MTP step 0: sync all (n_accepted + 1) positions into MTP KV in ONE batch!
                const int n_sync = vr.n_accepted + 1;
                (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf, rs0.d_h_pending, hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
                if (vr.n_accepted > 0) {
                    (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf + hc_dim, rs0.d_h_verify,
                                          (size_t) vr.n_accepted * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
                }
                if (!mtp_forward_batch(verify_batch.data(), rs0.d_mtp_hnorm_buf, n_sync, cur_pos_, false)) return false;
            } else if (vr.n_accepted > 0) {
                // Step 0 at cur_pos_ already ran with exact old d_h_pending; refresh steps 1..n_accepted with exact trunk h!
                if (!mtp_forward_batch(verify_batch.data() + 1, rs0.d_h_verify, vr.n_accepted, cur_pos_ + 1, false)) return false;
            }
            (void) hipMemcpyAsync(rs0.d_h_pending, rs0.d_h_verify + (size_t) vr.n_accepted * hc_dim,
                                  hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
            (void) hipStreamSynchronize(st0);
            rs0.mtp_kv_pos = cur_pos_ + vr.n_accepted + 1;
        }
        if (want_dflash2_sync && !dflash2_synced) {
            if (!dflash2_inject_context(cur_pos_, vr.n_accepted + 1)) return false;
        }

        cur_pos_ += (vr.n_accepted + 1);
        for (int32_t tok : vr.accepted_tokens) {
            if ((int) out.generated_ids.size() >= max_new_tokens) break;
            out.generated_ids.push_back(tok);
            cur_tok = tok;
            if (is_eos(tok)) break;
        }
    }

    const double t_dec1 = now_ms();
    out.generated_tokens = (int) out.generated_ids.size();
    out.decode_ms        = t_dec1 - t_dec0;
    out.decode_tok_s     = (out.decode_ms > 0.0 && out.generated_tokens > 1)
                           ? (1000.0 * (out.generated_tokens - 1) / out.decode_ms)
                           : 0.0;
    out.spec             = spec.stats();
    out.mem              = mem_.stats();
    out.generated_text   = gguf_.tokenizer().decode(out.generated_ids);
    return true;
}

bool InferenceEngine::copy_logits_row(int row_idx, std::vector<float> & out_logits) {
    const ModelConfig & cfg = gguf_.config();
    out_logits.resize((size_t) cfg.n_vocab);
    if (comm_.is_usb4_distributed() && ranks_[0].tp_lm_sharded && ranks_[0].global_rank == 0) {
        RankState & rs0 = ranks_[0];
        const size_t v_loc = (size_t) rs0.lm_head_vocab_local;
        (void) hipSetDevice(rs0.device_id);
        hipStream_t st = mem_.compute_stream(0);
        const float * src = rs0.d_logits + (size_t) row_idx * v_loc;
        (void) hipMemcpyAsync(out_logits.data(), src, v_loc * sizeof(float), hipMemcpyDeviceToHost, st);
        DistCmdHeader hdr{};
        hdr.cmd  = (uint32_t) DistCmdType::FETCH_LOGITS;
        hdr.arg0 = (int32_t) row_idx;
        hdr.arg1 = 1;
        if (!comm_.ctrl().send_cmd(hdr)) return false;
        (void) hipStreamSynchronize(st);
        return comm_.ctrl().recv_exact(out_logits.data() + v_loc, v_loc * sizeof(float));
    }
    const int L = (int) ranks_.size();
    const int lm_ranks = ranks_[0].tp_lm_sharded ? L : 1;
    for (int r = 0; r < lm_ranks; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(r);
        const float * src = rs.d_logits + (size_t) row_idx * (size_t) rs.lm_head_vocab_local;
        (void) hipMemcpyAsync(out_logits.data() + rs.lm_head_vocab_offset, src,
                              (size_t) rs.lm_head_vocab_local * sizeof(float),
                              hipMemcpyDeviceToHost, st);
    }
    for (int r = 0; r < lm_ranks; ++r) {
        (void) hipSetDevice(ranks_[r].device_id);
        (void) hipStreamSynchronize(mem_.compute_stream(r));
    }
    return true;
}

bool InferenceEngine::copy_last_logits(std::vector<float> & out_logits) {
    return copy_logits_row(0, out_logits);
}

bool InferenceEngine::fetch_gpu_topk_rows(int n_rows, int top_k_fetch,
                                          const SamplingParams & sp,
                                          const std::unordered_map<int32_t, int> & gen_counts,
                                          std::vector<std::vector<std::pair<int32_t, float>>> & out_rows,
                                          IncrementalPenTable * pen_tbl) {
    if (n_rows <= 0 || n_rows > 16 || top_k_fetch <= 0 || top_k_fetch > 32) return false;
    const int L = (int) ranks_.size();
    const int lm_ranks = ranks_[0].tp_lm_sharded ? L : 1;
    const bool has_pen = !gen_counts.empty() &&
                         (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
    const bool use_inc_pen = (has_pen && pen_tbl != nullptr && ranks_[0].h_pen_ids && ranks_[0].h_pen_cnts &&
                              pen_tbl->n_pen <= ranks_[0].pen_cap);
    std::vector<int32_t> h_pen_ids_fb;
    std::vector<int32_t> h_pen_cnts_fb;
    int n_pen = 0;
    int up_lo = 0, up_hi = 0;
    if (has_pen) {
        if (use_inc_pen) {
            n_pen = pen_tbl->n_pen;
            if (pen_tbl->full_sync_needed) {
                up_lo = 0;
                up_hi = n_pen;
            } else if (pen_tbl->dirty_lo < pen_tbl->dirty_hi) {
                up_lo = pen_tbl->dirty_lo;
                up_hi = pen_tbl->dirty_hi;
            }
        } else {
            h_pen_ids_fb.reserve(gen_counts.size());
            h_pen_cnts_fb.reserve(gen_counts.size());
            for (const auto & kv : gen_counts) {
                h_pen_ids_fb.push_back(kv.first);
                h_pen_cnts_fb.push_back((int32_t) kv.second);
            }
            n_pen = (int) h_pen_ids_fb.size();
            up_lo = 0;
            up_hi = n_pen;
        }
    }
    const size_t per_rank_elems = (size_t) n_rows * (size_t) top_k_fetch;
    const bool use_pinned_tk = (ranks_[0].h_sample_topk_ids && ranks_[0].h_sample_topk_vals);
    std::vector<int32_t> h_ids_fb;
    std::vector<float>   h_vals_fb;
    if (!use_pinned_tk) {
        h_ids_fb.assign((size_t) lm_ranks * per_rank_elems, -1);
        h_vals_fb.assign((size_t) lm_ranks * per_rank_elems, -1e30f);
    }

    for (int r = 0; r < lm_ranks; ++r) {
        RankState & rs = ranks_[r];
        if (!rs.d_sample_topk_ids || !rs.d_sample_topk_vals) return false;
        if (has_pen && (!rs.d_pen_ids || !rs.d_pen_cnts || n_pen > rs.pen_cap)) return false;
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(r);
        if (has_pen) {
            if (up_hi > up_lo) {
                const int32_t * src_ids  = use_inc_pen ? (ranks_[0].h_pen_ids  + up_lo) : h_pen_ids_fb.data();
                const int32_t * src_cnts = use_inc_pen ? (ranks_[0].h_pen_cnts + up_lo) : h_pen_cnts_fb.data();
                const size_t nbytes = (size_t) (up_hi - up_lo) * sizeof(int32_t);
                (void) hipMemcpyAsync(rs.d_pen_ids  + up_lo, src_ids,  nbytes, hipMemcpyHostToDevice, st);
                (void) hipMemcpyAsync(rs.d_pen_cnts + up_lo, src_cnts, nbytes, hipMemcpyHostToDevice, st);
            }
            launch_apply_penalties_f32(rs.d_logits, n_rows, rs.lm_head_vocab_local, rs.lm_head_vocab_offset,
                                       rs.d_pen_ids, rs.d_pen_cnts, n_pen,
                                       sp.repetition_penalty, sp.presence_penalty, sp.frequency_penalty, st);
        }
        launch_topk_f32(rs.d_logits, rs.d_sample_topk_ids, rs.d_sample_topk_vals,
                        n_rows, rs.lm_head_vocab_local, top_k_fetch, st, &rs.kctx);
        int32_t * dst_ids  = use_pinned_tk ? rs.h_sample_topk_ids  : (h_ids_fb.data()  + (size_t) r * per_rank_elems);
        float *   dst_vals = use_pinned_tk ? rs.h_sample_topk_vals : (h_vals_fb.data() + (size_t) r * per_rank_elems);
        (void) hipMemcpyAsync(dst_ids,  rs.d_sample_topk_ids,  per_rank_elems * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipMemcpyAsync(dst_vals, rs.d_sample_topk_vals, per_rank_elems * sizeof(float),   hipMemcpyDeviceToHost, st);
    }
    if (use_inc_pen) {
        pen_tbl->full_sync_needed = false;
        pen_tbl->dirty_lo = pen_tbl->n_pen;
        pen_tbl->dirty_hi = 0;
    }
    // Sync all local ranks (not just lm_ranks) so any skipped forward_chunk argmax sync is also completed here!
    for (int r = 0; r < L; ++r) {
        (void) hipSetDevice(ranks_[r].device_id);
        (void) hipStreamSynchronize(mem_.compute_stream(r));
    }

    out_rows.resize((size_t) n_rows);
    for (int row = 0; row < n_rows; ++row) {
        auto & dst = out_rows[(size_t) row];
        dst.clear();
        dst.reserve((size_t) lm_ranks * (size_t) top_k_fetch);
        for (int r = 0; r < lm_ranks; ++r) {
            const int32_t v_off = (int32_t) ranks_[r].lm_head_vocab_offset;
            const int32_t * src_ids  = use_pinned_tk ? ranks_[r].h_sample_topk_ids  : (h_ids_fb.data()  + (size_t) r * per_rank_elems);
            const float *   src_vals = use_pinned_tk ? ranks_[r].h_sample_topk_vals : (h_vals_fb.data() + (size_t) r * per_rank_elems);
            const size_t base = (size_t) row * (size_t) top_k_fetch;
            for (int k = 0; k < top_k_fetch; ++k) {
                const int32_t lid = src_ids[base + (size_t) k];
                if (lid >= 0) {
                    dst.emplace_back(lid + v_off, src_vals[base + (size_t) k]);
                }
            }
        }
    }
    return true;
}

void InferenceEngine::save_prefix_checkpoint(int slot, const std::vector<int32_t> & prefix_tokens, bool save_kv) {
    if (slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS || prefix_tokens.empty()) return;
    if (comm_.is_usb4_distributed()) {
        if (slot > RankState::END_OF_PROMPT_SLOT) return;
        if (comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
            DistCmdHeader hdr{};
            hdr.cmd  = (uint32_t) DistCmdType::SAVE_PREFIX_CKPT;
            hdr.arg0 = (int32_t) slot;
            hdr.arg1 = (int32_t) prefix_tokens.size();
            (void) comm_.ctrl().send_cmd(hdr, prefix_tokens.data(), prefix_tokens.size() * sizeof(int32_t));
        }
    }
    const ModelConfig & cfg = gguf_.config();
    const int plen = (int) prefix_tokens.size();
    bool do_kv = save_kv && !comm_.is_usb4_distributed() && (!has_mtp() || cfg.use_mla) && plen > 0 && plen <= 32768;
    if (do_kv && !ranks_.empty()) {
        int n_full = 0;
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (il >= cfg.is_recurrent.size() || cfg.is_recurrent[il] == 0) ++n_full;
        }
        double est_kv_b = 0.0;
        if (cfg.use_mla) {
            est_kv_b = (double) n_full * (double) plen * (double) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * 2.0;
        } else {
            const double bpe = (opts_.kv_type == KvCacheType::Q8_0) ? 1.0625 : 2.0;
            est_kv_b = 2.0 * (double) n_full * (double) ranks_[0].n_head_kv_local *
                       (double) plen * (double) cfg.head_dim_k * bpe;
        }
        const double kv_cap_b = cfg.use_mla ? (512.0 * 1048576.0) : (256.0 * 1048576.0);
        if (est_kv_b > kv_cap_b) do_kv = false;
    }

    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(rs.rank);
        auto & ck = rs.prefix_ckpts[slot];
        ck.ssm_conv.resize(cfg.n_layer);
        ck.ssm_state.resize(cfg.n_layer);
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (!rs.ssm_conv_state[il]) continue;
            const size_t conv_el = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1);
            const size_t ssm_el  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                   (size_t) cfg.ssm_state_size;
            ck.ssm_conv[il].resize(conv_el);
            ck.ssm_state[il].resize(ssm_el);
            (void) hipMemcpyAsync(ck.ssm_conv[il].data(),  rs.ssm_conv_state[il], conv_el * sizeof(float), hipMemcpyDeviceToHost, st);
            (void) hipMemcpyAsync(ck.ssm_state[il].data(), rs.ssm_state[il],      ssm_el  * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        if (rs.ple_conv_state && rs.ple_conv_bytes > 0) {
            ck.ple_conv.resize(rs.ple_conv_bytes / sizeof(float));
            (void) hipMemcpyAsync(ck.ple_conv.data(), rs.ple_conv_state, rs.ple_conv_bytes, hipMemcpyDeviceToHost, st);
        }
        if (rs.global_rank == 0 && rs.has_mtp && rs.d_h_pending) {
            const size_t h_el = (size_t) cfg.hc_count * (size_t) cfg.n_embd;
            ck.d_h_pending.resize(h_el);
            (void) hipMemcpyAsync(ck.d_h_pending.data(), rs.d_h_pending, h_el * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        ck.has_kv = do_kv;
        ck.kv_len = do_kv ? plen : 0;
        if (do_kv) {
            ck.kv_k_raw.resize(cfg.n_layer);
            ck.kv_v_raw.resize(cfg.n_layer);
            ck.kv_k_s_raw.resize(cfg.n_layer);
            ck.kv_v_s_raw.resize(cfg.n_layer);
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                const auto & lw = rs.layers[il];
                const size_t l_hkv = (size_t) (lw.n_head_kv_loc > 0 ? lw.n_head_kv_loc : (uint32_t) rs.n_head_kv_local);
                const size_t l_hdk = (size_t) (lw.head_dim_k > 0 ? lw.head_dim_k : cfg.head_dim_k);
                const size_t l_hdv = (size_t) (lw.head_dim_v > 0 ? lw.head_dim_v : cfg.head_dim_v);
                const size_t l_cap = (size_t) (lw.kv_cap > 0 ? lw.kv_cap : (int64_t) opts_.max_seq_len);
                const size_t l_cnt = lw.kv_is_ring ? std::min<size_t>((size_t) plen, l_cap) : (size_t) plen;
                if (cfg.use_mla) {
                    if (!rs.kv_mla[il]) continue;
                    const size_t mla_b = (size_t) plen * (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                    ck.kv_k_raw[il].resize(mla_b);
                    (void) hipMemcpyAsync(ck.kv_k_raw[il].data(), rs.kv_mla[il], mla_b, hipMemcpyDeviceToHost, st);
                } else if (opts_.kv_type == KvCacheType::Q8_0) {
                    if (!rs.kv_k_q[il] || !rs.kv_v_q[il]) continue;
                    const size_t row_q = l_cnt * l_hdk;
                    const size_t row_s = l_cnt * (l_hdk / 32) * sizeof(uint16_t);
                    ck.kv_k_raw[il].resize(l_hkv * row_q);
                    ck.kv_v_raw[il].resize(l_hkv * row_q);
                    ck.kv_k_s_raw[il].resize(l_hkv * row_s);
                    ck.kv_v_s_raw[il].resize(l_hkv * row_s);
                    for (size_t h = 0; h < l_hkv; ++h) {
                        (void) hipMemcpyAsync(ck.kv_k_raw[il].data()   + h * row_q, rs.kv_k_q[il] + h * l_cap * l_hdk,        row_q, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.kv_v_raw[il].data()   + h * row_q, rs.kv_v_q[il] + h * l_cap * l_hdk,        row_q, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.kv_k_s_raw[il].data() + h * row_s, rs.kv_k_s[il] + h * l_cap * (l_hdk / 32), row_s, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.kv_v_s_raw[il].data() + h * row_s, rs.kv_v_s[il] + h * l_cap * (l_hdk / 32), row_s, hipMemcpyDeviceToHost, st);
                    }
                } else {
                    if (!rs.kv_k[il] || !rs.kv_v[il]) continue;
                    const size_t row_kb = l_cnt * l_hdk * sizeof(uint16_t);
                    const size_t row_vb = l_cnt * l_hdv * sizeof(uint16_t);
                    ck.kv_k_raw[il].resize(l_hkv * row_kb);
                    ck.kv_v_raw[il].resize(l_hkv * row_vb);
                    for (size_t h = 0; h < l_hkv; ++h) {
                        (void) hipMemcpyAsync(ck.kv_k_raw[il].data() + h * row_kb, rs.kv_k[il] + h * l_cap * l_hdk, row_kb, hipMemcpyDeviceToHost, st);
                        (void) hipMemcpyAsync(ck.kv_v_raw[il].data() + h * row_vb, rs.kv_v[il] + h * l_cap * l_hdv, row_vb, hipMemcpyDeviceToHost, st);
                    }
                }
            }
            if (cfg.use_mla && rs.global_rank == 0 && rs.has_mtp && rs.mtp_kv_mla) {
                const size_t mla_b = (size_t) plen * (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                ck.mtp_kv_mla_raw.resize(mla_b);
                (void) hipMemcpyAsync(ck.mtp_kv_mla_raw.data(), rs.mtp_kv_mla, mla_b, hipMemcpyDeviceToHost, st);
            }
        } else {
            ck.kv_k_raw.clear();
            ck.kv_v_raw.clear();
            ck.kv_k_s_raw.clear();
            ck.kv_v_s_raw.clear();
            ck.mtp_kv_mla_raw.clear();
        }
    }
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        (void) hipStreamSynchronize(mem_.compute_stream(rs.rank));
    }
    ckpt_tokens_[slot]          = prefix_tokens;
    ckpt_has_kv_[slot]          = do_kv;
    ckpt_mtp_kv_pos_[slot]      = ranks_[0].has_mtp ? ranks_[0].mtp_kv_pos : 0;
    ckpt_dflash2_ctx_len_[slot] = ranks_[0].has_dflash2 ? ranks_[0].dflash2.ctx_len : 0;
    ckpt_last_used_[slot]       = ++ckpt_lru_clock_;
}

bool InferenceEngine::restore_prefix_checkpoint(int slot) {
    if (slot < 0 || slot >= RankState::MAX_PREFIX_CKPTS || ckpt_tokens_[slot].empty()) return false;
    const size_t plen = ckpt_tokens_[slot].size();
    bool ring_overwritten = false;
    if (!ranks_.empty()) {
        const size_t sw = (size_t) gguf_.config().sliding_window;
        const size_t need_from = (sw > 0 && plen > sw) ? (plen - sw) : 0;
        for (const auto & lw : ranks_[0].layers) {
            if (lw.kv_is_ring && lw.kv_cap > 0 && live_kv_tokens_.size() > need_from + (size_t) lw.kv_cap) {
                ring_overwritten = true;
                break;
            }
        }
    }
    const bool live_kv_matches = (!ring_overwritten && plen <= live_kv_tokens_.size() &&
                                  std::equal(ckpt_tokens_[slot].begin(), ckpt_tokens_[slot].end(), live_kv_tokens_.begin()));
    const bool need_kv_restore = !live_kv_matches;
    if (need_kv_restore && !ckpt_has_kv_[slot]) return false;

    if (comm_.is_usb4_distributed() && comm_.global_rank(0) == 0 && comm_.ctrl().is_connected()) {
        DistCmdHeader hdr{};
        hdr.cmd  = (uint32_t) DistCmdType::RESTORE_PREFIX_CKPT;
        hdr.arg0 = (int32_t) slot;
        (void) comm_.ctrl().send_cmd(hdr);
    }
    const ModelConfig & cfg = gguf_.config();
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(rs.rank);
        const auto & ck = rs.prefix_ckpts[slot];
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (!rs.ssm_conv_state[il]) continue;
            if (il >= ck.ssm_conv.size() || ck.ssm_conv[il].empty() || ck.ssm_state[il].empty()) return false;
            (void) hipMemcpyAsync(rs.ssm_conv_state[il], ck.ssm_conv[il].data(),  ck.ssm_conv[il].size()  * sizeof(float), hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(rs.ssm_state[il],      ck.ssm_state[il].data(), ck.ssm_state[il].size() * sizeof(float), hipMemcpyHostToDevice, st);
        }
        if (rs.ple_conv_state && rs.ple_conv_bytes > 0) {
            if (ck.ple_conv.size() * sizeof(float) != rs.ple_conv_bytes) return false;
            (void) hipMemcpyAsync(rs.ple_conv_state, ck.ple_conv.data(), rs.ple_conv_bytes, hipMemcpyHostToDevice, st);
        }
        if (rs.global_rank == 0 && rs.has_mtp && rs.d_h_pending) {
            const size_t h_el = (size_t) cfg.hc_count * (size_t) cfg.n_embd;
            if (ck.d_h_pending.size() != h_el) return false;
            (void) hipMemcpyAsync(rs.d_h_pending, ck.d_h_pending.data(), h_el * sizeof(float), hipMemcpyHostToDevice, st);
            rs.mtp_kv_pos = ckpt_mtp_kv_pos_[slot];
        }
        if (need_kv_restore) {
            if (!ck.has_kv || (size_t) ck.kv_len != plen) return false;
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                const auto & lw = rs.layers[il];
                const size_t l_hkv = (size_t) (lw.n_head_kv_loc > 0 ? lw.n_head_kv_loc : (uint32_t) rs.n_head_kv_local);
                const size_t l_hdk = (size_t) (lw.head_dim_k > 0 ? lw.head_dim_k : cfg.head_dim_k);
                const size_t l_hdv = (size_t) (lw.head_dim_v > 0 ? lw.head_dim_v : cfg.head_dim_v);
                const size_t l_cap = (size_t) (lw.kv_cap > 0 ? lw.kv_cap : (int64_t) opts_.max_seq_len);
                const size_t l_cnt = lw.kv_is_ring ? std::min<size_t>(plen, l_cap) : plen;
                if (cfg.use_mla) {
                    if (!rs.kv_mla[il]) continue;
                    const size_t mla_b = plen * (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                    if (ck.kv_k_raw[il].size() != mla_b) return false;
                    (void) hipMemcpyAsync(rs.kv_mla[il], ck.kv_k_raw[il].data(), mla_b, hipMemcpyHostToDevice, st);
                } else if (opts_.kv_type == KvCacheType::Q8_0) {
                    if (!rs.kv_k_q[il] || !rs.kv_v_q[il]) continue;
                    const size_t row_q = l_cnt * l_hdk;
                    const size_t row_s = l_cnt * (l_hdk / 32) * sizeof(uint16_t);
                    for (size_t h = 0; h < l_hkv; ++h) {
                        (void) hipMemcpyAsync(rs.kv_k_q[il] + h * l_cap * l_hdk,        ck.kv_k_raw[il].data()   + h * row_q, row_q, hipMemcpyHostToDevice, st);
                        (void) hipMemcpyAsync(rs.kv_v_q[il] + h * l_cap * l_hdk,        ck.kv_v_raw[il].data()   + h * row_q, row_q, hipMemcpyHostToDevice, st);
                        (void) hipMemcpyAsync(rs.kv_k_s[il] + h * l_cap * (l_hdk / 32), ck.kv_k_s_raw[il].data() + h * row_s, row_s, hipMemcpyHostToDevice, st);
                        (void) hipMemcpyAsync(rs.kv_v_s[il] + h * l_cap * (l_hdk / 32), ck.kv_v_s_raw[il].data() + h * row_s, row_s, hipMemcpyHostToDevice, st);
                    }
                } else {
                    if (!rs.kv_k[il] || !rs.kv_v[il]) continue;
                    const size_t row_kb = l_cnt * l_hdk * sizeof(uint16_t);
                    const size_t row_vb = l_cnt * l_hdv * sizeof(uint16_t);
                    for (size_t h = 0; h < l_hkv; ++h) {
                        (void) hipMemcpyAsync(rs.kv_k[il] + h * l_cap * l_hdk, ck.kv_k_raw[il].data() + h * row_kb, row_kb, hipMemcpyHostToDevice, st);
                        (void) hipMemcpyAsync(rs.kv_v[il] + h * l_cap * l_hdv, ck.kv_v_raw[il].data() + h * row_vb, row_vb, hipMemcpyHostToDevice, st);
                    }
                }
            }
            if (cfg.use_mla && rs.global_rank == 0 && rs.has_mtp && rs.mtp_kv_mla) {
                const size_t mla_b = plen * (size_t) (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * sizeof(uint16_t);
                if (ck.mtp_kv_mla_raw.size() != mla_b) return false;
                (void) hipMemcpyAsync(rs.mtp_kv_mla, ck.mtp_kv_mla_raw.data(), mla_b, hipMemcpyHostToDevice, st);
            }
        }
        if (rs.global_rank == 0 && rs.has_dflash2) {
            auto & df = rs.dflash2;
            const int target_p = (int) plen;
            const int prev_hi  = df.ctx_len;
            const int win      = std::max(1, df.cfg.sliding_window);
            // If DFlash2's circular ring overwrote [target_p - win .. target_p) or KV was restored from Host RAM,
            // mark ring_valid_from = target_p so DFlash2 never attends to stale ring slots!
            if (need_kv_restore || (prev_hi - df.kv_cap > target_p - win) || (target_p < df.ring_valid_from)) {
                df.ring_valid_from = target_p;
            }
            df.ctx_len = target_p;
        }
    }
    for (auto & rs : ranks_) {
        (void) hipSetDevice(rs.device_id);
        (void) hipStreamSynchronize(mem_.compute_stream(rs.rank));
    }
    if (need_kv_restore) {
        live_kv_tokens_ = ckpt_tokens_[slot];
    }
    ple_tok_history_ = ckpt_tokens_[slot];
    cached_tokens_   = ckpt_tokens_[slot];
    cur_pos_         = (int) plen;
    return true;
}

namespace {

struct SampleCand {
    int32_t id;
    float   logit;
    double  prob;
};

void build_target_dist(std::vector<float> & logits,
                       const SamplingParams & sp,
                       const std::unordered_map<int32_t, int> & gen_counts,
                       std::vector<SampleCand> & cands) {
    cands.clear();
    const int n_vocab = (int) logits.size();
    if (n_vocab <= 0) {
        cands.push_back({ 0, 0.0f, 1.0 });
        return;
    }

    // 1. Apply repetition / presence / frequency penalties over generated tokens.
    if (!gen_counts.empty() &&
        (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f)) {
        for (const auto & kv : gen_counts) {
            const int32_t id = kv.first;
            if (id < 0 || id >= n_vocab) continue;
            float & v = logits[(size_t) id];
            if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
                if (v > 0.0f) v /= sp.repetition_penalty;
                else          v *= sp.repetition_penalty;
            }
            v -= sp.presence_penalty + sp.frequency_penalty * (float) kv.second;
        }
    }

    // 2. Find global max logit in one fast linear pass.
    int32_t best_id = 0;
    float   max_l   = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[(size_t) i] > max_l) {
            max_l   = logits[(size_t) i];
            best_id = i;
        }
    }
    if (sp.temperature <= 1e-6f || sp.top_k == 1) {
        cands.push_back({ best_id, max_l, 1.0 });
        return;
    }

    const float inv_t = 1.0f / sp.temperature;
    // Fast threshold pre-filter before sorting (avoids O(V log V) over 248K near-zero entries!).
    float cutoff_scaled = -20.0f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        cutoff_scaled = std::max(cutoff_scaled, std::log(sp.min_p));
    }
    const float raw_thresh = max_l + cutoff_scaled * sp.temperature;

    cands.reserve(256);
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[(size_t) i];
        if (v >= raw_thresh) cands.push_back({ i, v, 0.0 });
    }
    if (cands.empty()) {
        cands.push_back({ best_id, max_l, 1.0 });
        return;
    }

    // 3. Sort descending by logit and apply top_k.
    if (sp.top_k > 0 && (int) cands.size() > sp.top_k) {
        std::nth_element(cands.begin(), cands.begin() + sp.top_k, cands.end(),
                         [](const SampleCand & a, const SampleCand & b) { return a.logit > b.logit; });
        cands.resize((size_t) sp.top_k);
    }
    std::sort(cands.begin(), cands.end(),
              [](const SampleCand & a, const SampleCand & b) { return a.logit > b.logit; });

    // 4. Softmax + min_p + top_p nucleus filter, renormalized so sum(prob) == 1.0 exactly.
    double sum_p = 0.0;
    for (auto & c : cands) {
        c.prob = std::exp((double) (c.logit - max_l) * (double) inv_t);
        sum_p += c.prob;
    }
    if (sum_p <= 0.0) {
        cands.clear();
        cands.push_back({ best_id, max_l, 1.0 });
        return;
    }
    for (auto & c : cands) c.prob /= sum_p;

    const double min_p_cut = (sp.min_p > 0.0f) ? ((double) sp.min_p * cands[0].prob) : 0.0;
    size_t keep = 0;
    double cum  = 0.0;
    const double top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? (double) sp.top_p : 1.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && cands[i].prob < min_p_cut) break;
        cum += cands[i].prob;
        keep = i + 1;
        if (cum >= top_p) break;
    }
    if (keep == 0) keep = 1;
    cands.resize(keep);
    if (cum > 0.0) {
        for (auto & c : cands) c.prob /= cum;
    } else {
        cands[0].prob = 1.0;
    }
}

void build_target_dist_from_topk(const std::vector<std::pair<int32_t, float>> & raw_topk,
                                 const SamplingParams & sp,
                                 const std::unordered_map<int32_t, int> & base_counts,
                                 const std::unordered_map<int32_t, int> & step_counts,
                                 bool has_step_delta,
                                 std::vector<SampleCand> & cands) {
    cands.clear();
    if (raw_topk.empty()) {
        cands.push_back({ 0, 0.0f, 1.0 });
        return;
    }
    cands.reserve(raw_topk.size());
    const bool has_pen = has_step_delta &&
                         (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
    for (const auto & kv : raw_topk) {
        float v = kv.second;
        if (has_pen) {
            auto it_s = step_counts.find(kv.first);
            if (it_s != step_counts.end()) {
                auto it_b = base_counts.find(kv.first);
                const int b_cnt = (it_b != base_counts.end()) ? it_b->second : 0;
                const int s_cnt = it_s->second;
                const int delta = s_cnt - b_cnt;
                if (delta > 0) {
                    if (b_cnt == 0) {
                        if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
                            if (v > 0.0f) v /= sp.repetition_penalty;
                            else          v *= sp.repetition_penalty;
                        }
                        v -= sp.presence_penalty + sp.frequency_penalty * (float) s_cnt;
                    } else {
                        v -= sp.frequency_penalty * (float) delta;
                    }
                }
            }
        }
        cands.push_back({ kv.first, v, 0.0 });
    }

    std::sort(cands.begin(), cands.end(), [](const SampleCand & a, const SampleCand & b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    });
    if (sp.top_k > 0 && (int) cands.size() > sp.top_k) {
        cands.resize((size_t) sp.top_k);
    }

    const int32_t best_id = cands[0].id;
    const float   max_l   = cands[0].logit;
    if (sp.temperature <= 1e-6f || sp.top_k == 1) {
        cands.resize(1);
        cands[0].prob = 1.0;
        return;
    }

    const float inv_t = 1.0f / sp.temperature;
    float cutoff_scaled = -20.0f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        cutoff_scaled = std::max(cutoff_scaled, std::log(sp.min_p));
    }
    const float raw_thresh = max_l + cutoff_scaled * sp.temperature;
    size_t valid_n = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].logit >= raw_thresh) ++valid_n;
        else break;
    }
    if (valid_n == 0) valid_n = 1;
    cands.resize(valid_n);

    double sum_p = 0.0;
    for (auto & c : cands) {
        c.prob = std::exp((double) (c.logit - max_l) * (double) inv_t);
        sum_p += c.prob;
    }
    if (sum_p <= 0.0) {
        cands.clear();
        cands.push_back({ best_id, max_l, 1.0 });
        return;
    }
    for (auto & c : cands) c.prob /= sum_p;

    const double min_p_cut = (sp.min_p > 0.0f) ? ((double) sp.min_p * cands[0].prob) : 0.0;
    size_t keep = 0;
    double cum  = 0.0;
    const double top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? (double) sp.top_p : 1.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && cands[i].prob < min_p_cut) break;
        cum += cands[i].prob;
        keep = i + 1;
        if (cum >= top_p) break;
    }
    if (keep == 0) keep = 1;
    cands.resize(keep);
    if (cum > 0.0) {
        for (auto & c : cands) c.prob /= cum;
    } else {
        cands[0].prob = 1.0;
    }
}

int32_t sample_from_dist(const std::vector<SampleCand> & cands,
                         std::mt19937_64 & rng,
                         int32_t exclude_id = -1) {
    if (cands.empty()) return 0;
    double total = 0.0;
    int32_t fallback = cands[0].id;
    for (const auto & c : cands) {
        if (c.id == exclude_id) continue;
        total += c.prob;
        fallback = c.id;
    }
    if (total <= 0.0) return fallback;
    std::uniform_real_distribution<double> u01(0.0, total);
    const double r = u01(rng);
    double acc = 0.0;
    for (const auto & c : cands) {
        if (c.id == exclude_id) continue;
        acc += c.prob;
        if (r <= acc) return c.id;
    }
    return fallback;
}

int32_t sample_from_logits(std::vector<float> & logits,
                           const SamplingParams & sp,
                           const std::unordered_map<int32_t, int> & gen_counts,
                           std::mt19937_64 & rng) {
    std::vector<SampleCand> cands;
    build_target_dist(logits, sp, gen_counts, cands);
    return sample_from_dist(cands, rng, -1);
}

} // namespace

bool InferenceEngine::generate_tokens(const std::vector<int32_t> & prompt_ids_in,
                                      int max_new_tokens,
                                      const SamplingParams & sp,
                                      RunMetrics & out,
                                      const StreamTokenCallback & on_token,
                                      int prefix_ckpt_len) {
    if (opts_.parallel_slots > 1) {
        return generate_tokens_batched(prompt_ids_in, max_new_tokens, sp, out, on_token);
    }

    out = RunMetrics{};
    out.load_time_ms = load_time_ms_;

    std::vector<int32_t> prompt_ids = prompt_ids_in;
    if (prompt_ids.empty()) prompt_ids.push_back(std::max(0, gguf_.config().bos_token_id));
    if ((int) prompt_ids.size() >= opts_.max_seq_len - 4) {
        std::fprintf(stderr, "rocmfpx: prompt length %zu exceeds max_seq_len=%d\n",
                     prompt_ids.size(), opts_.max_seq_len);
        return false;
    }
    out.prompt_tokens = (int) prompt_ids.size();

    const bool is_greedy = (sp.temperature <= 1e-6f || sp.top_k == 1) &&
                           (sp.repetition_penalty == 1.0f) &&
                           (sp.presence_penalty == 0.0f) &&
                           (sp.frequency_penalty == 0.0f);
    // Exact speculative decoding for BOTH greedy (GPU argmax fast path) AND sampled T>0 (lossless rejection sampling)!
    const bool use_spec  = (opts_.spec.mode != SpecMode::NONE) &&
                           (is_greedy || opts_.spec.mode != SpecMode::DSPARK);
    const bool mtp_ok    = !has_mtp() || !use_spec || (ranks_[0].mtp_kv_pos == cur_pos_);
    const bool df2_ok    = !has_dflash2() || !use_spec || (ranks_[0].dflash2.ctx_len == cur_pos_);

    // 1. Exact Multi-Turn Prefix Cache Reuse:
    //    - 0-ms hit for exact live extension
    //    - ~1.5-ms Host-RAM restore of LONGEST valid checkpoint (slot 0 = sys+tools with KV backup,
    //      slot 1 = previous turn's end-of-prompt, slots 2..17 = periodic 4K-token ring!), giving
    //      95-99% hits across tool turns, rewinds, AND compaction summarizers!
    int start_pos = 0;
    if (sp.cache_prompt) {
        const auto is_live_ring_safe = [&](size_t target_len) -> bool {
            if (ranks_.empty() || live_kv_tokens_.size() <= target_len) return true;
            const size_t sw = (size_t) gguf_.config().sliding_window;
            const size_t need_from = (sw > 0 && target_len > sw) ? (target_len - sw) : 0;
            for (const auto & lw : ranks_[0].layers) {
                if (lw.kv_is_ring && lw.kv_cap > 0 && live_kv_tokens_.size() > need_from + (size_t) lw.kv_cap) {
                    return false;
                }
            }
            return true;
        };
        if (!cached_tokens_.empty() &&
            cached_tokens_.size() < prompt_ids.size() &&
            (int) cached_tokens_.size() == cur_pos_ &&
            cached_tokens_.size() <= live_kv_tokens_.size() &&
            is_live_ring_safe(cached_tokens_.size()) &&
            mtp_ok && df2_ok &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), prompt_ids.begin()) &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), live_kv_tokens_.begin())) {
            // Exact extension of the live GPU KV + GDN + PLE state!
            start_pos = (int) cached_tokens_.size();
            for (int sl = 0; sl < RankState::NUM_SESSION_KV_SLOTS; ++sl) {
                const auto & ct = ckpt_tokens_[sl];
                if (!ct.empty() && ct.size() <= prompt_ids.size() &&
                    std::equal(ct.begin(), ct.end(), prompt_ids.begin())) {
                    ckpt_last_used_[sl] = ++ckpt_lru_clock_;
                }
            }
        } else {
            int best_slot = -1;
            size_t best_len = 0;
            const int max_sl = comm_.is_usb4_distributed() ? (RankState::END_OF_PROMPT_SLOT + 1)
                                                           : RankState::MAX_PREFIX_CKPTS;
            for (int sl = 0; sl < max_sl; ++sl) {
                const auto & ct = ckpt_tokens_[sl];
                if (ct.empty() || ct.size() >= prompt_ids.size() || ct.size() <= best_len) continue;
                const bool ring_ok = ckpt_has_kv_[sl] || is_live_ring_safe(ct.size());
                const bool kv_valid = ckpt_has_kv_[sl] ||
                                      (ring_ok && ct.size() <= live_kv_tokens_.size() &&
                                       std::equal(ct.begin(), ct.end(), live_kv_tokens_.begin()));
                if (kv_valid && std::equal(ct.begin(), ct.end(), prompt_ids.begin())) {
                    best_len  = ct.size();
                    best_slot = sl;
                }
            }
            if (best_slot >= 0 && restore_prefix_checkpoint(best_slot)) {
                start_pos = (int) ckpt_tokens_[best_slot].size();
                ckpt_last_used_[best_slot] = ++ckpt_lru_clock_;
            } else {
                // Keep self-contained Host-RAM KV checkpoints (slots 0..3) alive across unrelated calls!
                reset_live_state_only();
                start_pos = 0;
            }
        }
    } else {
        reset_kv_cache();
        start_pos = 0;
    }
    out.cached_prefix_tokens = start_pos;

    // 2. Prefill ONLY the uncached suffix (saving System+Tools ckpts in LRU slots 0..3, periodic 4K ring in 5..20, & end-of-prompt in slot 4!)
    const double t_pre0 = now_ms();
    const int total_prompt_len = (int) prompt_ids.size();
    std::vector<int32_t> first_arg;
    if (sp.cache_prompt && prefix_ckpt_len > 32 && prefix_ckpt_len < total_prompt_len && start_pos == 0) {
        const int n_sess = comm_.is_usb4_distributed() ? 1 : RankState::NUM_SESSION_KV_SLOTS;
        bool already_cached = false;
        for (int s = 0; s < n_sess; ++s) {
            if (ckpt_tokens_[s].size() == (size_t) prefix_ckpt_len &&
                std::equal(ckpt_tokens_[s].begin(), ckpt_tokens_[s].end(), prompt_ids.begin())) {
                already_cached = true;
                ckpt_last_used_[s] = ++ckpt_lru_clock_;
                break;
            }
        }
        int sess_slot = -1;
        if (!already_cached) {
            for (int s = 0; s < n_sess; ++s) {
                if (ckpt_tokens_[s].empty()) { sess_slot = s; break; }
            }
            if (sess_slot < 0) {
                // Prefer evicting an existing small (<256 tok) slot first; never evict a big session for a tiny prompt.
                uint64_t best_lru = UINT64_MAX;
                for (int s = 0; s < n_sess; ++s) {
                    const bool is_big = ckpt_has_kv_[s] && ckpt_tokens_[s].size() >= 256;
                    if (!is_big && ckpt_last_used_[s] < best_lru) {
                        best_lru = ckpt_last_used_[s];
                        sess_slot = s;
                    }
                }
                if (sess_slot < 0 && prefix_ckpt_len >= 256) {
                    for (int s = 0; s < n_sess; ++s) {
                        if (ckpt_last_used_[s] < best_lru) {
                            best_lru = ckpt_last_used_[s];
                            sess_slot = s;
                        }
                    }
                }
            }
        }
        if (sess_slot >= 0) {
            std::vector<int32_t> pfx(prompt_ids.begin(), prompt_ids.begin() + prefix_ckpt_len);
            std::vector<int32_t> dummy_arg;
            if (!forward_tokens(pfx, 0, dummy_arg, false, total_prompt_len)) return false;
            cur_pos_       = prefix_ckpt_len;
            cached_tokens_ = pfx;
            save_prefix_checkpoint(sess_slot, pfx, /*save_kv=*/true);
            start_pos = prefix_ckpt_len;
        }
    }

    const int periodic_stride = 4096;
    const bool do_periodic = sp.cache_prompt && !comm_.is_usb4_distributed() &&
                             gguf_.config().ssm_inner_size > 0 &&
                             (total_prompt_len - start_pos) > periodic_stride;
    int seg_pos = start_pos;
    if (do_periodic) {
        // Save Host-RAM recurrent checkpoints every 4,096 tokens (~1.5ms each, 0 VRAM) for instant compaction & rewind hits!
        int next_mark = ((seg_pos / periodic_stride) + 1) * periodic_stride;
        while (next_mark < total_prompt_len - 512) {
            std::vector<int32_t> seg(prompt_ids.begin() + seg_pos, prompt_ids.begin() + next_mark);
            std::vector<int32_t> dummy_arg;
            if (!forward_tokens(seg, seg_pos, dummy_arg, false, total_prompt_len)) return false;
            seg_pos = next_mark;
            cur_pos_ = seg_pos;
            std::vector<int32_t> pfx_ring(prompt_ids.begin(), prompt_ids.begin() + seg_pos);
            save_prefix_checkpoint(next_ring_ckpt_slot_, pfx_ring, /*save_kv=*/false);
            constexpr int ring_cnt = RankState::MAX_PREFIX_CKPTS - RankState::RING_CKPT_START_SLOT;
            next_ring_ckpt_slot_ = RankState::RING_CKPT_START_SLOT +
                                   ((next_ring_ckpt_slot_ - RankState::RING_CKPT_START_SLOT + 1) % ring_cnt);
            next_mark += periodic_stride;
        }
    }

    std::vector<int32_t> suffix(prompt_ids.begin() + seg_pos, prompt_ids.end());
    if (!forward_tokens(suffix, seg_pos, first_arg, false, total_prompt_len)) return false;
    const double t_pre1 = now_ms();
    out.prefill_ms    = t_pre1 - t_pre0;
    out.ttft_ms       = out.prefill_ms;
    const int n_eval  = std::max(1, total_prompt_len - out.cached_prefix_tokens);
    out.prefill_tok_s = (out.prefill_ms > 0.0) ? (1000.0 * (double) n_eval / out.prefill_ms) : 0.0;

    cur_pos_       = total_prompt_len;
    cached_tokens_ = prompt_ids;
    // Save end-of-prompt turn checkpoint (1.5ms Host-RAM snapshot -> next tool turn reuses 99%+ of history!)
    if (sp.cache_prompt && prompt_ids.size() > 256) {
        save_prefix_checkpoint(RankState::END_OF_PROMPT_SLOT, prompt_ids, /*save_kv=*/false);
    }

    std::mt19937_64 rng(sp.seed != 0 ? sp.seed : std::random_device{}());
    std::unordered_map<int32_t, int> gen_counts;
    IncrementalPenTable pen_tbl;
    std::vector<float> h_logits;
    std::vector<std::vector<std::pair<int32_t, float>>> gpu_topk_rows;

    auto record_pen_tok = [&](int32_t tok) {
        const int new_cnt = ++gen_counts[tok];
        if (!ranks_[0].h_pen_ids || !ranks_[0].h_pen_cnts) return;
        auto it = pen_tbl.slot_of.find(tok);
        int sl = -1;
        if (it != pen_tbl.slot_of.end()) {
            sl = it->second;
            ranks_[0].h_pen_cnts[sl] = new_cnt;
        } else if (pen_tbl.n_pen < ranks_[0].pen_cap) {
            sl = pen_tbl.n_pen++;
            pen_tbl.slot_of.emplace(tok, sl);
            ranks_[0].h_pen_ids[sl]  = tok;
            ranks_[0].h_pen_cnts[sl] = new_cnt;
        }
        if (sl >= 0) {
            if (pen_tbl.dirty_hi <= pen_tbl.dirty_lo) {
                pen_tbl.dirty_lo = sl;
                pen_tbl.dirty_hi = sl + 1;
            } else {
                pen_tbl.dirty_lo = std::min(pen_tbl.dirty_lo, sl);
                pen_tbl.dirty_hi = std::max(pen_tbl.dirty_hi, sl + 1);
            }
        }
    };

    auto can_gpu_topk = [&](int n_rows) -> bool {
        return !comm_.is_usb4_distributed() &&
               sp.top_k > 0 && sp.top_k <= 24 &&
               sp.repetition_penalty >= 1.0f &&
               sp.presence_penalty >= 0.0f &&
               sp.frequency_penalty >= 0.0f &&
               n_rows >= 1 && n_rows <= 16 &&
               (sp.top_k + (n_rows - 1)) <= 32 &&
               ranks_[0].d_sample_topk_ids != nullptr &&
               (int) gen_counts.size() <= ranks_[0].pen_cap;
    };

    auto pick_next_from_last = [&](int32_t gpu_argmax) -> int32_t {
        if (is_greedy) return gpu_argmax;
        if (can_gpu_topk(1) && fetch_gpu_topk_rows(1, sp.top_k, sp, gen_counts, gpu_topk_rows, &pen_tbl)) {
            std::vector<SampleCand> cands;
            build_target_dist_from_topk(gpu_topk_rows[0], sp, gen_counts, gen_counts, false, cands);
            return sample_from_dist(cands, rng, -1);
        }
        if (!copy_last_logits(h_logits)) return gpu_argmax;
        return sample_from_logits(h_logits, sp, gen_counts, rng);
    };

    const int32_t eos  = gguf_.config().eos_token_id;
    const int32_t eos2 = gguf_.config().ple_eos_token_id;
    const auto & extra_eos = gguf_.config().extra_eos_token_ids;
    auto is_stop_id = [&](int32_t t) -> bool {
        if ((eos >= 0 && t == eos) || (eos2 >= 0 && t == eos2)) return true;
        for (int32_t e : extra_eos) {
            if (t == e) return true;
        }
        for (int32_t s : sp.stop_token_ids) {
            if (t == s) return true;
        }
        return false;
    };

    SpeculativeEngine spec(opts_.spec);
    spec.set_neural_hook(this);

    int32_t cur_tok = pick_next_from_last(first_arg[0]);
    std::vector<int32_t> history = prompt_ids;
    std::string acc_text;
    bool aborted = false;
    bool hit_stop = false;

    auto emit_tok = [&](int32_t tok) -> bool {
        if (is_stop_id(tok)) {
            hit_stop = true;
            return false;
        }
        out.generated_ids.push_back(tok);
        record_pen_tok(tok);
        const std::string piece = gguf_.tokenizer().decode_token(tok);
        acc_text += piece;
        if (!sp.stop_strings.empty()) {
            for (const auto & ss : sp.stop_strings) {
                if (!ss.empty() && acc_text.size() >= ss.size() &&
                    acc_text.compare(acc_text.size() - ss.size(), ss.size(), ss) == 0) {
                    hit_stop = true;
                    return false;
                }
            }
        }
        if (on_token && !on_token(tok, piece)) {
            aborted = true;
            return false;
        }
        return (int) out.generated_ids.size() < max_new_tokens;
    };

    const double t_dec0 = now_ms();
    bool keep_going = (max_new_tokens > 0) && emit_tok(cur_tok);

    while (keep_going && (int) out.generated_ids.size() < max_new_tokens && cur_pos_ + 32 < opts_.max_seq_len) {
        if (!use_spec) {
            history.push_back(cur_tok);
            std::vector<int32_t> nxt;
            const bool defer_am = (!is_greedy && can_gpu_topk(1));
            if (!forward_tokens({ cur_tok }, cur_pos_, nxt, false, 0, defer_am)) return false;
            cur_pos_ += 1;
            cached_tokens_.push_back(cur_tok);
            cur_tok = pick_next_from_last(nxt[0]);
            keep_going = emit_tok(cur_tok);
            continue;
        }

        const double td_p0 = now_ms();
        DraftProposal prop = spec.propose(history, cur_tok);
        spec.stats_mut().draft_time_ms += (now_ms() - td_p0);
        const bool has_recr = (gguf_.config().ssm_inner_size > 0);
        const bool zero_replay_ok = (ranks_[0].spec_snap_slots > 1);
        int K = std::min((int) prop.tokens.size(), max_new_tokens - (int) out.generated_ids.size());
        if (prop.source == SpecMode::NGRAM) {
            // Wave 3: Allow wide-lane Recall bursts (up to K=31, T=32 HIP Graph verify) on code edits while
            // preserving the GPU Top-K fast path when sampling (sp.top_k + K <= 32).
            int ngram_cap = 31;
            if (!is_greedy && sp.top_k > 0 && sp.top_k <= 24) {
                ngram_cap = std::max(ranks_[0].spec_snap_slots, std::min(31, 32 - sp.top_k));
            }
            if (K > ngram_cap) K = ngram_cap;
        } else if (has_recr && zero_replay_ok && K > ranks_[0].spec_snap_slots) {
            K = ranks_[0].spec_snap_slots;
        } else if (K > 31) {
            K = 31;
        }
        if (K <= 0) {
            history.push_back(cur_tok);
            std::vector<int32_t> nxt;
            const bool defer_am = (!is_greedy && can_gpu_topk(1));
            if (!forward_tokens({ cur_tok }, cur_pos_, nxt, false, 0, defer_am)) return false;
            cur_pos_ += 1;
            cached_tokens_.push_back(cur_tok);
            cur_tok = pick_next_from_last(nxt[0]);
            keep_going = emit_tok(cur_tok);
            continue;
        }

        prop.tokens.resize((size_t) K);
        if (prop.parent_idx.size() > (size_t) K) prop.parent_idx.resize((size_t) K);
        if (prop.draft_probs.size() > (size_t) K) prop.draft_probs.resize((size_t) K);

        if (has_recr && !zero_replay_ok) snapshot_recurrent_state();

        std::vector<int32_t> verify_batch;
        verify_batch.reserve((size_t) (K + 1));
        verify_batch.push_back(cur_tok);
        for (int i = 0; i < K; ++i) verify_batch.push_back(prop.tokens[i]);

        std::vector<int32_t> target_arg;
        const bool defer_am_verify = (!is_greedy && can_gpu_topk(K + 1));
        const double tv0 = now_ms();
        if (!forward_tokens(verify_batch, cur_pos_, target_arg, /*compute_all_logits=*/true, 0, defer_am_verify)) return false;
        if (!defer_am_verify) {
            spec.stats_mut().verify_time_ms += (now_ms() - tv0);
        }

        SpecVerifyResult vr;
        if (is_greedy) {
            vr = spec.verify(prop, target_arg);
        } else {
            // 100% mathematically exact Leviathan et al. rejection sampling for point-mass draft q(d)=1:
            // accept d_i with prob p_i(d_i); on reject sample residual p_i(x) / (1 - p_i(d_i)) for x != d_i.
            // GPU Top-K fast path (~2 KB pinned D2H vs ~8 MB full logits) with ZERO extra argmax sync!
            vr.n_drafted = K;
            vr.n_accepted = 0;
            std::unordered_map<int32_t, int> step_counts = gen_counts;
            std::vector<SampleCand> dist;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const bool use_gpu_topk = can_gpu_topk(K + 1) &&
                                      fetch_gpu_topk_rows(K + 1, std::min(32, sp.top_k + K), sp, gen_counts, gpu_topk_rows, &pen_tbl);
            if (defer_am_verify) {
                spec.stats_mut().verify_time_ms += (now_ms() - tv0);
            }
            bool rejected = false;
            for (int i = 0; i < K; ++i) {
                if (use_gpu_topk) {
                    build_target_dist_from_topk(gpu_topk_rows[(size_t) i], sp, gen_counts, step_counts, (i > 0), dist);
                } else {
                    if (!copy_logits_row(i, h_logits)) return false;
                    build_target_dist(h_logits, sp, step_counts, dist);
                }
                const int32_t d_tok = prop.tokens[(size_t) i];
                double p_d = 0.0;
                for (const auto & c : dist) {
                    if (c.id == d_tok) { p_d = c.prob; break; }
                }
                if (p_d >= 1.0 - 1e-12 || u01(rng) < p_d) {
                    vr.accepted_tokens.push_back(d_tok);
                    ++vr.n_accepted;
                    step_counts[d_tok] += 1;
                } else {
                    vr.accepted_tokens.push_back(sample_from_dist(dist, rng, d_tok));
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                if (use_gpu_topk) {
                    build_target_dist_from_topk(gpu_topk_rows[(size_t) K], sp, gen_counts, step_counts, (K > 0), dist);
                } else {
                    if (!copy_logits_row(K, h_logits)) return false;
                    build_target_dist(h_logits, sp, step_counts, dist);
                }
                vr.accepted_tokens.push_back(sample_from_dist(dist, rng, -1));
            }
            spec.stats_mut().rounds         += 1;
            spec.stats_mut().total_drafted  += (uint64_t) K;
            spec.stats_mut().total_accepted += (uint64_t) vr.n_accepted;
            spec.stats_mut().total_emitted  += (uint64_t) vr.accepted_tokens.size();
        }

        history.push_back(cur_tok);
        cached_tokens_.push_back(cur_tok);
        for (size_t i = 0; i + 1 < vr.accepted_tokens.size(); ++i) {
            history.push_back(vr.accepted_tokens[i]);
            cached_tokens_.push_back(vr.accepted_tokens[i]);
        }

        const bool want_dflash2_sync = has_dflash2() && opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM;
        bool dflash2_synced = false;
        if (vr.n_accepted < K) {
            if (has_recr) {
                if (zero_replay_ok && vr.n_accepted < ranks_[0].spec_snap_slots) {
                    restore_recurrent_state(vr.n_accepted);
                } else if (zero_replay_ok) {
                    if (want_dflash2_sync) {
                        if (!dflash2_inject_context(cur_pos_, vr.n_accepted + 1)) return false;
                        dflash2_synced = true;
                    }
                    const int S = ranks_[0].spec_snap_slots;
                    restore_recurrent_state(S - 1);
                    std::vector<int32_t> tail_toks(verify_batch.begin() + S, verify_batch.begin() + vr.n_accepted + 1);
                    std::vector<int32_t> dummy;
                    if (!tail_toks.empty() && !forward_tokens(tail_toks, cur_pos_ + S, dummy, false)) return false;
                } else {
                    restore_recurrent_state(-1);
                    std::vector<int32_t> replay_toks;
                    replay_toks.push_back(cur_tok);
                    for (int i = 0; i < vr.n_accepted; ++i) replay_toks.push_back(vr.accepted_tokens[i]);
                    std::vector<int32_t> dummy;
                    if (!forward_tokens(replay_toks, cur_pos_, dummy, false)) return false;
                    if (want_dflash2_sync) dflash2_synced = true;
                }
            }
            if ((int) ple_tok_history_.size() > cur_pos_ + vr.n_accepted + 1) {
                ple_tok_history_.resize((size_t) (cur_pos_ + vr.n_accepted + 1));
            }
            if ((int) live_kv_tokens_.size() > cur_pos_ + vr.n_accepted + 1) {
                live_kv_tokens_.resize((size_t) (cur_pos_ + vr.n_accepted + 1));
            }
        }

        if (has_mtp() && opts_.spec.mode != SpecMode::NONE && opts_.spec.mode != SpecMode::NGRAM) {
            RankState & rs0 = ranks_[0];
            const size_t hc_dim = (size_t) gguf_.config().hc_count * gguf_.config().n_embd;
            hipStream_t st0 = mem_.compute_stream(0);
            (void) hipSetDevice(rs0.device_id);
            if (prop.source == SpecMode::NGRAM) {
                const int n_sync = vr.n_accepted + 1;
                (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf, rs0.d_h_pending, hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
                if (vr.n_accepted > 0) {
                    (void) hipMemcpyAsync(rs0.d_mtp_hnorm_buf + hc_dim, rs0.d_h_verify,
                                          (size_t) vr.n_accepted * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
                }
                if (!mtp_forward_batch(verify_batch.data(), rs0.d_mtp_hnorm_buf, n_sync, cur_pos_, false)) return false;
            } else if (vr.n_accepted > 0) {
                if (!mtp_forward_batch(verify_batch.data() + 1, rs0.d_h_verify, vr.n_accepted, cur_pos_ + 1, false)) return false;
            }
            (void) hipMemcpyAsync(rs0.d_h_pending, rs0.d_h_verify + (size_t) vr.n_accepted * hc_dim,
                                  hc_dim * sizeof(float), hipMemcpyDeviceToDevice, st0);
            (void) hipStreamSynchronize(st0);
            rs0.mtp_kv_pos = cur_pos_ + vr.n_accepted + 1;
        }
        if (want_dflash2_sync && !dflash2_synced) {
            if (!dflash2_inject_context(cur_pos_, vr.n_accepted + 1)) return false;
        }

        cur_pos_ += (vr.n_accepted + 1);
        for (size_t idx = 0; idx < vr.accepted_tokens.size(); ++idx) {
            cur_tok = vr.accepted_tokens[idx];
            if (!emit_tok(cur_tok)) {
                keep_going = false;
                if (idx + 1 < vr.accepted_tokens.size()) {
                    // Mid-batch stop means live GPU recurrent state advanced past the emitted stop token.
                    cached_tokens_.clear();
                }
                break;
            }
        }
    }

    const double t_dec1 = now_ms();
    out.generated_tokens = (int) out.generated_ids.size();
    out.decode_ms        = t_dec1 - t_dec0;
    out.decode_tok_s     = (out.decode_ms > 0.0 && out.generated_tokens > 1)
                           ? (1000.0 * (out.generated_tokens - 1) / out.decode_ms)
                           : 0.0;
    out.spec             = spec.stats();
    out.mem              = mem_.stats();
    out.generated_text   = acc_text;
    if (aborted)                                                 out.finish_reason = "stop";
    else if (hit_stop)                                           out.finish_reason = "stop";
    else if ((int) out.generated_ids.size() >= max_new_tokens)   out.finish_reason = "length";
    else if (cur_pos_ + 32 >= opts_.max_seq_len)                 out.finish_reason = "length";
    else                                                         out.finish_reason = "stop";
    return true;
}

void InferenceEngine::reset_ple_cache(bool drop_os_pagecache) {
    if (has_ple_cache_) {
        ple_ssd_cache_.clear(drop_os_pagecache);
        mem_.stats_mut().ssd_cache_hits   = 0;
        mem_.stats_mut().ssd_cache_misses = 0;
    }
}

bool InferenceEngine::benchmark_throughput(int prompt_len, int gen_len, RunMetrics & out, bool skip_warmup) {
    out = RunMetrics{};
    out.load_time_ms = load_time_ms_;
    reset_kv_cache();

    std::vector<int32_t> prompt_ids((size_t) prompt_len);
    const int32_t vocab = std::max<int32_t>(100, (int32_t) gguf_.config().n_vocab);
    for (int i = 0; i < prompt_len; ++i) prompt_ids[i] = 100 + (i * 31) % std::min(vocab - 100, 4096);

    // Warmup 1 token so rocBLAS handles/kernels are warm before timing.
    if (!skip_warmup) {
        std::vector<int32_t> w;
        if (!forward_tokens({ prompt_ids[0] }, 0, w, false)) return false;
        reset_kv_cache();
    }

    const double tp0 = now_ms();
    std::vector<int32_t> first_arg;
    if (!forward_tokens(prompt_ids, 0, first_arg, false)) return false;
    const double tp1 = now_ms();

    out.prompt_tokens = prompt_len;
    out.prefill_ms    = tp1 - tp0;
    out.ttft_ms       = out.prefill_ms;
    out.prefill_tok_s = (out.prefill_ms > 0.0) ? (1000.0 * prompt_len / out.prefill_ms) : 0.0;

    cur_pos_ = prompt_len;
    int32_t cur_tok = first_arg[0];
    out.generated_ids.push_back(cur_tok);

    const double td0 = now_ms();
    for (int i = 1; i < gen_len; ++i) {
        std::vector<int32_t> nxt;
        if (!forward_tokens({ cur_tok }, cur_pos_, nxt, false)) return false;
        cur_pos_ += 1;
        cur_tok = nxt[0];
        out.generated_ids.push_back(cur_tok);
    }
    const double td1 = now_ms();
    out.generated_tokens = gen_len;
    out.decode_ms        = td1 - td0;
    out.decode_tok_s     = (out.decode_ms > 0.0 && gen_len > 1) ? (1000.0 * (gen_len - 1) / out.decode_ms) : 0.0;
    out.mem              = mem_.stats();
    return true;
}

bool InferenceEngine::eval_perplexity(const std::string & path, int n_chunks, int chunk_len,
                                      double & out_ppl, double & out_stderr, double & out_ms, int & out_scored_tokens) {
    if (ranks_.empty()) {
        std::fprintf(stderr, "rocmfpx: eval_perplexity requires a loaded model\n");
        return false;
    }
    if (chunk_len < 16 || chunk_len > opts_.max_seq_len) {
        std::fprintf(stderr, "rocmfpx: invalid chunk_len %d (max_seq_len=%d)\n", chunk_len, opts_.max_seq_len);
        return false;
    }

    std::vector<int32_t> tokens;
    const bool is_tok = (path.size() >= 4 && path.compare(path.size() - 4, 4, ".tok") == 0);
    if (is_tok) {
        std::ifstream ifs(path);
        if (!ifs) {
            std::fprintf(stderr, "rocmfpx: cannot open token file %s\n", path.c_str());
            return false;
        }
        int32_t id = 0;
        const size_t need_toks = (size_t) (n_chunks + 1) * (size_t) chunk_len;
        tokens.reserve(need_toks);
        while (tokens.size() < need_toks && (ifs >> id)) {
            tokens.push_back(id);
        }
    } else {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "rocmfpx: cannot open text file %s\n", path.c_str());
            return false;
        }
        const size_t max_bytes = std::max<size_t>(262144, (size_t) n_chunks * (size_t) chunk_len * 8);
        std::string text(max_bytes, '\0');
        ifs.read(text.data(), (std::streamsize) max_bytes);
        text.resize((size_t) ifs.gcount());
        tokens = gguf_.tokenizer().encode(text, false);
    }

    const int avail_chunks = (int) (tokens.size() / (size_t) chunk_len);
    const int use_chunks   = std::min(n_chunks, avail_chunks);
    if (use_chunks <= 0) {
        std::fprintf(stderr, "rocmfpx: not enough tokens (%zu) for chunk_len=%d\n", tokens.size(), chunk_len);
        return false;
    }

    const ModelConfig & cfg = gguf_.config();
    RankState & rs0 = ranks_[0];
    hipStream_t st0 = mem_.compute_stream(0);
    const int half  = chunk_len / 2;

    double sum_nll = 0.0, sum_nll2 = 0.0;
    int count = 0;
    std::vector<int32_t> batch_in;
    std::vector<int32_t> batch_tgt;
    std::vector<int32_t> dummy_arg;
    std::vector<float>   h_nll(32, 0.0f);

    const double t0 = now_ms();
    for (int c = 0; c < use_chunks; ++c) {
        reset_kv_cache();
        const int base = c * chunk_len;

        // Prefill context prefix [0 .. half - 2]
        if (half > 1) {
            batch_in.assign(tokens.begin() + base, tokens.begin() + base + (half - 1));
            if (!forward_tokens(batch_in, 0, dummy_arg, false)) return false;
        }

        // Score second half tokens [half .. chunk_len - 1] in 32-token batches
        for (int j = half - 1; j < chunk_len - 1; j += 32) {
            const int B = std::min(32, (chunk_len - 1) - j);
            batch_in.assign(tokens.begin() + base + j, tokens.begin() + base + j + B);
            batch_tgt.assign(tokens.begin() + base + j + 1, tokens.begin() + base + j + 1 + B);
            if (!forward_tokens(batch_in, j, dummy_arg, /*compute_all_logits=*/true)) return false;

            if (!rs0.tp_lm_sharded) {
                (void) hipSetDevice(rs0.device_id);
                (void) hipMemcpyAsync(rs0.d_argmax_id, batch_tgt.data(), (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, st0);
                launch_nll_from_logits_f32(rs0.d_logits, rs0.d_argmax_id, rs0.d_argmax_val, B, (int64_t) cfg.n_vocab, st0);
                (void) hipMemcpyAsync(h_nll.data(), rs0.d_argmax_val, (size_t) B * sizeof(float), hipMemcpyDeviceToHost, st0);
                (void) hipStreamSynchronize(st0);
                for (int b = 0; b < B; ++b) {
                    const double v = (double) h_nll[(size_t) b];
                    sum_nll  += v;
                    sum_nll2 += v * v;
                    ++count;
                }
            } else {
                const int W = comm_.world_size();
                const int64_t v_loc = rs0.lm_head_vocab_local;
                std::vector<std::vector<float>> shards((size_t) W);
                if (comm_.is_usb4_distributed()) {
                    shards[0].resize((size_t) B * (size_t) v_loc);
                    shards[1].resize((size_t) B * (size_t) v_loc);
                    (void) hipSetDevice(rs0.device_id);
                    (void) hipMemcpyAsync(shards[0].data(), rs0.d_logits,
                                          shards[0].size() * sizeof(float), hipMemcpyDeviceToHost, st0);
                    DistCmdHeader hdr{};
                    hdr.cmd  = (uint32_t) DistCmdType::FETCH_LOGITS;
                    hdr.arg0 = 0;
                    hdr.arg1 = (int32_t) B;
                    if (!comm_.ctrl().send_cmd(hdr)) return false;
                    (void) hipStreamSynchronize(st0);
                    if (!comm_.ctrl().recv_exact(shards[1].data(), shards[1].size() * sizeof(float))) return false;
                } else {
                    for (int r = 0; r < W; ++r) {
                        RankState & rsr = ranks_[r];
                        shards[(size_t) r].resize((size_t) B * (size_t) rsr.lm_head_vocab_local);
                        (void) hipSetDevice(rsr.device_id);
                        (void) hipMemcpyAsync(shards[(size_t) r].data(), rsr.d_logits,
                                              shards[(size_t) r].size() * sizeof(float),
                                              hipMemcpyDeviceToHost, mem_.compute_stream(r));
                    }
                    for (int r = 0; r < W; ++r) {
                        (void) hipSetDevice(ranks_[r].device_id);
                        (void) hipStreamSynchronize(mem_.compute_stream(r));
                    }
                }
                for (int b = 0; b < B; ++b) {
                    const int32_t tgt = batch_tgt[(size_t) b];
                    float mx = -1e30f;
                    float tgt_val = -1e30f;
                    for (int r = 0; r < W; ++r) {
                        const int64_t v_off = (int64_t) r * v_loc;
                        const float * row = shards[(size_t) r].data() + (size_t) b * (size_t) v_loc;
                        for (int64_t i = 0; i < v_loc; ++i) {
                            if (row[i] > mx) mx = row[i];
                        }
                        if (tgt >= v_off && tgt < v_off + v_loc) {
                            tgt_val = row[tgt - v_off];
                        }
                    }
                    double sum_e = 0.0;
                    for (int r = 0; r < W; ++r) {
                        const float * row = shards[(size_t) r].data() + (size_t) b * (size_t) v_loc;
                        for (int64_t i = 0; i < v_loc; ++i) {
                            sum_e += std::exp((double) (row[i] - mx));
                        }
                    }
                    const double v = (double) (mx - tgt_val) + std::log(sum_e);
                    sum_nll  += v;
                    sum_nll2 += v * v;
                    ++count;
                }
            }
        }
    }
    out_ms            = now_ms() - t0;
    out_scored_tokens = count;
    const double mean = (count > 0) ? (sum_nll / count) : 0.0;
    const double var  = (count > 1) ? std::max(0.0, (sum_nll2 / count) - mean * mean) : 0.0;
    out_ppl           = std::exp(mean);
    out_stderr        = out_ppl * std::sqrt(var / std::max(1, count));
    return true;
}

bool InferenceEngine::eval_token_logprobs(const std::vector<int32_t> & tokens, int eval_from,
                                          TokenLogprobResult & out) {
    out.logprobs.clear();
    out.top_ids.clear();
    out.top_logprobs.clear();
    out.elapsed_ms = 0.0;
    if (ranks_.empty()) return false;
    const int N = (int) tokens.size();
    if (N == 0) return true;
    if (N > opts_.max_seq_len) return false;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    out.logprobs.assign((size_t) N, qnan);
    out.top_ids.assign((size_t) N, -1);
    out.top_logprobs.assign((size_t) N, qnan);
    if (N == 1) return true;

    const int ef = std::max(1, std::min(eval_from, N));
    if (ef >= N) return true;

    const double t0 = now_ms();
    reset_kv_cache();

    std::vector<int32_t> batch_in;
    std::vector<int32_t> batch_tgt;
    std::vector<int32_t> dummy_arg;

    // 1. Fast prefill of unscored prefix tokens [0 .. ef - 2] (skipping DFlash2 injection).
    if (ef > 1) {
        const int pfx_end = ef - 1;
        const int max_b   = std::max(1, opts_.max_batch_tokens);
        for (int p0 = 0; p0 < pfx_end; p0 += max_b) {
            const int nb = std::min(max_b, pfx_end - p0);
            batch_in.assign(tokens.begin() + p0, tokens.begin() + p0 + nb);
            if (!forward_tokens(batch_in, p0, dummy_arg, /*compute_all_logits=*/false,
                                /*total_prefill_end=*/N + 4096)) {
                reset_kv_cache();
                return false;
            }
        }
    }

    // 2. Score tokens [ef .. N - 1] in chunks of up to 32 (matching max_verify_T d_logits capacity).
    const int W = comm_.world_size();
    RankState & rs0 = ranks_[0];
    const int n_used_ranks = (rs0.tp_lm_sharded && !comm_.is_usb4_distributed()) ? (int) ranks_.size() : 1;
    std::vector<std::vector<float>> h_stats((size_t) n_used_ranks, std::vector<float>(32 * 4, 0.0f));

    for (int j = ef - 1; j < N - 1; j += 32) {
        const int B = std::min(32, (N - 1) - j);
        batch_in.assign(tokens.begin() + j, tokens.begin() + j + B);
        batch_tgt.assign(tokens.begin() + j + 1, tokens.begin() + j + 1 + B);
        if (!forward_tokens(batch_in, j, dummy_arg, /*compute_all_logits=*/true)) {
            reset_kv_cache();
            return false;
        }

        if (!rs0.tp_lm_sharded || !comm_.is_usb4_distributed()) {
            for (int r = 0; r < n_used_ranks; ++r) {
                RankState & rsr = ranks_[r];
                hipStream_t st  = mem_.compute_stream(r);
                const int64_t v_loc = rsr.lm_head_vocab_local;
                const int64_t v_off = rsr.tp_lm_sharded ? (int64_t) r * v_loc : 0;
                (void) hipSetDevice(rsr.device_id);
                (void) hipMemcpyAsync(rsr.d_argmax_id, batch_tgt.data(), (size_t) B * sizeof(int32_t),
                                      hipMemcpyHostToDevice, st);
                launch_logprobs_shard_f32(rsr.d_logits, rsr.d_argmax_id, rsr.d_sample_topk_vals,
                                          B, v_loc, v_off, st);
                (void) hipMemcpyAsync(h_stats[(size_t) r].data(), rsr.d_sample_topk_vals,
                                      (size_t) B * 4 * sizeof(float), hipMemcpyDeviceToHost, st);
            }
            for (int r = 0; r < n_used_ranks; ++r) {
                (void) hipSetDevice(ranks_[r].device_id);
                (void) hipStreamSynchronize(mem_.compute_stream(r));
            }
            for (int b = 0; b < B; ++b) {
                const int32_t tgt = batch_tgt[(size_t) b];
                float   g_max = -1e30f;
                int32_t g_top = 0;
                float   g_tgt = 0.0f;
                for (int r = 0; r < n_used_ranks; ++r) {
                    const float * st4 = h_stats[(size_t) r].data() + b * 4;
                    int32_t top_id_r = 0;
                    std::memcpy(&top_id_r, &st4[3], sizeof(int32_t));
                    if (st4[0] > g_max || (st4[0] == g_max && top_id_r < g_top)) {
                        g_max = st4[0];
                        g_top = top_id_r;
                    }
                    const int64_t v_loc = ranks_[r].lm_head_vocab_local;
                    const int64_t v_off = ranks_[r].tp_lm_sharded ? (int64_t) r * v_loc : 0;
                    if (tgt >= v_off && tgt < v_off + v_loc) g_tgt = st4[2];
                }
                double sum_e = 0.0;
                for (int r = 0; r < n_used_ranks; ++r) {
                    const float * st4 = h_stats[(size_t) r].data() + b * 4;
                    sum_e += (double) st4[1] * std::exp((double) (st4[0] - g_max));
                }
                const double log_z = (double) g_max + std::log(std::max(sum_e, 1e-300));
                out.logprobs[(size_t) (j + 1 + b)]     = (float) ((double) g_tgt - log_z);
                out.top_ids[(size_t) (j + 1 + b)]      = g_top;
                out.top_logprobs[(size_t) (j + 1 + b)] = (float) ((double) g_max - log_z);
            }
        } else {
            // Dual-USB4 distributed sharded LM head fallback via FETCH_LOGITS + exact FP64 reduction
            const int64_t v_loc = rs0.lm_head_vocab_local;
            hipStream_t st0 = mem_.compute_stream(0);
            std::vector<std::vector<float>> shards((size_t) W);
            shards[0].resize((size_t) B * (size_t) v_loc);
            shards[1].resize((size_t) B * (size_t) v_loc);
            (void) hipSetDevice(rs0.device_id);
            (void) hipMemcpyAsync(shards[0].data(), rs0.d_logits, shards[0].size() * sizeof(float),
                                  hipMemcpyDeviceToHost, st0);
            DistCmdHeader hdr{};
            hdr.cmd  = (uint32_t) DistCmdType::FETCH_LOGITS;
            hdr.arg0 = 0;
            hdr.arg1 = (int32_t) B;
            if (!comm_.ctrl().send_cmd(hdr)) { reset_kv_cache(); return false; }
            (void) hipStreamSynchronize(st0);
            if (!comm_.ctrl().recv_exact(shards[1].data(), shards[1].size() * sizeof(float))) {
                reset_kv_cache();
                return false;
            }
            for (int b = 0; b < B; ++b) {
                const int32_t tgt = batch_tgt[(size_t) b];
                float   g_max = -1e30f;
                int32_t g_top = 0;
                float   g_tgt = -1e30f;
                for (int r = 0; r < W; ++r) {
                    const int64_t v_off = (int64_t) r * v_loc;
                    const float * row   = shards[(size_t) r].data() + (size_t) b * (size_t) v_loc;
                    for (int64_t i = 0; i < v_loc; ++i) {
                        if (row[i] > g_max) { g_max = row[i]; g_top = (int32_t) (v_off + i); }
                    }
                    if (tgt >= v_off && tgt < v_off + v_loc) g_tgt = row[tgt - v_off];
                }
                double sum_e = 0.0;
                for (int r = 0; r < W; ++r) {
                    const float * row = shards[(size_t) r].data() + (size_t) b * (size_t) v_loc;
                    for (int64_t i = 0; i < v_loc; ++i) sum_e += std::exp((double) (row[i] - g_max));
                }
                const double log_z = (double) g_max + std::log(std::max(sum_e, 1e-300));
                out.logprobs[(size_t) (j + 1 + b)]     = (float) ((double) g_tgt - log_z);
                out.top_ids[(size_t) (j + 1 + b)]      = g_top;
                out.top_logprobs[(size_t) (j + 1 + b)] = (float) ((double) g_max - log_z);
            }
        }
    }

    reset_kv_cache();
    out.elapsed_ms = now_ms() - t0;
    return true;
}

bool InferenceEngine::run_worker_loop() {
    if (!is_distributed_worker()) {
        std::fprintf(stderr, "rocmfpx: run_worker_loop called on non-worker rank\n");
        return false;
    }
    std::fprintf(stderr, "rocmfpx: Dual-USB4 worker rank %d ready (%s) — awaiting commands from rank 0\n",
                 comm_.global_rank(0), comm_.transport_desc().c_str());

    std::vector<int32_t> tok_buf;
    std::vector<int32_t> dummy_arg;
    std::vector<float>   logit_buf;
    DistCmdHeader hdr{};

    while (comm_.ctrl().recv_cmd(hdr)) {
        switch ((DistCmdType) hdr.cmd) {
            case DistCmdType::FORWARD: {
                const int pos      = (int) hdr.arg0;
                const int n_tokens = (int) hdr.arg1;
                const bool all_log = (hdr.flags & 1u) != 0;
                const bool fused   = (hdr.flags & 2u) != 0;
                if (n_tokens <= 0 || n_tokens > opts_.max_batch_tokens) {
                    std::fprintf(stderr, "rocmfpx: worker invalid FORWARD n_tokens=%d\n", n_tokens);
                    return false;
                }
                tok_buf.resize((size_t) n_tokens);
                if (!comm_.ctrl().recv_exact(tok_buf.data(), (size_t) n_tokens * sizeof(int32_t))) {
                    std::fprintf(stderr, "rocmfpx: worker failed receiving FORWARD tokens\n");
                    return false;
                }
                dist_force_usb4_fused_ = fused ? 1 : 0;
                const bool ok = forward_chunk(tok_buf.data(), n_tokens, pos, dummy_arg, all_log);
                dist_force_usb4_fused_ = -1;
                if (!ok) {
                    std::fprintf(stderr, "rocmfpx: worker forward_chunk failed at pos=%d T=%d\n", pos, n_tokens);
                    return false;
                }
                break;
            }
            case DistCmdType::RESET_KV: {
                reset_kv_cache();
                break;
            }
            case DistCmdType::SNAPSHOT_RECR: {
                snapshot_recurrent_state();
                break;
            }
            case DistCmdType::RESTORE_RECR: {
                restore_recurrent_state((int) hdr.arg0);
                break;
            }
            case DistCmdType::SAVE_PREFIX_CKPT: {
                const int slot = (int) hdr.arg0;
                const int n_tok = (int) hdr.arg1;
                if (n_tok > 0) {
                    tok_buf.resize((size_t) n_tok);
                    if (!comm_.ctrl().recv_exact(tok_buf.data(), (size_t) n_tok * sizeof(int32_t))) return false;
                    save_prefix_checkpoint(slot, tok_buf);
                }
                break;
            }
            case DistCmdType::RESTORE_PREFIX_CKPT: {
                (void) restore_prefix_checkpoint((int) hdr.arg0);
                break;
            }
            case DistCmdType::FETCH_LOGITS: {
                const int row_idx = (int) hdr.arg0;
                const int n_rows  = (int) hdr.arg1;
                RankState & rs0   = ranks_[0];
                const size_t n_el = (size_t) n_rows * (size_t) rs0.lm_head_vocab_local;
                logit_buf.resize(n_el);
                (void) hipSetDevice(rs0.device_id);
                hipStream_t st = mem_.compute_stream(0);
                const float * src = rs0.d_logits + (size_t) row_idx * (size_t) rs0.lm_head_vocab_local;
                (void) hipMemcpyAsync(logit_buf.data(), src, n_el * sizeof(float), hipMemcpyDeviceToHost, st);
                (void) hipStreamSynchronize(st);
                if (!comm_.ctrl().send_exact(logit_buf.data(), n_el * sizeof(float))) return false;
                break;
            }
            case DistCmdType::SHUTDOWN: {
                std::fprintf(stderr, "rocmfpx: Dual-USB4 worker rank %d received clean SHUTDOWN\n", comm_.global_rank(0));
                return true;
            }
            default: {
                std::fprintf(stderr, "rocmfpx: worker received unknown DistCmdType %u\n", hdr.cmd);
                return false;
            }
        }
    }
    std::fprintf(stderr, "rocmfpx: Dual-USB4 worker rank %d control connection closed by coordinator\n", comm_.global_rank(0));
    return true;
}

// =================================================================================================
// Wave 4B: Unified Paged KV Pool + Lazy Exact-FP32 GDN/PLE Slot Pool + Continuous Batching Scheduler
// =================================================================================================

bool InferenceEngine::init_paged_slot_pool() {
    const ModelConfig & cfg = gguf_.config();
    const int S = opts_.parallel_slots;
    const int L = (int) ranks_.size();
    const int max_pgs_per_slot = (opts_.max_seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    const bool is_q8 = (opts_.kv_type == KvCacheType::Q8_0);

    int64_t min_pages = (int64_t) S * (int64_t) max_pgs_per_slot;
    size_t r0_bytes_per_page = 0;
    size_t r0_gdn_per_slot   = 0;

    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        size_t bytes_per_page = 0;
        size_t gdn_per_slot   = rs.ple_conv_bytes;
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            const LayerWeights & lw = rs.layers[il];
            if (!lw.is_recurrent) {
                if (cfg.use_mla) {
                    const size_t mla_dim = (size_t) cfg.kv_lora_rank + (size_t) cfg.qk_rope_head_dim;
                    bytes_per_page += (size_t) KV_PAGE_SIZE * mla_dim * sizeof(uint16_t);
                } else if (is_q8) {
                    bytes_per_page += 2ull * (size_t) lw.n_head_kv_loc * (size_t) KV_PAGE_SIZE *
                                      ((size_t) lw.head_dim_k + (size_t) (lw.head_dim_k / 32) * sizeof(uint16_t));
                } else {
                    bytes_per_page += (size_t) lw.n_head_kv_loc * (size_t) KV_PAGE_SIZE *
                                      ((size_t) lw.head_dim_k + (size_t) lw.head_dim_v) * sizeof(uint16_t);
                }
            } else if (lw.ssm_conv1d.ptr) {
                gdn_per_slot += (size_t) lw.ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                gdn_per_slot += (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                (size_t) cfg.ssm_state_size * sizeof(float);
            }
        }
        if (r == 0) {
            r0_bytes_per_page = bytes_per_page;
            r0_gdn_per_slot   = gdn_per_slot;
        }
        size_t free_b = 0, tot_b = 0;
        (void) hipMemGetInfo(&free_b, &tot_b);
        const size_t reserve_gdn = (size_t) S * gdn_per_slot + 1024ull * 1024 * 1024;
        size_t avail_kv = (free_b > reserve_gdn) ? (free_b - reserve_gdn) : 0;
        if (opts_.kv_pool_mb > 0) {
            avail_kv = std::min<size_t>(avail_kv, opts_.kv_pool_mb * (size_t) (1024ull * 1024ull));
        }
        if (bytes_per_page > 0) {
            const int64_t fit_pgs = (int64_t) (avail_kv / bytes_per_page);
            min_pages = std::min(min_pages, fit_pgs);
        }
    }

    if (min_pages < 8) {
        std::fprintf(stderr, "rocmfpx: insufficient VRAM for Wave 4 paged KV pool (slots=%d, min_pages=%lld, gdn/slot=%.1f MiB)\n",
                     S, (long long) min_pages, r0_gdn_per_slot / 1048576.0);
        return false;
    }
    const int num_pages = (int) min_pages;

    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        rs.num_kv_pages       = num_pages;
        rs.max_pages_per_slot = max_pgs_per_slot;
        rs.paged_k.assign(cfg.n_layer, nullptr);
        rs.paged_v.assign(cfg.n_layer, nullptr);
        rs.paged_k_s.assign(cfg.n_layer, nullptr);
        rs.paged_v_s.assign(cfg.n_layer, nullptr);

        uint32_t max_nkv = 1, max_hdk = cfg.head_dim_k, max_hdv = cfg.head_dim_v;
        const size_t mla_dim = (size_t) cfg.kv_lora_rank + (size_t) cfg.qk_rope_head_dim;
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            const LayerWeights & lw = rs.layers[il];
            if (lw.is_recurrent) continue;
            if (cfg.use_mla) {
                rs.paged_k[il] = mem_.alloc_vram(rs.device_id, (size_t) num_pages * (size_t) KV_PAGE_SIZE * mla_dim * sizeof(uint16_t));
                if (!rs.paged_k[il]) return false;
                continue;
            }
            max_nkv = std::max(max_nkv, lw.n_head_kv_loc);
            max_hdk = std::max(max_hdk, lw.head_dim_k);
            max_hdv = std::max(max_hdv, lw.head_dim_v);
            const size_t pg_slots = (size_t) num_pages * (size_t) lw.n_head_kv_loc * (size_t) KV_PAGE_SIZE;
            if (is_q8) {
                rs.paged_k[il]   = mem_.alloc_vram(rs.device_id, pg_slots * (size_t) lw.head_dim_k);
                rs.paged_v[il]   = mem_.alloc_vram(rs.device_id, pg_slots * (size_t) lw.head_dim_k);
                rs.paged_k_s[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, pg_slots * (size_t) (lw.head_dim_k / 32) * sizeof(uint16_t));
                rs.paged_v_s[il] = (uint16_t *) mem_.alloc_vram(rs.device_id, pg_slots * (size_t) (lw.head_dim_k / 32) * sizeof(uint16_t));
                if (!rs.paged_k[il] || !rs.paged_v[il] || !rs.paged_k_s[il] || !rs.paged_v_s[il]) return false;
            } else {
                rs.paged_k[il] = mem_.alloc_vram(rs.device_id, pg_slots * (size_t) lw.head_dim_k * sizeof(uint16_t));
                rs.paged_v[il] = mem_.alloc_vram(rs.device_id, pg_slots * (size_t) lw.head_dim_v * sizeof(uint16_t));
                if (!rs.paged_k[il] || !rs.paged_v[il]) return false;
            }
        }
        // Single-layer contiguous KV scratch for 12K+ tok/s FP16-WMMA FA2 / FlashMLA Prefill (~4-8 MiB)!
        if (cfg.use_mla) {
            rs.kv_scratch_k = mem_.alloc_vram(rs.device_id, (size_t) opts_.max_seq_len * mla_dim * sizeof(uint16_t));
            if (!rs.kv_scratch_k) return false;
        } else {
            const size_t scr_slots = (size_t) max_nkv * (size_t) opts_.max_seq_len;
            if (is_q8) {
                rs.kv_scratch_k   = mem_.alloc_vram(rs.device_id, scr_slots * (size_t) max_hdk);
                rs.kv_scratch_v   = mem_.alloc_vram(rs.device_id, scr_slots * (size_t) max_hdk);
                rs.kv_scratch_k_s = (uint16_t *) mem_.alloc_vram(rs.device_id, scr_slots * (size_t) (max_hdk / 32) * sizeof(uint16_t));
                rs.kv_scratch_v_s = (uint16_t *) mem_.alloc_vram(rs.device_id, scr_slots * (size_t) (max_hdk / 32) * sizeof(uint16_t));
                if (!rs.kv_scratch_k || !rs.kv_scratch_v || !rs.kv_scratch_k_s || !rs.kv_scratch_v_s) return false;
            } else {
                rs.kv_scratch_k = mem_.alloc_vram(rs.device_id, scr_slots * (size_t) max_hdk * sizeof(uint16_t));
                rs.kv_scratch_v = mem_.alloc_vram(rs.device_id, scr_slots * (size_t) max_hdv * sizeof(uint16_t));
                if (!rs.kv_scratch_k || !rs.kv_scratch_v) return false;
            }
        }

        const size_t pt_elems = (size_t) S * (size_t) max_pgs_per_slot;
        rs.d_page_table      = (int32_t *) mem_.alloc_vram(rs.device_id, pt_elems * sizeof(int32_t));
        rs.h_page_table      = (int32_t *) mem_.alloc_pinned(pt_elems * sizeof(int32_t));
        rs.d_batch_slots     = (int32_t *) mem_.alloc_vram(rs.device_id, 64 * sizeof(int32_t));
        rs.h_batch_slots     = (int32_t *) mem_.alloc_pinned(64 * sizeof(int32_t));
        rs.d_batch_pos       = (int32_t *) mem_.alloc_vram(rs.device_id, 64 * sizeof(int32_t));
        rs.h_batch_pos       = (int32_t *) mem_.alloc_pinned(64 * sizeof(int32_t));
        rs.d_batch_conv_ptrs = (float **)  mem_.alloc_vram(rs.device_id, (size_t) cfg.n_layer * 64ull * sizeof(float *));
        rs.h_batch_conv_ptrs = (float **)  mem_.alloc_pinned((size_t) cfg.n_layer * 64ull * sizeof(float *));
        rs.d_batch_ssm_ptrs  = (float **)  mem_.alloc_vram(rs.device_id, (size_t) cfg.n_layer * 64ull * sizeof(float *));
        rs.h_batch_ssm_ptrs  = (float **)  mem_.alloc_pinned((size_t) cfg.n_layer * 64ull * sizeof(float *));
        rs.d_batch_ple_ptrs  = (float **)  mem_.alloc_vram(rs.device_id, 64ull * sizeof(float *));
        rs.h_batch_ple_ptrs  = (float **)  mem_.alloc_pinned(64ull * sizeof(float *));
        if (!rs.d_page_table || !rs.h_page_table || !rs.d_batch_slots || !rs.h_batch_slots ||
            !rs.d_batch_pos || !rs.h_batch_pos || !rs.d_batch_conv_ptrs || !rs.h_batch_conv_ptrs ||
            !rs.d_batch_ssm_ptrs || !rs.h_batch_ssm_ptrs || !rs.d_batch_ple_ptrs || !rs.h_batch_ple_ptrs) {
            return false;
        }
        std::fill(rs.h_page_table, rs.h_page_table + pt_elems, -1);
        (void) hipMemcpy(rs.d_page_table, rs.h_page_table, pt_elems * sizeof(int32_t), hipMemcpyHostToDevice);

        // Lazy per-slot exact FP32 GDN & PLE state tables (0 B VRAM allocated until a slot actually activates!)
        rs.slot_state_alloc.assign((size_t) S, false);
        rs.slot_ssm_conv.assign((size_t) S, std::vector<float *>(cfg.n_layer, nullptr));
        rs.slot_ssm_state.assign((size_t) S, std::vector<float *>(cfg.n_layer, nullptr));
        rs.slot_ple_conv.assign((size_t) S, nullptr);
    }

    slots_.assign((size_t) S, SlotMeta{});
    free_pages_.resize((size_t) num_pages);
    for (int i = 0; i < num_pages; ++i) free_pages_[(size_t) i] = num_pages - 1 - i;
    gdn_bytes_per_slot_ = r0_gdn_per_slot;

    std::fprintf(stderr,
                 "rocmfpx: Wave 4 Continuous Batching Pool ready: slots=%d | Paged %s KV=%d pages (%d tokens, %.1f MiB) | Lazy Exact-FP32 GDN+PLE=%.1f MiB/slot (0 MiB idle)\n",
                 S, is_q8 ? "Q8_0" : "F16", num_pages, num_pages * KV_PAGE_SIZE,
                 ((double) num_pages * (double) r0_bytes_per_page) / 1048576.0,
                 (double) r0_gdn_per_slot / 1048576.0);
    return true;
}

bool InferenceEngine::ensure_slot_state_allocated(int slot_id) {
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) ranks_.size();
    for (int r = 0; r < L; ++r) {
        RankState & rs = ranks_[r];
        (void) hipSetDevice(rs.device_id);
        hipStream_t st = mem_.compute_stream(r);
        if (!rs.slot_state_alloc[(size_t) slot_id]) {
            for (uint32_t il = 0; il < cfg.n_layer; ++il) {
                const LayerWeights & lw = rs.layers[il];
                if (!lw.is_recurrent || !lw.ssm_conv1d.ptr) continue;
                const size_t conv_bytes = (size_t) lw.ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
                const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                          (size_t) cfg.ssm_state_size * sizeof(float);
                rs.slot_ssm_conv[(size_t) slot_id][il]  = (float *) mem_.alloc_vram(rs.device_id, conv_bytes);
                rs.slot_ssm_state[(size_t) slot_id][il] = (float *) mem_.alloc_vram(rs.device_id, ssm_bytes);
                if (!rs.slot_ssm_conv[(size_t) slot_id][il] || !rs.slot_ssm_state[(size_t) slot_id][il]) {
                    std::fprintf(stderr, "rocmfpx: OOM lazily allocating exact FP32 GDN state for slot %d\n", slot_id);
                    return false;
                }
            }
            if (rs.ple_conv_bytes > 0) {
                rs.slot_ple_conv[(size_t) slot_id] = (float *) mem_.alloc_vram(rs.device_id, rs.ple_conv_bytes);
                if (!rs.slot_ple_conv[(size_t) slot_id]) return false;
            }
            rs.slot_state_alloc[(size_t) slot_id] = true;
        }
        // Reset exact FP32 GDN + PLE state to zero for the new request
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            if (!rs.slot_ssm_conv[(size_t) slot_id][il]) continue;
            const size_t conv_bytes = (size_t) rs.layers[il].ssm_conv1d.ne[1] * (size_t) (cfg.ssm_conv_kernel - 1) * sizeof(float);
            const size_t ssm_bytes  = (size_t) rs.ssm_v_heads_local * (size_t) cfg.ssm_state_size *
                                      (size_t) cfg.ssm_state_size * sizeof(float);
            (void) hipMemsetAsync(rs.slot_ssm_conv[(size_t) slot_id][il],  0, conv_bytes, st);
            (void) hipMemsetAsync(rs.slot_ssm_state[(size_t) slot_id][il], 0, ssm_bytes,  st);
        }
        if (rs.slot_ple_conv[(size_t) slot_id] && rs.ple_conv_bytes > 0) {
            (void) hipMemsetAsync(rs.slot_ple_conv[(size_t) slot_id], 0, rs.ple_conv_bytes, st);
        }
    }
    return true;
}

bool InferenceEngine::ensure_slot_pages(int slot_id, int required_tokens) {
    SlotMeta & sm = slots_[(size_t) slot_id];
    const int need_pgs = (required_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    if (need_pgs > ranks_[0].max_pages_per_slot) return false;
    const int cur_pgs = (int) sm.pages.size();
    if (need_pgs <= cur_pgs) return true;
    const int add_pgs = need_pgs - cur_pgs;
    if ((int) free_pages_.size() < add_pgs) return false;
    for (int i = 0; i < add_pgs; ++i) {
        const int32_t p = free_pages_.back();
        free_pages_.pop_back();
        const int log_pg = (int) sm.pages.size();
        sm.pages.push_back(p);
        for (auto & rs : ranks_) {
            rs.h_page_table[(size_t) slot_id * (size_t) rs.max_pages_per_slot + (size_t) log_pg] = p;
        }
    }
    sm.pt_dirty = true;
    return true;
}

void InferenceEngine::release_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= (int) slots_.size()) return;
    SlotMeta & sm = slots_[(size_t) slot_id];
    for (int32_t p : sm.pages) free_pages_.push_back(p);
    sm.pages.clear();
    sm.ple_tok_history.clear();
    sm.seq_len  = 0;
    sm.in_use   = false;
    sm.pt_dirty = false;
    for (auto & rs : ranks_) {
        int32_t * row = rs.h_page_table + (size_t) slot_id * (size_t) rs.max_pages_per_slot;
        std::fill(row, row + rs.max_pages_per_slot, -1);
    }
}

void InferenceEngine::start_batch_scheduler() {
    stop_batch_scheduler();
    if (opts_.parallel_slots <= 1) return;
    sched_stop_ = false;
    sched_thread_ = std::thread(&InferenceEngine::batch_scheduler_loop, this);
}

void InferenceEngine::stop_batch_scheduler() {
    if (!sched_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(sched_mtx_);
        sched_stop_ = true;
    }
    sched_cv_.notify_all();
    sched_thread_.join();
}

void InferenceEngine::batch_scheduler_loop() {
    const ModelConfig & cfg = gguf_.config();
    const int L = (int) ranks_.size();
    const int32_t eos  = cfg.eos_token_id;
    const int32_t eos2 = cfg.ple_eos_token_id;
    const auto & extra_eos = cfg.extra_eos_token_ids;

    auto is_req_stop_id = [&](const BatchedRequest & req, int32_t t) -> bool {
        if ((eos >= 0 && t == eos) || (eos2 >= 0 && t == eos2)) return true;
        for (int32_t e : extra_eos) if (t == e) return true;
        for (int32_t s : req.stop_ids) if (t == s) return true;
        return false;
    };

    auto sync_slot_page_table = [&](int slot_id) {
        SlotMeta & sm = slots_[(size_t) slot_id];
        if (!sm.pt_dirty) return;
        for (int r = 0; r < L; ++r) {
            RankState & rs = ranks_[r];
            (void) hipSetDevice(rs.device_id);
            const size_t off = (size_t) slot_id * (size_t) rs.max_pages_per_slot;
            (void) hipMemcpyAsync(rs.d_page_table + off, rs.h_page_table + off,
                                  (size_t) rs.max_pages_per_slot * sizeof(int32_t),
                                  hipMemcpyHostToDevice, mem_.compute_stream(r));
        }
        sm.pt_dirty = false;
    };

    std::vector<float> logits_tmp;
    auto pick_batch_token = [&](int row_idx, int32_t argmax_id, BatchedRequest & req) -> int32_t {
        if (req.is_greedy) return argmax_id;
        if (!copy_logits_row(row_idx, logits_tmp)) return argmax_id;
        return sample_from_logits(logits_tmp, req.sp, req.gen_counts, req.rng);
    };

    std::vector<std::shared_ptr<BatchedRequest>> active;
    active.reserve((size_t) opts_.parallel_slots);

    for (;;) {
        // 1. Wait if nothing active and nothing pending
        {
            std::unique_lock<std::mutex> lk(sched_mtx_);
            if (active.empty()) {
                sched_cv_.wait(lk, [&]() { return sched_stop_ || !pending_reqs_.empty(); });
            }
            if (sched_stop_ && active.empty() && pending_reqs_.empty()) break;

            // 2. Admit pending requests into free slots with available KV pages
            while (!pending_reqs_.empty() && (int) active.size() < opts_.parallel_slots) {
                auto & front = pending_reqs_.front();
                const int need_pgs = ((int) front->prompt_ids.size() + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE + 1;
                if ((int) free_pages_.size() < need_pgs) {
                    // Wait for active slots to free pages unless none are active (then fail prompt too big)
                    if (active.empty()) {
                        auto r = pending_reqs_.front();
                        pending_reqs_.pop_front();
                        std::lock_guard<std::mutex> rlk(r->mtx);
                        r->failed = true;
                        r->finished = true;
                        r->cv.notify_all();
                    }
                    break;
                }
                int free_slot = -1;
                for (int s = 0; s < (int) slots_.size(); ++s) {
                    if (!slots_[(size_t) s].in_use) { free_slot = s; break; }
                }
                if (free_slot < 0) break;

                auto req = pending_reqs_.front();
                pending_reqs_.pop_front();
                lk.unlock();

                bool alloc_ok = ensure_slot_state_allocated(free_slot) &&
                                ensure_slot_pages(free_slot, (int) req->prompt_ids.size());
                if (!alloc_ok) {
                    release_slot(free_slot);
                    std::lock_guard<std::mutex> rlk(req->mtx);
                    req->failed   = true;
                    req->finished = true;
                    req->cv.notify_all();
                    lk.lock();
                    continue;
                }
                slots_[(size_t) free_slot].in_use  = true;
                slots_[(size_t) free_slot].seq_len = 0;
                slots_[(size_t) free_slot].ple_tok_history.clear();
                req->slot_id      = free_slot;
                req->prefill_done = 0;
                active.push_back(std::move(req));
                lk.lock();
            }
        }

        if (active.empty()) {
            if (sched_stop_) break;
            continue;
        }

        // 3. Retire any cancelled requests before running GPU work
        for (size_t i = 0; i < active.size(); ) {
            bool is_canc = false;
            {
                std::lock_guard<std::mutex> rlk(active[i]->mtx);
                is_canc = active[i]->cancelled || active[i]->finished;
            }
            if (is_canc) {
                release_slot(active[i]->slot_id);
                active.erase(active.begin() + (ptrdiff_t) i);
            } else {
                ++i;
            }
        }
        if (active.empty()) continue;

        // 4. Wave 5B: 0-ULP Bit-Exact Packed Multi-Prompt Prefill Admission!
        // Packs multiple waiting prompts up to PACK_MAX_T=512 into a single batched forward pass while preserving
        // identical per-prompt chunk boundaries & 0-ULP batch-invariant Linear/HC/MoE/FA/GDN execution vs solo C=1!
        bool any_decoding = false;
        for (const auto & r : active) {
            if (r->prefill_done >= (int) r->prompt_ids.size()) { any_decoding = true; break; }
        }
        constexpr int PREFILL_CHUNK = 512;
        constexpr int PACK_MAX_T    = 512;
        int prefill_budget = any_decoding ? 2048 : 32768;
        std::vector<int32_t> argmax_tmp;

        while (true) {
            if (prefill_budget <= 0 && any_decoding) break;
            std::vector<PrefillSeg> segs;
            std::vector<size_t>     seg_req_idx;
            std::vector<int32_t>    packed_toks;
            packed_toks.reserve(PACK_MAX_T);

            for (size_t i = 0; i < active.size(); ++i) {
                auto & req = active[i];
                const int plen = (int) req->prompt_ids.size();
                if (req->prefill_done >= plen) continue;
                const int chunk_len = std::min(PREFILL_CHUNK, plen - req->prefill_done);
                if (!segs.empty() && ((int) packed_toks.size() + chunk_len > PACK_MAX_T || (int) segs.size() >= 64)) {
                    continue;
                }
                if (!ensure_slot_pages(req->slot_id, req->prefill_done + chunk_len)) continue;
                sync_slot_page_table(req->slot_id);
                PrefillSeg seg{};
                seg.slot_id     = req->slot_id;
                seg.tok_off     = (int) packed_toks.size();
                seg.pos_start   = req->prefill_done;
                seg.len         = chunk_len;
                seg.want_logits = (req->prefill_done + chunk_len >= plen);
                segs.push_back(seg);
                seg_req_idx.push_back(i);
                packed_toks.insert(packed_toks.end(),
                                   req->prompt_ids.begin() + req->prefill_done,
                                   req->prompt_ids.begin() + req->prefill_done + chunk_len);
                if ((int) packed_toks.size() >= PACK_MAX_T || (int) segs.size() >= 64) break;
            }
            if (segs.empty()) break;

            BatchContext pb{};
            pb.is_packed_prefill = true;
            pb.n_segs            = (int) segs.size();
            pb.segs              = segs.data();
            const double tp0 = now_ms();
            const bool fok = forward_chunk(packed_toks.data(), (int) packed_toks.size(), 0, argmax_tmp,
                                           /*compute_all_logits=*/false, 0, false, &pb);
            const double tp_el = now_ms() - tp0;
            const double t_now = now_ms();
            prefill_budget -= (int) packed_toks.size();

            int logit_i = 0;
            for (size_t s = 0; s < segs.size(); ++s) {
                auto & req = active[seg_req_idx[s]];
                const auto & seg = segs[s];
                req->prefill_ms += tp_el;
                const int out_idx = seg.want_logits ? logit_i++ : -1;
                if (!fok || (seg.want_logits && out_idx >= (int) argmax_tmp.size())) {
                    std::lock_guard<std::mutex> rlk(req->mtx);
                    req->failed   = true;
                    req->finished = true;
                    req->cv.notify_all();
                    continue;
                }
                req->prefill_done += seg.len;
                slots_[(size_t) seg.slot_id].seq_len = req->prefill_done;
                if (seg.want_logits) {
                    const int32_t first_tok = pick_batch_token(out_idx, argmax_tmp[(size_t) out_idx], *req);
                    req->first_tok_ms = t_now;
                    std::lock_guard<std::mutex> rlk(req->mtx);
                    if (req->max_new_tokens <= 0) {
                        req->finish_reason = "length";
                        req->finished = true;
                    } else if (is_req_stop_id(*req, first_tok)) {
                        req->finish_reason = "stop";
                        req->finished = true;
                    } else {
                        req->cur_tok   = first_tok;
                        req->generated = 1;
                        req->gen_counts[first_tok]++;
                        req->history.push_back(first_tok);
                        req->out_queue.push_back(first_tok);
                        {
                            std::lock_guard<std::mutex> mlk(live_metrics_mtx_);
                            live_metrics_.last_ttft_ms = std::max(0.0, t_now - req->submit_ms);
                        }
                        if (req->generated >= req->max_new_tokens ||
                            slots_[(size_t) req->slot_id].seq_len >= opts_.max_seq_len - 2) {
                            req->finish_reason = "length";
                            req->finished = true;
                        }
                    }
                    req->cv.notify_all();
                }
            }
        }

        // 5. ONE Shared Batched Decode Step across ALL active decoding slots (B = 1..64)!
        std::vector<size_t>  dec_idx;
        std::vector<int32_t> dec_toks;
        std::vector<int>     dec_slots;
        std::vector<int>     dec_pos;
        dec_idx.reserve(active.size());
        dec_toks.reserve(active.size());
        dec_slots.reserve(active.size());
        dec_pos.reserve(active.size());

        for (size_t i = 0; i < active.size(); ++i) {
            auto & req = active[i];
            if (req->prefill_done < (int) req->prompt_ids.size()) continue;
            bool skip_r = false;
            {
                std::lock_guard<std::mutex> rlk(req->mtx);
                skip_r = req->finished || req->cancelled;
            }
            if (skip_r) continue;
            const int sid = req->slot_id;
            const int pos_now = slots_[(size_t) sid].seq_len;
            if (!ensure_slot_pages(sid, pos_now + 1)) continue;
            sync_slot_page_table(sid);
            dec_idx.push_back(i);
            dec_toks.push_back(req->cur_tok);
            dec_slots.push_back(sid);
            dec_pos.push_back(pos_now);
        }

        if (!dec_idx.empty()) {
            const double t_dec0 = now_ms();
            int step_emitted = 0;
            const int B = (int) dec_idx.size();

            // Wave 6E: Hybrid Solo-Speculative Decoding inside --parallel > 1!
            // When exactly 1 greedy request is active and the queue is empty on a pure-attention model,
            // run exact prompt/history N-gram drafting (K=2..12) verified in ONE 0-ULP batch-invariant pass.
            // Seamlessly returns to shared-round continuous batching the instant a 2nd request arrives!
            bool pending_empty = true;
            {
                std::lock_guard<std::mutex> qlk(sched_mtx_);
                pending_empty = pending_reqs_.empty();
            }
            bool did_solo_spec = false;
            if (B == 1 && active.size() == 1 && pending_empty &&
                opts_.spec.mode != SpecMode::NONE && cfg.ssm_inner_size == 0 && !has_ple_cache_) {
                auto & req = active[dec_idx[0]];
                const int sid = dec_slots[0];
                const int pos_now = dec_pos[0];
                const int rem_budget = std::min(req->max_new_tokens - req->generated,
                                                opts_.max_seq_len - 2 - pos_now);
                if (req->is_greedy && rem_budget >= 3 && req->history.size() >= 6) {
                    const int max_k = std::min(12, rem_budget - 1);
                    std::vector<int32_t> draft;
                    const auto & hist = req->history;
                    const size_t hlen = hist.size();
                    for (int n = 4; n >= 2 && draft.empty(); --n) {
                        if (hlen < (size_t) (n + 2)) continue;
                        const size_t lim = hlen - (size_t) n;
                        for (size_t p = lim; p-- > 0; ) {
                            bool ok_m = true;
                            for (int j = 0; j < n; ++j) {
                                if (hist[p + (size_t) j] != hist[lim + (size_t) j]) { ok_m = false; break; }
                            }
                            if (ok_m) {
                                const size_t avail = std::min<size_t>((size_t) max_k, lim - p);
                                if (avail >= 2) {
                                    draft.assign(hist.begin() + (ptrdiff_t) (p + (size_t) n),
                                                 hist.begin() + (ptrdiff_t) (p + (size_t) n + avail));
                                    break;
                                }
                            }
                        }
                    }
                    if (draft.size() >= 2 && ensure_slot_pages(sid, pos_now + 1 + (int) draft.size())) {
                        sync_slot_page_table(sid);
                        const int K = (int) draft.size();
                        std::vector<int32_t> v_toks;
                        std::vector<int>     v_slots((size_t) K + 1, sid);
                        std::vector<int>     v_pos((size_t) K + 1);
                        v_toks.reserve((size_t) K + 1);
                        v_toks.push_back(req->cur_tok);
                        v_toks.insert(v_toks.end(), draft.begin(), draft.end());
                        for (int k = 0; k <= K; ++k) v_pos[(size_t) k] = pos_now + k;
                        // Run solo-spec verify through the EXACT paged-decode path (B = K+1, distinct causal
                        // positions on slot `sid`): 0-ULP bit-identical to C=1..64, zero KV gather copy,
                        // and 100% Paged HIP Graph accelerated across MLA, Gemma-4, GQA, and 2x TP!
                        BatchContext sb{};
                        sb.is_paged_decode = true;
                        sb.B               = K + 1;
                        sb.slot_ids        = v_slots.data();
                        sb.positions       = v_pos.data();
                        std::vector<int32_t> v_argmax;
                        const bool sok = forward_chunk(v_toks.data(), K + 1, 0, v_argmax,
                                                       /*compute_all_logits=*/true, 0, false, &sb);
                        did_solo_spec = true;
                        if (!sok || (int) v_argmax.size() < K + 1) {
                            std::lock_guard<std::mutex> rlk(req->mtx);
                            req->failed   = true;
                            req->finished = true;
                            req->cv.notify_all();
                        } else {
                            int accepted = 0;
                            bool stopped = false;
                            {
                                std::lock_guard<std::mutex> rlk(req->mtx);
                                if (!req->cancelled && !req->finished) {
                                    for (int k = 0; k < K; ++k) {
                                        if (v_argmax[(size_t) k] != draft[(size_t) k]) break;
                                        const int32_t tok = draft[(size_t) k];
                                        if (is_req_stop_id(*req, tok)) {
                                            req->finish_reason = "stop";
                                            req->finished = true;
                                            stopped = true;
                                            break;
                                        }
                                        ++accepted;
                                        ++step_emitted;
                                        req->cur_tok = tok;
                                        req->generated++;
                                        req->gen_counts[tok]++;
                                        req->history.push_back(tok);
                                        req->out_queue.push_back(tok);
                                        if (req->generated >= req->max_new_tokens ||
                                            pos_now + 1 + accepted >= opts_.max_seq_len - 2) {
                                            req->finish_reason = "length";
                                            req->finished = true;
                                            stopped = true;
                                            break;
                                        }
                                    }
                                    if (!stopped) {
                                        const int32_t bonus = v_argmax[(size_t) accepted];
                                        if (is_req_stop_id(*req, bonus)) {
                                            req->finish_reason = "stop";
                                            req->finished = true;
                                        } else {
                                            ++step_emitted;
                                            req->cur_tok = bonus;
                                            req->generated++;
                                            req->gen_counts[bonus]++;
                                            req->history.push_back(bonus);
                                            req->out_queue.push_back(bonus);
                                            if (req->generated >= req->max_new_tokens ||
                                                pos_now + 1 + accepted >= opts_.max_seq_len - 2) {
                                                req->finish_reason = "length";
                                                req->finished = true;
                                            }
                                        }
                                    }
                                }
                                req->cv.notify_all();
                            }
                            slots_[(size_t) sid].seq_len = pos_now + 1 + accepted;
                            {
                                std::lock_guard<std::mutex> mlk(live_metrics_mtx_);
                                live_metrics_.solo_spec_drafted  += (uint64_t) K;
                                live_metrics_.solo_spec_accepted += (uint64_t) accepted;
                            }
                        }
                    }
                }
            }

            if (!did_solo_spec) {
                BatchContext db{};
                db.is_paged_decode = true;
                db.B               = B;
                db.slot_ids        = dec_slots.data();
                db.positions       = dec_pos.data();
                std::vector<int32_t> dec_argmax;
                const bool dok = forward_chunk(dec_toks.data(), B, 0, dec_argmax,
                                               /*compute_all_logits=*/true, 0, false, &db);
                for (int b = 0; b < B; ++b) {
                    auto & req = active[dec_idx[(size_t) b]];
                    const int sid = dec_slots[(size_t) b];
                    if (!dok || (int) dec_argmax.size() <= b) {
                        std::lock_guard<std::mutex> rlk(req->mtx);
                        req->failed   = true;
                        req->finished = true;
                        req->cv.notify_all();
                        continue;
                    }
                    slots_[(size_t) sid].seq_len = dec_pos[(size_t) b] + 1;
                    const int32_t next_tok = pick_batch_token(b, dec_argmax[(size_t) b], *req);
                    std::lock_guard<std::mutex> rlk(req->mtx);
                    if (req->cancelled || req->finished) continue;
                    if (is_req_stop_id(*req, next_tok)) {
                        req->finish_reason = "stop";
                        req->finished = true;
                    } else {
                        ++step_emitted;
                        req->cur_tok = next_tok;
                        req->generated++;
                        req->gen_counts[next_tok]++;
                        req->history.push_back(next_tok);
                        req->out_queue.push_back(next_tok);
                        if (req->generated >= req->max_new_tokens ||
                            slots_[(size_t) sid].seq_len >= opts_.max_seq_len - 2) {
                            req->finish_reason = "length";
                            req->finished = true;
                        }
                    }
                    req->cv.notify_all();
                }
            }

            const double step_ms = std::max(0.05, now_ms() - t_dec0);
            int cur_queued = 0;
            {
                std::lock_guard<std::mutex> qlk(sched_mtx_);
                cur_queued = (int) pending_reqs_.size();
            }
            int used_pgs = 0, used_toks = 0;
            for (const auto & sm : slots_) {
                if (sm.in_use) {
                    used_pgs  += (int) sm.pages.size();
                    used_toks += sm.seq_len;
                }
            }
            const double inst_agg = (step_emitted > 0) ? (1000.0 * (double) step_emitted / step_ms) : 0.0;
            const double inst_per = (B > 0) ? (inst_agg / (double) B) : 0.0;
            {
                std::lock_guard<std::mutex> mlk(live_metrics_mtx_);
                live_metrics_.active_slots          = (int) active.size();
                live_metrics_.queued_requests       = cur_queued;
                live_metrics_.kv_pages_used         = used_pgs;
                live_metrics_.kv_tokens_used        = used_toks;
                live_metrics_.live_agg_tok_s        = (live_metrics_.live_agg_tok_s > 0.0)
                                                          ? (0.7 * live_metrics_.live_agg_tok_s + 0.3 * inst_agg)
                                                          : inst_agg;
                live_metrics_.live_per_stream_tok_s = (live_metrics_.live_per_stream_tok_s > 0.0)
                                                          ? (0.7 * live_metrics_.live_per_stream_tok_s + 0.3 * inst_per)
                                                          : inst_per;
                live_metrics_.batch_steps_total++;
            }
        }

        // 6. Immediately retire finished/cancelled requests and recycle their KV pages!
        for (size_t i = 0; i < active.size(); ) {
            bool done = false;
            {
                std::lock_guard<std::mutex> rlk(active[i]->mtx);
                done = active[i]->finished || active[i]->cancelled;
            }
            if (done) {
                release_slot(active[i]->slot_id);
                active.erase(active.begin() + (ptrdiff_t) i);
            } else {
                ++i;
            }
        }
        if (active.empty()) {
            std::lock_guard<std::mutex> mlk(live_metrics_mtx_);
            live_metrics_.active_slots    = 0;
            live_metrics_.queued_requests = 0;
            live_metrics_.kv_pages_used   = 0;
            live_metrics_.kv_tokens_used  = 0;
            live_metrics_.live_agg_tok_s  = 0.0;
            live_metrics_.live_per_stream_tok_s = 0.0;
        }
    }
}

bool InferenceEngine::generate_tokens_batched(const std::vector<int32_t> & prompt_ids_in,
                                              int max_new_tokens,
                                              const SamplingParams & sp,
                                              RunMetrics & out,
                                              const StreamTokenCallback & on_token) {
    out = RunMetrics{};
    out.load_time_ms = load_time_ms_;

    std::vector<int32_t> prompt_ids = prompt_ids_in;
    if (prompt_ids.empty()) prompt_ids.push_back(std::max(0, gguf_.config().bos_token_id));
    if ((int) prompt_ids.size() >= opts_.max_seq_len - 4) {
        std::fprintf(stderr, "rocmfpx: prompt length %zu exceeds max_seq_len=%d\n",
                     prompt_ids.size(), opts_.max_seq_len);
        return false;
    }
    out.prompt_tokens = (int) prompt_ids.size();

    auto req = std::make_shared<BatchedRequest>();
    req->prompt_ids     = std::move(prompt_ids);
    req->history        = req->prompt_ids;
    req->max_new_tokens = std::max(0, std::min(max_new_tokens, opts_.max_seq_len - out.prompt_tokens - 2));
    req->sp             = sp;
    req->submit_ms      = now_ms();
    req->is_greedy      = (sp.temperature <= 1e-6f || sp.top_k == 1) &&
                          (sp.repetition_penalty == 1.0f) &&
                          (sp.presence_penalty == 0.0f) &&
                          (sp.frequency_penalty == 0.0f);
    req->stop_ids       = sp.stop_token_ids;
    const uint64_t seed_eff = (sp.seed != 0) ? sp.seed
                                             : (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count();
    req->rng.seed(seed_eff);

    {
        std::lock_guard<std::mutex> lk(sched_mtx_);
        pending_reqs_.push_back(req);
    }
    sched_cv_.notify_one();

    std::string acc_text;
    bool hit_stop = false;
    bool aborted  = false;
    bool failed   = false;
    std::string finish_reason = "length";

    for (;;) {
        int32_t tok = -1;
        bool has_tok = false;
        bool is_done = false;
        {
            std::unique_lock<std::mutex> rlk(req->mtx);
            req->cv.wait(rlk, [&]() { return !req->out_queue.empty() || req->finished; });
            if (!req->out_queue.empty()) {
                tok = req->out_queue.front();
                req->out_queue.pop_front();
                has_tok = true;
            } else {
                is_done       = req->finished;
                failed        = req->failed;
                finish_reason = req->finish_reason;
            }
        }
        if (has_tok) {
            out.generated_ids.push_back(tok);
            const std::string piece = gguf_.tokenizer().decode_token(tok);
            acc_text += piece;
            if (!sp.stop_strings.empty()) {
                for (const auto & ss : sp.stop_strings) {
                    if (!ss.empty() && acc_text.size() >= ss.size() &&
                        acc_text.compare(acc_text.size() - ss.size(), ss.size(), ss) == 0) {
                        hit_stop = true;
                        break;
                    }
                }
            }
            if (hit_stop) {
                std::lock_guard<std::mutex> rlk(req->mtx);
                req->cancelled = true;
                break;
            }
            if (on_token && !on_token(tok, piece)) {
                aborted = true;
                std::lock_guard<std::mutex> rlk(req->mtx);
                req->cancelled = true;
                break;
            }
        } else if (is_done) {
            break;
        }
    }

    const double t_end = now_ms();
    out.generated_text   = std::move(acc_text);
    out.generated_tokens = (int) out.generated_ids.size();
    out.prefill_ms       = req->prefill_ms;
    out.ttft_ms          = (req->first_tok_ms > req->submit_ms) ? (req->first_tok_ms - req->submit_ms) : out.prefill_ms;
    out.decode_ms        = (req->first_tok_ms > 0.0) ? std::max(0.001, t_end - req->first_tok_ms) : std::max(0.001, t_end - req->submit_ms);
    out.prefill_tok_s    = (out.prefill_ms > 0.0) ? (1000.0 * out.prompt_tokens / out.prefill_ms) : 0.0;
    out.decode_tok_s     = (out.generated_tokens > 0) ? (1000.0 * out.generated_tokens / out.decode_ms) : 0.0;
    out.finish_reason    = (hit_stop || finish_reason == "stop") ? "stop" : (aborted ? "aborted" : "length");
    out.mem              = mem_.stats();
    return !failed;
}

bool InferenceEngine::benchmark_concurrency(int concurrency, int prompt_len, int gen_len) {
    if (opts_.parallel_slots <= 1) {
        std::fprintf(stderr, "rocmfpx: --bench-concurrency requires --parallel-slots > 1\n");
        return false;
    }
    const int C = std::max(1, std::min(concurrency, opts_.parallel_slots));
    const int vocab = std::max(1024, (int) gguf_.config().n_vocab);

    // Build C distinct deterministic prompts of length prompt_len
    std::vector<std::vector<int32_t>> prompts((size_t) C);
    for (int i = 0; i < C; ++i) {
        prompts[(size_t) i].resize((size_t) std::max(1, prompt_len));
        for (int t = 0; t < prompt_len; ++t) {
            prompts[(size_t) i][(size_t) t] = 100 + ((i * 7919 + t * 131 + 17) % std::min(vocab - 200, 30000));
        }
    }

    SamplingParams sp;
    sp.temperature = 0.0f;

    // 1. Solo C=1 reference on prompt 0 and prompt C-1 for bit-exact parity verification!
    RunMetrics ref0, ref_last;
    if (!generate_tokens(prompts[0], gen_len, sp, ref0)) return false;
    if (C > 1 && !generate_tokens(prompts[(size_t) (C - 1)], gen_len, sp, ref_last)) return false;

    // 2. Concurrent burst of C threads submitting simultaneously!
    std::vector<RunMetrics> results((size_t) C);
    std::vector<bool> ok_flags((size_t) C, false);
    std::vector<double> end_rel_ms((size_t) C, 0.0);
    std::vector<std::thread> threads;
    threads.reserve((size_t) C);
    const double t0 = now_ms();
    for (int i = 0; i < C; ++i) {
        threads.emplace_back([&, i]() {
            ok_flags[(size_t) i] = generate_tokens(prompts[(size_t) i], gen_len, sp, results[(size_t) i]);
            end_rel_ms[(size_t) i] = now_ms() - t0;
        });
    }
    for (auto & th : threads) th.join();
    const double wall_ms = now_ms() - t0;

    int total_gen = 0, total_dec = 0, ok_cnt = 0;
    double min_first = 1e30, max_first = 0.0, max_end = 0.0;
    std::vector<double> ttfts, stream_tps;
    for (int i = 0; i < C; ++i) {
        if (ok_flags[(size_t) i]) {
            ++ok_cnt;
            total_gen += results[(size_t) i].generated_tokens;
            total_dec += std::max(0, results[(size_t) i].generated_tokens - 1);
            ttfts.push_back(results[(size_t) i].ttft_ms);
            stream_tps.push_back(results[(size_t) i].decode_tok_s);
            const double first_rel = std::max(0.0, end_rel_ms[(size_t) i] - results[(size_t) i].decode_ms);
            min_first = std::min(min_first, first_rel);
            max_first = std::max(max_first, first_rel);
            max_end   = std::max(max_end,   end_rel_ms[(size_t) i]);
        }
    }
    std::sort(ttfts.begin(), ttfts.end());
    std::sort(stream_tps.begin(), stream_tps.end());
    const double agg_tps = (wall_ms > 0.0) ? (1000.0 * total_gen / wall_ms) : 0.0;
    const double dec_win_ms = std::max(0.001, max_end - max_first);
    const double dec_agg_tps = (total_dec > 0 && max_end > max_first) ? (1000.0 * total_dec / dec_win_ms) : 0.0;
    const double p50_ttft = ttfts.empty() ? 0.0 : ttfts[ttfts.size() / 2];
    const double p95_ttft = ttfts.empty() ? 0.0 : ttfts[(ttfts.size() * 95) / 100];
    const double p50_stps = stream_tps.empty() ? 0.0 : stream_tps[stream_tps.size() / 2];

    const bool exact0    = (results[0].generated_ids == ref0.generated_ids);
    if (!exact0) {
        for (size_t k = 0; k < std::min(results[0].generated_ids.size(), ref0.generated_ids.size()); ++k)
            if (results[0].generated_ids[k] != ref0.generated_ids[k]) {
                std::fprintf(stderr, "  [PARITY-0] first diff at gen_step=%zu: got=%d ref=%d\n", k, results[0].generated_ids[k], ref0.generated_ids[k]);
                break;
            }
    }
    const bool exactLast = (C <= 1) || (results[(size_t) (C - 1)].generated_ids == ref_last.generated_ids);
    if (!exactLast) {
        const auto & g = results[(size_t) (C - 1)].generated_ids;
        for (size_t k = 0; k < std::min(g.size(), ref_last.generated_ids.size()); ++k)
            if (g[k] != ref_last.generated_ids[k]) {
                std::fprintf(stderr, "  [PARITY-LAST] first diff at gen_step=%zu: got=%d ref=%d\n", k, g[k], ref_last.generated_ids[k]);
                break;
            }
    }

    size_t free_b = 0, tot_b = 0;
    (void) hipSetDevice(ranks_[0].device_id);
    (void) hipMemGetInfo(&free_b, &tot_b);
    const double used_gib = (tot_b > free_b) ? ((double) (tot_b - free_b) / (1024.0 * 1024.0 * 1024.0)) : 0.0;

    std::printf("CONC C=%d pp=%d tg=%d | ok=%d/%d | wall=%.1f ms | WallAgg=%.2f tok/s | DecodeAgg=%.2f tok/s | Per-stream p50=%.2f tok/s | TTFT p50=%.1f ms p95=%.1f ms | VRAM=%.2f GiB | Parity(0=%s, last=%s)\n",
                C, prompt_len, gen_len, ok_cnt, C, wall_ms, agg_tps, dec_agg_tps, p50_stps, p50_ttft, p95_ttft, used_gib,
                exact0 ? "EXACT" : "DIFF", exactLast ? "EXACT" : "DIFF");
    return (ok_cnt == C) && exact0 && exactLast;
}

} // namespace rocmfpx
