#include "rocmfpx/speculative.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace rocmfpx {

SpecMode parse_spec_mode(const std::string & raw) {
    std::string s = raw;
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "none" || s == "off")                return SpecMode::NONE;
    if (s == "mtp")                               return SpecMode::MTP;
    if (s == "mtp-greedy" || s == "mtp_greedy")   return SpecMode::MTP_GREEDY;
    if (s == "dflash")                            return SpecMode::DFLASH;
    if (s == "dflash2")                           return SpecMode::DFLASH2;
    if (s == "dspark")                            return SpecMode::DSPARK;
    if (s == "ngram" || s == "ngram-simple")      return SpecMode::NGRAM;
    if (s == "hybrid")                            return SpecMode::HYBRID;
    return SpecMode::NONE;
}

SpeculativeEngine::SpeculativeEngine(const SpecConfig & cfg)
    : cfg_(cfg), rng_(cfg.seed) {}

void SpeculativeEngine::reset() {
    stats_ = SpecStats{};
    rng_.seed(cfg_.seed);
    recall_h3_.clear();
    recall_h4_.clear();
    recall_indexed_len_ = 0;
    recall_prefix_sig_  = 0;
}

static inline size_t snap_recall_bucket(size_t copy_max, size_t max_m) {
    if (copy_max < max_m && max_m >= 7) {
        if (copy_max >= 31)      return 31;
        else if (copy_max >= 23) return 23;
        else if (copy_max >= 15) return 15;
        else if (copy_max >= 12) return 12;
        else if (copy_max >= 7)  return 7;
        else if (copy_max >= 3)  return 3;
        else                     return 0;
    }
    return copy_max;
}

void SpeculativeEngine::recall_sync(const std::vector<int32_t> & history) {
    const size_t n = history.size();
    if (n < 3) return;
    const uint64_t sig = ((uint64_t) (uint32_t) history[0] << 32) ^ (uint64_t) (uint32_t) history[1]
                       ^ ((uint64_t) (uint32_t) history[2] * 0x9E3779B185EBCA87ull);
    if (recall_h3_.empty() || n < recall_indexed_len_ || sig != recall_prefix_sig_) {
        recall_h3_.assign((size_t) RECALL_MASK + 1u, RecallBucket{});
        recall_h4_.assign((size_t) RECALL_MASK + 1u, RecallBucket{});
        recall_indexed_len_ = 0;
        recall_prefix_sig_  = sig;
    }
    const size_t start3 = (recall_indexed_len_ >= 3) ? (recall_indexed_len_ - 2) : 0;
    for (size_t i = start3; i + 3 <= n; ++i) {
        recall_push(recall_h3_[hash3(history[i], history[i + 1], history[i + 2])], (uint32_t) i);
    }
    const size_t start4 = (recall_indexed_len_ >= 4) ? (recall_indexed_len_ - 3) : 0;
    for (size_t i = start4; i + 4 <= n; ++i) {
        recall_push(recall_h4_[hash4(history[i], history[i + 1], history[i + 2], history[i + 3])], (uint32_t) i);
    }
    recall_indexed_len_ = n;
}

std::vector<int32_t> SpeculativeEngine::recall_search(const std::vector<int32_t> & history,
                                                      int32_t last_token,
                                                      int min_n,
                                                      int max_m) const {
    if (min_n < 3 || recall_h3_.empty() || history.size() <= (size_t) min_n) {
        return ngram_suffix_search(history, last_token, min_n, max_m);
    }
    const size_t cur_len = history.size();
    if (max_m <= 0 || cur_len < 4) return {};

    constexpr size_t max_ext_limit = 24;
    bool   found     = false;
    size_t match_pos = 0;
    size_t match_n   = 0;
    size_t best_len  = 0;

    auto eval_bucket = [&](const RecallBucket & b, size_t n_key) {
        if (b.cnt == 0 || cur_len <= n_key) return;
        const size_t suffix_start = cur_len - (n_key - 1);
        for (int k = 0; k < (int) b.cnt; ++k) {
            // Iterate newest-first so recency wins ties!
            const int idx = ((int) b.wr - 1 - k) & (RECALL_WAYS - 1);
            const size_t j = (size_t) b.pos[idx];
            if (j + n_key >= cur_len) continue;
            if (history[j + n_key - 1] != last_token) continue;
            bool ok = true;
            for (size_t m = 0; m + 1 < n_key; ++m) {
                if (history[j + m] != history[suffix_start + m]) { ok = false; break; }
            }
            if (!ok) continue;
            size_t ext = 0;
            const size_t max_ext = std::min({ max_ext_limit, j, suffix_start });
            while (ext < max_ext && history[j - 1 - ext] == history[suffix_start - 1 - ext]) {
                ++ext;
            }
            const size_t total_len = n_key + ext;
            if (!found || total_len > best_len) {
                found     = true;
                match_pos = j;
                match_n   = n_key;
                best_len  = total_len;
            }
        }
    };

    if (cur_len >= 4) {
        const uint32_t h4 = hash4(history[cur_len - 3], history[cur_len - 2], history[cur_len - 1], last_token);
        eval_bucket(recall_h4_[h4], 4);
    }
    if (!found && min_n <= 3 && cur_len >= 3) {
        const uint32_t h3 = hash3(history[cur_len - 2], history[cur_len - 1], last_token);
        eval_bucket(recall_h3_[h3], 3);
    }
    if (!found) return {};

    // Row-cost lane cap: preserve full <=15 copy for short n-grams, and only unlock wide lanes (23/31)
    // when backward context match depth confirms strong landing probability (edit / verbatim copy spans)!
    size_t lane_cap = (size_t) max_m;
    if (lane_cap > 15) {
        if (best_len < 5)      lane_cap = 15;
        else if (best_len < 6) lane_cap = 23;
    }
    size_t copy_max = std::min(lane_cap, cur_len - (match_pos + match_n));
    if (copy_max < std::min((size_t) min_n, (size_t) max_m)) return {};
    copy_max = snap_recall_bucket(copy_max, (size_t) max_m);
    if (copy_max == 0) return {};

    std::vector<int32_t> out;
    out.reserve(copy_max);
    for (size_t k = 0; k < copy_max; ++k) out.push_back(history[match_pos + match_n + k]);
    return out;
}

// Longest-suffix-first n-gram matching with RDNA4 WMMA tile-aligned bucket snapping ({3,7,15,31}).
std::vector<int32_t> SpeculativeEngine::ngram_suffix_search(const std::vector<int32_t> & history,
                                                            int32_t last_token,
                                                            int min_n,
                                                            int max_m) {
    std::vector<int32_t> out;
    const size_t cur_len = history.size();
    if (min_n <= 0 || max_m <= 0 || cur_len <= (size_t) min_n) {
        return out;
    }

    const size_t n = (size_t) min_n;
    std::vector<int32_t> pat;
    pat.reserve(n);
    for (size_t i = cur_len - n + 1; i < cur_len; ++i) pat.push_back(history[i]);
    pat.push_back(last_token);

    const size_t suffix_start = cur_len - n + 1;
    constexpr size_t max_ext_limit = 16;

    bool   found     = false;
    size_t match_pos = 0;
    size_t best_len  = 0;

    for (size_t j = cur_len - n; j-- > 0; ) {
        bool ok = true;
        for (size_t k = 0; k < n; ++k) {
            if (history[j + k] != pat[k]) { ok = false; break; }
        }
        if (ok) {
            size_t ext = 0;
            const size_t max_ext = std::min({ max_ext_limit, j, suffix_start });
            while (ext < max_ext && history[j - 1 - ext] == history[suffix_start - 1 - ext]) {
                ++ext;
            }
            const size_t total_len = n + ext;
            if (!found || total_len > best_len) {
                found     = true;
                match_pos = j;
                best_len  = total_len;
                if (ext == max_ext_limit) break;
            }
        }
    }
    if (!found) return out;

    size_t copy_max = std::min((size_t) max_m, cur_len - (match_pos + n));
    if (copy_max < std::min((size_t) min_n, (size_t) max_m)) return out;

    // Snap truncated tail matches to clean tile-aligned buckets ({3, 7, 11, 15, 23, 31}) so
    // wide-lane Recall bursts emit up to K=31 tokens/round while keeping verify HIP Graph count minimal!
    copy_max = snap_recall_bucket(copy_max, (size_t) max_m);
    if (copy_max == 0) return out;

    out.reserve(copy_max);
    for (size_t k = 0; k < copy_max; ++k) {
        out.push_back(history[match_pos + n + k]);
    }
    return out;
}

std::vector<int32_t> SpeculativeEngine::fallback_block_propose(const std::vector<int32_t> & history,
                                                               int32_t last_token,
                                                               int width) const {
    // Relaxed suffix continuation (tries n = 4, 3, 2, 1) to populate a parallel block draft
    // when an external DFlash2/MTP neural drafter checkpoint is not loaded.
    for (int n = std::min(4, cfg_.ngram_n + 1); n >= 1; --n) {
        if (history.size() <= (size_t) n) continue;
        std::vector<int32_t> cand = ngram_suffix_search(history, last_token, n, width);
        if (!cand.empty()) return cand;
    }
    return {};
}

DraftProposal SpeculativeEngine::propose(const std::vector<int32_t> & history, int32_t last_token, bool allow_recall) {
    DraftProposal prop;
    if (cfg_.mode == SpecMode::NONE) {
        return prop;
    }

    auto fill_linear_parents = [&](DraftProposal & p) {
        p.parent_idx.resize(p.tokens.size());
        for (size_t i = 0; i < p.tokens.size(); ++i) p.parent_idx[i] = (int32_t) i - 1;
        p.is_tree = false;
    };

    if (allow_recall && (cfg_.mode == SpecMode::NGRAM || cfg_.mode == SpecMode::HYBRID)) {
        recall_sync(history);
        // When a neural drafter is attached in HYBRID mode, require >=4-token match depth before
        // overriding MTP with Recall so incidental 3-gram hits never waste wide MoE verify lanes.
        const int eff_min_n = (cfg_.mode == SpecMode::HYBRID && hook_ != nullptr)
                                  ? std::max(4, cfg_.ngram_n)
                                  : cfg_.ngram_n;
        auto ng = recall_search(history, last_token, eff_min_n, cfg_.ngram_m);
        if (!ng.empty()) {
            prop.tokens = std::move(ng);
            prop.draft_probs.assign(prop.tokens.size(), 1.0f);
            prop.source = SpecMode::NGRAM;
            fill_linear_parents(prop);
            ++stats_.ngram_hits;
            return prop;
        }
        if (cfg_.mode == SpecMode::NGRAM) return prop;
    }

    const SpecMode active = (cfg_.mode == SpecMode::HYBRID) ? cfg_.fallback_mode : cfg_.mode;

    if (active == SpecMode::MTP || active == SpecMode::MTP_GREEDY) {
        const bool greedy = (active == SpecMode::MTP_GREEDY || cfg_.temperature <= 0.0f);
        if (hook_ && hook_->draft_linear(history, last_token, cfg_.draft_len, greedy, prop.tokens, prop.draft_probs)) {
            // Wave 3: MTP-to-Recall Grafting! If HYBRID MTP bridges across an edit/new identifier back onto
            // a known context suffix, extend the draft up to K=31 via O(1) Recall for ZERO extra lm_head cost!
            if (allow_recall && cfg_.mode == SpecMode::HYBRID && !prop.tokens.empty() && (int) prop.tokens.size() < cfg_.ngram_m) {
                std::vector<int32_t> vhist = history;
                vhist.push_back(last_token);
                for (size_t i = 0; i + 1 < prop.tokens.size(); ++i) vhist.push_back(prop.tokens[i]);
                const int rem = cfg_.ngram_m - (int) prop.tokens.size();
                auto graft = recall_search(vhist, prop.tokens.back(), std::max(4, cfg_.ngram_n), rem);
                if (graft.size() >= 4) {
                    const size_t total = std::min((size_t) cfg_.ngram_m, prop.tokens.size() + graft.size());
                    const size_t target_k = snap_recall_bucket(total, (size_t) cfg_.ngram_m);
                    if (target_k > prop.tokens.size()) {
                        const size_t add = std::min(graft.size(), target_k - prop.tokens.size());
                        for (size_t k = 0; k < add; ++k) {
                            prop.tokens.push_back(graft[k]);
                            prop.draft_probs.push_back(1.0f);
                        }
                        ++stats_.ngram_hits;
                    }
                }
            }
            prop.source = active;
            fill_linear_parents(prop);
            ++stats_.neural_proposals;
            return prop;
        }
        // Fallback suffix continuation if no draft checkpoint is attached.
        prop.tokens = fallback_block_propose(history, last_token, cfg_.draft_len);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = active;
        fill_linear_parents(prop);
        return prop;
    }

    if (active == SpecMode::DFLASH || active == SpecMode::DFLASH2) {
        const int steps = (active == SpecMode::DFLASH2) ? 1 : std::max(2, cfg_.diffusion_steps);
        if (hook_ && hook_->draft_block_parallel(history, last_token, cfg_.block_size, steps, prop.tokens, prop.draft_probs)) {
            prop.source = active;
            fill_linear_parents(prop);
            ++stats_.neural_proposals;
            return prop;
        }
        prop.tokens = fallback_block_propose(history, last_token, cfg_.block_size);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = active;
        fill_linear_parents(prop);
        return prop;
    }

    if (active == SpecMode::DSPARK) {
        // Wave 11J: O(1) Prompt-Lookup Recall + DSpark-to-Recall Grafting (capped at K<=15 -> T<=16 single-loop!).
        // On file edits, code refactoring & summaries, exact >=4-gram matches bypass DSpark (~0.05 ms) and verify
        // up to 15 exact tokens in ONE MoE sweep (100% token-for-token exact)!
        static const bool use_dspark_recall = []() {
            const char * e = std::getenv("ROCMFPX_DSPARK_NO_RECALL");
            return !(e && std::atoi(e) != 0);
        }();
        constexpr int kDSparkRecallMaxK = 15;
        if (allow_recall && use_dspark_recall && history.size() >= 48) {
            recall_sync(history);
            auto ng = recall_search(history, last_token, 4, kDSparkRecallMaxK);
            if (ng.size() >= 6) {
                prop.tokens = std::move(ng);
                prop.draft_probs.assign(prop.tokens.size(), 1.0f);
                prop.source = SpecMode::NGRAM;
                fill_linear_parents(prop);
                ++stats_.ngram_hits;
                return prop;
            }
        }
        if (hook_ && hook_->draft_tree(history, last_token, cfg_.tree_width, cfg_.tree_branches,
                                       prop.tokens, prop.parent_idx, prop.draft_probs)) {
            // If DSpark produced a linear chain and its tail bridges onto a known 4-gram in context, graft up to K=15!
            bool is_linear = !prop.tokens.empty() && prop.parent_idx.size() == prop.tokens.size();
            for (size_t i = 0; is_linear && i < prop.tokens.size(); ++i) {
                if (prop.parent_idx[i] != (int32_t) i - 1) is_linear = false;
            }
            if (allow_recall && use_dspark_recall && is_linear && history.size() >= 48 &&
                (int) prop.tokens.size() < kDSparkRecallMaxK) {
                std::vector<int32_t> vhist = history;
                vhist.push_back(last_token);
                for (size_t i = 0; i + 1 < prop.tokens.size(); ++i) vhist.push_back(prop.tokens[i]);
                const int rem = kDSparkRecallMaxK - (int) prop.tokens.size();
                auto graft = recall_search(vhist, prop.tokens.back(), 4, rem);
                if (graft.size() >= 4) {
                    const size_t add = std::min<size_t>(graft.size(), (size_t) rem);
                    for (size_t k = 0; k < add; ++k) {
                        const int32_t par = (int32_t) prop.tokens.size() - 1;
                        prop.tokens.push_back(graft[k]);
                        prop.parent_idx.push_back(par);
                        prop.draft_probs.push_back(1.0f);
                    }
                    ++stats_.ngram_hits;
                }
            }
            prop.source  = SpecMode::DSPARK;
            prop.is_tree = true;
            ++stats_.neural_proposals;
            return prop;
        }
        // Build a compact suffix-guided linear/branching DSpark proposal.
        prop.tokens = fallback_block_propose(history, last_token, cfg_.tree_width);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = SpecMode::DSPARK;
        fill_linear_parents(prop);
        return prop;
    }

    return prop;
}

SpecVerifyResult SpeculativeEngine::verify(const DraftProposal & prop,
                                           const std::vector<int32_t> & target_argmax,
                                           const std::vector<float> * target_probs_of_draft,
                                           const std::vector<int32_t> * target_resampled) {
    SpecVerifyResult res;
    const int K = (int) prop.tokens.size();
    res.n_drafted = K;
    ++stats_.rounds;
    stats_.total_drafted += (uint64_t) K;

    if (K == 0 || target_argmax.empty()) {
        if (!target_argmax.empty()) {
            res.accepted_tokens.push_back(target_argmax[0]);
            stats_.total_emitted += 1;
        }
        return res;
    }

    // Tree verification path (DSpark): walk from root (-1) picking matching child at each depth.
    if (prop.is_tree && prop.parent_idx.size() == prop.tokens.size()) {
        int cur_node = -1; // -1 maps to target_argmax[0]; node i maps to target_argmax[i + 1]
        while (true) {
            const int32_t target_next = target_argmax[cur_node + 1];
            int matched_child = -1;
            for (int i = 0; i < K; ++i) {
                if (prop.parent_idx[i] == cur_node && prop.tokens[i] == target_next) {
                    matched_child = i;
                    break;
                }
            }
            if (matched_child >= 0) {
                res.accepted_tokens.push_back(prop.tokens[matched_child]);
                ++res.n_accepted;
                cur_node = matched_child;
            } else {
                // Append the corrected/bonus token from target and stop.
                res.accepted_tokens.push_back(target_next);
                break;
            }
        }
        stats_.total_accepted += (uint64_t) res.n_accepted;
        stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
        return res;
    }

    // Linear chain verification (MTP, MTP-Greedy, DFlash, DFlash2, Ngram, Hybrid).
    const bool stochastic = (cfg_.mode == SpecMode::MTP && cfg_.temperature > 0.0f &&
                             target_probs_of_draft != nullptr && target_resampled != nullptr &&
                             target_probs_of_draft->size() >= (size_t) K &&
                             target_resampled->size() >= (size_t) (K + 1));

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int i = 0; i < K; ++i) {
        if (!stochastic) {
            if (prop.tokens[i] == target_argmax[i]) {
                res.accepted_tokens.push_back(prop.tokens[i]);
                ++res.n_accepted;
            } else {
                res.accepted_tokens.push_back(target_argmax[i]);
                res.rewind_from = i;
                stats_.total_accepted += (uint64_t) res.n_accepted;
                stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
                return res;
            }
        } else {
            const float p_t = (*target_probs_of_draft)[i];
            const float p_d = std::max(1e-8f, i < (int) prop.draft_probs.size() ? prop.draft_probs[i] : 1.0f);
            const float accept_prob = std::min(1.0f, p_t / p_d);
            if (u01(rng_) < accept_prob) {
                res.accepted_tokens.push_back(prop.tokens[i]);
                ++res.n_accepted;
            } else {
                res.accepted_tokens.push_back((*target_resampled)[i]);
                res.rewind_from = i;
                stats_.total_accepted += (uint64_t) res.n_accepted;
                stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
                return res;
            }
        }
    }

    // All K drafts accepted -> append the bonus token predicted after draft[K-1]!
    const int32_t bonus = stochastic ? (*target_resampled)[K] : target_argmax[K];
    res.accepted_tokens.push_back(bonus);
    res.rewind_from = K;
    stats_.total_accepted += (uint64_t) res.n_accepted;
    stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
    return res;
}

namespace {

int32_t sample_cand_vec(const std::vector<SampleCand> & cands,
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

} // namespace

BlockVerifyOutcome verify_block_exact(const std::vector<int32_t> & drafts,
                                      const std::vector<std::vector<SampleCand>> & p_rows,
                                      const std::vector<const std::vector<SampleCand> *> & q_rows,
                                      std::mt19937_64 & rng) {
    BlockVerifyOutcome out{};
    const int K = (int) drafts.size();
    if (K <= 0 || (int) p_rows.size() <= K) {
        out.accepted = 0;
        out.bonus_token = p_rows.empty() ? 0 : sample_cand_vec(p_rows[0], rng, -1);
        return out;
    }

    // Forward cumulative ratio: gam[0] = 1, gam[i] = min(1, gam[i-1] * p_{i-1}(x_{i-1}) / q_{i-1}(x_{i-1}))
    std::vector<double> gam((size_t) (K + 1), 1.0);
    for (int i = 1; i <= K; ++i) {
        const int32_t d_tok = drafts[(size_t) (i - 1)];
        double p_d = 0.0;
        for (const auto & c : p_rows[(size_t) (i - 1)]) {
            if (c.id == d_tok) { p_d = c.prob; break; }
        }
        const std::vector<SampleCand> * qd = (i - 1 < (int) q_rows.size()) ? q_rows[(size_t) (i - 1)] : nullptr;
        double q_d = 1.0;
        if (qd != nullptr && !qd->empty()) {
            q_d = 0.0;
            for (const auto & c : *qd) {
                if (c.id == d_tok) { q_d = c.prob; break; }
            }
        }
        gam[(size_t) i] = (q_d > 0.0) ? std::min(1.0, gam[(size_t) (i - 1)] * (p_d / q_d)) : 0.0;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (gam[(size_t) K] >= 1.0 - 1e-12 || u01(rng) < gam[(size_t) K]) {
        out.accepted = K;
        out.bonus_token = sample_cand_vec(p_rows[(size_t) K], rng, -1);
        return out;
    }

    std::vector<SampleCand> res_dist;
    for (int j = K - 1; j >= 1; --j) {
        const auto & pj = p_rows[(size_t) j];
        const std::vector<SampleCand> * qj = (j < (int) q_rows.size()) ? q_rows[(size_t) j] : nullptr;
        const double gj = gam[(size_t) j];
        res_dist.clear();
        double Mj = 0.0;
        double p_sum = 0.0;
        for (const auto & pc : pj) {
            p_sum += pc.prob;
            double qv = 0.0;
            if (qj != nullptr && !qj->empty()) {
                for (const auto & qc : *qj) {
                    if (qc.id == pc.id) { qv = qc.prob; break; }
                }
            } else if (pc.id == drafts[(size_t) j]) {
                qv = 1.0;
            }
            const double rv = gj * pc.prob - qv;
            if (rv > 0.0) {
                res_dist.push_back({ pc.id, pc.logit, rv });
                Mj += rv;
            }
        }
        double q_sum = 1.0;
        if (qj != nullptr && !qj->empty()) {
            q_sum = 0.0;
            for (const auto & qc : *qj) q_sum += qc.prob;
        }
        const double Uj = Mj + std::max(0.0, q_sum - gj * p_sum);
        const bool acc_j = (Uj <= 1e-15) ? (Mj > 1e-15) : (u01(rng) * Uj < Mj);
        if (acc_j && Mj > 1e-15) {
            for (auto & rc : res_dist) rc.prob /= Mj;
            out.accepted = j;
            out.bonus_token = sample_cand_vec(res_dist, rng, -1);
            return out;
        }
    }

    // Fallback to tau = 0: sample from exact residual (p_0 - q_0)_+
    out.accepted = 0;
    const auto & p0d = p_rows[0];
    const std::vector<SampleCand> * q0d = (!q_rows.empty()) ? q_rows[0] : nullptr;
    if (q0d != nullptr && !q0d->empty()) {
        res_dist.clear();
        double rsum = 0.0;
        for (const auto & pc : p0d) {
            double qv = 0.0;
            for (const auto & qc : *q0d) {
                if (qc.id == pc.id) { qv = qc.prob; break; }
            }
            const double rv = pc.prob - qv;
            if (rv > 0.0) {
                res_dist.push_back({ pc.id, pc.logit, rv });
                rsum += rv;
            }
        }
        if (rsum > 1e-12) {
            for (auto & rc : res_dist) rc.prob /= rsum;
            out.bonus_token = sample_cand_vec(res_dist, rng, -1);
        } else {
            out.bonus_token = sample_cand_vec(p0d, rng, -1);
        }
    } else {
        out.bonus_token = sample_cand_vec(p0d, rng, drafts[0]);
    }
    return out;
}

} // namespace rocmfpx
