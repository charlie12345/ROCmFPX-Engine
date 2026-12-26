#include "rocmfpx/think_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>

namespace rocmfpx {

void ThinkLoopGuard::init(const ThinkGuardConfig & cfg, int max_new_tokens) {
    cfg_               = cfg;
    max_new_tokens_    = std::max(0, max_new_tokens);
    in_thinking_       = cfg.in_thinking_initially;
    think_closed_once_ = false;
    think_tokens_       = 0;
    severe_loop_hits_   = 0;
    clean_think_run_    = 0;
    content_loop_hits_  = 0;
    content_loop_abort_ = false;
    last_match_len_     = 0;
    span_start_idx_    = 0;
    gen_tokens_.clear();
    forced_queue_.clear();
    force_cursor_      = 0;
    stats_             = ThinkGuardStats{};

    breaker_set_.clear();
    breaker_set_.reserve(cfg_.breaker_ids.size() * 2 + 8);
    for (int32_t b : cfg_.breaker_ids) {
        if (b >= 0) breaker_set_.insert(b);
    }

    // Under ROCMFPX_EXACT_PARITY, never perturb logits with DRY or heuristic loop-breaks,
    // while still honoring deterministic zero-perturbation think-budget / answer-tail exits.
    const char * ep = std::getenv("ROCMFPX_EXACT_PARITY");
    const bool exact_parity = (ep && std::atoi(ep) != 0);
    if (exact_parity) {
        cfg_.dry_multiplier          = 0.0f;
        cfg_.loop_break_hits         = 0;
        cfg_.content_loop_guard      = false;
        cfg_.content_loop_abort_hits = 0;
    }

    const bool has_dry    = (cfg_.dry_multiplier > 0.0f && cfg_.dry_base > 1.0f && cfg_.dry_allowed_length >= 1);
    const bool has_exit   = !cfg_.think_end_ids.empty() &&
                            (cfg_.loop_break_hits > 0 || cfg_.think_budget_tokens > 0 || cfg_.answer_tail_tokens > 0);
    const bool has_cloop  = cfg_.content_loop_guard && (cfg_.dry_multiplier > 0.0f || cfg_.content_loop_abort_hits > 0);
    active_ = cfg_.enabled && (has_dry || has_exit || has_cloop);
}

bool ThinkLoopGuard::is_breaker(int32_t tok) const {
    return !breaker_set_.empty() && breaker_set_.find(tok) != breaker_set_.end();
}

bool ThinkLoopGuard::suffix_matches(const std::vector<int32_t> & seq, const std::vector<int32_t> & pat) const {
    if (pat.empty() || seq.size() < pat.size()) return false;
    const size_t off = seq.size() - pat.size();
    for (size_t i = 0; i < pat.size(); ++i) {
        if (seq[off + i] != pat[i]) return false;
    }
    return true;
}

int ThinkLoopGuard::effective_tail_reserve() const {
    if (cfg_.answer_tail_tokens <= 0 || max_new_tokens_ < 64) return 0;
    // Cap reserve at half of max_new_tokens so moderate max_tokens (e.g. 256-512) still get real thinking room.
    return std::min(cfg_.answer_tail_tokens, max_new_tokens_ / 2);
}

bool ThinkLoopGuard::suppress_recall() const {
    if (!active_) return false;
    if (!in_thinking_) {
        if (content_loop_hits_ > 0 || content_loop_abort_) {
            ++stats_.recall_brakes;
            return true;
        }
        return false;
    }
    if (has_forced_token()) return true;
    if (cfg_.dry_multiplier <= 0.0f && cfg_.loop_break_hits <= 0) return false;
    const int brake_len = std::max(3, std::min(4, cfg_.loop_min_span));
    if (severe_loop_hits_ > 0 || last_match_len_ >= brake_len) {
        ++stats_.recall_brakes;
        return true;
    }
    return false;
}

int ThinkLoopGuard::max_spec_draft_k(int total_generated) const {
    if (!active_ || !in_thinking_ || cfg_.think_end_ids.empty()) return 1000000;
    if (has_forced_token()) return 0;

    int limit = 1000000;
    if (cfg_.think_budget_tokens > 0) {
        const int rem_budget = cfg_.think_budget_tokens - think_tokens_;
        limit = std::min(limit, std::max(0, rem_budget));
    }
    const int tail_res = effective_tail_reserve();
    if (tail_res > 0) {
        // Reserve tail_res tokens AFTER the closing tag (+ optional exit suffix) sequence.
        const int close_len = (int) (cfg_.think_end_ids.size() + cfg_.think_exit_suffix_ids.size());
        const int trigger_at = max_new_tokens_ - tail_res - close_len;
        const int rem_before_tail = trigger_at - total_generated;
        limit = std::min(limit, std::max(0, rem_before_tail));
    }
    return limit;
}

bool ThinkLoopGuard::check_and_arm_exit(int total_generated) {
    if (!active_ || !in_thinking_ || cfg_.think_end_ids.empty()) return false;
    if (has_forced_token()) return true;

    bool trigger_loop   = (cfg_.loop_break_hits > 0 && severe_loop_hits_ >= cfg_.loop_break_hits);
    bool trigger_budget = (cfg_.think_budget_tokens > 0 && think_tokens_ >= cfg_.think_budget_tokens);
    bool trigger_tail   = false;
    const int tail_res  = effective_tail_reserve();
    if (tail_res > 0) {
        const int close_len = (int) (cfg_.think_end_ids.size() + cfg_.think_exit_suffix_ids.size());
        const int trigger_at = max_new_tokens_ - tail_res - close_len;
        if (total_generated >= trigger_at && total_generated < max_new_tokens_) {
            trigger_tail = true;
        }
    }

    if (!trigger_loop && !trigger_budget && !trigger_tail) return false;

    forced_queue_ = cfg_.think_end_ids;
    forced_queue_.insert(forced_queue_.end(), cfg_.think_exit_suffix_ids.begin(), cfg_.think_exit_suffix_ids.end());
    force_cursor_ = 0;
    if (trigger_loop)        ++stats_.loop_forced_exits;
    else if (trigger_budget) ++stats_.budget_forced_exits;
    else if (trigger_tail)   ++stats_.tail_forced_exits;
    return true;
}

int32_t ThinkLoopGuard::pop_forced_token() {
    if (force_cursor_ >= forced_queue_.size()) return -1;
    return forced_queue_[force_cursor_++];
}

void ThinkLoopGuard::compute_dry_penalties(const int32_t * extra_toks,
                                           int extra_len,
                                           std::unordered_map<int32_t, float> & out_penalties,
                                           int * out_max_match) const {
    out_penalties.clear();
    if (out_max_match) *out_max_match = 0;
    if (!active_ || cfg_.dry_multiplier <= 0.0f || cfg_.dry_base <= 1.0f) return;

    // Determine effective <think> state after tentative extra_toks (speculative verify lookahead).
    bool eff_in_think = in_thinking_;
    bool eff_closed   = think_closed_once_;
    size_t eff_span_start = span_start_idx_;
    const size_t base_n = gen_tokens_.size();
    const int eff_extra = (extra_toks && extra_len > 0) ? extra_len : 0;
    const size_t total_n = base_n + (size_t) eff_extra;

    auto tok_at = [&](size_t idx) -> int32_t {
        return (idx < base_n) ? gen_tokens_[idx] : extra_toks[idx - base_n];
    };
    auto suffix_matches_at = [&](size_t len, const std::vector<int32_t> & pat) -> bool {
        if (pat.empty() || len < pat.size()) return false;
        const size_t off = len - pat.size();
        for (size_t j = 0; j < pat.size(); ++j) {
            if (tok_at(off + j) != pat[j]) return false;
        }
        return true;
    };

    // Exact lookahead update for single-token AND multi-token think_start / think_end tags inside extra_toks.
    if (eff_extra > 0) {
        for (int e = 0; e < eff_extra; ++e) {
            const size_t pos_after = base_n + (size_t) e + 1;
            if (eff_in_think && suffix_matches_at(pos_after, cfg_.think_end_ids)) {
                eff_in_think   = false;
                eff_closed     = true;
                eff_span_start = pos_after;
            } else if (!eff_in_think && !eff_closed && suffix_matches_at(pos_after, cfg_.think_start_ids)) {
                eff_in_think   = true;
                eff_span_start = pos_after;
            }
        }
    }

    // High-threshold emergency loop guard inside content / <tool_call> spans (catches runaway
    // degenerate repeats like `this\.this\.` or `:onFence?STONE` without touching normal code/JSON!).
    if (!eff_in_think && cfg_.content_loop_guard && total_n > eff_span_start + 8) {
        const size_t avail_c = total_n - eff_span_start;
        for (size_t p = 1; p <= 32; ++p) {
            const size_t min_reps = (p == 1) ? 14u : ((p == 2) ? 10u : ((p <= 6) ? 8u : 6u));
            if (avail_c < p * min_reps) continue;
            size_t match_toks = 0;
            const size_t max_cmp = std::min<size_t>(avail_c - p, p * 24u);
            while (match_toks < max_cmp &&
                   tok_at(total_n - 1 - match_toks) == tok_at(total_n - 1 - p - match_toks)) {
                ++match_toks;
            }
            const size_t reps = (match_toks / p) + 1u;
            if (reps >= min_reps) {
                const int32_t next_cyc = tok_at(total_n - p);
                const float cpen = std::min(64.0f, 16.0f * (float) (reps - min_reps + 1u));
                auto it = out_penalties.find(next_cyc);
                if (it == out_penalties.end() || cpen > it->second) out_penalties[next_cyc] = cpen;
            }
        }
        // Low-entropy degenerate chatter inside content (<=3 distinct token IDs across 48 consecutive tokens)
        if (avail_c >= 48) {
            int32_t uniq[4] = {};
            int n_uniq = 0;
            for (size_t k = 0; k < 48; ++k) {
                const int32_t t = tok_at(total_n - 1 - k);
                bool found = false;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq[u] == t) { found = true; break; }
                }
                if (!found) {
                    if (n_uniq >= 3) { n_uniq = 4; break; }
                    uniq[n_uniq++] = t;
                }
            }
            if (n_uniq <= 3) {
                for (int u = 0; u < n_uniq; ++u) {
                    auto it = out_penalties.find(uniq[u]);
                    if (it == out_penalties.end() || 24.0f > it->second) out_penalties[uniq[u]] = 24.0f;
                }
            }
        }
    }

    if (cfg_.span_aware_think_only && !eff_in_think) {
        if (!out_penalties.empty()) {
            ++stats_.dry_steps_applied;
            stats_.dry_tokens_penalized += (uint64_t) out_penalties.size();
        }
        return;
    }

    const int min_len = std::max(1, cfg_.dry_allowed_length);
    if (total_n <= eff_span_start + 2) return;

    // Breaker-agnostic exact adjacent short-cycle + low-entropy chatter detector inside <think>
    // (catches e.g. "Let\n\nLet\n\n" and `;""""""";""";` / ``=`.`.`=`.`` that otherwise reset on breakers).
    if (eff_in_think) {
        const size_t avail_cyc = total_n - eff_span_start;
        for (size_t p = 1; p <= 8; ++p) {
            const size_t min_reps = (p == 1) ? 4u : 3u;
            if (avail_cyc < p * min_reps) continue;
            size_t match_toks = 0;
            const size_t max_cmp = std::min<size_t>(avail_cyc - p, p * 12u);
            while (match_toks < max_cmp &&
                   tok_at(total_n - 1 - match_toks) == tok_at(total_n - 1 - p - match_toks)) {
                ++match_toks;
            }
            const size_t reps = (match_toks / p) + 1u;
            if (reps >= min_reps) {
                const int32_t next_cyc = tok_at(total_n - p);
                if (cfg_.think_end_ids.empty() || next_cyc != cfg_.think_end_ids[0]) {
                    const float cpen = std::min(64.0f, 8.0f * (float) (reps - min_reps + 1u));
                    auto it = out_penalties.find(next_cyc);
                    if (it == out_penalties.end() || cpen > it->second) out_penalties[next_cyc] = cpen;
                }
            }
        }
        // Low-entropy punctuation/quote chatter: <=4 distinct token IDs across 32 consecutive <think> tokens
        if (avail_cyc >= 32) {
            int32_t uniq[5] = {};
            int n_uniq = 0;
            for (size_t k = 0; k < 32; ++k) {
                const int32_t t = tok_at(total_n - 1 - k);
                bool found = false;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq[u] == t) { found = true; break; }
                }
                if (!found) {
                    if (n_uniq >= 4) { n_uniq = 5; break; }
                    uniq[n_uniq++] = t;
                }
            }
            if (n_uniq <= 4) {
                for (int u = 0; u < n_uniq; ++u) {
                    if (!cfg_.think_end_ids.empty() && uniq[u] == cfg_.think_end_ids[0]) continue;
                    auto it = out_penalties.find(uniq[u]);
                    if (it == out_penalties.end() || 24.0f > it->second) out_penalties[uniq[u]] = 24.0f;
                }
            }
        }
    }

    if (total_n <= eff_span_start + (size_t) min_len) {
        if (!out_penalties.empty()) {
            ++stats_.dry_steps_applied;
            stats_.dry_tokens_penalized += (uint64_t) out_penalties.size();
        }
        return;
    }

    const int32_t last_tok = tok_at(total_n - 1);
    if (is_breaker(last_tok)) {
        if (!out_penalties.empty()) {
            ++stats_.dry_steps_applied;
            stats_.dry_tokens_penalized += (uint64_t) out_penalties.size();
        }
        return;
    }

    const size_t span_len = total_n - eff_span_start;
    const size_t win_len  = (cfg_.dry_penalty_last_n > 0)
                                ? std::min<size_t>(span_len, (size_t) cfg_.dry_penalty_last_n)
                                : span_len;
    const size_t win_begin = total_n - win_len;

    // Cache-friendly backward suffix scan inside the active span window (~2-5 us for 2048 tokens).
    std::unordered_map<int32_t, int> best_len;
    int max_seen = 0;
    const size_t tail_idx = total_n - 1;
    for (size_t i = tail_idx; i > win_begin; ) {
        --i;
        if (tok_at(i) != last_tok) continue;
        // Walk backward matching suffix [i - m + 1 .. i] == [tail_idx - m + 1 .. tail_idx], stopping on breakers.
        int m = 1;
        const size_t max_back = std::min<size_t>(i - win_begin, (size_t) 128);
        while ((size_t) m <= max_back) {
            const int32_t a = tok_at(i - (size_t) m);
            const int32_t b = tok_at(tail_idx - (size_t) m);
            if (a != b || is_breaker(a)) break;
            ++m;
        }
        if (m >= min_len) {
            const int32_t next_tok = tok_at(i + 1);
            // Never penalize the closing </think> token itself!
            if (!cfg_.think_end_ids.empty() && next_tok == cfg_.think_end_ids[0]) continue;
            auto it = best_len.find(next_tok);
            if (it == best_len.end() || m > it->second) {
                best_len[next_tok] = m;
            }
            if (m > max_seen) max_seen = m;
        }
    }

    if (out_max_match) *out_max_match = max_seen;
    if (best_len.empty()) {
        if (!out_penalties.empty()) {
            ++stats_.dry_steps_applied;
            stats_.dry_tokens_penalized += (uint64_t) out_penalties.size();
        }
        return;
    }

    // Escalate gently when inside <think> and severe loop hits have already accumulated.
    const float loop_boost = (eff_in_think && severe_loop_hits_ > 0)
                                 ? (1.0f + 0.35f * (float) severe_loop_hits_)
                                 : 1.0f;
    for (const auto & kv : best_len) {
        const int exp_pow = std::min(16, kv.second - min_len);
        const float pen = std::min(64.0f, cfg_.dry_multiplier * loop_boost *
                                          std::pow(cfg_.dry_base, (float) exp_pow));
        if (pen > 0.0f) {
            auto it = out_penalties.find(kv.first);
            if (it == out_penalties.end() || pen > it->second) out_penalties[kv.first] = pen;
        }
    }
    if (!out_penalties.empty()) {
        ++stats_.dry_steps_applied;
        stats_.dry_tokens_penalized += (uint64_t) out_penalties.size();
        if (max_seen > stats_.max_match_len_seen) stats_.max_match_len_seen = max_seen;
    }
}

void ThinkLoopGuard::observe_token(int32_t tok) {
    if (!active_) return;

    // Measure whether this newly emitted token continued a repeated span BEFORE appending it.
    int matched = 0;
    const bool need_scan = (cfg_.dry_multiplier > 0.0f || cfg_.loop_break_hits > 0);
    if (need_scan && in_thinking_ && gen_tokens_.size() > span_start_idx_ + 2 && !is_breaker(tok)) {
        const size_t n = gen_tokens_.size();
        const size_t span_len = n - span_start_idx_;
        const size_t win_len  = (cfg_.dry_penalty_last_n > 0)
                                    ? std::min<size_t>(span_len, (size_t) cfg_.dry_penalty_last_n)
                                    : span_len;
        const size_t win_begin = n - win_len;
        // Find longest match ending at n-1 whose next token equals `tok`.
        for (size_t i = n - 1; i > win_begin; ) {
            --i;
            if (gen_tokens_[i + 1] != tok) continue;
            int m = 0;
            const size_t max_back = std::min<size_t>(i - win_begin + 1, (size_t) 128);
            while ((size_t) m < max_back) {
                const int32_t a = gen_tokens_[i - (size_t) m];
                const int32_t b = gen_tokens_[n - 1 - (size_t) m];
                if (a != b || is_breaker(a)) break;
                ++m;
            }
            if (m > matched) matched = m;
        }
    }
    last_match_len_ = matched;

    gen_tokens_.push_back(tok);

    if (in_thinking_) {
        ++think_tokens_;
        if (suffix_matches(gen_tokens_, cfg_.think_end_ids)) {
            in_thinking_        = false;
            think_closed_once_  = true;
            severe_loop_hits_   = 0;
            clean_think_run_    = 0;
            content_loop_hits_  = 0;
            content_loop_abort_ = false;
            last_match_len_     = 0;
            span_start_idx_     = gen_tokens_.size(); // Fresh span window for final answer!
            return;
        }
        bool cyc_loop = false;
        const size_t gn = gen_tokens_.size();
        const size_t avail_cyc = (gn > span_start_idx_) ? (gn - span_start_idx_) : 0;
        for (size_t p = 1; p <= 8 && !cyc_loop; ++p) {
            const size_t min_reps = (p == 1) ? 6u : 4u;
            if (avail_cyc < p * min_reps) continue;
            bool ok = true;
            for (size_t k = 0; k < p * (min_reps - 1u); ++k) {
                if (gen_tokens_[gn - 1 - k] != gen_tokens_[gn - 1 - p - k]) {
                    ok = false;
                    break;
                }
            }
            if (ok) cyc_loop = true;
        }
        if (!cyc_loop && avail_cyc >= 32) {
            int32_t uniq[5] = {};
            int n_uniq = 0;
            for (size_t k = 0; k < 32; ++k) {
                const int32_t t = gen_tokens_[gn - 1 - k];
                bool found = false;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq[u] == t) { found = true; break; }
                }
                if (!found) {
                    if (n_uniq >= 4) { n_uniq = 5; break; }
                    uniq[n_uniq++] = t;
                }
            }
            if (n_uniq <= 4) cyc_loop = true;
        }
        const int sev_min = std::max(3, cfg_.loop_min_span);
        if (matched >= sev_min || cyc_loop) {
            ++severe_loop_hits_;
            clean_think_run_ = 0;
            if (matched > stats_.max_match_len_seen) stats_.max_match_len_seen = matched;
        } else {
            ++clean_think_run_;
            if (clean_think_run_ >= 16 && severe_loop_hits_ > 0) {
                --severe_loop_hits_;
                clean_think_run_ = 0;
            }
        }
    } else if (!think_closed_once_ && suffix_matches(gen_tokens_, cfg_.think_start_ids)) {
        in_thinking_        = true;
        severe_loop_hits_   = 0;
        clean_think_run_    = 0;
        content_loop_hits_  = 0;
        content_loop_abort_ = false;
        last_match_len_     = 0;
        span_start_idx_     = gen_tokens_.size();
    } else if (cfg_.content_loop_guard && cfg_.content_loop_abort_hits > 0) {
        const size_t gn = gen_tokens_.size();
        const size_t avail_c = (gn > span_start_idx_) ? (gn - span_start_idx_) : 0;
        bool cloop = false;
        for (size_t p = 1; p <= 32 && !cloop; ++p) {
            const size_t min_reps = (p == 1) ? 14u : ((p == 2) ? 10u : ((p <= 6) ? 8u : 6u));
            if (avail_c < p * min_reps) continue;
            bool ok = true;
            for (size_t k = 0; k < p * (min_reps - 1u); ++k) {
                if (gen_tokens_[gn - 1 - k] != gen_tokens_[gn - 1 - p - k]) {
                    ok = false;
                    break;
                }
            }
            if (ok) cloop = true;
        }
        if (!cloop && avail_c >= 48) {
            int32_t uniq[4] = {};
            int n_uniq = 0;
            for (size_t k = 0; k < 48; ++k) {
                const int32_t t = gen_tokens_[gn - 1 - k];
                bool found = false;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq[u] == t) { found = true; break; }
                }
                if (!found) {
                    if (n_uniq >= 3) { n_uniq = 4; break; }
                    uniq[n_uniq++] = t;
                }
            }
            if (n_uniq <= 3) cloop = true;
        }
        if (cloop) {
            ++content_loop_hits_;
            if (content_loop_hits_ >= cfg_.content_loop_abort_hits && !content_loop_abort_) {
                content_loop_abort_ = true;
                ++stats_.content_loop_aborts;
            }
        } else if (content_loop_hits_ > 0) {
            content_loop_hits_ = std::max(0, content_loop_hits_ - 2);
        }
    }
}

std::vector<int32_t> ThinkLoopGuard::default_breaker_ids(int vocab_size,
                                                         const std::function<std::string(int32_t)> & decode_fn) {
    std::vector<int32_t> out;
    if (!decode_fn || vocab_size <= 0) return out;
    out.reserve(64);
    for (int32_t id = 0; id < vocab_size; ++id) {
        const std::string s = decode_fn(id);
        if (s.empty() || s.size() > 2) continue;
        // Standard structural sequence breakers: newline, double-newline, colon, quote.
        // Intentionally exclude bare "*" so repeating math loops (e.g. "3*7*? 3*7*?") are still caught by DRY.
        if (s == "\n" || s == "\n\n" || s == "\r\n" || s == ":" || s == "\"" || s == ":\n") {
            out.push_back(id);
        }
    }
    return out;
}

} // namespace rocmfpx
