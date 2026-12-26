#pragma once

// ROCmFPX-Engine Clean-Room ThinkLoopGuard (MIT License)
//
// 100% original implementation for ROCmFPX-Engine providing:
//   1. Span-Aware DRY (Don't Repeat Yourself) suffix-match logit penalties scoped to
//      <think> reasoning spans (with automatic window reset on </think> so the final
//      answer is never penalized for repeating code or identifiers planned during reasoning).
//      Conceptual attribution: exponential suffix-match repetition penalty inspired by
//      Philipp Emanuel Weidmann's DRY sampling algorithm.
//   2. Think-Loop Escalation & Recall Brake: suppresses N-gram/Recall speculative amplification
//      when a <think> suffix repeats, and forces clean exit out of <think> after repeated
//      long-span reasoning cycles.
//   3. Answer-Tail Protection: reserves the final N tokens of max_tokens (or enforces an
//      optional think_budget) by cleanly emitting the model's exact closing think tag so
//      reasoning models produce a complete answer instead of truncating with empty content.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocmfpx {

struct ThinkGuardConfig {
    bool  enabled               = false; // Master switch (--think-loop-guard or per-request)
    bool  in_thinking_initially = false; // True when chat template opened <think> in prompt
    bool  span_aware_think_only = true;  // True = apply DRY only inside <think>; false = all spans (reset on </think>)
    float dry_multiplier        = 0.8f;  // Escalating suffix-match penalty scale (0 disables DRY)
    float dry_base              = 1.75f; // Exponential base: mult * base^(match_len - allowed_len)
    int   dry_allowed_length    = 4;     // Minimum repeated suffix length before applying DRY (4 avoids penalizing short code/math idioms)
    int   dry_penalty_last_n    = 2048;  // Sliding window inside active span (0 = entire span)
    int   loop_break_hits       = 4;     // Severe repeating-span hits inside <think> before forcing clean exit
    int   loop_min_span         = 6;     // Suffix match length counted as a severe <think> cycle hit
    int   think_budget_tokens   = 0;     // Optional hard limit on tokens emitted inside <think> (0 = unlimited)
    int   answer_tail_tokens    = 256;   // Reserve final N tokens of max_new_tokens for the final answer (0 = disabled)
    bool  content_loop_guard    = true;  // High-threshold emergency loop guard inside content / <tool_call> spans
    int   content_loop_abort_hits = 24;  // Consecutive severe content-loop tokens before clean early abort (0 = penalty only)

    std::vector<int32_t> think_start_ids;       // Exact token sequence entering <think> (e.g. <think>)
    std::vector<int32_t> think_end_ids;         // Exact token sequence closing <think> (e.g. </think>)
    std::vector<int32_t> think_exit_suffix_ids; // Optional clean paragraph break emitted after forced </think> (e.g. \n\n)
    std::vector<int32_t> breaker_ids;           // Structural sequence-breaker token IDs (e.g. \n, :, ")
};

struct ThinkGuardStats {
    uint64_t dry_steps_applied    = 0;
    uint64_t dry_tokens_penalized = 0;
    uint64_t recall_brakes        = 0;
    uint64_t loop_forced_exits    = 0;
    uint64_t budget_forced_exits  = 0;
    uint64_t tail_forced_exits    = 0;
    uint64_t content_loop_aborts  = 0;
    int      max_match_len_seen   = 0;
};

class ThinkLoopGuard {
public:
    ThinkLoopGuard() = default;

    void init(const ThinkGuardConfig & cfg, int max_new_tokens);

    bool is_enabled() const { return active_; }
    bool in_thinking() const { return in_thinking_; }
    bool has_forced_token() const { return force_cursor_ < forced_queue_.size(); }
    int  think_tokens_emitted() const { return think_tokens_; }
    int  severe_loop_hits() const { return severe_loop_hits_; }
    bool should_abort_content_loop() const { return active_ && !in_thinking_ && content_loop_abort_; }
    const ThinkGuardStats & stats() const { return stats_; }

    // True when Recall / N-gram speculative drafting should be suppressed so it cannot amplify a <think> loop.
    bool suppress_recall() const;

    // Maximum speculative draft width K allowed before reaching a think-budget or answer-tail boundary.
    // Returns a large value when no deterministic boundary is imminent.
    int max_spec_draft_k(int total_generated) const;

    // Evaluates loop-break, think-budget, and answer-tail triggers.
    // If triggered while in <think> with valid think_end_ids, queues the exact closing sequence and returns true.
    bool check_and_arm_exit(int total_generated);

    // Pops the next forced closing token (caller checks has_forced_token() first).
    int32_t pop_forced_token();

    // Computes span-aware DRY logit penalties for the current state plus an optional speculative lookahead suffix
    // `extra_toks[0..extra_len-1]` (tokens tentatively accepted earlier in the same speculative verify round).
    // Leaves `out_penalties` empty whenever DRY is inactive or no suffix match >= dry_allowed_length exists.
    void compute_dry_penalties(const int32_t * extra_toks,
                               int extra_len,
                               std::unordered_map<int32_t, float> & out_penalties,
                               int * out_max_match = nullptr) const;

    // Records a newly committed/emitted token and updates <think> span tracking and severe loop counters.
    void observe_token(int32_t tok);

    // Helper: collect single-token structural sequence breakers from a tokenizer decoder callback.
    static std::vector<int32_t> default_breaker_ids(int vocab_size,
                                                    const std::function<std::string(int32_t)> & decode_fn);

private:
    bool is_breaker(int32_t tok) const;
    bool suffix_matches(const std::vector<int32_t> & seq, const std::vector<int32_t> & pat) const;
    int  effective_tail_reserve() const;

    ThinkGuardConfig             cfg_;
    bool                         active_            = false;
    bool                         in_thinking_       = false;
    bool                         think_closed_once_ = false;
    int                          max_new_tokens_    = 0;
    int                          think_tokens_      = 0;
    int                          severe_loop_hits_  = 0;
    int                          clean_think_run_   = 0;
    int                          content_loop_hits_ = 0;
    bool                         content_loop_abort_ = false;
    int                          last_match_len_    = 0;
    size_t                       span_start_idx_    = 0;
    std::vector<int32_t>         gen_tokens_;
    std::unordered_set<int32_t>  breaker_set_;
    std::vector<int32_t>         forced_queue_;
    size_t                       force_cursor_      = 0;
    mutable ThinkGuardStats      stats_;
};

} // namespace rocmfpx
