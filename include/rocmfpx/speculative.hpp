#pragma once

#include "types.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace rocmfpx {

// Unified speculative decoding strategy selector.
enum class SpecMode : uint8_t {
    NONE       = 0, // Pure autoregressive decode
    MTP        = 1, // Multi-Token Prediction with lossless stochastic rejection sampling
    MTP_GREEDY = 2, // Multi-Token Prediction exact greedy fast path
    DFLASH     = 3, // Multi-step parallel Block-Diffusion drafter (B=8..16)
    DFLASH2    = 4, // Single-pass hidden-conditioned parallel Block-Diffusion drafter (B=8..16, alpha ~4-6)
    DSPARK     = 5, // Multi-branch adaptive speculative tree + suffix-guided branch pruning
    NGRAM      = 6, // Longest-suffix-first bucket-snapped n-gram drafter ({3,7,15,31})
    HYBRID     = 7, // Cascade: Ngram (bucket-snapped) -> DFlash2 / DSpark / MTP-Greedy
};

inline const char * spec_mode_name(SpecMode m) {
    switch (m) {
        case SpecMode::NONE:       return "none";
        case SpecMode::MTP:        return "mtp";
        case SpecMode::MTP_GREEDY: return "mtp-greedy";
        case SpecMode::DFLASH:     return "dflash";
        case SpecMode::DFLASH2:    return "dflash2";
        case SpecMode::DSPARK:     return "dspark";
        case SpecMode::NGRAM:      return "ngram";
        case SpecMode::HYBRID:     return "hybrid";
        default:                   return "unknown";
    }
}

SpecMode parse_spec_mode(const std::string & s);

struct SpecConfig {
    SpecMode mode            = SpecMode::NONE;
    SpecMode fallback_mode   = SpecMode::MTP_GREEDY; // Used by HYBRID when n-gram misses
    int      draft_len       = 4;                    // Draft tokens for MTP / MTP-Greedy
    int      block_size      = 12;                   // Parallel block width for DFlash / DFlash2 (8..16)
    int      diffusion_steps = 1;                    // Denoising steps (DFlash=2..4, DFlash2=1)
    int      tree_width      = 12;                   // Total tree nodes for DSpark (<= 31)
    int      tree_branches   = 2;                    // Top-K branching factor at high-entropy roots (DSpark)
    int      ngram_n         = 3;                    // Minimum suffix match length
    int      ngram_m         = 31;                   // Maximum n-gram draft length (bucket-snapped)
    float    temperature     = 0.0f;                 // 0.0 = exact greedy
    uint64_t seed            = 42;
};

// A proposed speculative batch (linear chain OR tree for DSpark!).
struct DraftProposal {
    std::vector<int32_t> tokens;         // Proposed draft token IDs (len K <= 31)
    std::vector<int32_t> parent_idx;     // Tree parent (-1 = root/last accepted token; i-1 for linear chains)
    std::vector<float>   draft_probs;    // Draft probability p_draft(token) for stochastic rejection (MTP)
    SpecMode             source = SpecMode::NONE;
    bool                 is_tree = false;
};

struct SpecVerifyResult {
    std::vector<int32_t> accepted_tokens; // Always >= 1 token (accepted drafts + bonus/corrected target token)
    int                  n_drafted   = 0;
    int                  n_accepted  = 0; // Draft tokens accepted (excludes final bonus token)
    int                  rewind_from = 0; // State rollback position if any draft rejected
};

// Candidate token with logit and normalized probability for exact stochastic verification.
struct SampleCand {
    int32_t id    = 0;
    float   logit = 0.0f;
    double  prob  = 0.0;
};

struct BlockVerifyOutcome {
    int     accepted    = 0;  // Number of draft tokens accepted in [0..K]
    int32_t bonus_token = -1; // Exact lossless residual / bonus token
};

// Lossless Exact Block Verification (Sun et al., ICLR 2025):
// Given K drafted tokens drafts[0..K-1], target distributions p_rows[0..K], and draft distributions q_rows[0..K-1]
// (a nullptr or empty entry at step i denotes a point-mass draft on drafts[i]), accepts the longest lossless prefix
// tau in [0..K] and samples the exact residual/bonus token so the joint output matches the target distribution exactly.
BlockVerifyOutcome verify_block_exact(const std::vector<int32_t> & drafts,
                                      const std::vector<std::vector<SampleCand>> & p_rows,
                                      const std::vector<const std::vector<SampleCand> *> & q_rows,
                                      std::mt19937_64 & rng);

struct SpecStats {
    uint64_t rounds            = 0;
    uint64_t total_drafted     = 0;
    uint64_t total_accepted    = 0;
    uint64_t total_emitted     = 0;
    uint64_t ngram_hits        = 0;
    uint64_t neural_proposals  = 0;
    double   draft_time_ms     = 0.0;
    double   verify_time_ms    = 0.0;

    double acceptance_rate() const {
        return total_drafted > 0 ? double(total_accepted) / double(total_drafted) : 0.0;
    }
    double mean_accepted_len() const {
        return rounds > 0 ? double(total_emitted) / double(rounds) : 0.0;
    }
};

// Callback into target or external draft model (e.g. standalone MTP / DFlash2 checkpoint)
// to obtain top-K token proposals conditioned on hidden state + history.
struct NeuralDraftHook {
    // Returns up to `count` drafted tokens (and optional top-2 branches + probabilities).
    virtual ~NeuralDraftHook() = default;
    virtual bool draft_linear(const std::vector<int32_t> & history,
                              int32_t last_token,
                              int count,
                              bool greedy,
                              std::vector<int32_t> & out_tokens,
                              std::vector<float> & out_probs) = 0;

    virtual bool draft_block_parallel(const std::vector<int32_t> & history,
                                      int32_t last_token,
                                      int block_size,
                                      int diffusion_steps,
                                      std::vector<int32_t> & out_tokens,
                                      std::vector<float> & out_probs) = 0;

    virtual bool draft_tree(const std::vector<int32_t> & history,
                            int32_t last_token,
                            int max_nodes,
                            int branches,
                            std::vector<int32_t> & out_tokens,
                            std::vector<int32_t> & out_parents,
                            std::vector<float> & out_probs) = 0;
};

// Unified Speculative Decoding Engine handling all modes (MTP, MTP-Greedy, DFlash, DFlash2, DSpark, Ngram, Hybrid).
class SpeculativeEngine {
public:
    explicit SpeculativeEngine(const SpecConfig & cfg);

    void set_neural_hook(NeuralDraftHook * hook) { hook_ = hook; }
    void reset();

    // Propose next speculative batch given committed token history & last accepted token.
    // Set allow_recall=false when ThinkLoopGuard detects a repeating <think> suffix to brake loop amplification.
    DraftProposal propose(const std::vector<int32_t> & history, int32_t last_token, bool allow_recall = true);

    // Exact target verification for linear chains (MTP, MTP-Greedy, DFlash, DFlash2, Ngram, Hybrid)
    // AND tree batches (DSpark)!
    // target_argmax[0..K]: greedy argmax token at each verified position (pos 0 = last_token, pos i = draft[i-1]).
    // target_probs_of_draft[0..K-1]: optional target prob of draft[i] (for stochastic MTP rejection).
    // target_resampled[0..K]: optional resampled token from target distribution (for stochastic MTP).
    SpecVerifyResult verify(const DraftProposal & prop,
                            const std::vector<int32_t> & target_argmax,
                            const std::vector<float> * target_probs_of_draft = nullptr,
                            const std::vector<int32_t> * target_resampled = nullptr);

    // Longest-suffix-first bucket-snapped n-gram search (snaps truncated tails to {3,7,11,15,23,31}).
    static std::vector<int32_t> ngram_suffix_search(const std::vector<int32_t> & history,
                                                    int32_t last_token,
                                                    int min_n,
                                                    int max_m);

    // Wave 3: O(1) Incremental Rolling-Hash Recall Copy-Proposer (fast even on 64K prompts + MTP-to-Recall grafting!).
    void recall_sync(const std::vector<int32_t> & history);
    std::vector<int32_t> recall_search(const std::vector<int32_t> & history,
                                       int32_t last_token,
                                       int min_n,
                                       int max_m) const;

    const SpecConfig & config() const { return cfg_; }
    const SpecStats &  stats() const { return stats_; }
    SpecStats &        stats_mut() { return stats_; }

private:
    SpecConfig        cfg_;
    SpecStats         stats_;
    NeuralDraftHook * hook_ = nullptr;
    std::mt19937_64   rng_;

    // O(1) Rolling-Hash Recall index over current history (65536 buckets x 4 most-recent positions for 3-grams & 4-grams!)
    static constexpr uint32_t RECALL_MASK  = (1u << 16) - 1u;
    static constexpr int      RECALL_WAYS  = 4;
    struct RecallBucket {
        uint32_t pos[RECALL_WAYS] = {};
        uint8_t  cnt = 0;
        uint8_t  wr  = 0;
    };
    std::vector<RecallBucket> recall_h3_;
    std::vector<RecallBucket> recall_h4_;
    size_t                    recall_indexed_len_ = 0;
    uint64_t                  recall_prefix_sig_  = 0;

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t x = (uint64_t) (uint32_t) a * 0x9E3779B185EBCA87ull
                   ^ ((uint64_t) (uint32_t) b * 0xC2B2AE3D27D4EB4Full)
                   ^ ((uint64_t) (uint32_t) c * 0x165667B19E3779F9ull);
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        return (uint32_t) x & RECALL_MASK;
    }
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t x = (uint64_t) (uint32_t) a * 0x9E3779B185EBCA87ull
                   ^ ((uint64_t) (uint32_t) b * 0xC2B2AE3D27D4EB4Full)
                   ^ ((uint64_t) (uint32_t) c * 0x165667B19E3779F9ull)
                   ^ ((uint64_t) (uint32_t) d * 0x94D049BB133111EBull);
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        return (uint32_t) x & RECALL_MASK;
    }
    static inline void recall_push(RecallBucket & b, uint32_t p) {
        b.pos[b.wr] = p;
        b.wr = (uint8_t) ((b.wr + 1) & (RECALL_WAYS - 1));
        if (b.cnt < RECALL_WAYS) ++b.cnt;
    }

    // Suffix trie/n-gram frequency table built on the fly for fast DSpark/DFlash fallback proposals
    // when no external DFlash2/MTP checkpoint file is supplied.
    std::vector<int32_t> fallback_block_propose(const std::vector<int32_t> & history,
                                                int32_t last_token,
                                                int width) const;
};

} // namespace rocmfpx
