#pragma once

#include "types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocmfpx {

struct GgufTensorInfo {
    struct TensorSlice {
        int      shard_idx  = 0;
        uint64_t abs_offset = 0;
        size_t   nbytes     = 0;
    };
    std::string name;
    uint32_t    n_dims = 0;
    int64_t     ne[4]  = { 1, 1, 1, 1 };
    TensorType  type   = TensorType::UNKNOWN;
    uint64_t    rel_offset = 0; // offset from data_offset
    uint64_t    abs_offset = 0; // absolute byte offset in shard file
    size_t      nbytes     = 0;
    int         shard_idx  = 0;     // shard file index (0 for GGUF & single-file safetensors)
    bool        is_preswizzled = false; // true when stored on disk in AMD_TILE16_SWIZ layout
    std::vector<TensorSlice> virtual_slices; // non-empty for virtually stacked HF per-expert MoE tensors
};

enum class RopeScalingType : uint32_t {
    NONE         = 0,
    LINEAR       = 1,
    LLAMA3       = 2,
    YARN         = 3,
    PROPORTIONAL = 4, // Gemma 4 proportional partial RoPE (only first partial_rotary_factor pairs rotate)
};

// Model-agnostic architecture hyperparameters auto-detected from any GGUF or HF safetensors file.
struct ModelConfig {
    std::string architecture;   // e.g. "llama", "qwen2", "qwen3", "qwen35", "qwen4exp", "gemma2", "gemma3", "deepseek2", "hy_v4", "hy_v4_flash"
    std::string name;
    uint32_t    n_layer         = 0; // trunk layers (excluding nextn MTP layers)
    uint32_t    n_layer_all     = 0; // total block_count in GGUF
    uint32_t    n_layer_nextn   = 0;
    uint32_t    n_vocab         = 0;
    uint32_t    n_embd          = 0;
    uint32_t    n_ff            = 0;
    uint32_t    n_ctx_train     = 4096;
    uint32_t    n_head          = 0;
    uint32_t    n_head_kv       = 0;
    uint32_t    head_dim_k      = 0;
    uint32_t    head_dim_v      = 0;
    uint32_t    rope_dim        = 0;
    float       rope_freq_base  = 10000.0f;
    float       rope_local_freq_base = 0.0f; // Local/sliding-window layer RoPE base (Gemma3/HY4-flash)
    RopeScalingType rope_scaling_type = RopeScalingType::NONE;
    float       rope_factor          = 1.0f;
    uint32_t    rope_orig_ctx        = 0;
    float       rope_low_freq_factor = 1.0f;  // Llama-3 smoothstep low-freq factor
    float       rope_high_freq_factor = 4.0f; // Llama-3 smoothstep high-freq factor
    float       rope_beta_fast       = 32.0f; // YaRN beta_fast
    float       rope_beta_slow       = 1.0f;  // YaRN beta_slow
    float       rope_mscale          = 1.0f;  // YaRN mscale
    float       rope_mscale_all_dim  = 0.0f;  // YaRN mscale_all_dim (0 => use mscale^2 directly)
    float       rope_partial_factor  = 1.0f;  // Proportional RoPE partial_rotary_factor (e.g. 0.25 on Gemma 4 global layers)
    bool        rope_interleaved     = false; // True for interleaved (2i, 2i+1) RoPE (DeepSeek MLA / GLM-4 / HY4)
    float       rms_eps         = 1e-6f;
    bool        rms_weight_plus1 = false; // Gemma/Gemma2/Gemma3 (1 + w) RMSNorm

    // Gemma 2 / Gemma 3 / Gemma 4 / general attention & activation options
    float       embed_scale          = 1.0f;  // sqrt(n_embd) for Gemma2/Gemma3/Gemma4
    bool        use_geglu            = false; // GeGLU (gelu_pytorch_tanh) for Gemma2/Gemma3/Gemma4
    bool        use_geglu_moe        = false; // GeGLU activation inside routed MoE experts (Gemma 4)
    float       swiglu_limit         = 0.0f;  // Clamped SwiGLU limit (10.0 for Tencent HY4 / GPT-OSS)
    float       query_pre_attn_scalar = 0.0f; // >0 => attn_scale = 1/sqrt(query_pre_attn_scalar)
    float       attn_logit_softcap   = 0.0f;  // Gemma2 attention softcapping (e.g. 50.0)
    float       final_logit_softcap  = 0.0f;  // Gemma2/Gemma4 final logit softcapping (e.g. 30.0)
    uint32_t    sliding_window       = 0;     // Per-layer SWA window (0 = full causal)
    uint32_t    sliding_window_pattern = 0;   // Gemma3 cadence (e.g. 6 => every 6th layer global)
    std::vector<uint8_t> is_sliding_window;   // Per-layer SWA flag
    uint32_t    global_head_dim      = 0;     // Full-attention layer head_dim when different from SWA (512 on Gemma 4)
    uint32_t    global_n_head_kv     = 0;     // Full-attention layer n_head_kv when different from SWA (2 on Gemma 4)
    bool        attention_k_eq_v     = false; // Full-attention layers reuse k_proj output as raw V (Gemma 4)
    bool        use_v_norm           = false; // Per-head unweighted RMSNorm on V before KV store (Gemma 4)
    bool        has_dual_ffn         = false; // Parallel Dense MLP + Sparse MoE FFN with 4 post/pre norms + layer_scalar (Gemma 4)
    bool        gemma4_router        = false; // Unweighted RMSNorm * router_scale * hidden_size^-0.5 -> proj -> softmax -> topk -> renorm * per_expert_scale

    // DeepSeek-V2/V3/R1 & Tencent HY4 Multi-Head Latent Attention (MLA) + Gated MLA + Learnable Sink
    bool        use_mla          = false;
    bool        gated_mla        = false; // HY4 elementwise sigmoid gate on MLA output (linear_gate)
    bool        learnable_sink   = false; // HY4 / GPT-OSS per-head learnable attention sink
    uint32_t    q_lora_rank      = 0;
    uint32_t    kv_lora_rank     = 0;
    uint32_t    qk_nope_head_dim = 0;
    uint32_t    qk_rope_head_dim = 0;
    uint32_t    v_head_dim       = 0;

    // MoE parameters (0 for dense models like Llama, Gemma, Qwen Dense, Qwen3.5-0.8B)
    uint32_t    n_expert          = 0;
    uint32_t    n_expert_used     = 0;
    uint32_t    n_ff_exp          = 0;
    uint32_t    n_ff_shexp        = 0;
    uint32_t    moe_n_group       = 1;     // DeepSeek-V3 group-limited routing (e.g. 8)
    uint32_t    moe_topk_group    = 1;     // DeepSeek-V3 top-K groups (e.g. 4)
    uint32_t    first_k_dense_replace = 0; // DeepSeek / HY4 leading dense layers before MoE
    uint32_t    routed_expert_hidden_size = 0; // HY4-flash latent MoE input/output bottleneck (e.g. 1536)
    bool        moe_use_sigmoid   = false; // Sigmoid + exp_probs_b routing (DeepSeek-V3 / MiniCPM5 / HY4)
    bool        moe_use_sqrtsoftplus = false; // DeepSeek-V4.1 sqrt(softplus(x)) + exp_probs_b routing (expert_gating_func=4)
    bool        moe_norm_topk_prob = true; // expert_weights_norm
    float       moe_routed_scale  = 1.0f;  // expert_weights_scale (e.g. 3.66 MiniCPM5, 2.5 DS-V3, 1.5 DS-V4.1)

    // DeepSeek-V4.1 CSA2 + Indexer + mHC + Engram + DSpark metadata
    bool        is_deepseek41            = false;
    bool        is_ling33                = false;
    uint32_t    o_groups                 = 0;     // Grouped low-rank O projection groups (8 on DS-V4.1)
    uint32_t    o_lora_rank              = 0;     // Per-group O low-rank bottleneck (1024 on DS-V4.1)
    float       compress_rope_freq_base  = 0.0f;  // YaRN RoPE base for compressed attention layers (160000.0)
    std::vector<uint32_t> compress_ratios;        // Per-layer CSA2 compression ratio (0, 2, or 1)
    std::vector<uint32_t> kv_source_layers;       // Layers that compress KV + compute index keys ([2,8,14,20])
    std::vector<uint32_t> index_source_layers;    // Layers running Lightning Indexer ([2,8,14,20,24,28,32,36])
    uint32_t    index_n_heads            = 0;     // 32
    uint32_t    index_head_dim           = 0;     // 128
    uint32_t    index_topk               = 0;     // 512
    int32_t     candidate_source_layer   = -1;    // 20 (two-level hierarchical block filter)
    uint32_t    candidate_topk_blocks    = 0;     // 2048
    uint32_t    candidate_block_size     = 0;     // 8
    uint32_t    hc_sinkhorn_iters        = 0;     // 20 Sinkhorn-Knopp iterations for mHC doubly-stochastic comb
    std::vector<int32_t>  ple_layers;             // Multiple Engram/PLE layer IDs (e.g. [1, 14] on DS-V4.1)
    std::vector<int32_t>  engram_token_map;       // Compressed vocabulary map [vocab_size] for DS-V4.1 Engram
    int32_t     engram_pad_token_id      = 2;     // Raw token ID whose mapped entry is pad_id
    uint32_t    dspark_block_size        = 0;     // 5 (DSpark parallel draft width)
    int32_t     dspark_noise_token_id    = -1;    // 128799
    std::vector<int32_t>  dspark_target_layers;   // [37, 38, 39]
    bool        dspark_sample_from_anchor = false;
    bool        dspark_has_conf_head     = false;

    // Mistral 5 / NemoChonk-Nano hybrid GDP + DSA Sparse MQA + Wide-Residual + Latent Shortcut MoE metadata
    bool        is_nemochonk             = false;
    uint32_t    nc_num_residuals         = 3;
    float       nc_max_forget            = 0.1f;
    float       nc_clamp_scale           = 16.0f;
    uint32_t    nc_gdp_qk_heads          = 24;
    uint32_t    nc_gdp_v_heads           = 24;
    uint32_t    nc_gdp_qk_hd             = 128;
    uint32_t    nc_gdp_v_hd              = 64;
    uint32_t    nc_gdp_conv_k            = 4;
    uint32_t    nc_gdp_num_hh            = 3;
    float       nc_idx_norm_eps          = 1e-6f;
    bool        nc_has_mtp               = false;
    std::vector<uint8_t> nc_block_mixer; // per block: 0 = GDP, 1 = DSA Sparse MQA
    std::vector<uint8_t> nc_block_ffn;   // per block: 0 = none, 1 = Dense ClampedReLU2, 2 = Latent Shortcut MoE

    // Hybrid recurrent / Gated DeltaNet (GDN) parameters (0 for pure-attention models)
    uint32_t    ssm_conv_kernel = 0;
    uint32_t    ssm_state_size  = 0;
    uint32_t    ssm_group_count = 0;
    uint32_t    ssm_dt_rank     = 0;
    uint32_t    ssm_inner_size  = 0;
    uint32_t    full_attn_interval = 0;
    std::vector<uint8_t> is_recurrent; // per-layer flag

    // Hyper-Connections (Qwen4 / DeepSeek-V4 / Tencent HY4 iHC)
    uint32_t    hc_count        = 1;
    uint32_t    hc_low_rank     = 0;
    bool        enable_ihc      = false; // Tencent HY4 Independent Hyper-Connections (hc_fn/hc_scale/hc_base)
    float       hc_magnitude    = 2.0f;  // HY4 iHC post-gate magnitude multiplier
    float       hc_eps          = 1e-6f; // HY4 iHC gate stability epsilon

    // Per-Layer Embeddings (PLE) n-gram hash table (Qwen4 / Gemma3n / Gemma4)
    int32_t     ple_layer           = -1;
    uint32_t    ple_ngram_size      = 0;
    uint32_t    ple_heads_per_ngram = 0;
    uint32_t    ple_n_heads         = 0;
    uint32_t    ple_head_dim        = 0;
    uint32_t    ple_conv_kernel     = 0;
    int32_t     ple_eos_token_id    = -1;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    // Prism Hadamard-256 input rotation metadata
    uint32_t    hadamard_block_size = 0;
    std::unordered_map<uint32_t, std::vector<int8_t>> hadamard_signs; // width -> {-1, +1}[width]
    std::unordered_set<std::string>                   hadamard_weights;

    // Tokenizer metadata
    int32_t     bos_token_id = -1;
    int32_t     eos_token_id = -1;
    std::vector<int32_t> extra_eos_token_ids; // Additional EOS IDs from HF eos_token_id arrays (e.g. GLM-4.7 <|user|>/<|observation|>)
    int32_t     pad_token_id = -1;
    bool        add_bos      = false;
    std::string chat_template; // Raw Jinja2 chat template from GGUF / tokenizer_config.json / chat_template.jinja
    bool        has_attn_gate     = false; // Qwen3.5 / Qwen4 joint Q+gate attention output sigmoid gate
    bool        has_sep_attn_gate = false; // Separate blk.{i}.attn_gate.weight on full-attention layers (MiniCPM5)
    bool        tied_embeddings   = false;

    // DFlash2 block-diffusion drafter metadata (parsed from HF config.json)
    struct DFlash2Config {
        bool                 enabled          = false;
        bool                 is_causal        = false;
        bool                 capture_d_norm   = false; // true = SGLang normalized_input (hc_attn_mix entering il+1); false = hc_mean(res_hc)
        int32_t              block_size       = 8;
        int32_t              mask_token_id    = -1;
        int32_t              conv_kernel_size = 2;
        int32_t              conv_group_size  = 16;
        int32_t              selector_rank    = 256;
        int32_t              selector_top_k   = 16;
        int32_t              sliding_window   = 2048;
        std::string          tap_mode;        // e.g. "block_readout" on NemoChonk DFlash2
        std::vector<int32_t> target_layer_ids;
        std::vector<int32_t> no_rope_layers;  // e.g. [4] on NemoChonk DFlash2
    };
    DFlash2Config dflash2;
};

class SimpleTokenizer {
public:
    std::vector<std::string> id_to_token;
    std::vector<std::string> raw_merges;
    std::vector<uint8_t>     token_is_special; // GGUF token_type == 3 (CONTROL) or 4 (USER_DEFINED)
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    bool    is_byte_level = true;
    bool    is_tekken     = false;
    int32_t tekken_num_special = 1000;

    void init_from_vocab(std::vector<std::string> tokens,
                         std::vector<std::string> merges,
                         int32_t bos, int32_t eos, bool byte_level,
                         std::vector<uint8_t> special_flags = {},
                         bool tekken = false, int32_t tekken_n_special = 1000);

    std::vector<int32_t> encode(const std::string & text, bool add_special = false, bool parse_special = true) const;
    int32_t              find_token_id(const std::string & tok) const;
    std::string          decode_token(int32_t id) const;
    std::string          decode(const std::vector<int32_t> & ids) const;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    bool open(const std::string & path, bool use_mmap = true, const std::string & extra_ple_path = "");
    bool attach_extra_gguf_shard(const std::string & path, bool use_mmap = true);
    void close();
    // Release OS page cache (munmap non-PLE shards + MADV_DONTNEED + POSIX_FADV_DONTNEED) for shards/ranges
    // already copied to GPU VRAM, excluding optional mmap-active shard or byte range (e.g. PLE/Engram table).
    size_t release_os_pagecache(int exclude_shard_idx = -1, uint64_t exclude_off = 0, size_t exclude_len = 0);

    const ModelConfig &     config() const { return cfg_; }
    const SimpleTokenizer & tokenizer() const { return tok_; }
    const std::string &     path() const { return path_; }
    const std::string &     container_format() const { return container_format_; }
    int                     fd() const { return fd_; }
    uint64_t                data_offset() const { return data_offset_; }
    size_t                  file_size() const { return file_size_; }
    size_t                  num_shards() const { return shards_.size(); }
    const std::string &     shard_path(int idx) const { return shards_[(size_t) idx].path; }

    const GgufTensorInfo *  find_tensor(const std::string & name) const;
    const std::vector<GgufTensorInfo> & tensors() const { return tensors_; }

    // Returns pointer into mmap if mapped, or reads into caller buffer via pread.
    const void * mapped_ptr(const GgufTensorInfo & ti) const;
    bool         read_slice(uint64_t abs_off, void * dst, size_t nbytes, int shard_idx = 0) const;
    bool         read_tensor_slice(const GgufTensorInfo & ti, uint64_t rel_off, void * dst, size_t nbytes) const;

private:
    struct ShardFile {
        std::string path;
        int         fd        = -1;
        void *      mmap_base = nullptr;
        size_t      map_len   = 0;
        size_t      file_size = 0;
    };

    bool open_gguf(const std::string & path, bool use_mmap, const std::string & extra_ple_path);
    bool open_safetensors(const std::string & path, bool use_mmap);

    std::string path_;
    std::string container_format_ = "gguf";
    int         fd_          = -1;
    void *      mmap_base_   = nullptr;
    size_t      file_size_   = 0;
    uint64_t    data_offset_ = 0;
    std::vector<ShardFile> shards_;

    ModelConfig     cfg_;
    SimpleTokenizer tok_;
    std::vector<GgufTensorInfo>             tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

// Helper: map Hugging Face weight tensor name -> ROCmFPX canonical tensor name (returns "" if unrecognized).
std::string map_hf_tensor_name(const std::string & hf_name);
// Helper: parse Hugging Face config.json string into ModelConfig (unwraps text_config for VLM checkpoints).
bool        parse_hf_config_json_str(const std::string & json_str, ModelConfig & cfg);
// Helper: parse Mistral tekken.json into SimpleTokenizer & ModelConfig (bos/eos/pad/vocab).
bool        load_tekken_json_file(const std::string & path, ModelConfig & cfg, SimpleTokenizer & tok);
// Helper: serialize/deserialize ModelConfig to/from compact JSON for rocmfpx_v1 safetensors metadata.
std::string serialize_model_config_json(const ModelConfig & cfg, bool tok_byte_level,
                                        bool tok_is_tekken = false, int32_t tok_tekken_n_spec = 1000);
bool        deserialize_model_config_json(const std::string & json_str, ModelConfig & cfg, bool & tok_byte_level,
                                          bool * tok_is_tekken = nullptr, int32_t * tok_tekken_n_spec = nullptr);
// Helper: pack/unpack string arrays (vocab tokens/merges) into raw U8 binary blob.
std::vector<uint8_t>     pack_string_list_blob(const std::vector<std::string> & list);
std::vector<std::string> unpack_string_list_blob(const uint8_t * data, size_t nbytes);

} // namespace rocmfpx
