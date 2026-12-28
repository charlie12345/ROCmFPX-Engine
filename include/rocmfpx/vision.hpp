#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rocmfpx {

struct VisionImageRGB {
    int width  = 0;
    int height = 0;
    uint64_t hash = 0; // FNV-1a 64-bit hash of raw encoded input bytes
    std::vector<uint8_t> rgb; // H * W * 3, RGB interleaved [0..255]
};

struct VisionPatches {
    int grid_t = 1;
    int grid_h = 0; // resized_h / patch_size (even)
    int grid_w = 0; // resized_w / patch_size (even)
    int n_patches = 0;    // grid_t * grid_h * grid_w
    int n_vis_tokens = 0; // n_patches / (merge_size * merge_size)
    uint64_t hash = 0;
    // Packed patch tensor: [n_patches, 3 * 2 * 16 * 16 = 1536] in exact BailingMM2 / Qwen3-ViT merge order
    std::vector<float> patches;
};

struct VisionPromptSpan {
    int start_pos = 0; // index in prompt_ids where the first visual token sits
    int grid_t    = 1;
    int grid_h    = 0;
    int grid_w    = 0;
    int n_tokens  = 0; // (grid_t * grid_h * grid_w) / 4
    uint64_t hash = 0;
};

// Deterministic negative synthetic token ID for visual patch `idx` of an image with content hash `hash`.
// Never collides with any vocabulary token [0..157183] and prevents false prefix-cache hits between
// distinct images of identical dimensions, while giving 99%+ prefix-cache hits across multi-turn follow-ups!
inline int32_t make_vision_syn_token_id(uint64_t hash, int tok_idx) {
    uint64_t x = hash ^ ((uint64_t) (uint32_t) tok_idx * 0x9E3779B97F4A7C15ull);
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    const uint32_t mag = 1000000u + (uint32_t) (x & 0x3FFFFFFFu);
    return -(int32_t) mag;
}

// 64-bit FNV-1a content hash
uint64_t vision_fnv1a_64(const void * data, size_t nbytes);

// Decode raw encoded image bytes (PNG, JPEG, WebP, BMP, PPM) -> RGB888
bool decode_image_bytes(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err);

// Decode OpenAI image_url ("data:image/...;base64,...", raw base64, or "file:///...") -> RGB888
bool decode_image_url(const std::string & url, VisionImageRGB & out, std::string & err);

// Exact BailingMM2ImageProcessor smart_resize (factor=32, min_pixels=4096, max_pixels default 1048576..4194304)
void ling33_smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                         int & out_h, int & out_w);

// Exact BailingMM2ImageProcessor preprocessing: bicubic smart_resize -> /255 -> OpenAI CLIP normalize
// -> temporal tile (2) -> merge-ordered [grid_t * grid_h * grid_w, 1536] FP32 patches.
bool preprocess_ling33_image(const VisionImageRGB & img, int min_pixels, int max_pixels,
                             VisionPatches & out, std::string & err);

// Exact BailingMoeV3VLModel.get_rope_index + BailingMoeV3VLRotaryEmbedding (mrope_section = [8, 12, 12]):
// Produces cos[n_pos, 32] and sin[n_pos, 32] for prompt positions [0..n_pos-1] AND returns `out_rope_delta`
// so all subsequent generated tokens use 1D pos = seq_idx + out_rope_delta.
void compute_ling33_mrope_tables(int total_prompt_len,
                                 const std::vector<VisionPromptSpan> & spans,
                                 double rope_theta,
                                 std::vector<float> & out_cos,
                                 std::vector<float> & out_sin,
                                 int & out_rope_delta);

} // namespace rocmfpx
