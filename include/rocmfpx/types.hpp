#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace rocmfpx {

// Standard GGUF / GGML tensor types including Unsloth Dynamic (UD) & native ROCmFPX / ROCmTrellis formats.
enum class TensorType : uint32_t {
    F32               = 0,
    F16               = 1,
    Q4_0              = 2,
    Q4_1              = 3,
    Q5_0              = 6,
    Q5_1              = 7,
    Q8_0              = 8,
    Q2_K              = 10,
    Q3_K              = 11,
    Q4_K              = 12,
    Q5_K              = 13,
    Q6_K              = 14,
    IQ2_XXS           = 16,
    IQ2_XS            = 17,
    IQ3_XXS           = 18,
    IQ1_S             = 19,
    IQ4_NL            = 20,
    IQ3_S             = 21,
    IQ2_S             = 22,
    IQ4_XS            = 23,
    IQ1_M             = 29,
    BF16              = 30,
    MXFP4             = 39,
    // ROCmFPX native AMD formats (exact ggml_type IDs 100..117)
    Q4_0_ROCMFP4      = 100,
    Q4_0_ROCMFP4_FAST = 101,
    Q6_0_ROCMFPX      = 102,
    Q8_0_ROCMFPX      = 103,
    Q3_0_ROCMFPX      = 104,
    TURBO3_0          = 105,
    TURBO4_0          = 106,
    Q4_0_ROCMI4       = 108,
    Q5_0_ROCMFPX      = 109,
    Q7_0_ROCMFPX      = 110,
    Q2_0_ROCMFPX      = 111,
    Q3_0_ROCMFPX_V2   = 112,
    Q4_0_ROCMFP4_NL   = 113,
    Q2_0_ROCME8       = 114,
    Q2_T_ROCMFPX      = 115,
    Q3_T_ROCMFPX      = 116,
    Q4_T_ROCMFPX      = 117,
    Q1_5_ROCMFPX      = 118, // 1.625 bpw 2D Vector Trellis (13 x u32 = 52B / 256 weights, AMD Tile-16 swizzlable!)
    Q4_16_UNIQ        = 119, // 4.50 bpw Portable Fine-Scale INT4 (18B / 32 weights: 16B split-half nibbles + 2x UE4M3 per-16 scales, TILE16 swizzlable!)
    UNKNOWN           = 0xFFFFFFFFu,
};

struct TypeTraits {
    const char * name;
    uint32_t     block_elems;
    uint32_t     block_bytes;
    bool         is_rocmfpx;
    bool         is_trellis;
    bool         can_preswizzle;
};

inline TypeTraits get_type_traits(TensorType t) {
    switch (t) {
        case TensorType::F32:               return { "F32",               1,   4,   false, false, false };
        case TensorType::F16:               return { "F16",               1,   2,   false, false, false };
        case TensorType::BF16:              return { "BF16",              1,   2,   false, false, false };
        case TensorType::Q4_0:              return { "Q4_0",              32,  18,  false, false, true  };
        case TensorType::Q4_1:              return { "Q4_1",              32,  20,  false, false, false };
        case TensorType::Q5_0:              return { "Q5_0",              32,  22,  false, false, false };
        case TensorType::Q5_1:              return { "Q5_1",              32,  24,  false, false, false };
        case TensorType::Q8_0:              return { "Q8_0",              32,  34,  false, false, true  };
        case TensorType::Q2_K:              return { "Q2_K",              256, 84,  false, false, false };
        case TensorType::Q3_K:              return { "Q3_K",              256, 110, false, false, false };
        case TensorType::Q4_K:              return { "Q4_K",              256, 144, false, false, true  };
        case TensorType::Q5_K:              return { "Q5_K",              256, 176, false, false, true  };
        case TensorType::Q6_K:              return { "Q6_K",              256, 210, false, false, true  };
        case TensorType::IQ2_XXS:           return { "IQ2_XXS",           256, 66,  false, false, false };
        case TensorType::IQ2_XS:            return { "IQ2_XS",            256, 74,  false, false, false };
        case TensorType::IQ3_XXS:           return { "IQ3_XXS",           256, 98,  false, false, false };
        case TensorType::IQ1_S:             return { "IQ1_S",             256, 50,  false, false, false };
        case TensorType::IQ4_NL:            return { "IQ4_NL",            32,  18,  false, false, true  };
        case TensorType::IQ3_S:             return { "IQ3_S",             256, 110, false, false, false };
        case TensorType::IQ2_S:             return { "IQ2_S",             256, 82,  false, false, false };
        case TensorType::IQ4_XS:            return { "IQ4_XS",            256, 136, false, false, false };
        case TensorType::IQ1_M:             return { "IQ1_M",             256, 56,  false, false, false };
        case TensorType::MXFP4:             return { "MXFP4",             32,  17,  false, false, true  };
        case TensorType::Q4_0_ROCMFP4:      return { "Q4_0_ROCMFP4",      32,  18,  true,  false, true  };
        case TensorType::Q4_0_ROCMFP4_FAST: return { "Q4_0_ROCMFP4_FAST", 32,  17,  true,  false, true  };
        case TensorType::Q2_0_ROCMFPX:      return { "Q2_0_ROCMFPX",      32,  10,  true,  false, true  };
        case TensorType::Q3_0_ROCMFPX:      return { "Q3_0_ROCMFPX",      32,  14,  true,  false, false };
        case TensorType::Q5_0_ROCMFPX:      return { "Q5_0_ROCMFPX",      32,  22,  true,  false, false };
        case TensorType::Q6_0_ROCMFPX:      return { "Q6_0_ROCMFPX",      32,  26,  true,  false, true  };
        case TensorType::Q7_0_ROCMFPX:      return { "Q7_0_ROCMFPX",      32,  30,  true,  false, false };
        case TensorType::Q8_0_ROCMFPX:      return { "Q8_0_ROCMFPX",      32,  33,  true,  false, false };
        case TensorType::Q4_0_ROCMI4:       return { "Q4_0_ROCMI4",       32,  17,  true,  false, true  };
        case TensorType::Q3_0_ROCMFPX_V2:   return { "Q3_0_ROCMFPX_V2",   32,  14,  true,  false, false };
        case TensorType::Q4_0_ROCMFP4_NL:   return { "Q4_0_ROCMFP4_NL",   32,  18,  true,  false, false };
        case TensorType::Q2_0_ROCME8:       return { "Q2_0_ROCME8",       32,  9,   true,  false, true  };
        case TensorType::Q2_T_ROCMFPX:      return { "Q2_T_ROCMFPX",      256, 68,  true,  true,  true  };
        case TensorType::Q3_T_ROCMFPX:      return { "Q3_T_ROCMFPX",      256, 100, true,  true,  true  };
        case TensorType::Q4_T_ROCMFPX:      return { "Q4_T_ROCMFPX",      256, 132, true,  true,  true  };
        case TensorType::Q1_5_ROCMFPX:      return { "Q1_5_ROCMFPX",      256, 52,  true,  true,  true  };
        case TensorType::Q4_16_UNIQ:        return { "Q4_16_UNIQ",        32,  18,  true,  false, true  };
        default:                            return { "UNKNOWN",           1,   1,   false, false, false };
    }
}

inline bool is_ggml_ext_quant(TensorType t) {
    switch (t) {
        case TensorType::Q4_0:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::IQ2_XXS:
        case TensorType::IQ2_XS:
        case TensorType::IQ3_XXS:
        case TensorType::IQ1_S:
        case TensorType::IQ4_NL:
        case TensorType::IQ3_S:
        case TensorType::IQ2_S:
        case TensorType::IQ4_XS:
        case TensorType::IQ1_M:
        case TensorType::MXFP4:
            return true;
        default:
            return false;
    }
}

inline bool is_ggml_swiz_quant(TensorType t) {
    return t == TensorType::MXFP4 || t == TensorType::Q4_0 || t == TensorType::IQ4_NL ||
           t == TensorType::Q4_K  || t == TensorType::Q5_K;
}

inline bool is_ggml_moe_quant(TensorType t) {
    return is_ggml_ext_quant(t) || t == TensorType::Q6_K || t == TensorType::Q8_0;
}

inline size_t row_nbytes(TensorType t, int64_t ne0) {
    const auto tr = get_type_traits(t);
    return (size_t) ((ne0 / tr.block_elems) * tr.block_bytes);
}

// ROCmTrellis 14-bit pure-integer hash codebook constants (exact match with ROCmFPX GGUFs).
static constexpr uint32_t TRELLIS_QK      = 256u;
static constexpr uint32_t TRELLIS_L       = 14u;
static constexpr uint32_t TRELLIS_MASK    = (1u << TRELLIS_L) - 1u;
static constexpr uint32_t TRELLIS_MUL_C   = 0x625F3B4Fu;
static constexpr uint32_t TRELLIS_MUL_LO  = 0x005F3B4Fu;
static constexpr uint32_t TRELLIS_MUL_HI  = 0x62u;
static constexpr uint32_t TRELLIS_MUL_C2  = 0x9E3779B1u;
static constexpr uint32_t TRELLIS_MUL2_LO = 0x003779B1u;
static constexpr uint32_t TRELLIS_MUL2_HI = 0x9Eu;

// Q2_0_ROCME8 2.25 bpw 8D spherical/E8 magnitude table (MIT, Carlo Pasquale).
static constexpr float ROCME8_SCALE_SHIFT = 0.0625f;
#define ROCME8_TABLE_U64_INIT { \
    0x0404040404040404ULL, 0x0404040404040412ULL, 0x0404040404041204ULL, 0x0404040404120404ULL, \
    0x0404040412040404ULL, 0x0404041204040404ULL, 0x0404120404040404ULL, 0x0412040404040404ULL, \
    0x1204040404040404ULL, 0x0404040404040b0bULL, 0x04040404040b040bULL, 0x040404040b04040bULL, \
    0x0404040b0404040bULL, 0x04040b040404040bULL, 0x040b04040404040bULL, 0x0b0404040404040bULL, \
    0x04040404040b0b04ULL, 0x040404040b040b04ULL, 0x0404040b04040b04ULL, 0x04040b0404040b04ULL, \
    0x040b040404040b04ULL, 0x0b04040404040b04ULL, 0x040404040b0b0404ULL, 0x0404040b040b0404ULL, \
    0x04040b04040b0404ULL, 0x040b0404040b0404ULL, 0x0b040404040b0404ULL, 0x0404040b0b040404ULL, \
    0x04040b040b040404ULL, 0x040b04040b040404ULL, 0x0b0404040b040404ULL, 0x04040b0b04040404ULL, \
    0x040b040b04040404ULL, 0x0b04040b04040404ULL, 0x040b0b0404040404ULL, 0x0b040b0404040404ULL, \
    0x0b0b040404040404ULL, 0x04040404040d0d0dULL, 0x040404040d040d0dULL, 0x0404040d04040d0dULL, \
    0x04040d0404040d0dULL, 0x040d040404040d0dULL, 0x0d04040404040d0dULL, 0x040404040d0d040dULL, \
    0x0404040d040d040dULL, 0x04040d04040d040dULL, 0x040d0404040d040dULL, 0x0d040404040d040dULL, \
    0x0404040d0d04040dULL, 0x04040d040d04040dULL, 0x040d04040d04040dULL, 0x0d0404040d04040dULL, \
    0x04040d0d0404040dULL, 0x040d040d0404040dULL, 0x0d04040d0404040dULL, 0x040d0d040404040dULL, \
    0x0d040d040404040dULL, 0x0d0d04040404040dULL, 0x040404040d0d0d04ULL, 0x0404040d040d0d04ULL, \
    0x04040d04040d0d04ULL, 0x040d0404040d0d04ULL, 0x0d040404040d0d04ULL, 0x0404040d0d040d04ULL, \
    0x04040d040d040d04ULL, 0x040d04040d040d04ULL, 0x0d0404040d040d04ULL, 0x04040d0d04040d04ULL, \
    0x040d040d04040d04ULL, 0x0d04040d04040d04ULL, 0x040d0d0404040d04ULL, 0x0d040d0404040d04ULL, \
    0x0d0d040404040d04ULL, 0x0404040d0d0d0404ULL, 0x04040d040d0d0404ULL, 0x040d04040d0d0404ULL, \
    0x0d0404040d0d0404ULL, 0x04040d0d040d0404ULL, 0x040d040d040d0404ULL, 0x0d04040d040d0404ULL, \
    0x040d0d04040d0404ULL, 0x0d040d04040d0404ULL, 0x0d0d0404040d0404ULL, 0x04040d0d0d040404ULL, \
    0x040d040d0d040404ULL, 0x0d04040d0d040404ULL, 0x040d0d040d040404ULL, 0x0d040d040d040404ULL, \
    0x0d0d04040d040404ULL, 0x040d0d0d04040404ULL, 0x0d040d0d04040404ULL, 0x0d0d040d04040404ULL, \
    0x0d0d0d0404040404ULL, 0x040404040f0f0f0fULL, 0x0404040f040f0f0fULL, 0x04040f04040f0f0fULL, \
    0x040f0404040f0f0fULL, 0x0f040404040f0f0fULL, 0x0404040f0f040f0fULL, 0x04040f040f040f0fULL, \
    0x040f04040f040f0fULL, 0x0f0404040f040f0fULL, 0x04040f0f04040f0fULL, 0x040f040f04040f0fULL, \
    0x0f04040f04040f0fULL, 0x040f0f0404040f0fULL, 0x0f040f0404040f0fULL, 0x0f0f040404040f0fULL, \
    0x0404040f0f0f040fULL, 0x04040f040f0f040fULL, 0x040f04040f0f040fULL, 0x0f0404040f0f040fULL, \
    0x04040f0f040f040fULL, 0x040f040f040f040fULL, 0x0f04040f040f040fULL, 0x040f0f04040f040fULL, \
    0x0f040f04040f040fULL, 0x0f0f0404040f040fULL, 0x04040f0f0f04040fULL, 0x040f040f0f04040fULL, \
    0x0f04040f0f04040fULL, 0x040f0f040f04040fULL, 0x0f040f040f04040fULL, 0x0f0f04040f04040fULL, \
    0x040f0f0f0404040fULL, 0x0f040f0f0404040fULL, 0x0f0f040f0404040fULL, 0x0f0f0f040404040fULL, \
    0x0404040f0f0f0f04ULL, 0x04040f040f0f0f04ULL, 0x040f04040f0f0f04ULL, 0x0f0404040f0f0f04ULL, \
    0x04040f0f040f0f04ULL, 0x040f040f040f0f04ULL, 0x0f04040f040f0f04ULL, 0x040f0f04040f0f04ULL, \
    0x0f040f04040f0f04ULL, 0x0f0f0404040f0f04ULL, 0x04040f0f0f040f04ULL, 0x040f040f0f040f04ULL, \
    0x0f04040f0f040f04ULL, 0x040f0f040f040f04ULL, 0x0f040f040f040f04ULL, 0x0f0f04040f040f04ULL, \
    0x040f0f0f04040f04ULL, 0x0f040f0f04040f04ULL, 0x0f0f040f04040f04ULL, 0x0f0f0f0404040f04ULL, \
    0x04040f0f0f0f0404ULL, 0x040f040f0f0f0404ULL, 0x0f04040f0f0f0404ULL, 0x040f0f040f0f0404ULL, \
    0x0f040f040f0f0404ULL, 0x0f0f04040f0f0404ULL, 0x040f0f0f040f0404ULL, 0x0f040f0f040f0404ULL, \
    0x0f0f040f040f0404ULL, 0x0f0f0f04040f0404ULL, 0x040f0f0f0f040404ULL, 0x0f040f0f0f040404ULL, \
    0x0f0f040f0f040404ULL, 0x0f0f0f040f040404ULL, 0x0f0f0f0f04040404ULL, 0x060606060606061eULL, \
    0x0606060606061e06ULL, 0x06060606061e0606ULL, 0x060606061e060606ULL, 0x0606061e06060606ULL, \
    0x06061e0606060606ULL, 0x061e060606060606ULL, 0x1e06060606060606ULL, 0x0505050505050e16ULL, \
    0x05050505050e0516ULL, 0x050505050e050516ULL, 0x0505050e05050516ULL, 0x05050e0505050516ULL, \
    0x050e050505050516ULL, 0x0e05050505050516ULL, 0x050505050505160eULL, 0x05050505050e1605ULL, \
    0x050505050e051605ULL, 0x0505050e05051605ULL, 0x05050e0505051605ULL, 0x050e050505051605ULL, \
    0x0e05050505051605ULL, 0x050505050516050eULL, 0x0505050505160e05ULL, 0x050505050e160505ULL, \
    0x0505050e05160505ULL, 0x05050e0505160505ULL, 0x050e050505160505ULL, 0x0e05050505160505ULL, \
    0x050505051605050eULL, 0x0505050516050e05ULL, 0x05050505160e0505ULL, 0x0505050e16050505ULL, \
    0x05050e0516050505ULL, 0x050e050516050505ULL, 0x0e05050516050505ULL, 0x050505160505050eULL, \
    0x0505051605050e05ULL, 0x05050516050e0505ULL, 0x050505160e050505ULL, 0x05050e1605050505ULL, \
    0x050e051605050505ULL, 0x0e05051605050505ULL, 0x050516050505050eULL, 0x0505160505050e05ULL, \
    0x05051605050e0505ULL, 0x050516050e050505ULL, 0x0505160e05050505ULL, 0x050e160505050505ULL, \
    0x0e05160505050505ULL, 0x051605050505050eULL, 0x0516050505050e05ULL, 0x05160505050e0505ULL, \
    0x051605050e050505ULL, 0x0516050e05050505ULL, 0x05160e0505050505ULL, 0x0e16050505050505ULL, \
    0x160505050505050eULL, 0x1605050505050e05ULL, 0x16050505050e0505ULL, 0x160505050e050505ULL, \
    0x1605050e05050505ULL, 0x16050e0505050505ULL, 0x160e050505050505ULL, 0x0707070707071616ULL, \
    0x0707070707160716ULL, 0x0707070716070716ULL, 0x0707071607070716ULL, 0x0707160707070716ULL, \
    0x0716070707070716ULL, 0x1607070707070716ULL, 0x0707070707161607ULL, 0x0707070716071607ULL, \
    0x0707071607071607ULL, 0x0707160707071607ULL, 0x0716070707071607ULL, 0x1607070707071607ULL, \
    0x0707070716160707ULL, 0x0707071607160707ULL, 0x0707160707160707ULL, 0x0716070707160707ULL, \
    0x1607070707160707ULL, 0x0707071616070707ULL, 0x0707160716070707ULL, 0x0716070716070707ULL, \
    0x1607070716070707ULL, 0x0707161607070707ULL, 0x0716071607070707ULL, 0x1607071607070707ULL, \
    0x0716160707070707ULL, 0x1607160707070707ULL, 0x1616070707070707ULL, 0x0909090909090909ULL \
}
inline const uint64_t * rocme8_table_u64_host() {
    static constexpr uint64_t kTbl[256] = ROCME8_TABLE_U64_INIT;
    return kTbl;
}

// Host-side FP16 -> FP32 exact conversion.
inline float fp16_to_f32_host(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t m = man;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t bits = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

inline float ue4m3_to_f32_host(uint8_t x) {
    const uint32_t u = x < 0x7Fu ? (uint32_t) x : 0u;
    const bool sub = u < 8u;
    const uint32_t bits = (u << 20) + ((sub ? 120u : 119u) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return sub ? (f - (1.0f / 128.0f)) : f;
}

inline int8_t trellis_decode_i8_host(uint32_t state14) {
    const uint32_t u = (state14 & TRELLIS_MASK) * TRELLIS_MUL_C;
    const uint32_t bs = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + ((u >> 24) & 0xFFu);
    return (int8_t) ((int32_t) ((bs + 3u) >> 2) - 128);
}

inline int8_t trellis_decode_i8_c2_host(uint32_t state14) {
    const uint32_t u = (state14 & TRELLIS_MASK) * TRELLIS_MUL_C2;
    const uint32_t bs = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + ((u >> 24) & 0xFFu);
    return (int8_t) ((int32_t) ((bs + 3u) >> 2) - 128);
}

// Host-side exact Q8_0_ROCMFPX (32 int8 qs + 1B UE4M3 scale = 33B) dequantizer.
inline void dequant_q8_0_rocmfpx_row_host(const uint8_t * src, float * dst, int64_t n_elems) {
    const int64_t nb = n_elems / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t * blk = src + ib * 33;
        const float d = ue4m3_to_f32_host(blk[32]);
        const int8_t * qs = (const int8_t *) blk;
        float * y = dst + ib * 32;
        for (int j = 0; j < 32; ++j) y[j] = d * (float) qs[j];
    }
}

// Host-side exact Q3_0_ROCMFPX (block_rocmfp3: 32 elems = 12B packed 3-bit codes + 2B UE4M3 scales) dequantizer.
inline void dequant_q3_0_rocmfpx_row_host(const uint8_t * src, float * dst, int64_t n_elems) {
    static constexpr float mag[4] = { 0.0f, 1.0f, 2.0f, 4.0f };
    const int64_t nb = n_elems / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t * qs = src + ib * 14;
        const float s0 = ue4m3_to_f32_host(qs[12]);
        const float s1 = ue4m3_to_f32_host(qs[13]);
        uint8_t c[32];
        for (int g = 0; g < 4; ++g) {
            const uint8_t * p = qs + g * 3;
            uint8_t * o = c + g * 8;
            o[0] =  p[0]       & 7u;
            o[1] = (p[0] >> 3) & 7u;
            o[2] = ((p[0] >> 6) & 3u) | ((p[1] & 1u) << 2);
            o[3] = (p[1] >> 1) & 7u;
            o[4] = (p[1] >> 4) & 7u;
            o[5] = ((p[1] >> 7) & 1u) | ((p[2] & 3u) << 1);
            o[6] = (p[2] >> 2) & 7u;
            o[7] = (p[2] >> 5) & 7u;
        }
        float * y = dst + ib * 32;
        for (int j = 0; j < 16; ++j) {
            const float v0 = mag[c[j] & 3u];
            y[j] = ((c[j] & 4u) ? -v0 : v0) * s0;
            const float v1 = mag[c[j + 16] & 3u];
            y[j + 16] = ((c[j + 16] & 4u) ? -v1 : v1) * s1;
        }
    }
}

// Memory residency tiers for 3-tier hybrid VRAM + Pinned Host RAM + NVMe SSD execution.
enum class MemoryTier : uint8_t {
    VRAM       = 0, // Resident on GPU HBM/GDDR (optionally preswizzled for RDNA4/CDNA WMMA/MFMA)
    HOST_RAM   = 1, // Pinned host memory (hipHostMalloc) streamed via async DMA
    SSD_CACHE  = 2, // Lazy NVMe SSD file backing with pinned LRU host cache (e.g. PLE, cold experts)
};

// Parallelism strategy across AMD GPUs.
enum class ParallelMode : uint8_t {
    SINGLE_GPU      = 0,
    TENSOR_PARALLEL = 1, // RCCL AllReduce per attention/FFN block
    LAYER_PARALLEL  = 2, // Pipeline split by layer across GPUs
};

// Load-time weight layout descriptor.
// Preswizzled layout packs 16 consecutive rows per K-block together in column-major
// tile order [k_block][row_in_tile(16)][word_in_block] so every wave32 coalesces 100%.
enum class WeightLayout : uint8_t {
    GGUF_ROW_MAJOR   = 0,
    AMD_TILE16_SWIZ  = 1,
};

struct DeviceTensor {
    void *       ptr        = nullptr; // GPU pointer (VRAM), host pinned pointer (HOST_RAM), or nullptr (SSD_CACHE)
    TensorType   type       = TensorType::UNKNOWN;
    WeightLayout layout     = WeightLayout::GGUF_ROW_MAJOR;
    MemoryTier   tier       = MemoryTier::VRAM;
    int          device_id  = 0;
    int64_t      ne[4]      = { 1, 1, 1, 1 }; // ne[0]=K (innermost), ne[1]=M (rows), ne[2]=experts/batch, ne[3]=1
    size_t       nbytes     = 0;
    uint64_t     file_off   = 0; // absolute byte offset in GGUF file (for SSD_CACHE / on-demand streaming)
    bool         has_hadamard = false; // requires input Hadamard-256 FWHT + sign flip before GEMM
    float        tensor_scale = 1.0f;  // companion *.scale scalar (ROCmFPX / ROCmTrellis per-tensor scale)
    const float *  expert_scales_host = nullptr; // companion *.scale[n_experts] for MoE experts
    const float *  expert_scales_dev  = nullptr; // GPU copy of *.scale[n_experts] for zero-sync GPU MoE decode
    const int8_t * hadamard_signs_dev = nullptr; // exact per-tensor (possibly TP-sliced) sign vector on GPU
};

} // namespace rocmfpx
