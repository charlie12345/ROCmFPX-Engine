#include "win_compat.h"

#include "rocmfpx/gguf.hpp"
#include "rocmfpx/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>

namespace rocmfpx {

namespace {

// Standard GPT-2 byte-to-unicode mapping (used by Qwen2/3/3.5/4, Llama3, GPT-2 BPE tokenizers).
void build_gpt2_byte_tables(std::string byte_to_utf8[256],
                            std::unordered_map<std::string, uint8_t> & utf8_to_byte) {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char) cp);
        } else if (cp < 0x800) {
            s.push_back((char) (0xC0 | (cp >> 6)));
            s.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char) (0xE0 | (cp >> 12)));
            s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char) (0x80 | (cp & 0x3F)));
        }
        return s;
    };
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string u = cp_to_utf8(cs[i]);
        byte_to_utf8[bs[i]] = u;
        utf8_to_byte[u]     = (uint8_t) bs[i];
    }
}

struct Reader {
    const uint8_t * data = nullptr;
    size_t          size = 0;
    size_t          pos  = 0;

    bool ok(size_t n) const { return pos + n <= size; }

    template <typename T>
    bool read(T & out) {
        if (!ok(sizeof(T))) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string & out) {
        uint64_t len = 0;
        if (!read(len) || !ok(len)) return false;
        out.assign((const char *) (data + pos), (size_t) len);
        pos += (size_t) len;
        return true;
    }

    bool skip(size_t n) {
        if (!ok(n)) return false;
        pos += n;
        return true;
    }
};

enum GgufValType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12,
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
        case GGUF_UINT16: case GGUF_INT16: return 2;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

bool read_scalar_u64(Reader & r, uint32_t t, uint64_t & out) {
    switch (t) {
        case GGUF_UINT8:  { uint8_t  v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT8:   { int8_t   v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT16: { uint16_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT16:  { int16_t  v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT32: { uint32_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT32:  { int32_t  v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT64: { uint64_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT64:  { int64_t  v; if (!r.read(v)) return false; out = (uint64_t) v; return true; }
        case GGUF_BOOL:   { uint8_t  v; if (!r.read(v)) return false; out = v != 0 ? 1 : 0; return true; }
        default: return false;
    }
}

bool read_scalar_f64(Reader & r, uint32_t t, double & out) {
    if (t == GGUF_FLOAT32) { float v; if (!r.read(v)) return false; out = v; return true; }
    if (t == GGUF_FLOAT64) { double v; if (!r.read(v)) return false; out = v; return true; }
    uint64_t u = 0;
    if (!read_scalar_u64(r, t, u)) return false;
    out = (double) u;
    return true;
}

bool skip_val(Reader & r, uint32_t t) {
    const size_t sz = scalar_size(t);
    if (sz > 0) return r.skip(sz);
    if (t == GGUF_STRING) {
        std::string s;
        return r.read_string(s);
    }
    if (t == GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r.read(et) || !r.read(cnt)) return false;
        const size_t esz = scalar_size(et);
        if (esz > 0) return r.skip((size_t) cnt * esz);
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_val(r, et)) return false;
        }
        return true;
    }
    return false;
}

} // namespace

void SimpleTokenizer::init_from_vocab(std::vector<std::string> tokens,
                                      std::vector<std::string> merges,
                                      int32_t bos, int32_t eos, bool byte_level,
                                      std::vector<uint8_t> special_flags,
                                      bool tekken, int32_t tekken_n_special) {
    id_to_token        = std::move(tokens);
    raw_merges         = merges;
    token_is_special   = std::move(special_flags);
    bos_id             = bos;
    eos_id             = eos;
    is_byte_level      = byte_level;
    is_tekken          = tekken;
    tekken_num_special = tekken_n_special;
    token_to_id.clear();
    token_to_id.reserve(id_to_token.size() * 2);
    for (size_t i = 0; i < id_to_token.size(); ++i) {
        token_to_id.emplace(id_to_token[i], (int32_t) i);
    }
    merge_ranks.clear();
    if (is_tekken) {
        // For Mistral Tekken (Tiktoken-style rank BPE), merge_ranks maps raw byte pieces -> exact rank (id - tekken_num_special).
        // Zero collision with special token IDs [0..tekken_num_special-1]!
        const size_t start = (size_t) std::max<int32_t>(0, tekken_num_special);
        if (id_to_token.size() > start) {
            merge_ranks.reserve((id_to_token.size() - start) * 2);
            for (size_t i = start; i < id_to_token.size(); ++i) {
                merge_ranks.emplace(id_to_token[i], (int32_t) (i - start));
            }
        }
    } else {
        merge_ranks.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            merge_ranks.emplace(merges[i], (int32_t) i);
        }
    }
}

int32_t SimpleTokenizer::find_token_id(const std::string & tok) const {
    auto it = token_to_id.find(tok);
    return (it != token_to_id.end()) ? it->second : -1;
}

std::vector<int32_t> SimpleTokenizer::encode(const std::string & text, bool add_special, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_special && bos_id >= 0) {
        out.push_back(bos_id);
    }
    if (text.empty()) return out;

    static std::once_flag tables_once;
    static std::string b2u[256];
    static std::unordered_map<std::string, uint8_t> u2b;
    std::call_once(tables_once, [&]() { build_gpt2_byte_tables(b2u, u2b); });

    // Match special control tokens (Qwen, GLM-4.7, MiniCPM5, Llama-3, Gemma/Gemma4, DeepSeek, Harmony) verbatim when parse_special is enabled!
    static const char * kSpecials[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "[gMASK]", "<sop>", "<eop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
        "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|eom_id|>", "<start_of_turn>", "<end_of_turn>", "<|return|>",
        "<bos>", "<eos>", "<pad>", "<unk>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
        "<|think|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>", "<|\"|>",
        "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]",
        "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
    };
    static const char * kTypedSpecials[] = {
        "<s>", "</s>", "<tools>", "</tools>", "<function", "</function>", "<param", "</param>"
    };
    std::vector<std::pair<std::string, int32_t>> specials;
    std::unordered_set<int32_t> added_sp;
    if (parse_special) {
        for (const char * sp : kSpecials) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end() && added_sp.insert(it->second).second) {
                specials.emplace_back(sp, it->second);
            }
        }
        for (const char * sp : kTypedSpecials) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end() &&
                (size_t) it->second < token_is_special.size() &&
                token_is_special[(size_t) it->second] != 0 &&
                added_sp.insert(it->second).second) {
                specials.emplace_back(sp, it->second);
            }
        }
        for (size_t id = 0; id < token_is_special.size() && id < id_to_token.size(); ++id) {
            if (token_is_special[id] == 0) continue;
            const std::string & s = id_to_token[id];
            if (s.size() < 2) continue;
            if (s.find("reserved") != std::string::npos || s.find("unused") != std::string::npos ||
                s.find("extra_id") != std::string::npos || s.rfind("<SPECIAL_", 0) == 0 ||
                s.find("place_holder") != std::string::npos ||
                s.find("place\xe2\x96\x81" "holder") != std::string::npos) continue;
            if (added_sp.insert((int32_t) id).second) {
                specials.emplace_back(s, (int32_t) id);
            }
        }
    }

    auto encode_plain = [&](const std::string & seg) {
        if (seg.empty()) return;
        if (is_tekken) {
            // Exact Mistral Tekken v15 pre-tokenizer + rank-BPE:
            // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
            // |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            // |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
            // | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
            struct CpSpan { uint32_t cp; size_t beg; size_t end; };
            std::vector<CpSpan> cps;
            cps.reserve(seg.size());
            for (size_t i = 0; i < seg.size(); ) {
                const uint8_t b0 = (uint8_t) seg[i];
                uint32_t cp = b0;
                size_t len = 1;
                if ((b0 & 0xE0u) == 0xC0u && i + 1 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x1Fu) << 6) | ((uint8_t) seg[i + 1] & 0x3Fu);
                    len = 2;
                } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x0Fu) << 12) | (((uint8_t) seg[i + 1] & 0x3Fu) << 6) | ((uint8_t) seg[i + 2] & 0x3Fu);
                    len = 3;
                } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x07u) << 18) | (((uint8_t) seg[i + 1] & 0x3Fu) << 12) |
                         (((uint8_t) seg[i + 2] & 0x3Fu) << 6) | ((uint8_t) seg[i + 3] & 0x3Fu);
                    len = 4;
                }
                cps.push_back({ cp, i, i + len });
                i += len;
            }
            auto is_nl  = [](uint32_t c) -> bool { return c == '\n' || c == '\r'; };
            auto is_ws  = [](uint32_t c) -> bool {
                return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
                       c == 0xA0u || c == 0x1680u || (c >= 0x2000u && c <= 0x200Au) ||
                       c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
            };
            auto is_dig = [](uint32_t c) -> bool { return c >= '0' && c <= '9'; };
            auto is_upper = [](uint32_t c) -> bool {
                if (c >= 'A' && c <= 'Z') return true;
                if ((c >= 0xC0u && c <= 0xDEu && c != 0xD7u) || (c >= 0x391u && c <= 0x3ABu) || (c >= 0x410u && c <= 0x42Fu)) return true;
                return false;
            };
            auto is_lower = [](uint32_t c) -> bool {
                if (c >= 'a' && c <= 'z') return true;
                if ((c >= 0xDFu && c <= 0xFFu && c != 0xF7u) || (c >= 0x3B1u && c <= 0x3CBu) || (c >= 0x430u && c <= 0x44Fu)) return true;
                return false;
            };
            auto is_other_let = [](uint32_t c) -> bool {
                if (c < 128u) return false;
                return (c >= 0x100u && c <= 0x24Fu) || (c >= 0x300u && c <= 0x36Fu) ||
                       (c >= 0x370u && c <= 0x1FFFu) || (c >= 0x3040u && c <= 0x30FFu) ||
                       (c >= 0x3400u && c <= 0x9FFFu) || (c >= 0xAC00u && c <= 0xD7AFu) ||
                       (c >= 0xF900u && c <= 0xFAFFu) || (c >= 0x20000u && c <= 0x2FFFFu);
            };
            auto is_let = [&](uint32_t c) -> bool { return is_upper(c) || is_lower(c) || is_other_let(c); };
            auto is_up_or_other = [&](uint32_t c) -> bool { return is_upper(c) || is_other_let(c); };
            auto is_lo_or_other = [&](uint32_t c) -> bool { return is_lower(c) || is_other_let(c); };

            auto bpe_bytes = [&](const char * ptr, size_t len) {
                if (len == 0) return;
                std::string whole(ptr, len);
                auto wit = merge_ranks.find(whole);
                if (wit != merge_ranks.end()) {
                    out.push_back(tekken_num_special + wit->second);
                    return;
                }
                if (len == 1) {
                    out.push_back(tekken_num_special + (int32_t) (uint8_t) ptr[0]);
                    return;
                }
                // Tiktoken-style iterative rank-BPE (byte span merge, O(L * merges), exact lowest-rank first!)
                std::vector<size_t> parts;
                parts.reserve(len + 1);
                for (size_t k = 0; k <= len; ++k) parts.push_back(k);
                while (parts.size() > 2) {
                    int32_t best_rank = std::numeric_limits<int32_t>::max();
                    size_t  best_idx  = parts.size();
                    for (size_t k = 0; k + 2 < parts.size(); ++k) {
                        std::string sub(ptr + parts[k], parts[k + 2] - parts[k]);
                        auto it = merge_ranks.find(sub);
                        if (it != merge_ranks.end() && it->second < best_rank) {
                            best_rank = it->second;
                            best_idx  = k;
                        }
                    }
                    if (best_idx == parts.size()) break;
                    parts.erase(parts.begin() + (ptrdiff_t) (best_idx + 1));
                }
                for (size_t k = 0; k + 1 < parts.size(); ++k) {
                    std::string sub(ptr + parts[k], parts[k + 1] - parts[k]);
                    auto it = merge_ranks.find(sub);
                    if (it != merge_ranks.end()) {
                        out.push_back(tekken_num_special + it->second);
                    } else {
                        for (size_t b = parts[k]; b < parts[k + 1]; ++b) {
                            out.push_back(tekken_num_special + (int32_t) (uint8_t) ptr[b]);
                        }
                    }
                }
            };

            const size_t N = cps.size();
            size_t i = 0;
            while (i < N) {
                size_t j = i;
                // 1 & 2. Case-aware word: [^\r\n\p{L}\p{N}]? (Upper* Lower+ | Upper+ Lower*)
                {
                    size_t start = i;
                    bool has_pfx = (!is_nl(cps[i].cp) && !is_let(cps[i].cp) && !is_dig(cps[i].cp));
                    if (has_pfx && i + 1 < N && is_let(cps[i + 1].cp)) start = i + 1;
                    if (start < N && is_let(cps[start].cp)) {
                        // Branch 1: Upper/other* followed by Lower/other+
                        size_t k = start;
                        while (k < N && is_up_or_other(cps[k].cp) && !is_lower(cps[k].cp)) ++k;
                        size_t m = k;
                        while (m < N && is_lo_or_other(cps[m].cp)) ++m;
                        if (m > k) {
                            j = m;
                        } else if (k > start) {
                            // Branch 2: Upper/other+ followed by Lower/other*
                            j = k;
                            while (j < N && is_lo_or_other(cps[j].cp)) ++j;
                        }
                    }
                }
                // 3. Right-aligned 3-digit grouping: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
                if (j == i && is_dig(cps[i].cp)) {
                    size_t d_end = i + 1;
                    while (d_end < N && is_dig(cps[d_end].cp)) ++d_end;
                    const size_t rem = (d_end - i) % 3;
                    j = i + ((rem == 0) ? 3 : rem);
                }
                // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
                if (j == i) {
                    size_t k = i;
                    if (cps[k].cp == ' ' && k + 1 < N && !is_ws(cps[k + 1].cp) && !is_let(cps[k + 1].cp) && !is_dig(cps[k + 1].cp)) {
                        ++k;
                    }
                    if (!is_ws(cps[k].cp) && !is_let(cps[k].cp) && !is_dig(cps[k].cp)) {
                        j = k + 1;
                        while (j < N && !is_ws(cps[j].cp) && !is_let(cps[j].cp) && !is_dig(cps[j].cp)) ++j;
                        while (j < N && (is_nl(cps[j].cp) || cps[j].cp == '/')) ++j;
                    }
                }
                // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
                if (j == i && is_ws(cps[i].cp)) {
                    size_t k = i;
                    size_t last_nl = N;
                    while (k < N && is_ws(cps[k].cp)) {
                        if (is_nl(cps[k].cp)) last_nl = k;
                        ++k;
                    }
                    if (last_nl != N)      j = last_nl + 1;
                    else if (k < N && (k - i) > 1) j = k - 1;
                    else                   j = k;
                }
                if (j == i) j = i + 1;
                bpe_bytes(seg.data() + cps[i].beg, cps[j - 1].end - cps[i].beg);
                i = j;
            }
            return;
        }
        std::vector<std::string> chunks;
        if (is_byte_level) {
            // Exact cl100k_base / Llama-3 / Qwen / GLM-4.7 UTF-8 BPE pre-tokenizer:
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
            struct CpSpan { uint32_t cp; size_t beg; size_t end; };
            std::vector<CpSpan> cps;
            cps.reserve(seg.size());
            for (size_t i = 0; i < seg.size(); ) {
                const uint8_t b0 = (uint8_t) seg[i];
                uint32_t cp = b0;
                size_t len = 1;
                if ((b0 & 0xE0u) == 0xC0u && i + 1 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x1Fu) << 6) | ((uint8_t) seg[i + 1] & 0x3Fu);
                    len = 2;
                } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x0Fu) << 12) | (((uint8_t) seg[i + 1] & 0x3Fu) << 6) | ((uint8_t) seg[i + 2] & 0x3Fu);
                    len = 3;
                } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < seg.size()) {
                    cp = ((uint32_t) (b0 & 0x07u) << 18) | (((uint8_t) seg[i + 1] & 0x3Fu) << 12) |
                         (((uint8_t) seg[i + 2] & 0x3Fu) << 6) | ((uint8_t) seg[i + 3] & 0x3Fu);
                    len = 4;
                }
                cps.push_back({ cp, i, i + len });
                i += len;
            }
            auto is_nl = [](uint32_t c) -> bool { return c == '\n' || c == '\r'; };
            auto is_ws = [](uint32_t c) -> bool {
                return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
                       c == 0xA0u || c == 0x1680u || (c >= 0x2000u && c <= 0x200Au) ||
                       c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
            };
            auto is_dig = [](uint32_t c) -> bool { return c >= '0' && c <= '9'; };
            auto is_let = [](uint32_t c) -> bool {
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
                if (c < 128u) return false;
                if ((c >= 0xC0u && c <= 0x24Fu && c != 0xD7u && c != 0xF7u) ||
                    (c >= 0x370u && c <= 0x1FFFu) ||
                    (c >= 0x3040u && c <= 0x30FFu) ||
                    (c >= 0x3400u && c <= 0x9FFFu) ||
                    (c >= 0xAC00u && c <= 0xD7AFu) ||
                    (c >= 0xF900u && c <= 0xFAFFu) ||
                    (c >= 0x20000u && c <= 0x2FFFFu)) return true;
                return false;
            };
            auto tolower_ascii = [](uint32_t c) -> uint32_t {
                return (c >= 'A' && c <= 'Z') ? (c + 32u) : c;
            };

            const size_t N = cps.size();
            size_t i = 0;
            while (i < N) {
                size_t j = i;
                // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
                if (cps[i].cp == '\'' && i + 1 < N) {
                    const uint32_t c1 = tolower_ascii(cps[i + 1].cp);
                    const uint32_t c2 = (i + 2 < N) ? tolower_ascii(cps[i + 2].cp) : 0u;
                    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                        j = i + 2;
                    } else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        j = i + 3;
                    }
                }
                // 2. [^\r\n\p{L}\p{N}]?\p{L}+
                if (j == i) {
                    if (is_let(cps[i].cp)) {
                        j = i + 1;
                        while (j < N && is_let(cps[j].cp)) ++j;
                    } else if (!is_nl(cps[i].cp) && !is_dig(cps[i].cp) && i + 1 < N && is_let(cps[i + 1].cp)) {
                        j = i + 2;
                        while (j < N && is_let(cps[j].cp)) ++j;
                    }
                }
                // 3. \p{N}{1,3}
                if (j == i && is_dig(cps[i].cp)) {
                    j = i + 1;
                    while (j < N && j < i + 3 && is_dig(cps[j].cp)) ++j;
                }
                // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
                if (j == i) {
                    size_t k = i;
                    if (cps[k].cp == ' ' && k + 1 < N && !is_ws(cps[k + 1].cp) && !is_let(cps[k + 1].cp) && !is_dig(cps[k + 1].cp)) {
                        ++k;
                    }
                    if (!is_ws(cps[k].cp) && !is_let(cps[k].cp) && !is_dig(cps[k].cp)) {
                        j = k + 1;
                        while (j < N && !is_ws(cps[j].cp) && !is_let(cps[j].cp) && !is_dig(cps[j].cp)) ++j;
                        while (j < N && is_nl(cps[j].cp)) ++j;
                    }
                }
                // 5. \s*[\r\n]+  |  6. \s+(?!\S)  |  7. \s+
                if (j == i && is_ws(cps[i].cp)) {
                    size_t k = i;
                    size_t last_nl = N;
                    while (k < N && is_ws(cps[k].cp)) {
                        if (is_nl(cps[k].cp)) last_nl = k;
                        ++k;
                    }
                    if (last_nl != N) {
                        j = last_nl + 1; // \s*[\r\n]+
                    } else if (k < N && (k - i) > 1) {
                        j = k - 1; // \s+(?!\S) leaves last space for the following token
                    } else {
                        j = k; // \s+
                    }
                }
                if (j == i) j = i + 1;
                chunks.push_back(seg.substr(cps[i].beg, cps[j - 1].end - cps[i].beg));
                i = j;
            }
        } else if (token_to_id.find("\xE2\x96\x81") != token_to_id.end()) {
            // SentencePiece-style BPE (Gemma 2 / Gemma 3 / Gemma 4):
            // 1. Replace ASCII space ' ' -> U+2581 ('▁') across the entire segment
            // 2. Split into UTF-8 codepoints (falling back to <0xXX> byte tokens for unmapped codepoints)
            // 3. Run O(N log N) doubly-linked-list + min-heap BPE merges (exact match to HF tokenizers BPE!)
            std::string norm;
            norm.reserve(seg.size() + seg.size() / 4);
            for (char c : seg) {
                if (c == ' ') norm.append("\xE2\x96\x81", 3);
                else          norm.push_back(c);
            }
            struct SymNode {
                std::string text;
                int prev = -1;
                int next = -1;
                bool alive = true;
            };
            std::vector<SymNode> nodes;
            nodes.reserve(norm.size());
            auto push_byte_fallback = [&](const std::string & raw_bytes) {
                char hexbuf[8];
                for (unsigned char b : raw_bytes) {
                    std::snprintf(hexbuf, sizeof(hexbuf), "<0x%02X>", (unsigned) b);
                    SymNode nd;
                    nd.text = hexbuf;
                    nodes.push_back(std::move(nd));
                }
            };
            for (size_t i = 0; i < norm.size(); ) {
                const uint8_t b0 = (uint8_t) norm[i];
                size_t len = 1;
                if ((b0 & 0xE0u) == 0xC0u && i + 1 < norm.size())      len = 2;
                else if ((b0 & 0xF0u) == 0xE0u && i + 2 < norm.size()) len = 3;
                else if ((b0 & 0xF8u) == 0xF0u && i + 3 < norm.size()) len = 4;
                std::string cp = norm.substr(i, len);
                if (token_to_id.find(cp) != token_to_id.end()) {
                    SymNode nd;
                    nd.text = std::move(cp);
                    nodes.push_back(std::move(nd));
                } else {
                    push_byte_fallback(cp);
                }
                i += len;
            }
            const int N = (int) nodes.size();
            for (int i = 0; i < N; ++i) {
                nodes[i].prev = i - 1;
                nodes[i].next = (i + 1 < N) ? (i + 1) : -1;
            }
            struct MergeCand {
                int32_t rank;
                int     left;
                int     right;
                bool operator>(const MergeCand & o) const {
                    return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
                }
            };
            std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
            auto try_push = [&](int l, int r) {
                if (l < 0 || r < 0 || !nodes[l].alive || !nodes[r].alive) return;
                std::string pair;
                pair.reserve(nodes[l].text.size() + 1 + nodes[r].text.size());
                pair.append(nodes[l].text);
                pair.push_back(' ');
                pair.append(nodes[r].text);
                auto it = merge_ranks.find(pair);
                if (it != merge_ranks.end()) {
                    pq.push({ it->second, l, r });
                }
            };
            for (int i = 0; i + 1 < N; ++i) try_push(i, i + 1);
            while (!pq.empty()) {
                const MergeCand top = pq.top();
                pq.pop();
                const int l = top.left, r = top.right;
                if (!nodes[l].alive || !nodes[r].alive || nodes[l].next != r) continue;
                // Re-verify pair rank in case node text was updated by an earlier merge!
                std::string pair;
                pair.reserve(nodes[l].text.size() + 1 + nodes[r].text.size());
                pair.append(nodes[l].text);
                pair.push_back(' ');
                pair.append(nodes[r].text);
                auto it = merge_ranks.find(pair);
                if (it == merge_ranks.end() || it->second != top.rank) continue;

                nodes[l].text += nodes[r].text;
                nodes[r].alive = false;
                const int rn = nodes[r].next;
                nodes[l].next = rn;
                if (rn >= 0) nodes[rn].prev = l;
                try_push(nodes[l].prev, l);
                try_push(l, rn);
            }
            for (int cur = 0; cur >= 0 && cur < N; cur = nodes[cur].next) {
                if (!nodes[cur].alive) break;
                auto it = token_to_id.find(nodes[cur].text);
                if (it != token_to_id.end()) {
                    out.push_back(it->second);
                } else {
                    char hexbuf[8];
                    for (unsigned char b : nodes[cur].text) {
                        std::snprintf(hexbuf, sizeof(hexbuf), "<0x%02X>", (unsigned) b);
                        auto bit = token_to_id.find(hexbuf);
                        if (bit != token_to_id.end()) out.push_back(bit->second);
                    }
                }
            }
            return;
        } else {
            size_t i = 0;
            while (i < seg.size()) {
                size_t j = i + 1;
                while (j < seg.size() && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') ++j;
                chunks.push_back(seg.substr(i, j - i));
                i = j;
            }
        }

        for (const std::string & ch : chunks) {
            std::vector<std::string> syms;
            if (is_byte_level) {
                syms.reserve(ch.size());
                for (unsigned char c : ch) syms.push_back(b2u[c]);
            } else {
                for (size_t p = 0; p < ch.size(); ++p) syms.push_back(ch.substr(p, 1));
            }

            // Iterative BPE merges using GGUF merge table.
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t  best_idx  = syms.size();
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string pair = syms[k] + " " + syms[k + 1];
                    auto it = merge_ranks.find(pair);
                    if (it != merge_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx  = k;
                    }
                }
                if (best_idx == syms.size()) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + best_idx + 1);
            }

            for (const std::string & s : syms) {
                auto it = token_to_id.find(s);
                if (it != token_to_id.end()) {
                    out.push_back(it->second);
                } else {
                    // Fallback byte-by-byte
                    for (unsigned char c : s) {
                        auto bit = token_to_id.find(b2u[c]);
                        if (bit != token_to_id.end()) out.push_back(bit->second);
                    }
                }
            }
        }
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto & sp : specials) {
            size_t f = text.find(sp.first, pos);
            if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.first.size() > best_len))) {
                best_pos = f;
                best_len = sp.first.size();
                best_id  = sp.second;
            }
        }
        if (best_pos == std::string::npos) {
            encode_plain(text.substr(pos));
            break;
        }
        if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos));
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string SimpleTokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t) id >= id_to_token.size()) return "";
    const std::string & tok = id_to_token[id];
    if (is_tekken) {
        return tok;
    }
    if (!is_byte_level) {
        // SentencePiece ByteFallback (<0xXX>) -> raw byte
        if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
            auto hex_v = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex_v(tok[3]), lo = hex_v(tok[4]);
            if (hi >= 0 && lo >= 0) {
                return std::string(1, (char) ((hi << 4) | lo));
            }
        }
        // SentencePiece U+2581 space replacement
        std::string res;
        for (size_t i = 0; i < tok.size(); ) {
            if (i + 2 < tok.size() && (uint8_t) tok[i] == 0xE2 && (uint8_t) tok[i + 1] == 0x96 && (uint8_t) tok[i + 2] == 0x81) {
                res.push_back(' ');
                i += 3;
            } else {
                res.push_back(tok[i++]);
            }
        }
        return res;
    }

    static std::once_flag dec_once;
    static std::string b2u[256];
    static std::unordered_map<std::string, uint8_t> u2b;
    std::call_once(dec_once, [&]() { build_gpt2_byte_tables(b2u, u2b); });

    std::string bytes;
    for (size_t i = 0; i < tok.size(); ) {
        unsigned char c = (unsigned char) tok[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > tok.size()) len = 1;
        std::string ch = tok.substr(i, len);
        auto it = u2b.find(ch);
        if (it != u2b.end()) {
            bytes.push_back((char) it->second);
        } else {
            bytes.append(ch);
        }
        i += len;
    }
    return bytes;
}

std::string SimpleTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id == eos_id) break;
        out += decode_token(id);
    }
    return out;
}

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    for (auto & s : shards_) {
        fpx::unmap(s.mmap_base, s.map_len);
        fpx::close_file(s.fd);
    }
    shards_.clear();
    mmap_base_ = nullptr;
    fd_        = -1;
    file_size_ = 0;
    data_offset_ = 0;
    container_format_ = "gguf";
    cfg_ = ModelConfig{};
    tensors_.clear();
    tensor_index_.clear();
}

size_t GgufFile::release_os_pagecache(int exclude_shard_idx, uint64_t exclude_off, size_t exclude_len) {
    size_t freed_bytes = 0;
#ifndef _WIN32
    if (std::getenv("ROCMFPX_KEEP_PAGECACHE") != nullptr) return 0;
    const size_t ps = 4096;
    auto drop_range = [&](ShardFile & s, size_t lo, size_t hi, bool unmap_whole) {
        if (hi > s.file_size) hi = s.file_size;
        const size_t a_lo = (lo == 0) ? 0 : ((lo + ps - 1) & ~(ps - 1));
        const size_t a_hi = (hi >= s.file_size) ? s.file_size : (hi & ~(ps - 1));
        if (a_hi <= a_lo) return;
        const size_t len = a_hi - a_lo;
        int rc_m = 0, rc_f = 0;
        if (unmap_whole && s.mmap_base && s.map_len > 0) {
            // Unmapping weight-only shards guarantees Linux posix_fadvise immediately drops 100% of pages to 0 B
            // (read_slice automatically falls back to pread on s.fd if ever called later).
            fpx::unmap(s.mmap_base, s.map_len);
            if (mmap_base_ == s.mmap_base) mmap_base_ = nullptr;
            s.mmap_base = nullptr;
            s.map_len   = 0;
        } else if (s.mmap_base && a_lo < s.map_len) {
            const size_t mlen = std::min(len, s.map_len - a_lo);
            if (mlen > 0) rc_m = madvise(static_cast<uint8_t *>(s.mmap_base) + a_lo, mlen, MADV_DONTNEED);
        }
        if (s.fd >= 0) {
            rc_f = posix_fadvise(s.fd, static_cast<off_t>(a_lo),
                                 unmap_whole ? static_cast<off_t>(0) : static_cast<off_t>(len),
                                 POSIX_FADV_DONTNEED);
        }
        if (rc_m != 0 || rc_f != 0) {
            std::fprintf(stderr, "rocmfpx[mem]: page-cache advise %s range=[%zu..%zu) madvise=%d fadvise=%d\n",
                         s.path.c_str(), a_lo, a_hi, rc_m, rc_f);
        }
        freed_bytes += len;
    };
    for (size_t i = 0; i < shards_.size(); ++i) {
        auto & s = shards_[i];
        if ((int) i == exclude_shard_idx) {
            if (exclude_len == 0) continue;
            if (exclude_off > 0) drop_range(s, 0, (size_t) exclude_off, false);
            const size_t tail_off = (size_t) exclude_off + exclude_len;
            if (tail_off < s.file_size) drop_range(s, tail_off, s.file_size, false);
        } else {
            drop_range(s, 0, s.file_size, true);
        }
    }
#else
    (void) exclude_shard_idx; (void) exclude_off; (void) exclude_len;
#endif
    return freed_bytes;
}

static bool has_suffix(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::string dirname_of(const std::string & p) {
    std::filesystem::path pp(p);
    auto parent = pp.parent_path();
    return parent.empty() ? std::string(".") : parent.string();
}

static bool read_text_file(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

std::string map_hf_tensor_name(const std::string & hf_in) {
    // Skip multimodal vision/audio tower weights cleanly on VLM checkpoints (Gemma 4, Gemma 3-VL, Qwen-VL).
    if (hf_in.rfind("model.vision_tower.", 0) == 0 || hf_in.rfind("model.embed_vision.", 0) == 0 ||
        hf_in.rfind("model.audio_tower.", 0) == 0  || hf_in.rfind("model.embed_audio.", 0) == 0 ||
        hf_in.rfind("vision_tower.", 0) == 0       || hf_in.rfind("multi_modal_projector.", 0) == 0) {
        return "__skip__";
    }
    // Strip optional VLM wrapper prefix ("language_model." or "model.language_model.") used by Gemma3-VL / Gemma4 / HY4-VL / Qwen-VL.
    std::string hf = hf_in;
    if (hf.rfind("language_model.", 0) == 0)       hf = hf.substr(15);
    else if (hf.rfind("model.language_model.", 0) == 0) hf = "model." + hf.substr(21);

    if (hf == "model.embed_tokens.weight" || hf == "tok_embeddings.weight") return "token_embd.weight";
    if (hf == "model.norm.weight" || hf == "norm.weight")                   return "output_norm.weight";
    if (hf == "lm_head.weight" || hf == "output.weight")                    return "output.weight";
    // Tencent HY4 global iHC output collapse head
    if (hf == "model.hc_head.hc_head_fn")                                   return "ihc_head_fn.weight";
    if (hf == "model.hc_head.hc_head_scale")                                return "ihc_head_scale.weight";
    if (hf == "model.hc_head.hc_head_base")                                 return "ihc_head_base.weight";

    const std::string pfx = "model.layers.";
    if (hf.rfind(pfx, 0) != 0) return "";
    size_t dot = hf.find('.', pfx.size());
    if (dot == std::string::npos) return "";
    const std::string lidx = hf.substr(pfx.size(), dot - pfx.size());
    const std::string rest = hf.substr(dot + 1);
    const std::string bp   = "blk." + lidx + ".";

    if (rest == "input_layernorm.weight")              return bp + "attn_norm.weight";
    if (rest == "post_attention_layernorm.weight")     return bp + "post_attention_norm.weight";
    if (rest == "pre_feedforward_layernorm.weight")    return bp + "ffn_norm.weight";
    if (rest == "pre_feedforward_layernorm_2.weight")  return bp + "ffn_norm_2.weight";
    if (rest == "post_feedforward_layernorm.weight")   return bp + "post_ffn_norm.weight";
    if (rest == "post_feedforward_layernorm_1.weight") return bp + "post_ffn_norm_1.weight";
    if (rest == "post_feedforward_layernorm_2.weight") return bp + "post_ffn_norm_2.weight";
    if (rest == "layer_scalar")                        return bp + "layer_scalar.weight";
    if (rest == "self_attn.q_proj.weight")             return bp + "attn_q.weight";
    if (rest == "self_attn.k_proj.weight")             return bp + "attn_k.weight";
    if (rest == "self_attn.v_proj.weight")             return bp + "attn_v.weight";
    if (rest == "self_attn.o_proj.weight")             return bp + "attn_output.weight";
    if (rest == "self_attn.q_proj.bias")               return bp + "attn_q.bias";
    if (rest == "self_attn.k_proj.bias")               return bp + "attn_k.bias";
    if (rest == "self_attn.v_proj.bias")               return bp + "attn_v.bias";
    if (rest == "self_attn.o_proj.bias")               return bp + "attn_output.bias";
    if (rest == "self_attn.q_norm.weight")             return bp + "attn_q_norm.weight";
    if (rest == "self_attn.k_norm.weight")             return bp + "attn_k_norm.weight";
    if (rest == "self_attn.g_proj.weight" ||
        rest == "self_attn.gate_proj.weight")          return bp + "attn_gate.weight";
    // DeepSeek-V2/V3/R1 & Tencent HY4 Multi-Head Latent Attention (MLA) + Gated MLA + Learnable Sink
    if (rest == "self_attn.q_a_proj.weight")           return bp + "attn_q_a.weight";
    if (rest == "self_attn.q_a_layernorm.weight")      return bp + "attn_q_a_norm.weight";
    if (rest == "self_attn.q_b_proj.weight")           return bp + "attn_q_b.weight";
    if (rest == "self_attn.kv_a_proj_with_mqa.weight") return bp + "attn_kv_a_mqa.weight";
    if (rest == "self_attn.kv_a_layernorm.weight")     return bp + "attn_kv_a_norm.weight";
    if (rest == "self_attn.kv_b_proj.weight")          return bp + "attn_kv_b.weight";
    if (rest == "self_attn.linear_gate.weight")        return bp + "attn_mla_gate.weight";
    if (rest == "self_attn.learnable_sink_param" ||
        rest == "self_attn.sinks")                     return bp + "attn_sink.weight";
    if (rest == "self_attn.post_proj_norm.weight")     return bp + "attn_post_proj_norm.weight";
    // Tencent HY4 per-layer Independent Hyper-Connections (iHC)
    if (rest == "hc_attn_layer.hc_pre.hc_fn")          return bp + "ihc_attn_fn.weight";
    if (rest == "hc_attn_layer.hc_pre.hc_scale")       return bp + "ihc_attn_scale.weight";
    if (rest == "hc_attn_layer.hc_pre.hc_base")        return bp + "ihc_attn_base.weight";
    if (rest == "hc_mlp_layer.hc_pre.hc_fn")           return bp + "ihc_mlp_fn.weight";
    if (rest == "hc_mlp_layer.hc_pre.hc_scale")        return bp + "ihc_mlp_scale.weight";
    if (rest == "hc_mlp_layer.hc_pre.hc_base")         return bp + "ihc_mlp_base.weight";
    // Dense & MoE FFN weights (standard, DeepSeek, Tencent HY4 / HY4-flash)
    if (rest == "mlp.gate_proj.weight")                return bp + "ffn_gate.weight";
    if (rest == "mlp.up_proj.weight")                  return bp + "ffn_up.weight";
    if (rest == "mlp.down_proj.weight")                return bp + "ffn_down.weight";
    if (rest == "mlp.post_fc2_norm.weight" ||
        rest == "mlp.combine_output_norm.weight")      return bp + "post_ffn_norm.weight";
    if (rest == "mlp.gate.weight" ||
        rest == "router.proj.weight")                  return bp + "ffn_gate_inp.weight";
    if (rest == "router.scale")                        return bp + "ffn_router_scale.weight";
    if (rest == "router.per_expert_scale")             return bp + "exp_probs_scale.weight";
    if (rest == "mlp.gate.e_score_correction_bias")    return bp + "exp_probs_b.bias";
    if (rest == "mlp.experts.gate_up_proj" ||
        rest == "mlp.experts.gate_up_proj.weight" ||
        rest == "experts.gate_up_proj" ||
        rest == "experts.gate_up_proj.weight")         return bp + "ffn_gate_up_exps.weight";
    if (rest == "mlp.experts.down_proj" ||
        rest == "mlp.experts.down_proj.weight" ||
        rest == "experts.down_proj" ||
        rest == "experts.down_proj.weight")            return bp + "ffn_down_exps.weight";
    if (rest == "mlp.routed_expert_down_proj.weight")  return bp + "ffn_moe_in_proj.weight";
    if (rest == "mlp.routed_expert_up_proj.weight")    return bp + "ffn_moe_out_proj.weight";
    if (rest == "mlp.shared_expert.gate_proj.weight" ||
        rest == "mlp.shared_experts.gate_proj.weight") return bp + "ffn_gate_shexp.weight";
    if (rest == "mlp.shared_expert.up_proj.weight" ||
        rest == "mlp.shared_experts.up_proj.weight")   return bp + "ffn_up_shexp.weight";
    if (rest == "mlp.shared_expert.down_proj.weight" ||
        rest == "mlp.shared_experts.down_proj.weight") return bp + "ffn_down_shexp.weight";
    if (rest == "mlp.shared_expert_gate.weight")       return bp + "ffn_gate_inp_shexp.weight";
    // Built-in MTP (NextN) prediction layer weights (DeepSeek-V3 / GLM-4.7-Flash)
    if (rest == "eh_proj.weight")                      return bp + "nextn.eh_proj.weight";
    if (rest == "enorm.weight")                        return bp + "nextn.enorm.weight";
    if (rest == "hnorm.weight")                        return bp + "nextn.hnorm.weight";
    if (rest == "shared_head.norm.weight")             return bp + "nextn.shared_head_norm.weight";
    if (rest == "shared_head.head.weight")             return bp + "nextn.shared_head.weight";
    if (rest == "embed_tokens.weight")                 return bp + "nextn.embed_tokens.weight";
    return "";
}

// Parse per-expert HF MoE tensor names (e.g. model.layers.L.mlp.experts.E.gate_proj.weight
// or Mixtral model.layers.L.block_sparse_moe.experts.E.w1.weight) for virtual 3D stacking.
static bool parse_hf_per_expert_name(const std::string & hf_in,
                                     int & out_layer, int & out_exp, std::string & out_kind) {
    std::string hf = hf_in;
    if (hf.rfind("language_model.", 0) == 0) hf = hf.substr(15);
    const std::string pfx = "model.layers.";
    if (hf.rfind(pfx, 0) != 0) return false;
    size_t dot = hf.find('.', pfx.size());
    if (dot == std::string::npos) return false;
    const std::string lstr = hf.substr(pfx.size(), dot - pfx.size());
    if (lstr.empty()) return false;
    for (char c : lstr) if (c < '0' || c > '9') return false;
    const std::string rest = hf.substr(dot + 1);

    std::string epfx;
    if (rest.rfind("mlp.experts.", 0) == 0) epfx = "mlp.experts.";
    else if (rest.rfind("block_sparse_moe.experts.", 0) == 0) epfx = "block_sparse_moe.experts.";
    else return false;

    size_t edot = rest.find('.', epfx.size());
    if (edot == std::string::npos) return false;
    const std::string estr = rest.substr(epfx.size(), edot - epfx.size());
    if (estr.empty()) return false;
    for (char c : estr) if (c < '0' || c > '9') return false;
    const std::string tail = rest.substr(edot + 1);

    if (tail == "gate_proj.weight" || tail == "w1.weight") out_kind = "ffn_gate_exps.weight";
    else if (tail == "up_proj.weight" || tail == "w3.weight") out_kind = "ffn_up_exps.weight";
    else if (tail == "down_proj.weight" || tail == "w2.weight") out_kind = "ffn_down_exps.weight";
    else return false;

    out_layer = std::atoi(lstr.c_str());
    out_exp   = std::atoi(estr.c_str());
    return true;
}

std::vector<uint8_t> pack_string_list_blob(const std::vector<std::string> & list) {
    size_t total = 4;
    for (const auto & s : list) total += 4 + s.size();
    std::vector<uint8_t> out(total);
    uint8_t * p = out.data();
    uint32_t cnt = (uint32_t) list.size();
    std::memcpy(p, &cnt, 4); p += 4;
    for (const auto & s : list) {
        uint32_t len = (uint32_t) s.size();
        std::memcpy(p, &len, 4); p += 4;
        if (len > 0) { std::memcpy(p, s.data(), len); p += len; }
    }
    return out;
}

std::vector<std::string> unpack_string_list_blob(const uint8_t * data, size_t nbytes) {
    std::vector<std::string> out;
    if (!data || nbytes < 4) return out;
    uint32_t cnt = 0;
    std::memcpy(&cnt, data, 4);
    size_t pos = 4;
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt && pos + 4 <= nbytes; ++i) {
        uint32_t len = 0;
        std::memcpy(&len, data + pos, 4);
        pos += 4;
        if (pos + len > nbytes) break;
        out.emplace_back((const char *) (data + pos), len);
        pos += len;
    }
    return out;
}

static std::string base64_decode_bytes(const std::string & in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : in) {
        const int8_t v = kDec[c];
        if (v < 0) {
            if (v == -2) break;
            continue;
        }
        buf = (buf << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char) ((buf >> bits) & 0xFFu));
        }
    }
    return out;
}

bool load_tekken_json_file(const std::string & path, ModelConfig & cfg, SimpleTokenizer & tok) {
    std::string raw;
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.seekg(0, std::ios::end);
        const std::streamoff sz = f.tellg();
        if (sz <= 0) return false;
        raw.resize((size_t) sz);
        f.seekg(0, std::ios::beg);
        f.read(raw.data(), sz);
    }
    Json root;
    JsonParser jp(raw);
    if (!jp.parse(root) || !root.is_obj()) return false;
    const Json * jcfg = root.get("config");
    const int32_t n_spec = (jcfg && jcfg->is_obj()) ? (int32_t) jcfg->int_or("default_num_special_tokens", 1000) : 1000;
    const int32_t n_voc  = (jcfg && jcfg->is_obj()) ? (int32_t) jcfg->int_or("default_vocab_size", 262144) : 262144;
    if (n_voc <= n_spec) return false;

    std::vector<std::string> tokens((size_t) n_voc);
    std::vector<uint8_t>     special_flags((size_t) n_voc, 0);
    if (const Json * sp = root.get("special_tokens"); sp && sp->is_arr()) {
        for (const auto & item : sp->arr) {
            if (!item.is_obj()) continue;
            const int32_t rank = (int32_t) item.int_or("rank", -1);
            if (rank < 0 || rank >= n_spec) continue;
            tokens[(size_t) rank] = item.str_or("token_str", "");
            special_flags[(size_t) rank] = 1;
        }
    }
    if (const Json * vb = root.get("vocab"); vb && vb->is_arr()) {
        for (const auto & item : vb->arr) {
            if (!item.is_obj()) continue;
            const int32_t rank = (int32_t) item.int_or("rank", -1);
            if (rank < 0 || n_spec + rank >= n_voc) continue;
            const std::string tb = item.str_or("token_bytes", "");
            tokens[(size_t) (n_spec + rank)] = base64_decode_bytes(tb);
        }
    }
    cfg.n_vocab      = (uint32_t) n_voc;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.pad_token_id = 11;
    cfg.add_bos      = true;
    tok.init_from_vocab(std::move(tokens), {}, cfg.bos_token_id, cfg.eos_token_id,
                        /*byte_level=*/false, std::move(special_flags),
                        /*tekken=*/true, n_spec);
    return true;
}

std::string serialize_model_config_json(const ModelConfig & c, bool tok_byte_level,
                                        bool tok_is_tekken, int32_t tok_tekken_n_spec) {
    Json j = Json::make_obj();
    j.set("architecture", Json::make_str(c.architecture));
    j.set("name", Json::make_str(c.name));
    j.set("n_layer", Json::make_int(c.n_layer));
    j.set("n_layer_all", Json::make_int(c.n_layer_all));
    j.set("n_layer_nextn", Json::make_int(c.n_layer_nextn));
    j.set("n_vocab", Json::make_int(c.n_vocab));
    j.set("n_embd", Json::make_int(c.n_embd));
    j.set("n_ff", Json::make_int(c.n_ff));
    j.set("n_ctx_train", Json::make_int(c.n_ctx_train));
    j.set("n_head", Json::make_int(c.n_head));
    j.set("n_head_kv", Json::make_int(c.n_head_kv));
    j.set("head_dim_k", Json::make_int(c.head_dim_k));
    j.set("head_dim_v", Json::make_int(c.head_dim_v));
    j.set("rope_dim", Json::make_int(c.rope_dim));
    j.set("rope_freq_base", Json::make_num((double) c.rope_freq_base));
    j.set("rope_local_freq_base", Json::make_num((double) c.rope_local_freq_base));
    j.set("rope_scaling_type", Json::make_int((int64_t) c.rope_scaling_type));
    j.set("rope_factor", Json::make_num((double) c.rope_factor));
    j.set("rope_orig_ctx", Json::make_int(c.rope_orig_ctx));
    j.set("rope_low_freq_factor", Json::make_num((double) c.rope_low_freq_factor));
    j.set("rope_high_freq_factor", Json::make_num((double) c.rope_high_freq_factor));
    j.set("rope_beta_fast", Json::make_num((double) c.rope_beta_fast));
    j.set("rope_beta_slow", Json::make_num((double) c.rope_beta_slow));
    j.set("rope_mscale", Json::make_num((double) c.rope_mscale));
    j.set("rope_mscale_all_dim", Json::make_num((double) c.rope_mscale_all_dim));
    j.set("rope_partial_factor", Json::make_num((double) c.rope_partial_factor));
    j.set("rope_interleaved", Json::make_bool(c.rope_interleaved));
    j.set("rms_eps", Json::make_num((double) c.rms_eps));
    j.set("rms_weight_plus1", Json::make_bool(c.rms_weight_plus1));
    j.set("embed_scale", Json::make_num((double) c.embed_scale));
    j.set("use_geglu", Json::make_bool(c.use_geglu));
    j.set("use_geglu_moe", Json::make_bool(c.use_geglu_moe));
    j.set("swiglu_limit", Json::make_num((double) c.swiglu_limit));
    j.set("query_pre_attn_scalar", Json::make_num((double) c.query_pre_attn_scalar));
    j.set("attn_logit_softcap", Json::make_num((double) c.attn_logit_softcap));
    j.set("final_logit_softcap", Json::make_num((double) c.final_logit_softcap));
    j.set("sliding_window", Json::make_int(c.sliding_window));
    j.set("sliding_window_pattern", Json::make_int(c.sliding_window_pattern));
    {
        Json a = Json::make_arr();
        for (uint8_t v : c.is_sliding_window) a.arr.push_back(Json::make_int(v ? 1 : 0));
        j.set("is_sliding_window", std::move(a));
    }
    j.set("global_head_dim", Json::make_int(c.global_head_dim));
    j.set("global_n_head_kv", Json::make_int(c.global_n_head_kv));
    j.set("attention_k_eq_v", Json::make_bool(c.attention_k_eq_v));
    j.set("use_v_norm", Json::make_bool(c.use_v_norm));
    j.set("has_dual_ffn", Json::make_bool(c.has_dual_ffn));
    j.set("gemma4_router", Json::make_bool(c.gemma4_router));
    j.set("use_mla", Json::make_bool(c.use_mla));
    j.set("gated_mla", Json::make_bool(c.gated_mla));
    j.set("learnable_sink", Json::make_bool(c.learnable_sink));
    j.set("q_lora_rank", Json::make_int(c.q_lora_rank));
    j.set("kv_lora_rank", Json::make_int(c.kv_lora_rank));
    j.set("qk_nope_head_dim", Json::make_int(c.qk_nope_head_dim));
    j.set("qk_rope_head_dim", Json::make_int(c.qk_rope_head_dim));
    j.set("v_head_dim", Json::make_int(c.v_head_dim));
    j.set("n_expert", Json::make_int(c.n_expert));
    j.set("n_expert_used", Json::make_int(c.n_expert_used));
    j.set("n_ff_exp", Json::make_int(c.n_ff_exp));
    j.set("n_ff_shexp", Json::make_int(c.n_ff_shexp));
    j.set("moe_n_group", Json::make_int(c.moe_n_group));
    j.set("moe_topk_group", Json::make_int(c.moe_topk_group));
    j.set("first_k_dense_replace", Json::make_int(c.first_k_dense_replace));
    j.set("routed_expert_hidden_size", Json::make_int(c.routed_expert_hidden_size));
    j.set("moe_use_sigmoid", Json::make_bool(c.moe_use_sigmoid));
    j.set("moe_use_sqrtsoftplus", Json::make_bool(c.moe_use_sqrtsoftplus));
    j.set("moe_norm_topk_prob", Json::make_bool(c.moe_norm_topk_prob));
    j.set("moe_routed_scale", Json::make_num((double) c.moe_routed_scale));
    if (c.is_deepseek41) {
        j.set("is_deepseek41", Json::make_bool(true));
        j.set("o_groups", Json::make_int(c.o_groups));
        j.set("o_lora_rank", Json::make_int(c.o_lora_rank));
        j.set("compress_rope_freq_base", Json::make_num((double) c.compress_rope_freq_base));
        j.set("index_n_heads", Json::make_int(c.index_n_heads));
        j.set("index_head_dim", Json::make_int(c.index_head_dim));
        j.set("index_topk", Json::make_int(c.index_topk));
        j.set("candidate_source_layer", Json::make_int(c.candidate_source_layer));
        j.set("candidate_topk_blocks", Json::make_int(c.candidate_topk_blocks));
        j.set("candidate_block_size", Json::make_int(c.candidate_block_size));
        j.set("hc_sinkhorn_iters", Json::make_int(c.hc_sinkhorn_iters));
        j.set("engram_pad_token_id", Json::make_int(c.engram_pad_token_id));
        j.set("dspark_block_size", Json::make_int(c.dspark_block_size));
        j.set("dspark_noise_token_id", Json::make_int(c.dspark_noise_token_id));
        auto set_u32 = [&](const char * k, const std::vector<uint32_t> & v) {
            Json a = Json::make_arr();
            for (uint32_t x : v) a.arr.push_back(Json::make_int(x));
            j.set(k, std::move(a));
        };
        auto set_i32 = [&](const char * k, const std::vector<int32_t> & v) {
            Json a = Json::make_arr();
            for (int32_t x : v) a.arr.push_back(Json::make_int(x));
            j.set(k, std::move(a));
        };
        set_u32("compress_ratios", c.compress_ratios);
        set_u32("kv_source_layers", c.kv_source_layers);
        set_u32("index_source_layers", c.index_source_layers);
        set_i32("ple_layers", c.ple_layers);
        set_i32("dspark_target_layers", c.dspark_target_layers);
    }
    if (c.is_nemochonk) {
        j.set("is_nemochonk", Json::make_bool(true));
        j.set("nc_num_residuals", Json::make_int(c.nc_num_residuals));
        j.set("nc_max_forget", Json::make_num((double) c.nc_max_forget));
        j.set("nc_clamp_scale", Json::make_num((double) c.nc_clamp_scale));
        j.set("nc_gdp_qk_heads", Json::make_int(c.nc_gdp_qk_heads));
        j.set("nc_gdp_v_heads", Json::make_int(c.nc_gdp_v_heads));
        j.set("nc_gdp_qk_hd", Json::make_int(c.nc_gdp_qk_hd));
        j.set("nc_gdp_v_hd", Json::make_int(c.nc_gdp_v_hd));
        j.set("nc_gdp_conv_k", Json::make_int(c.nc_gdp_conv_k));
        j.set("nc_gdp_num_hh", Json::make_int(c.nc_gdp_num_hh));
        j.set("nc_idx_norm_eps", Json::make_num((double) c.nc_idx_norm_eps));
        j.set("nc_has_mtp", Json::make_bool(c.nc_has_mtp));
        j.set("index_n_heads", Json::make_int(c.index_n_heads));
        j.set("index_head_dim", Json::make_int(c.index_head_dim));
        j.set("index_topk", Json::make_int(c.index_topk));
        {
            Json a = Json::make_arr();
            for (uint8_t v : c.nc_block_mixer) a.arr.push_back(Json::make_int(v));
            j.set("nc_block_mixer", std::move(a));
        }
        {
            Json a = Json::make_arr();
            for (uint8_t v : c.nc_block_ffn) a.arr.push_back(Json::make_int(v));
            j.set("nc_block_ffn", std::move(a));
        }
    }
    j.set("ssm_conv_kernel", Json::make_int(c.ssm_conv_kernel));
    j.set("ssm_state_size", Json::make_int(c.ssm_state_size));
    j.set("ssm_group_count", Json::make_int(c.ssm_group_count));
    j.set("ssm_dt_rank", Json::make_int(c.ssm_dt_rank));
    j.set("ssm_inner_size", Json::make_int(c.ssm_inner_size));
    j.set("full_attn_interval", Json::make_int(c.full_attn_interval));
    {
        Json a = Json::make_arr();
        for (uint8_t v : c.is_recurrent) a.arr.push_back(Json::make_int(v ? 1 : 0));
        j.set("is_recurrent", std::move(a));
    }
    j.set("hc_count", Json::make_int(c.hc_count));
    j.set("hc_low_rank", Json::make_int(c.hc_low_rank));
    j.set("enable_ihc", Json::make_bool(c.enable_ihc));
    j.set("hc_magnitude", Json::make_num((double) c.hc_magnitude));
    j.set("hc_eps", Json::make_num((double) c.hc_eps));
    j.set("ple_layer", Json::make_int(c.ple_layer));
    j.set("ple_ngram_size", Json::make_int(c.ple_ngram_size));
    j.set("ple_heads_per_ngram", Json::make_int(c.ple_heads_per_ngram));
    j.set("ple_n_heads", Json::make_int(c.ple_n_heads));
    j.set("ple_head_dim", Json::make_int(c.ple_head_dim));
    j.set("ple_conv_kernel", Json::make_int(c.ple_conv_kernel));
    j.set("ple_eos_token_id", Json::make_int(c.ple_eos_token_id));
    auto set_u64_strs = [&](const char * k, const std::vector<uint64_t> & vec) {
        Json a = Json::make_arr();
        for (uint64_t v : vec) a.arr.push_back(Json::make_str(std::to_string(v)));
        j.set(k, std::move(a));
    };
    set_u64_strs("ple_multipliers", c.ple_multipliers);
    set_u64_strs("ple_head_offsets", c.ple_head_offsets);
    set_u64_strs("ple_head_vocab_sizes", c.ple_head_vocab_sizes);
    j.set("hadamard_block_size", Json::make_int(c.hadamard_block_size));
    {
        Json a = Json::make_arr();
        std::vector<std::string> sorted_hw(c.hadamard_weights.begin(), c.hadamard_weights.end());
        std::sort(sorted_hw.begin(), sorted_hw.end());
        for (const auto & s : sorted_hw) a.arr.push_back(Json::make_str(s));
        j.set("hadamard_weights", std::move(a));
    }
    j.set("bos_token_id", Json::make_int(c.bos_token_id));
    j.set("eos_token_id", Json::make_int(c.eos_token_id));
    if (!c.extra_eos_token_ids.empty()) {
        Json a = Json::make_arr();
        for (int32_t eid : c.extra_eos_token_ids) a.arr.push_back(Json::make_int(eid));
        j.set("extra_eos_token_ids", std::move(a));
    }
    j.set("pad_token_id", Json::make_int(c.pad_token_id));
    j.set("add_bos", Json::make_bool(c.add_bos));
    j.set("has_attn_gate", Json::make_bool(c.has_attn_gate));
    j.set("has_sep_attn_gate", Json::make_bool(c.has_sep_attn_gate));
    j.set("tied_embeddings", Json::make_bool(c.tied_embeddings));
    j.set("tok_byte_level", Json::make_bool(tok_byte_level));
    if (tok_is_tekken) {
        j.set("tok_is_tekken", Json::make_bool(true));
        j.set("tok_tekken_n_spec", Json::make_int(tok_tekken_n_spec));
    }
    if (!c.chat_template.empty()) {
        j.set("chat_template", Json::make_str(c.chat_template));
    }
    return json_dump(j);
}

bool deserialize_model_config_json(const std::string & json_str, ModelConfig & c, bool & tok_byte_level,
                                   bool * tok_is_tekken, int32_t * tok_tekken_n_spec) {
    Json j;
    JsonParser jp(json_str);
    if (!jp.parse(j) || !j.is_obj()) return false;
    c = ModelConfig{};
    c.architecture        = j.str_or("architecture", "llama");
    c.name                = j.str_or("name", "");
    c.n_layer             = (uint32_t) j.int_or("n_layer", 0);
    c.n_layer_all         = (uint32_t) j.int_or("n_layer_all", c.n_layer);
    c.n_layer_nextn       = (uint32_t) j.int_or("n_layer_nextn", 0);
    c.n_vocab             = (uint32_t) j.int_or("n_vocab", 0);
    c.n_embd              = (uint32_t) j.int_or("n_embd", 0);
    c.n_ff                = (uint32_t) j.int_or("n_ff", 0);
    c.n_ctx_train         = (uint32_t) j.int_or("n_ctx_train", 4096);
    c.n_head              = (uint32_t) j.int_or("n_head", 0);
    c.n_head_kv           = (uint32_t) j.int_or("n_head_kv", c.n_head);
    c.head_dim_k          = (uint32_t) j.int_or("head_dim_k", 0);
    c.head_dim_v          = (uint32_t) j.int_or("head_dim_v", c.head_dim_k);
    c.rope_dim            = (uint32_t) j.int_or("rope_dim", c.head_dim_k);
    c.rope_freq_base      = (float) j.num_or("rope_freq_base", 10000.0);
    c.rope_local_freq_base = (float) j.num_or("rope_local_freq_base", 0.0);
    c.rope_scaling_type   = (RopeScalingType) (uint32_t) j.int_or("rope_scaling_type", 0);
    c.rope_factor         = (float) j.num_or("rope_factor", 1.0);
    c.rope_orig_ctx       = (uint32_t) j.int_or("rope_orig_ctx", 0);
    c.rope_low_freq_factor = (float) j.num_or("rope_low_freq_factor", 1.0);
    c.rope_high_freq_factor = (float) j.num_or("rope_high_freq_factor", 4.0);
    c.rope_beta_fast      = (float) j.num_or("rope_beta_fast", 32.0);
    c.rope_beta_slow      = (float) j.num_or("rope_beta_slow", 1.0);
    c.rope_mscale         = (float) j.num_or("rope_mscale", 1.0);
    c.rope_mscale_all_dim = (float) j.num_or("rope_mscale_all_dim", 0.0);
    c.rope_partial_factor = (float) j.num_or("rope_partial_factor", 1.0);
    c.rope_interleaved    = j.bool_or("rope_interleaved", false);
    c.rms_eps             = (float) j.num_or("rms_eps", 1e-6);
    c.rms_weight_plus1    = j.bool_or("rms_weight_plus1", false);
    c.embed_scale         = (float) j.num_or("embed_scale", 1.0);
    c.use_geglu           = j.bool_or("use_geglu", false);
    c.use_geglu_moe       = j.bool_or("use_geglu_moe", false);
    c.swiglu_limit        = (float) j.num_or("swiglu_limit", 0.0);
    c.query_pre_attn_scalar = (float) j.num_or("query_pre_attn_scalar", 0.0);
    c.attn_logit_softcap  = (float) j.num_or("attn_logit_softcap", 0.0);
    c.final_logit_softcap = (float) j.num_or("final_logit_softcap", 0.0);
    c.sliding_window      = (uint32_t) j.int_or("sliding_window", 0);
    c.sliding_window_pattern = (uint32_t) j.int_or("sliding_window_pattern", 0);
    if (const Json * a = j.get("is_sliding_window"); a && a->is_arr()) {
        c.is_sliding_window.reserve(a->arr.size());
        for (const auto & el : a->arr) c.is_sliding_window.push_back((el.is_num() && el.ival != 0) ? 1 : 0);
    }
    if (c.is_sliding_window.size() < c.n_layer_all) c.is_sliding_window.resize(c.n_layer_all, 0);
    c.global_head_dim     = (uint32_t) j.int_or("global_head_dim", 0);
    c.global_n_head_kv    = (uint32_t) j.int_or("global_n_head_kv", 0);
    c.attention_k_eq_v    = j.bool_or("attention_k_eq_v", false);
    c.use_v_norm          = j.bool_or("use_v_norm", false);
    c.has_dual_ffn        = j.bool_or("has_dual_ffn", false);
    c.gemma4_router       = j.bool_or("gemma4_router", false);
    c.use_mla             = j.bool_or("use_mla", false);
    c.gated_mla           = j.bool_or("gated_mla", false);
    c.learnable_sink      = j.bool_or("learnable_sink", false);
    c.q_lora_rank         = (uint32_t) j.int_or("q_lora_rank", 0);
    c.kv_lora_rank        = (uint32_t) j.int_or("kv_lora_rank", 0);
    c.qk_nope_head_dim    = (uint32_t) j.int_or("qk_nope_head_dim", 0);
    c.qk_rope_head_dim    = (uint32_t) j.int_or("qk_rope_head_dim", 0);
    c.v_head_dim          = (uint32_t) j.int_or("v_head_dim", 0);
    c.n_expert            = (uint32_t) j.int_or("n_expert", 0);
    c.n_expert_used       = (uint32_t) j.int_or("n_expert_used", 0);
    c.n_ff_exp            = (uint32_t) j.int_or("n_ff_exp", 0);
    c.n_ff_shexp          = (uint32_t) j.int_or("n_ff_shexp", 0);
    c.moe_n_group         = (uint32_t) j.int_or("moe_n_group", 1);
    c.moe_topk_group      = (uint32_t) j.int_or("moe_topk_group", 1);
    c.first_k_dense_replace = (uint32_t) j.int_or("first_k_dense_replace", 0);
    c.routed_expert_hidden_size = (uint32_t) j.int_or("routed_expert_hidden_size", 0);
    c.moe_use_sigmoid     = j.bool_or("moe_use_sigmoid", false);
    c.moe_use_sqrtsoftplus = j.bool_or("moe_use_sqrtsoftplus", false);
    c.moe_norm_topk_prob  = j.bool_or("moe_norm_topk_prob", true);
    c.moe_routed_scale    = (float) j.num_or("moe_routed_scale", 1.0);
    c.is_deepseek41       = j.bool_or("is_deepseek41", c.architecture == "deepseek41");
    if (c.is_deepseek41) {
        c.o_groups                = (uint32_t) j.int_or("o_groups", 0);
        c.o_lora_rank             = (uint32_t) j.int_or("o_lora_rank", 0);
        c.compress_rope_freq_base = (float) j.num_or("compress_rope_freq_base", 160000.0);
        c.index_n_heads           = (uint32_t) j.int_or("index_n_heads", 0);
        c.index_head_dim          = (uint32_t) j.int_or("index_head_dim", 0);
        c.index_topk              = (uint32_t) j.int_or("index_topk", 0);
        c.candidate_source_layer  = (int32_t) j.int_or("candidate_source_layer", -1);
        c.candidate_topk_blocks   = (uint32_t) j.int_or("candidate_topk_blocks", 0);
        c.candidate_block_size    = (uint32_t) j.int_or("candidate_block_size", 0);
        c.hc_sinkhorn_iters       = (uint32_t) j.int_or("hc_sinkhorn_iters", 20);
        c.engram_pad_token_id     = (int32_t) j.int_or("engram_pad_token_id", 2);
        c.dspark_block_size       = (uint32_t) j.int_or("dspark_block_size", 0);
        c.dspark_noise_token_id   = (int32_t) j.int_or("dspark_noise_token_id", -1);
        auto get_u32 = [&](const char * k, std::vector<uint32_t> & out) {
            if (const Json * a = j.get(k); a && a->is_arr()) {
                for (const auto & el : a->arr) if (el.is_num()) out.push_back((uint32_t) el.ival);
            }
        };
        auto get_i32 = [&](const char * k, std::vector<int32_t> & out) {
            if (const Json * a = j.get(k); a && a->is_arr()) {
                for (const auto & el : a->arr) if (el.is_num()) out.push_back((int32_t) el.ival);
            }
        };
        get_u32("compress_ratios", c.compress_ratios);
        get_u32("kv_source_layers", c.kv_source_layers);
        get_u32("index_source_layers", c.index_source_layers);
        get_i32("ple_layers", c.ple_layers);
        get_i32("dspark_target_layers", c.dspark_target_layers);
    }
    c.is_nemochonk        = j.bool_or("is_nemochonk", c.architecture == "nemochonk");
    if (c.is_nemochonk) {
        c.nc_num_residuals = (uint32_t) j.int_or("nc_num_residuals", 3);
        c.nc_max_forget    = (float) j.num_or("nc_max_forget", 0.1);
        c.nc_clamp_scale   = (float) j.num_or("nc_clamp_scale", 16.0);
        c.nc_gdp_qk_heads  = (uint32_t) j.int_or("nc_gdp_qk_heads", 24);
        c.nc_gdp_v_heads   = (uint32_t) j.int_or("nc_gdp_v_heads", 24);
        c.nc_gdp_qk_hd     = (uint32_t) j.int_or("nc_gdp_qk_hd", 128);
        c.nc_gdp_v_hd      = (uint32_t) j.int_or("nc_gdp_v_hd", 64);
        c.nc_gdp_conv_k    = (uint32_t) j.int_or("nc_gdp_conv_k", 4);
        c.nc_gdp_num_hh    = (uint32_t) j.int_or("nc_gdp_num_hh", 3);
        c.nc_idx_norm_eps  = (float) j.num_or("nc_idx_norm_eps", 1e-6);
        c.nc_has_mtp       = j.bool_or("nc_has_mtp", false);
        c.index_n_heads    = (uint32_t) j.int_or("index_n_heads", 4);
        c.index_head_dim   = (uint32_t) j.int_or("index_head_dim", 128);
        c.index_topk       = (uint32_t) j.int_or("index_topk", 2048);
        if (const Json * a = j.get("nc_block_mixer"); a && a->is_arr()) {
            for (const auto & el : a->arr) if (el.is_num()) c.nc_block_mixer.push_back((uint8_t) el.ival);
        }
        if (const Json * a = j.get("nc_block_ffn"); a && a->is_arr()) {
            for (const auto & el : a->arr) if (el.is_num()) c.nc_block_ffn.push_back((uint8_t) el.ival);
        }
    }
    c.ssm_conv_kernel     = (uint32_t) j.int_or("ssm_conv_kernel", 0);
    c.ssm_state_size      = (uint32_t) j.int_or("ssm_state_size", 0);
    c.ssm_group_count     = (uint32_t) j.int_or("ssm_group_count", 0);
    c.ssm_dt_rank         = (uint32_t) j.int_or("ssm_dt_rank", 0);
    c.ssm_inner_size      = (uint32_t) j.int_or("ssm_inner_size", 0);
    c.full_attn_interval  = (uint32_t) j.int_or("full_attn_interval", 0);
    if (const Json * a = j.get("is_recurrent"); a && a->is_arr()) {
        c.is_recurrent.reserve(a->arr.size());
        for (const auto & el : a->arr) c.is_recurrent.push_back((el.is_num() && el.ival != 0) ? 1 : 0);
    }
    if (c.is_recurrent.size() < c.n_layer_all) c.is_recurrent.resize(c.n_layer_all, 0);
    c.hc_count            = (uint32_t) j.int_or("hc_count", 1);
    c.hc_low_rank         = (uint32_t) j.int_or("hc_low_rank", 0);
    c.enable_ihc          = j.bool_or("enable_ihc", false);
    c.hc_magnitude        = (float) j.num_or("hc_magnitude", 2.0);
    c.hc_eps              = (float) j.num_or("hc_eps", 1e-6);
    c.ple_layer           = (int32_t) j.int_or("ple_layer", -1);
    c.ple_ngram_size      = (uint32_t) j.int_or("ple_ngram_size", 0);
    c.ple_heads_per_ngram = (uint32_t) j.int_or("ple_heads_per_ngram", 0);
    c.ple_n_heads         = (uint32_t) j.int_or("ple_n_heads", 0);
    c.ple_head_dim        = (uint32_t) j.int_or("ple_head_dim", 0);
    c.ple_conv_kernel     = (uint32_t) j.int_or("ple_conv_kernel", 0);
    c.ple_eos_token_id    = (int32_t) j.int_or("ple_eos_token_id", -1);
    auto get_u64_strs = [&](const char * k, std::vector<uint64_t> & out) {
        if (const Json * a = j.get(k); a && a->is_arr()) {
            for (const auto & el : a->arr) {
                if (el.is_str()) out.push_back(std::strtoull(el.sval.c_str(), nullptr, 10));
                else if (el.is_num()) out.push_back((uint64_t) el.ival);
            }
        }
    };
    get_u64_strs("ple_multipliers", c.ple_multipliers);
    get_u64_strs("ple_head_offsets", c.ple_head_offsets);
    get_u64_strs("ple_head_vocab_sizes", c.ple_head_vocab_sizes);
    c.hadamard_block_size = (uint32_t) j.int_or("hadamard_block_size", 0);
    if (const Json * a = j.get("hadamard_weights"); a && a->is_arr()) {
        for (const auto & el : a->arr) if (el.is_str()) c.hadamard_weights.insert(el.sval);
    }
    c.bos_token_id        = (int32_t) j.int_or("bos_token_id", -1);
    c.eos_token_id        = (int32_t) j.int_or("eos_token_id", -1);
    if (const Json * a = j.get("extra_eos_token_ids"); a && a->is_arr()) {
        for (const auto & el : a->arr) {
            if (el.is_num()) c.extra_eos_token_ids.push_back((int32_t) el.ival);
        }
    }
    c.pad_token_id        = (int32_t) j.int_or("pad_token_id", -1);
    c.add_bos             = j.bool_or("add_bos", false);
    c.has_attn_gate       = j.bool_or("has_attn_gate", false);
    c.has_sep_attn_gate   = j.bool_or("has_sep_attn_gate", false);
    c.tied_embeddings     = j.bool_or("tied_embeddings", false);
    c.chat_template       = j.str_or("chat_template", "");
    tok_byte_level        = j.bool_or("tok_byte_level", true);
    if (tok_is_tekken)     *tok_is_tekken     = j.bool_or("tok_is_tekken", false);
    if (tok_tekken_n_spec) *tok_tekken_n_spec = (int32_t) j.int_or("tok_tekken_n_spec", 1000);
    return true;
}

static void load_hf_chat_template(const std::string & dir, ModelConfig & cfg) {
    if (!cfg.chat_template.empty()) return;
    std::string raw;
    if (read_text_file(dir + "/chat_template.jinja", raw) && !raw.empty()) {
        cfg.chat_template = std::move(raw);
        return;
    }
    if (read_text_file(dir + "/tokenizer_config.json", raw) && !raw.empty()) {
        Json tc;
        JsonParser jp(raw);
        if (jp.parse(tc) && tc.is_obj()) {
            if (const Json * ct = tc.get("chat_template")) {
                if (ct->is_str() && !ct->sval.empty()) {
                    cfg.chat_template = ct->sval;
                } else if (ct->is_arr()) {
                    for (const auto & item : ct->arr) {
                        if (!item.is_obj()) continue;
                        const std::string nm = item.str_or("name");
                        const std::string tp = item.str_or("template");
                        if (!tp.empty() && (cfg.chat_template.empty() || nm == "default")) {
                            cfg.chat_template = tp;
                            if (nm == "default") break;
                        }
                    }
                }
            }
            if (tc.get("add_bos_token") && tc.get("add_bos_token")->is_bool()) {
                cfg.add_bos = tc.get("add_bos_token")->bval;
            }
        }
    }
}

static bool load_hf_tokenizer_json(const std::string & dir, ModelConfig & cfg, SimpleTokenizer & tok) {
    std::string raw;
    if (!read_text_file(dir + "/tokenizer.json", raw)) return false;
    Json root;
    JsonParser jp(raw);
    if (!jp.parse(root) || !root.is_obj()) return false;

    std::vector<std::string> vocab;
    std::vector<uint8_t>     special;
    std::vector<std::string> merges;

    if (const Json * mod = root.get("model"); mod && mod->is_obj()) {
        if (const Json * vm = mod->get("vocab"); vm && vm->is_obj()) {
            int64_t max_id = -1;
            for (size_t i = 0; i < vm->vals.size(); ++i) {
                if (vm->vals[i].is_num()) max_id = std::max(max_id, vm->vals[i].ival);
            }
            if (max_id >= 0 && max_id < 2000000) {
                vocab.resize((size_t) max_id + 1);
                special.resize((size_t) max_id + 1, 0);
                for (size_t i = 0; i < vm->keys.size(); ++i) {
                    int64_t id = vm->vals[i].ival;
                    if (id >= 0 && (size_t) id < vocab.size()) vocab[(size_t) id] = vm->keys[i];
                }
            }
        }
        if (const Json * mg = mod->get("merges"); mg && mg->is_arr()) {
            merges.reserve(mg->arr.size());
            for (const auto & el : mg->arr) {
                if (el.is_str()) {
                    merges.push_back(el.sval);
                } else if (el.is_arr() && el.arr.size() == 2 && el.arr[0].is_str() && el.arr[1].is_str()) {
                    merges.push_back(el.arr[0].sval + " " + el.arr[1].sval);
                }
            }
        }
    }
    if (const Json * at = root.get("added_tokens"); at && at->is_arr()) {
        for (const auto & el : at->arr) {
            if (!el.is_obj()) continue;
            int64_t id = el.int_or("id", -1);
            std::string content = el.str_or("content", "");
            bool is_sp = el.bool_or("special", false);
            if (id >= 0 && id < 2000000) {
                if ((size_t) id >= vocab.size()) {
                    vocab.resize((size_t) id + 1);
                    special.resize((size_t) id + 1, 0);
                }
                vocab[(size_t) id] = content;
                const bool is_placeholder =
                    content.find("place_holder") != std::string::npos ||
                    content.find("place\xe2\x96\x81" "holder") != std::string::npos ||
                    content.find("reserved") != std::string::npos ||
                    content.find("unused") != std::string::npos ||
                    content.find("extra_id") != std::string::npos;
                const bool is_added_ctrl =
                    !is_placeholder && content.size() >= 3 &&
                    ((content.front() == '<' && content.back() == '>') ||
                     (content.front() == '[' && content.back() == ']') ||
                     (content.size() >= 6 &&
                      content.compare(0, 3, "\xef\xbd\x9c") == 0 &&
                      content.compare(content.size() - 3, 3, "\xef\xbd\x9c") == 0) ||
                     content == "<dsml:" || content == "</dsml:");
                if ((is_sp && !is_placeholder) || is_added_ctrl) special[(size_t) id] = 1;
            }
        }
    }
    if (vocab.empty()) return false;
    if (cfg.n_vocab == 0) cfg.n_vocab = (uint32_t) vocab.size();
    bool is_byte_level = true;
    if (const Json * norm = root.get("normalizer"); norm && norm->is_obj()) {
        if (norm->str_or("type") == "Replace" && norm->str_or("content") == "\xE2\x96\x81") {
            is_byte_level = false;
        }
    }
    if (is_byte_level) {
        bool has_spm = false, has_gpt2_sp = false;
        for (const auto & tk : vocab) {
            if (tk == "\xE2\x96\x81") has_spm = true;
            else if (tk == "\xC4\xA0") has_gpt2_sp = true;
        }
        if (has_spm && !has_gpt2_sp) is_byte_level = false;
    }
    tok.init_from_vocab(std::move(vocab), std::move(merges), cfg.bos_token_id, cfg.eos_token_id, is_byte_level, std::move(special));
    return true;
}

bool parse_hf_config_json_str(const std::string & raw, ModelConfig & cfg) {
    Json root;
    JsonParser jp(raw);
    if (!jp.parse(root) || !root.is_obj()) return false;

    // Unwrap nested text_config for multimodal checkpoints (Gemma3-VL, HY4-VL, HY4-flash).
    const Json & j = (root.get("text_config") && root.get("text_config")->is_obj())
                         ? *root.get("text_config")
                         : root;

    cfg.architecture   = j.str_or("model_type", root.str_or("model_type", "llama"));
    cfg.name           = root.str_or("_name_or_path", j.str_or("_name_or_path", cfg.architecture));
    cfg.n_layer        = (uint32_t) j.int_or("num_hidden_layers", 0);
    cfg.n_layer_nextn  = (uint32_t) j.int_or("num_nextn_predict_layers", 0);
    cfg.n_layer_all    = cfg.n_layer + cfg.n_layer_nextn;
    cfg.n_vocab        = (uint32_t) j.int_or("vocab_size", root.int_or("vocab_size", 0));
    cfg.n_embd         = (uint32_t) j.int_or("hidden_size", 0);
    cfg.n_ff           = (uint32_t) j.int_or("intermediate_size", 0);
    cfg.n_ctx_train    = (uint32_t) j.int_or("max_position_embeddings", 4096);
    cfg.n_head         = (uint32_t) j.int_or("num_attention_heads", 0);
    cfg.n_head_kv      = (uint32_t) j.int_or("num_key_value_heads", cfg.n_head);
    cfg.head_dim_k     = (uint32_t) j.int_or("head_dim", cfg.n_head > 0 ? cfg.n_embd / cfg.n_head : 0);
    cfg.head_dim_v     = cfg.head_dim_k;
    cfg.rope_dim       = cfg.head_dim_k;
    cfg.rope_freq_base = (float) j.num_or("rope_theta", 10000.0);
    cfg.rope_local_freq_base = (float) j.num_or("rope_local_base_freq", 0.0);

    // Parse rope_scaling or transformers v5 rope_parameters (including dual sliding/full maps on HY4-flash!)
    auto parse_rope_obj = [&](const Json & r) {
        if (r.get("rope_theta") && r.get("rope_theta")->is_num()) {
            cfg.rope_freq_base = (float) r.num_or("rope_theta", cfg.rope_freq_base);
        }
        const std::string rt = r.str_or("rope_type", r.str_or("type", ""));
        if (rt == "linear")            cfg.rope_scaling_type = RopeScalingType::LINEAR;
        else if (rt == "llama3")       cfg.rope_scaling_type = RopeScalingType::LLAMA3;
        else if (rt == "yarn")         cfg.rope_scaling_type = RopeScalingType::YARN;
        else if (rt == "proportional") cfg.rope_scaling_type = RopeScalingType::PROPORTIONAL;
        cfg.rope_factor           = (float) r.num_or("factor", cfg.rope_factor);
        cfg.rope_orig_ctx         = (uint32_t) r.int_or("original_max_position_embeddings", cfg.rope_orig_ctx);
        cfg.rope_low_freq_factor  = (float) r.num_or("low_freq_factor", cfg.rope_low_freq_factor);
        cfg.rope_high_freq_factor = (float) r.num_or("high_freq_factor", cfg.rope_high_freq_factor);
        cfg.rope_beta_fast        = (float) r.num_or("beta_fast", cfg.rope_beta_fast);
        cfg.rope_beta_slow        = (float) r.num_or("beta_slow", cfg.rope_beta_slow);
        cfg.rope_mscale           = (float) r.num_or("mscale", cfg.rope_mscale);
        cfg.rope_mscale_all_dim   = (float) r.num_or("mscale_all_dim", cfg.rope_mscale_all_dim);
        if (r.get("partial_rotary_factor") && r.get("partial_rotary_factor")->is_num()) {
            cfg.rope_partial_factor = (float) r.num_or("partial_rotary_factor", cfg.rope_partial_factor);
        }
        if (r.get("mrope_interleaved") && r.get("mrope_interleaved")->is_bool()) {
            cfg.rope_interleaved = r.get("mrope_interleaved")->bval;
        }
    };
    if (const Json * rs = j.get("rope_scaling"); rs && rs->is_obj()) parse_rope_obj(*rs);
    if (const Json * rp = j.get("rope_parameters"); rp && rp->is_obj()) {
        if (const Json * full_rp = rp->get("deepseek_sparse_attention"); full_rp && full_rp->is_obj()) {
            parse_rope_obj(*full_rp);
        } else if (const Json * full_rp2 = rp->get("full_attention"); full_rp2 && full_rp2->is_obj()) {
            parse_rope_obj(*full_rp2);
        } else {
            parse_rope_obj(*rp);
        }
        if (const Json * swa_rp = rp->get("sliding_attention"); swa_rp && swa_rp->is_obj()) {
            cfg.rope_local_freq_base = (float) swa_rp->num_or("rope_theta", cfg.rope_local_freq_base);
        }
    }
    if (const Json * prf = j.get("partial_rotary_factor"); prf && prf->is_num() && prf->nval > 0.0 && prf->nval < 1.0) {
        cfg.rope_dim = (uint32_t) std::round((double) cfg.head_dim_k * prf->nval);
    }

    cfg.rms_eps = (float) j.num_or("rms_norm_eps", 1e-6);

    // Gemma 2 / Gemma 3 / Gemma 4 specifics
    const bool is_gemma  = (cfg.architecture == "gemma" || cfg.architecture == "gemma2" ||
                            cfg.architecture == "gemma3" || cfg.architecture == "gemma3_text");
    const bool is_gemma4 = (cfg.architecture == "gemma4" || cfg.architecture == "gemma4_text");
    const std::string hact = j.str_or("hidden_activation", j.str_or("hidden_act", "silu"));
    cfg.use_geglu             = (hact == "gelu_pytorch_tanh" || hact == "gelu" || hact == "gelu_new" || is_gemma || is_gemma4);
    cfg.rms_weight_plus1      = is_gemma; // Gemma 4 uses plain RMSNorm weight (NOT 1 + w)!
    cfg.embed_scale           = (is_gemma || is_gemma4) ? std::sqrt((float) std::max<uint32_t>(1, cfg.n_embd)) : 1.0f;
    cfg.query_pre_attn_scalar = (float) j.num_or("query_pre_attn_scalar", is_gemma4 ? 1.0 : 0.0);
    cfg.attn_logit_softcap    = (float) j.num_or("attn_logit_softcapping", 0.0);
    cfg.final_logit_softcap   = (float) j.num_or("final_logit_softcapping", 0.0);
    cfg.swiglu_limit          = (float) j.num_or("swiglu_limit", 0.0);
    cfg.sliding_window        = (uint32_t) j.int_or("sliding_window", 0);
    cfg.sliding_window_pattern = (uint32_t) j.int_or("sliding_window_pattern", 0);
    cfg.global_head_dim       = (uint32_t) j.int_or("global_head_dim", 0);
    cfg.global_n_head_kv      = (uint32_t) j.int_or("num_global_key_value_heads", 0);
    cfg.attention_k_eq_v      = j.bool_or("attention_k_eq_v", false);
    cfg.use_v_norm            = is_gemma4;

    // DeepSeek-V2/V3/R1 & Tencent HY4 MLA + Gated MLA + iHC
    cfg.kv_lora_rank     = (uint32_t) j.int_or("kv_lora_rank", 0);
    cfg.q_lora_rank      = (uint32_t) j.int_or("q_lora_rank", 0);
    cfg.qk_nope_head_dim = (uint32_t) j.int_or("qk_nope_head_dim", 0);
    cfg.qk_rope_head_dim = (uint32_t) j.int_or("qk_rope_head_dim", 0);
    cfg.v_head_dim       = (uint32_t) j.int_or("v_head_dim", 0);
    cfg.use_mla          = j.bool_or("use_mla", cfg.kv_lora_rank > 0);
    cfg.gated_mla        = j.bool_or("gated_mla", false);
    cfg.learnable_sink   = j.bool_or("learnable_sink", false);
    if (cfg.use_mla && cfg.qk_nope_head_dim > 0 && cfg.qk_rope_head_dim > 0) {
        cfg.head_dim_k = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        cfg.head_dim_v = (cfg.v_head_dim > 0) ? cfg.v_head_dim : cfg.qk_nope_head_dim;
        cfg.rope_dim   = cfg.qk_rope_head_dim;
        // DeepSeek-V2/V3/R1, Kimi-K2, & GLM-4.7 MLA rotate q_pe/k_pe with interleaved pairs unless disabled
        if (cfg.architecture == "deepseek_v2" || cfg.architecture == "deepseek_v3" ||
            cfg.architecture == "deepseek2" || cfg.architecture == "kimi_k2" ||
            cfg.architecture == "glm4_moe_lite" || cfg.architecture == "glm4_moe") {
            cfg.rope_interleaved = j.bool_or("rope_interleave", true);
        }
    }

    // Tencent HY4 Independent Hyper-Connections (iHC)
    cfg.enable_ihc   = j.bool_or("enable_ihc", false);
    if (cfg.enable_ihc) {
        cfg.hc_count     = (uint32_t) j.int_or("hc_mult", 4);
        cfg.hc_magnitude = (float) j.num_or("hc_magnitude", 2.0);
        cfg.hc_eps       = (float) j.num_or("hc_eps", 1e-6);
    }

    // MoE parameters (standard, DeepSeek-V3, MiniCPM5, Tencent HY4 / HY4-flash, Gemma 4)
    cfg.n_expert        = (uint32_t) j.int_or("num_experts", j.int_or("num_local_experts", j.int_or("n_routed_experts", 0)));
    cfg.n_expert_used   = (uint32_t) j.int_or("num_experts_per_tok", j.int_or("top_k_experts", 0));
    cfg.n_ff_exp        = (uint32_t) j.int_or("moe_intermediate_size", 0);
    if (is_gemma4 && j.bool_or("enable_moe_block", cfg.n_expert > 0)) {
        cfg.has_dual_ffn  = true;
        cfg.gemma4_router = true;
        cfg.use_geglu_moe = cfg.use_geglu;
    }
    const uint32_t n_sh = (uint32_t) j.int_or("n_shared_experts", 0);
    cfg.n_ff_shexp      = (uint32_t) j.int_or("shared_expert_intermediate_size", n_sh > 0 ? n_sh * cfg.n_ff_exp : 0);
    cfg.moe_n_group     = (uint32_t) j.int_or("n_group", 1);
    cfg.moe_topk_group  = (uint32_t) j.int_or("topk_group", 1);
    cfg.first_k_dense_replace     = (uint32_t) j.int_or("first_k_dense_replace", 0);
    cfg.routed_expert_hidden_size = (uint32_t) j.int_or("routed_expert_hidden_size", 0);
    cfg.moe_routed_scale          = (float) j.num_or("routed_scaling_factor", 1.0);
    cfg.moe_norm_topk_prob        = j.bool_or("norm_topk_prob", true);
    const bool is_hy4 = (cfg.architecture == "hy_v4" || cfg.architecture == "hy_v4_vl" ||
                         cfg.architecture == "hy_v4_flash" || cfg.architecture == "hy_v3");
    const bool is_glm_moe = (cfg.architecture == "glm4_moe_lite" || cfg.architecture == "glm4_moe");
    cfg.moe_use_sigmoid = (j.str_or("scoring_func", "") == "sigmoid") ||
                          (j.str_or("topk_method", "") == "noaux_tc") ||
                          j.bool_or("moe_router_use_sigmoid", false) || is_hy4 || is_glm_moe;

    cfg.tied_embeddings = j.bool_or("tie_word_embeddings", root.bool_or("tie_word_embeddings", false));
    cfg.bos_token_id    = (int32_t) j.int_or("bos_token_id", root.int_or("bos_token_id", -1));
    cfg.pad_token_id    = (int32_t) j.int_or("pad_token_id", root.int_or("pad_token_id", -1));
    cfg.extra_eos_token_ids.clear();
    if (const Json * eos = j.get("eos_token_id") ? j.get("eos_token_id") : root.get("eos_token_id")) {
        if (eos->is_num()) {
            cfg.eos_token_id = (int32_t) eos->ival;
        } else if (eos->is_arr() && !eos->arr.empty()) {
            for (const auto & el : eos->arr) {
                if (!el.is_num()) continue;
                const int32_t eid = (int32_t) el.ival;
                if (cfg.eos_token_id < 0) cfg.eos_token_id = eid;
                else if (eid != cfg.eos_token_id) cfg.extra_eos_token_ids.push_back(eid);
            }
        }
    }

    // Per-layer sliding window flags (swa_pattern on HY4-flash, layer_types on Gemma3/Mistral, or sliding_window_pattern)
    cfg.is_sliding_window.assign(cfg.n_layer_all, 0);
    if (const Json * sp = j.get("swa_pattern"); sp && sp->is_arr()) {
        for (size_t i = 0; i < std::min(sp->arr.size(), cfg.is_sliding_window.size()); ++i) {
            cfg.is_sliding_window[i] = (sp->arr[i].is_num() && sp->arr[i].ival != 0) ? 1 : 0;
        }
    } else if (const Json * lt = j.get("layer_types"); lt && lt->is_arr()) {
        for (size_t i = 0; i < std::min(lt->arr.size(), cfg.is_sliding_window.size()); ++i) {
            cfg.is_sliding_window[i] = (lt->arr[i].is_str() && lt->arr[i].sval == "sliding_attention") ? 1 : 0;
        }
    } else if (cfg.sliding_window > 0) {
        if (cfg.sliding_window_pattern > 0) {
            for (uint32_t i = 0; i < cfg.n_layer_all; ++i) {
                cfg.is_sliding_window[i] = (((i + 1) % cfg.sliding_window_pattern) != 0) ? 1 : 0;
            }
        } else if (cfg.architecture == "gemma2") {
            for (uint32_t i = 0; i < cfg.n_layer_all; ++i) {
                cfg.is_sliding_window[i] = ((i % 2) == 0) ? 1 : 0;
            }
        } else {
            cfg.is_sliding_window.assign(cfg.n_layer_all, 1);
        }
    }

    if (const Json * archs = root.get("architectures"); archs && archs->is_arr()) {
        for (const auto & a : archs->arr) {
            if (a.is_str() && (a.sval == "DFlash2DraftModel" || a.sval == "DFlashDraftModel")) {
                cfg.dflash2.enabled = true;
            }
        }
    }
    if (const Json * df = j.get("dflash_config"); df && df->is_obj()) {
        cfg.dflash2.enabled          = true;
        cfg.dflash2.is_causal        = j.bool_or("is_causal", df->bool_or("causal", false));
        cfg.dflash2.capture_d_norm   = (j.get("specforge_artifact") != nullptr || cfg.dflash2.is_causal);
        cfg.dflash2.block_size       = (int32_t) df->int_or("block_size", 8);
        cfg.dflash2.mask_token_id    = (int32_t) df->int_or("mask_token_id", -1);
        cfg.dflash2.conv_kernel_size = (int32_t) df->int_or("conv_kernel_size", 2);
        cfg.dflash2.conv_group_size  = (int32_t) df->int_or("conv_group_size", 16);
        cfg.dflash2.selector_rank    = (int32_t) df->int_or("selector_rank", 256);
        cfg.dflash2.selector_top_k   = (int32_t) df->int_or("selector_top_k", 16);
        cfg.dflash2.sliding_window   = (int32_t) j.int_or("sliding_window", 2048);
        cfg.dflash2.tap_mode         = df->str_or("tap_mode", "");
        cfg.dflash2.target_layer_ids.clear();
        if (const Json * tl = df->get("target_layer_ids"); tl && tl->is_arr()) {
            for (const auto & el : tl->arr) {
                if (el.is_num()) cfg.dflash2.target_layer_ids.push_back((int32_t) el.ival);
            }
        }
        cfg.dflash2.no_rope_layers.clear();
        if (const Json * nr = j.get("no_rope_layers"); nr && nr->is_arr()) {
            for (const auto & el : nr->arr) {
                if (el.is_num()) cfg.dflash2.no_rope_layers.push_back((int32_t) el.ival);
            }
        }
    }
    if (cfg.architecture == "bailing_hybrid" || cfg.architecture == "bailing_moe_v3_vl" ||
        cfg.architecture == "ling33") {
        cfg.architecture       = "ling33";
        cfg.is_ling33          = true;
        cfg.n_layer            = (uint32_t) j.int_or("num_hidden_layers", 72);
        cfg.n_layer_all        = cfg.n_layer;
        cfg.n_embd             = (uint32_t) j.int_or("hidden_size", 4096);
        cfg.n_vocab            = (uint32_t) j.int_or("vocab_size", 157184);
        cfg.n_head             = (uint32_t) j.int_or("num_attention_heads", 64);
        cfg.n_head_kv          = (uint32_t) j.int_or("num_key_value_heads", 64);
        cfg.head_dim_k         = (uint32_t) j.int_or("head_dim", 128);
        cfg.head_dim_v         = cfg.head_dim_k;
        cfg.rope_dim           = (uint32_t) j.int_or("qk_rope_head_dim", 64);
        cfg.rope_freq_base     = (float)    j.num_or("rope_theta", 20000000.0);
        cfg.rope_interleaved   = true;
        cfg.rms_eps            = (float)    j.num_or("rms_norm_eps", 1e-6);
        cfg.n_ctx_train        = (uint32_t) j.int_or("max_position_embeddings", 1048576);
        cfg.n_expert           = (uint32_t) j.int_or("num_experts", 512);
        cfg.n_expert_used      = (uint32_t) j.int_or("num_experts_per_tok", 8);
        cfg.moe_n_group        = (uint32_t) j.int_or("n_group", 8);
        cfg.moe_topk_group     = (uint32_t) j.int_or("topk_group", 4);
        cfg.moe_routed_scale   = (float)    j.num_or("routed_scaling_factor", 2.5);
        cfg.moe_use_sigmoid    = true;
        cfg.moe_norm_topk_prob = true;
        cfg.first_k_dense_replace = (uint32_t) j.int_or("first_k_dense_replace", 4);
        if (cfg.eos_token_id < 0) cfg.eos_token_id = 156895;
        bool has_pad_eos = (cfg.eos_token_id == 156892);
        for (int32_t e : cfg.extra_eos_token_ids) if (e == 156892) has_pad_eos = true;
        if (!has_pad_eos) cfg.extra_eos_token_ids.push_back(156892);
    }
    if (cfg.architecture == "deepseek_v41" || cfg.architecture == "deepseek_v41_text") {
        cfg.architecture             = "deepseek41";
        cfg.is_deepseek41            = true;
        cfg.rope_dim                 = (uint32_t) j.int_or("qk_rope_head_dim", 64);
        cfg.rope_interleaved         = true;
        cfg.learnable_sink           = true;
        cfg.moe_use_sqrtsoftplus     = true;
        cfg.moe_use_sigmoid          = false;
        cfg.o_groups                 = (uint32_t) j.int_or("o_groups", 8);
        cfg.o_lora_rank              = (uint32_t) j.int_or("o_lora_rank", 1024);
        cfg.compress_rope_freq_base  = (float) j.num_or("compress_rope_theta", 160000.0);
        cfg.compress_ratios.clear();
        if (const Json * cr = j.get("compress_ratios"); cr && cr->is_arr()) {
            for (const auto & el : cr->arr) if (el.is_num()) cfg.compress_ratios.push_back((uint32_t) el.ival);
        }
        cfg.kv_source_layers.clear();
        if (const Json * kv = j.get("kv_source_layer_ids"); kv && kv->is_arr()) {
            for (const auto & el : kv->arr) if (el.is_num()) cfg.kv_source_layers.push_back((uint32_t) el.ival);
        }
        cfg.index_source_layers.clear();
        if (const Json * ix = j.get("index_source_layer_ids"); ix && ix->is_arr()) {
            for (const auto & el : ix->arr) if (el.is_num()) cfg.index_source_layers.push_back((uint32_t) el.ival);
        }
        cfg.index_n_heads            = (uint32_t) j.int_or("index_n_heads", 32);
        cfg.index_head_dim           = (uint32_t) j.int_or("index_head_dim", 128);
        cfg.index_topk               = (uint32_t) j.int_or("index_topk", 512);
        cfg.candidate_source_layer   = (int32_t) j.int_or("candidate_source_layer_id", -1);
        cfg.candidate_topk_blocks    = (uint32_t) j.int_or("candidate_topk_blocks", 2048);
        cfg.candidate_block_size     = (uint32_t) j.int_or("candidate_block_size", 8);
        cfg.hc_count                 = (uint32_t) j.int_or("hc_mult", 4);
        cfg.hc_sinkhorn_iters        = (uint32_t) j.int_or("hc_sinkhorn_iters", 20);
        cfg.hc_eps                   = (float) j.num_or("hc_eps", 1e-6);
        cfg.ple_layers.clear();
        if (const Json * el = j.get("engram_layer_ids"); el && el->is_arr()) {
            for (const auto & x : el->arr) if (x.is_num()) cfg.ple_layers.push_back((int32_t) x.ival);
        }
        if (!cfg.ple_layers.empty()) cfg.ple_layer = cfg.ple_layers[0];
        cfg.ple_ngram_size           = (uint32_t) j.int_or("engram_max_ngram_size", 4);
        cfg.ple_heads_per_ngram      = (uint32_t) j.int_or("engram_n_heads", 8);
        cfg.ple_n_heads              = (cfg.ple_ngram_size >= 2) ? (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram : 0;
        cfg.ple_head_dim             = (uint32_t) j.int_or("engram_head_dim", 256);
        cfg.engram_pad_token_id      = (int32_t) j.int_or("engram_pad_token_id", 2);
        cfg.dspark_block_size        = (uint32_t) j.int_or("dspark_block_size", 5);
        cfg.dspark_noise_token_id    = (int32_t) j.int_or("dspark_noise_token_id", 128799);
        cfg.dspark_has_conf_head     = true;
        cfg.dspark_target_layers.clear();
        if (const Json * tl = j.get("dspark_target_layer_ids"); tl && tl->is_arr()) {
            for (const auto & x : tl->arr) if (x.is_num()) cfg.dspark_target_layers.push_back((int32_t) x.ival);
        }
    }
    cfg.is_recurrent.assign(cfg.n_layer_all, 0);
    return true;
}

static bool load_hf_config_json(const std::string & dir, ModelConfig & cfg) {
    std::string raw;
    if (!read_text_file(dir + "/config.json", raw)) return false;
    return parse_hf_config_json_str(raw, cfg);
}

static TensorType safetensors_dtype_to_type(const std::string & dt) {
    if (dt == "F32")  return TensorType::F32;
    if (dt == "F16")  return TensorType::F16;
    if (dt == "BF16") return TensorType::BF16;
    return TensorType::UNKNOWN;
}

bool GgufFile::open(const std::string & path, bool use_mmap, const std::string & extra_ple_path) {
    close();
    path_ = path;

    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::path(path), ec)) {
        std::fprintf(stderr, "rocmfpx: path not found: %s\n", path.c_str());
        return false;
    }
    if (std::filesystem::is_directory(std::filesystem::path(path), ec) || has_suffix(path, ".safetensors")) {
        if (!open_safetensors(path, use_mmap)) return false;
        if (!extra_ple_path.empty()) {
            if (!attach_extra_gguf_shard(extra_ple_path, use_mmap)) return false;
        }
        return true;
    }
    // Sniff magic bytes: "GGUF" -> GGUF, otherwise try safetensors.
    int probe = fpx::open_read(path.c_str());
    if (probe < 0) {
        std::fprintf(stderr, "rocmfpx: failed to open %s\n", path.c_str());
        return false;
    }
    char hdr[16] = {};
    ssize_t nr = fpx::read_some(probe, hdr, sizeof(hdr));
    fpx::close_file(probe);
    if (nr >= 4 && std::memcmp(hdr, "GGUF", 4) == 0) {
        return open_gguf(path, use_mmap, extra_ple_path);
    }
    if (nr >= 9) {
        uint64_t hlen = 0;
        std::memcpy(&hlen, hdr, 8);
        if (hlen > 2 && hlen < 256ull * 1024 * 1024 && hdr[8] == '{') {
            if (!open_safetensors(path, use_mmap)) return false;
            if (!extra_ple_path.empty()) {
                if (!attach_extra_gguf_shard(extra_ple_path, use_mmap)) return false;
            }
            return true;
        }
    }
    return open_gguf(path, use_mmap, extra_ple_path);
}

bool GgufFile::attach_extra_gguf_shard(const std::string & path, bool use_mmap) {
    const int sfd = fpx::open_read(path.c_str());
    if (sfd < 0) {
        std::fprintf(stderr, "rocmfpx: failed to open external PLE/extra GGUF shard %s\n", path.c_str());
        return false;
    }
    const int64_t ssz = fpx::file_size(sfd);
    if (ssz < 24) {
        fpx::close_file(sfd);
        return false;
    }
    const size_t s_fsize = (size_t) ssz;
    const size_t s_mlen  = use_mmap ? s_fsize : std::min<size_t>(s_fsize, 128ull * 1024 * 1024);
    void * s_base = fpx::map_read(sfd, s_mlen);
    if (!s_base) {
        fpx::close_file(sfd);
        return false;
    }
    const int shard_idx = (int) shards_.size();
    shards_.push_back({ path, sfd, s_base, s_mlen, s_fsize });
    Reader sr{ (const uint8_t *) s_base, s_mlen, 0 };
    char smagic[4];
    uint32_t sver = 0;
    uint64_t s_nt = 0, s_nkv = 0;
    if (!sr.read(smagic) || std::memcmp(smagic, "GGUF", 4) != 0 ||
        !sr.read(sver) || !sr.read(s_nt) || !sr.read(s_nkv)) {
        std::fprintf(stderr, "rocmfpx: invalid GGUF header in external shard %s\n", path.c_str());
        return false;
    }
    uint64_t s_align = 32;
    for (uint64_t k = 0; k < s_nkv; ++k) {
        std::string skey;
        uint32_t svt = 0;
        if (!sr.read_string(skey) || !sr.read(svt)) return false;
        if (skey == "general.alignment" && (svt == GGUF_UINT32 || svt == GGUF_UINT64)) {
            uint64_t av = 0;
            if (!read_scalar_u64(sr, svt, av)) return false;
            if (av > 0) s_align = av;
        } else {
            if (!skip_val(sr, svt)) return false;
        }
    }
    const size_t base_idx = tensors_.size();
    tensors_.resize(base_idx + (size_t) s_nt);
    for (uint64_t i = 0; i < s_nt; ++i) {
        auto & ti = tensors_[base_idx + (size_t) i];
        if (!sr.read_string(ti.name) || !sr.read(ti.n_dims)) return false;
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            uint64_t v = 1;
            if (!sr.read(v)) return false;
            ti.ne[d] = (int64_t) v;
        }
        uint32_t t_raw = 0;
        if (!sr.read(t_raw) || !sr.read(ti.rel_offset)) return false;
        ti.type      = (TensorType) t_raw;
        ti.shard_idx = shard_idx;
        const size_t n_rows = (size_t) (ti.ne[1] * ti.ne[2] * ti.ne[3]);
        ti.nbytes    = row_nbytes(ti.type, ti.ne[0]) * n_rows;
        tensor_index_[ti.name] = base_idx + (size_t) i;
    }
    const uint64_t s_doff = (sr.pos + s_align - 1) & ~(s_align - 1);
    for (uint64_t i = 0; i < s_nt; ++i) {
        tensors_[base_idx + (size_t) i].abs_offset = s_doff + tensors_[base_idx + (size_t) i].rel_offset;
    }
    if (!use_mmap) {
        fpx::unmap(shards_[shard_idx].mmap_base, shards_[shard_idx].map_len);
        shards_[shard_idx].mmap_base = nullptr;
        shards_[shard_idx].map_len   = 0;
    }
    return true;
}

bool GgufFile::open_safetensors(const std::string & path, bool use_mmap) {
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::path(path), ec)) return false;

    std::vector<std::string> shard_paths;
    std::string base_dir;
    if (std::filesystem::is_directory(std::filesystem::path(path), ec)) {
        base_dir = path;
        // Fast path for pre-sharded Ling-3.3-flash MXFP4-Tuned RFX directories (ling33_manifest.json + config.json):
        if (std::filesystem::exists(std::filesystem::path(base_dir + "/ling33_manifest.json"), ec) &&
            std::filesystem::exists(std::filesystem::path(base_dir + "/config.json"), ec)) {
            ModelConfig probe_cfg;
            if (load_hf_config_json(base_dir, probe_cfg) && probe_cfg.is_ling33) {
                cfg_ = std::move(probe_cfg);
                container_format_ = "ling33_rfx";
                (void) load_hf_tokenizer_json(base_dir, cfg_, tok_);
                load_hf_chat_template(base_dir, cfg_);
                cfg_.add_bos = false; // Ling-3.3 tokenizer_config.json specifies add_bos_token=false
                // Ensure both <|role_end|> (156895) and <|endoftext|> (156892) are registered stop IDs.
                if (cfg_.eos_token_id < 0) cfg_.eos_token_id = 156895;
                if (std::find(cfg_.extra_eos_token_ids.begin(), cfg_.extra_eos_token_ids.end(), 156892) == cfg_.extra_eos_token_ids.end() &&
                    cfg_.eos_token_id != 156892) {
                    cfg_.extra_eos_token_ids.push_back(156892);
                }
                if (std::find(cfg_.extra_eos_token_ids.begin(), cfg_.extra_eos_token_ids.end(), 156895) == cfg_.extra_eos_token_ids.end() &&
                    cfg_.eos_token_id != 156895) {
                    cfg_.extra_eos_token_ids.push_back(156895);
                }
                return true;
            }
        }
        // Fast path for pre-sharded DeepSeek-V4.1 MXFP4/FP8 Strix directories (strix_shard.json + config.json):
        // Avoids mmap'ing 140+ GiB / indexing 96K raw tensors in GgufFile; engine_ds41 streams directly!
        if (std::filesystem::exists(std::filesystem::path(base_dir + "/strix_shard.json"), ec) &&
            std::filesystem::exists(std::filesystem::path(base_dir + "/config.json"), ec)) {
            ModelConfig probe_cfg;
            if (load_hf_config_json(base_dir, probe_cfg) && probe_cfg.is_deepseek41) {
                cfg_ = std::move(probe_cfg);
                container_format_ = "ds41_strix_safetensors";
                (void) load_hf_tokenizer_json(base_dir, cfg_, tok_);
                load_hf_chat_template(base_dir, cfg_);
                // Populate deterministic DeepSeek-V4.1 Engram multipliers (layers [1, 14], compressed_vocab=99092).
                if (cfg_.ple_layers.size() == 2 && cfg_.ple_layers[0] == 1 && cfg_.ple_layers[1] == 14 &&
                    cfg_.ple_ngram_size == 4) {
                    cfg_.ple_multipliers = {
                        76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull,
                        67716810739261ull, 51510806800915ull, 30921347202721ull, 82619226485591ull
                    };
                }
                // Populate Engram head primes & offsets from engram_manifest.json if present.
                std::string em_raw;
                if (read_text_file(base_dir + "/engram_manifest.json", em_raw)) {
                    Json em;
                    JsonParser ejp(em_raw);
                    if (ejp.parse(em) && em.is_obj()) {
                        if (const Json * lobj = em.get("layers"); lobj && lobj->is_obj()) {
                            cfg_.ple_head_vocab_sizes.clear();
                            cfg_.ple_head_offsets.clear();
                            for (int32_t lid : cfg_.ple_layers) {
                                const Json * le = lobj->get(std::to_string(lid));
                                if (!le || !le->is_obj()) continue;
                                const Json * pr = le->get("primes");
                                if (!pr || !pr->is_arr()) continue;
                                uint64_t acc_off = 0;
                                for (const auto & pval : pr->arr) {
                                    const uint64_t pv = (uint64_t) pval.ival;
                                    cfg_.ple_head_vocab_sizes.push_back(pv);
                                    cfg_.ple_head_offsets.push_back(acc_off);
                                    acc_off += pv;
                                }
                            }
                        }
                    }
                }
                // Load precomputed compressed Engram token map (129280 x int32_t) from model dir or engine assets.
                const char * env_tm = std::getenv("ROCMFPX_DS41_ENGRAM_MAP");
                std::vector<std::string> map_cands;
                if (env_tm && env_tm[0]) map_cands.push_back(env_tm);
                map_cands.push_back(base_dir + "/ds41_engram_token_map.bin");
                map_cands.push_back("/home/caf/ROCmFPX-Engine/assets/ds41_engram_token_map.bin");
                for (const auto & mp : map_cands) {
                    int mfd = fpx::open_read(mp.c_str());
                    if (mfd >= 0) {
                        const int64_t msz = fpx::file_size(mfd);
                        if (msz >= (int64_t) cfg_.n_vocab * 4) {
                            cfg_.engram_token_map.resize(cfg_.n_vocab);
                            const ssize_t nr = fpx::pread_some(mfd, cfg_.engram_token_map.data(),
                                                               (size_t) cfg_.n_vocab * 4, 0);
                            if (nr != (ssize_t) (cfg_.n_vocab * 4)) cfg_.engram_token_map.clear();
                        }
                        fpx::close_file(mfd);
                        if (!cfg_.engram_token_map.empty()) break;
                    }
                }
                return true;
            }
        }
        std::string idx_raw;
        if (read_text_file(base_dir + "/model.safetensors.index.json", idx_raw)) {
            Json idx;
            JsonParser jp(idx_raw);
            if (jp.parse(idx) && idx.is_obj()) {
                if (const Json * wm = idx.get("weight_map"); wm && wm->is_obj()) {
                    std::unordered_set<std::string> seen;
                    for (const auto & v : wm->vals) {
                        if (v.is_str() && seen.insert(v.sval).second) {
                            shard_paths.push_back(base_dir + "/" + v.sval);
                        }
                    }
                    std::sort(shard_paths.begin(), shard_paths.end());
                }
            }
        }
        if (shard_paths.empty()) {
            std::error_code dec;
            for (const auto & ent : std::filesystem::directory_iterator(std::filesystem::path(base_dir), dec)) {
                if (!ent.is_regular_file()) continue;
                const std::string fn = ent.path().filename().string();
                if (has_suffix(fn, ".safetensors")) shard_paths.push_back(base_dir + "/" + fn);
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
    } else {
        base_dir = dirname_of(path);
        // Auto-discover sibling multi-shard .safetensors when given "...-00001-of-00003.safetensors" directly!
        const size_t suf_len = std::strlen(".safetensors");
        const size_t min_pat = 14 + suf_len; // "-00001-of-00003.safetensors"
        bool found_siblings = false;
        if (path.size() > min_pat) {
            const size_t p_of = path.rfind("-of-", path.size() - suf_len);
            if (p_of != std::string::npos && p_of >= 6 && path[p_of - 6] == '-') {
                const std::string total_s = path.substr(p_of + 4, path.size() - suf_len - (p_of + 4));
                const int n_tot = std::atoi(total_s.c_str());
                if (n_tot >= 2 && n_tot <= 999) {
                    const std::string pfx = path.substr(0, p_of - 5);
                    std::vector<std::string> cand;
                    for (int idx = 1; idx <= n_tot; ++idx) {
                        char num[32];
                        std::snprintf(num, sizeof(num), "%05d-of-%05d", idx, n_tot);
                        const std::string sp = pfx + num + ".safetensors";
                        if (std::filesystem::exists(std::filesystem::path(sp), ec)) cand.push_back(sp);
                    }
                    if ((int) cand.size() == n_tot) {
                        shard_paths = std::move(cand);
                        found_siblings = true;
                    }
                }
            }
        }
        if (!found_siblings) shard_paths.push_back(path);
    }

    if (shard_paths.empty()) {
        std::fprintf(stderr, "rocmfpx: no .safetensors files found at %s\n", path.c_str());
        return false;
    }

    bool is_rocmfpx_v1 = false;
    bool tok_byte_level = true;
    bool tok_is_tekken = false;
    int32_t tok_tekken_n_spec = 1000;
    Json tensor_meta_obj;
    bool has_tensor_meta = false;

    struct PendingExpertItem {
        int         exp_idx   = 0;
        int         shard_idx = 0;
        uint64_t    abs_off   = 0;
        size_t      nbytes    = 0;
        TensorType  type      = TensorType::UNKNOWN;
        int64_t     ne0       = 0;
        int64_t     ne1       = 0;
    };
    std::unordered_map<std::string, std::vector<PendingExpertItem>> pending_experts;

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        ShardFile sf;
        sf.path = shard_paths[si];
        sf.fd   = fpx::open_read(sf.path.c_str());
        if (sf.fd < 0) { close(); return false; }
        const int64_t sst_size = fpx::file_size(sf.fd);
        if (sst_size < 16) { fpx::close_file(sf.fd); close(); return false; }
        sf.file_size = (size_t) sst_size;

        uint64_t header_len = 0;
        if (fpx::pread_some(sf.fd, &header_len, 8, 0) != 8 || header_len < 2 || header_len > 256ull * 1024 * 1024 ||
            8 + header_len > sf.file_size) {
            std::fprintf(stderr, "rocmfpx: invalid safetensors header length in %s\n", sf.path.c_str());
            fpx::close_file(sf.fd);
            close();
            return false;
        }
        const uint64_t shard_data_off = 8 + header_len;

        sf.map_len = use_mmap ? sf.file_size : std::min<size_t>(sf.file_size, (size_t) shard_data_off);
        sf.mmap_base = fpx::map_read(sf.fd, sf.map_len);
        if (!sf.mmap_base) {
            fpx::close_file(sf.fd);
            close();
            return false;
        }
        shards_.push_back(sf);
        if (si == 0) {
            fd_          = sf.fd;
            mmap_base_   = sf.mmap_base;
            file_size_   = sf.file_size;
            data_offset_ = shard_data_off;
        }

        std::string hdr_json((const char *) sf.mmap_base + 8, (size_t) header_len);
        Json root;
        JsonParser jp(hdr_json);
        if (!jp.parse(root) || !root.is_obj()) {
            std::fprintf(stderr, "rocmfpx: failed to parse safetensors JSON header in %s\n", sf.path.c_str());
            close();
            return false;
        }

        if (const Json * meta = root.get("__metadata__"); meta && meta->is_obj()) {
            if (meta->str_or("format") == "rocmfpx_v1") {
                is_rocmfpx_v1 = true;
                container_format_ = "rocmfpx_safetensors";
                const std::string cfg_s = meta->str_or("rocmfpx.config_json");
                if (!cfg_s.empty() && !deserialize_model_config_json(cfg_s, cfg_, tok_byte_level, &tok_is_tekken, &tok_tekken_n_spec)) {
                    std::fprintf(stderr, "rocmfpx: failed to parse rocmfpx.config_json\n");
                    close();
                    return false;
                }
                const std::string tm_s = meta->str_or("rocmfpx.tensor_meta");
                if (!tm_s.empty()) {
                    JsonParser tp(tm_s);
                    if (tp.parse(tensor_meta_obj) && tensor_meta_obj.is_obj()) has_tensor_meta = true;
                }
            }
        }

        for (size_t k = 0; k < root.keys.size(); ++k) {
            const std::string & tname = root.keys[k];
            if (tname == "__metadata__") continue;
            const Json & entry = root.vals[k];
            if (!entry.is_obj()) continue;
            const Json * offs = entry.get("data_offsets");
            if (!offs || !offs->is_arr() || offs->arr.size() != 2) continue;
            const uint64_t rel_beg = (uint64_t) offs->arr[0].ival;
            const uint64_t rel_end = (uint64_t) offs->arr[1].ival;
            if (rel_end < rel_beg || shard_data_off + rel_end > sf.file_size) continue;

            GgufTensorInfo ti;
            ti.name       = tname;
            ti.rel_offset = rel_beg;
            ti.abs_offset = shard_data_off + rel_beg;
            ti.nbytes     = (size_t) (rel_end - rel_beg);
            ti.shard_idx  = (int) si;

            if (is_rocmfpx_v1 && has_tensor_meta) {
                if (const Json * tm = tensor_meta_obj.get(tname); tm && tm->is_arr() && tm->arr.size() >= 7) {
                    ti.type           = (TensorType) (uint32_t) tm->arr[0].ival;
                    ti.n_dims         = (uint32_t) tm->arr[1].ival;
                    ti.ne[0]          = tm->arr[2].ival;
                    ti.ne[1]          = tm->arr[3].ival;
                    ti.ne[2]          = tm->arr[4].ival;
                    ti.ne[3]          = tm->arr[5].ival;
                    ti.is_preswizzled = (tm->arr[6].ival != 0);
                } else {
                    ti.type = safetensors_dtype_to_type(entry.str_or("dtype"));
                    if (const Json * shp = entry.get("shape"); shp && shp->is_arr()) {
                        ti.n_dims = (uint32_t) std::min<size_t>(shp->arr.size(), 4);
                        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.ne[d] = shp->arr[ti.n_dims - 1 - d].ival;
                    }
                }
            } else {
                // Standard HF safetensors: collect per-expert MoE weights for virtual 3D stacking,
                // or map standard tensor name + reverse PyTorch shape to GGML ne[0..3].
                int pe_layer = -1, pe_exp = -1;
                std::string pe_kind;
                if (parse_hf_per_expert_name(tname, pe_layer, pe_exp, pe_kind)) {
                    const TensorType pt = safetensors_dtype_to_type(entry.str_or("dtype"));
                    const Json * shp = entry.get("shape");
                    if (pt != TensorType::UNKNOWN && shp && shp->is_arr() && shp->arr.size() == 2) {
                        const std::string key = "blk." + std::to_string(pe_layer) + "." + pe_kind;
                        PendingExpertItem pe;
                        pe.exp_idx   = pe_exp;
                        pe.shard_idx = (int) si;
                        pe.abs_off   = shard_data_off + rel_beg;
                        pe.nbytes    = (size_t) (rel_end - rel_beg);
                        pe.type      = pt;
                        pe.ne0       = shp->arr[1].ival; // K (row length)
                        pe.ne1       = shp->arr[0].ival; // M (num rows)
                        pending_experts[key].push_back(pe);
                        continue;
                    }
                }
                std::string mapped = map_hf_tensor_name(tname);
                if (mapped == "__skip__") continue;
                if (!mapped.empty()) ti.name = mapped;
                ti.type = safetensors_dtype_to_type(entry.str_or("dtype"));
                if (const Json * shp = entry.get("shape"); shp && shp->is_arr()) {
                    ti.n_dims = (uint32_t) std::min<size_t>(shp->arr.size(), 4);
                    for (uint32_t d = 0; d < ti.n_dims; ++d) ti.ne[d] = shp->arr[ti.n_dims - 1 - d].ival;
                }
                // Virtually split fused 3D [E, 2*d_ff, K] gate_up_proj into separate ffn_gate_exps + ffn_up_exps
                // with zero extra copy (enables clean per-expert quantization, UE4M3 scales, and direct BF16 load!).
                const std::string gu_suf = "ffn_gate_up_exps.weight";
                if (ti.name.size() > gu_suf.size() &&
                    ti.name.compare(ti.name.size() - gu_suf.size(), gu_suf.size(), gu_suf) == 0 &&
                    ti.n_dims == 3 && (ti.ne[1] % 2 == 0) && ti.ne[2] > 0 &&
                    (ti.type == TensorType::BF16 || ti.type == TensorType::F16 || ti.type == TensorType::F32)) {
                    const std::string pfx = ti.name.substr(0, ti.name.size() - gu_suf.size());
                    const int64_t half_m  = ti.ne[1] / 2;
                    const size_t  half_b  = (size_t) half_m * row_nbytes(ti.type, ti.ne[0]);
                    const size_t  exp_b   = half_b * 2;
                    GgufTensorInfo gti = ti, uti = ti;
                    gti.name      = pfx + "ffn_gate_exps.weight";
                    uti.name      = pfx + "ffn_up_exps.weight";
                    gti.ne[1]     = half_m;
                    uti.ne[1]     = half_m;
                    gti.nbytes    = (size_t) ti.ne[2] * half_b;
                    uti.nbytes    = (size_t) ti.ne[2] * half_b;
                    gti.shard_idx = -1;
                    uti.shard_idx = -1;
                    gti.virtual_slices.reserve((size_t) ti.ne[2]);
                    uti.virtual_slices.reserve((size_t) ti.ne[2]);
                    for (int64_t e = 0; e < ti.ne[2]; ++e) {
                        const uint64_t base_off = ti.abs_offset + (uint64_t) e * exp_b;
                        gti.virtual_slices.push_back({ (int) si, base_off,          half_b });
                        uti.virtual_slices.push_back({ (int) si, base_off + half_b, half_b });
                    }
                    tensor_index_[gti.name] = tensors_.size();
                    tensors_.push_back(std::move(gti));
                    tensor_index_[uti.name] = tensors_.size();
                    tensors_.push_back(std::move(uti));
                    continue;
                }
            }

            tensor_index_[ti.name] = tensors_.size();
            tensors_.push_back(std::move(ti));
        }
    }

    // Assemble virtually stacked 3D MoE expert tensors [K, M, n_experts] in deterministic name order!
    if (!pending_experts.empty()) {
        std::vector<std::string> pkeys;
        pkeys.reserve(pending_experts.size());
        for (const auto & kv : pending_experts) pkeys.push_back(kv.first);
        std::sort(pkeys.begin(), pkeys.end());
        for (const std::string & key : pkeys) {
            auto & vec = pending_experts[key];
            std::sort(vec.begin(), vec.end(),
                      [](const PendingExpertItem & a, const PendingExpertItem & b) { return a.exp_idx < b.exp_idx; });
            if (vec.empty()) continue;
            bool contig = true;
            const TensorType tt = vec[0].type;
            const int64_t ne0 = vec[0].ne0, ne1 = vec[0].ne1;
            const size_t  eb  = vec[0].nbytes;
            for (size_t e = 0; e < vec.size(); ++e) {
                if (vec[e].exp_idx != (int) e || vec[e].type != tt ||
                    vec[e].ne0 != ne0 || vec[e].ne1 != ne1 || vec[e].nbytes != eb) {
                    contig = false;
                    break;
                }
            }
            if (!contig) continue;
            GgufTensorInfo vti;
            vti.name           = key;
            vti.type           = tt;
            vti.n_dims         = 3;
            vti.ne[0]          = ne0;
            vti.ne[1]          = ne1;
            vti.ne[2]          = (int64_t) vec.size();
            vti.ne[3]          = 1;
            vti.nbytes         = vec.size() * eb;
            vti.shard_idx      = -1;
            vti.is_preswizzled = false;
            vti.virtual_slices.reserve(vec.size());
            for (const auto & item : vec) {
                vti.virtual_slices.push_back({ item.shard_idx, item.abs_off, item.nbytes });
            }
            tensor_index_[vti.name] = tensors_.size();
            tensors_.push_back(std::move(vti));
        }
    }

    if (!is_rocmfpx_v1) {
        container_format_ = "hf_safetensors";
        (void) load_hf_config_json(base_dir, cfg_);
        // Merge extra EOS token IDs from generation_config.json if present (e.g. Gemma 4 [1, 106, 50]).
        std::string graw;
        if (read_text_file(base_dir + "/generation_config.json", graw)) {
            Json gc;
            JsonParser gjp(graw);
            if (gjp.parse(gc) && gc.is_obj()) {
                if (const Json * eos = gc.get("eos_token_id"); eos && eos->is_arr()) {
                    for (const auto & el : eos->arr) {
                        if (!el.is_num()) continue;
                        const int32_t eid = (int32_t) el.ival;
                        if (cfg_.eos_token_id < 0) {
                            cfg_.eos_token_id = eid;
                        } else if (eid != cfg_.eos_token_id &&
                                   std::find(cfg_.extra_eos_token_ids.begin(), cfg_.extra_eos_token_ids.end(), eid) == cfg_.extra_eos_token_ids.end()) {
                            cfg_.extra_eos_token_ids.push_back(eid);
                        }
                    }
                }
            }
        }
        if (const auto * te = find_tensor("token_embd.weight")) cfg_.n_vocab = (uint32_t) te->ne[1];
        cfg_.tied_embeddings = (find_tensor("output.weight") == nullptr);
    }

    // Load embedded ROCmFPX Hadamard signs and vocab blobs if present inside the .safetensors file.
    for (const auto & ti : tensors_) {
        const std::string hs_pfx = "__rocmfpx__.hadamard_signs.";
        if (ti.name.rfind(hs_pfx, 0) == 0) {
            uint32_t w = (uint32_t) std::strtoul(ti.name.c_str() + hs_pfx.size(), nullptr, 10);
            if (w > 0 && ti.nbytes == (size_t) w) {
                std::vector<int8_t> signs(w);
                if (read_tensor_slice(ti, 0, signs.data(), w)) {
                    cfg_.hadamard_signs[w] = std::move(signs);
                }
            }
        }
    }

    std::vector<std::string> vocab_tokens, vocab_merges;
    std::vector<uint8_t>     vocab_special;
    if (const auto * vt = find_tensor("__rocmfpx__.vocab_tokens")) {
        std::vector<uint8_t> buf(vt->nbytes);
        if (read_tensor_slice(*vt, 0, buf.data(), buf.size())) {
            vocab_tokens = unpack_string_list_blob(buf.data(), buf.size());
        }
    }
    if (const auto * vm = find_tensor("__rocmfpx__.vocab_merges")) {
        std::vector<uint8_t> buf(vm->nbytes);
        if (read_tensor_slice(*vm, 0, buf.data(), buf.size())) {
            vocab_merges = unpack_string_list_blob(buf.data(), buf.size());
        }
    }
    if (const auto * vs = find_tensor("__rocmfpx__.vocab_special")) {
        vocab_special.resize(vs->nbytes);
        (void) read_tensor_slice(*vs, 0, vocab_special.data(), vocab_special.size());
    }

    if (const auto * etm = find_tensor("__rocmfpx__.engram_token_map")) {
        const size_t n = etm->nbytes / sizeof(int32_t);
        cfg_.engram_token_map.resize(n);
        if (n > 0) (void) read_tensor_slice(*etm, 0, cfg_.engram_token_map.data(), n * sizeof(int32_t));
    }

    if (!vocab_tokens.empty()) {
        tok_.init_from_vocab(std::move(vocab_tokens), std::move(vocab_merges),
                             cfg_.bos_token_id, cfg_.eos_token_id, tok_byte_level, std::move(vocab_special),
                             tok_is_tekken, tok_tekken_n_spec);
    } else {
        (void) load_hf_tokenizer_json(base_dir, cfg_, tok_);
    }
    load_hf_chat_template(base_dir, cfg_);

    if (!use_mmap) {
        for (auto & s : shards_) {
            if (s.mmap_base) { fpx::unmap(s.mmap_base, s.map_len); s.mmap_base = nullptr; s.map_len = 0; }
        }
        mmap_base_ = nullptr;
    }
    return true;
}

bool GgufFile::open_gguf(const std::string & path, bool use_mmap, const std::string & extra_ple_path) {
    container_format_ = "gguf";
    fd_ = fpx::open_read(path.c_str());
    if (fd_ < 0) {
        std::fprintf(stderr, "rocmfpx: failed to open %s\n", path.c_str());
        return false;
    }
    const int64_t st_size = fpx::file_size(fd_);
    if (st_size < 24) {
        fpx::close_file(fd_);
        fd_ = -1;
        return false;
    }
    file_size_ = (size_t) st_size;

    // Always mmap header (and whole file when use_mmap == true) for fast zero-copy parsing.
    size_t map_len = use_mmap ? file_size_ : std::min<size_t>(file_size_, 128ull * 1024 * 1024);
    mmap_base_ = fpx::map_read(fd_, map_len);
    if (!mmap_base_) {
        fpx::close_file(fd_);
        fd_ = -1;
        return false;
    }
    shards_.push_back({ path, fd_, mmap_base_, map_len, file_size_ });

    Reader r{ (const uint8_t *) mmap_base_, map_len, 0 };
    char magic[4];
    if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "rocmfpx: invalid GGUF magic in %s\n", path.c_str());
        close();
        return false;
    }
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(ver) || !r.read(n_tensors) || !r.read(n_kv)) {
        close();
        return false;
    }

    uint64_t alignment = 32;
    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, double>   kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::vector<uint32_t> had_widths;
    std::vector<int8_t>   had_signs;
    std::vector<std::string> had_weights;
    std::vector<uint8_t>  recr_flags;
    std::vector<uint64_t> ple_layers;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vocabs;
    std::vector<uint32_t> compress_ratios;
    std::vector<uint32_t> kv_source_layers;
    std::vector<uint32_t> index_source_layers;
    std::vector<int32_t>  engram_token_map;
    std::vector<int32_t>  dspark_target_layers;
    float                 swiglu_clamp_exp_val = 0.0f;
    std::vector<std::string> vocab_tokens;
    std::vector<uint8_t>     vocab_special_flags;
    std::vector<std::string> vocab_merges;
    std::string tok_model;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_string(key) || !r.read(vt)) {
            close();
            return false;
        }
        if (vt == GGUF_STRING) {
            std::string v;
            if (!r.read_string(v)) { close(); return false; }
            if (key == "general.architecture") cfg_.architecture = v;
            else if (key == "general.name") cfg_.name = v;
            else if (key == "tokenizer.ggml.model") tok_model = v;
            else if (key == "tokenizer.chat_template") cfg_.chat_template = v;
            else kv_str[key] = std::move(v);
        } else if (vt == GGUF_FLOAT32 || vt == GGUF_FLOAT64) {
            double v = 0.0;
            if (!read_scalar_f64(r, vt, v)) { close(); return false; }
            kv_f64[key] = v;
        } else if (scalar_size(vt) > 0) {
            uint64_t v = 0;
            if (!read_scalar_u64(r, vt, v)) { close(); return false; }
            if (key == "general.alignment") alignment = v;
            else kv_u64[key] = v;
        } else if (vt == GGUF_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt)) { close(); return false; }

            if (key == "tokenizer.ggml.tokens" && et == GGUF_STRING) {
                vocab_tokens.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(vocab_tokens[j])) { close(); return false; }
                }
            } else if (key == "tokenizer.ggml.token_type") {
                vocab_special_flags.resize((size_t) cnt, 0);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t tt = 0;
                    if (!read_scalar_u64(r, et, tt)) { close(); return false; }
                    vocab_special_flags[(size_t) j] = (tt == 3 || tt == 4) ? 1 : 0;
                }
            } else if (key == "tokenizer.ggml.merges" && et == GGUF_STRING) {
                vocab_merges.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(vocab_merges[j])) { close(); return false; }
                }
            } else if (key == "prism.hadamard.sign_widths") {
                had_widths.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    had_widths[j] = (uint32_t) u;
                }
            } else if (key == "prism.hadamard.sign_values") {
                had_signs.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    had_signs[j] = (int8_t) (int64_t) u;
                }
            } else if (key == "prism.hadamard.weight_names" && et == GGUF_STRING) {
                had_weights.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(had_weights[j])) { close(); return false; }
                }
            } else if (key.find(".attention.recurrent_layers") != std::string::npos) {
                recr_flags.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    recr_flags[j] = (uint8_t) (u != 0 ? 1 : 0);
                }
            } else if (key.find(".expert_feed_forward_length") != std::string::npos && cnt > 0) {
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    if (j == 0) kv_u64[key] = u;
                }
            } else if (key.find(".ple.layers") != std::string::npos) {
                ple_layers.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_layers[j])) { close(); return false; }
                }
            } else if (key.find(".ple.layer_multipliers") != std::string::npos) {
                ple_mults.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_mults[j])) { close(); return false; }
                }
            } else if (key.find(".ple.head_offsets") != std::string::npos) {
                ple_offsets.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_offsets[j])) { close(); return false; }
                }
            } else if (key.find(".ple.head_vocab_sizes") != std::string::npos) {
                ple_vocabs.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_vocabs[j])) { close(); return false; }
                }
            } else if (key.find(".attention.compress_ratios") != std::string::npos) {
                compress_ratios.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    compress_ratios[j] = (uint32_t) u;
                }
            } else if (key.find(".attention.kv_source_layers") != std::string::npos) {
                kv_source_layers.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    kv_source_layers[j] = (uint32_t) u;
                }
            } else if (key.find(".attention.indexer.source_layers") != std::string::npos) {
                index_source_layers.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    index_source_layers[j] = (uint32_t) u;
                }
            } else if (key.find(".engram.token_map") != std::string::npos) {
                engram_token_map.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    engram_token_map[j] = (int32_t) u;
                }
            } else if (key.find(".dspark.target_layers") != std::string::npos ||
                       key == "dflash.target_layers") {
                dspark_target_layers.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    dspark_target_layers[j] = (int32_t) u;
                }
            } else if (key.find(".swiglu_clamp_exp") != std::string::npos && cnt > 0) {
                for (uint64_t j = 0; j < cnt; ++j) {
                    double dv = 0.0;
                    if (!read_scalar_f64(r, et, dv)) { close(); return false; }
                    if (j == 0) swiglu_clamp_exp_val = (float) dv;
                }
            } else {
                const size_t esz = scalar_size(et);
                if (esz > 0) {
                    if (!r.skip((size_t) cnt * esz)) { close(); return false; }
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) {
                        if (!skip_val(r, et)) { close(); return false; }
                    }
                }
            }
        } else {
            if (!skip_val(r, vt)) { close(); return false; }
        }
    }

    // Parse tensor descriptors.
    tensors_.resize((size_t) n_tensors);
    tensor_index_.reserve((size_t) n_tensors * 2);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & ti = tensors_[i];
        if (!r.read_string(ti.name) || !r.read(ti.n_dims)) { close(); return false; }
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            uint64_t v = 1;
            if (!r.read(v)) { close(); return false; }
            ti.ne[d] = (int64_t) v;
        }
        uint32_t t_raw = 0;
        if (!r.read(t_raw) || !r.read(ti.rel_offset)) { close(); return false; }
        ti.type = (TensorType) t_raw;
        const size_t n_rows = (size_t) (ti.ne[1] * ti.ne[2] * ti.ne[3]);
        ti.nbytes = row_nbytes(ti.type, ti.ne[0]) * n_rows;
        tensor_index_[ti.name] = (size_t) i;
    }

    data_offset_ = (r.pos + alignment - 1) & ~(alignment - 1);
    for (auto & ti : tensors_) {
        ti.abs_offset = data_offset_ + ti.rel_offset;
        ti.shard_idx  = 0;
    }

    // Native Multi-Shard GGUF support (*-00001-of-0000N.gguf, e.g. split BF16/FP16 HuggingFace GGUFs)!
    const uint32_t split_count = kv_u64.count("split.count") ? (uint32_t) kv_u64["split.count"] : 1u;
    if (split_count > 1u && split_count <= 256u) {
        const size_t of_pos = path.rfind("-of-");
        if (of_pos != std::string::npos && of_pos >= 6 && path[of_pos - 6] == '-') {
            const std::string prefix = path.substr(0, of_pos - 5);
            const std::string suffix = path.substr(of_pos);
            for (uint32_t si = 1u; si < split_count; ++si) {
                char num_buf[16];
                std::snprintf(num_buf, sizeof(num_buf), "%05u", si + 1u);
                const std::string spath = prefix + num_buf + suffix;
                const int sfd = fpx::open_read(spath.c_str());
                if (sfd < 0) {
                    // Allow skipping a missing Engram/PLE split shard when --ple provides it (e.g. DeepSeek-V4.1 shared Q5_K Engram)!
                    if (!extra_ple_path.empty()) {
                        std::fprintf(stderr, "rocmfpx: skipping missing split shard %s (will attach external --ple shard)\n", spath.c_str());
                        continue;
                    }
                    std::fprintf(stderr, "rocmfpx: failed to open split GGUF shard %s\n", spath.c_str());
                    close();
                    return false;
                }
                const int64_t ssz = fpx::file_size(sfd);
                if (ssz < 24) {
                    fpx::close_file(sfd);
                    close();
                    return false;
                }
                const size_t s_fsize = (size_t) ssz;
                const size_t s_mlen  = use_mmap ? s_fsize : std::min<size_t>(s_fsize, 128ull * 1024 * 1024);
                void * s_base = fpx::map_read(sfd, s_mlen);
                if (!s_base) {
                    fpx::close_file(sfd);
                    close();
                    return false;
                }
                const int cur_shard_idx = (int) shards_.size();
                shards_.push_back({ spath, sfd, s_base, s_mlen, s_fsize });
                Reader sr{ (const uint8_t *) s_base, s_mlen, 0 };
                char smagic[4];
                uint32_t sver = 0;
                uint64_t s_nt = 0, s_nkv = 0;
                if (!sr.read(smagic) || std::memcmp(smagic, "GGUF", 4) != 0 ||
                    !sr.read(sver) || !sr.read(s_nt) || !sr.read(s_nkv)) {
                    close();
                    return false;
                }
                uint64_t s_align = alignment;
                for (uint64_t k = 0; k < s_nkv; ++k) {
                    std::string skey;
                    uint32_t svt = 0;
                    if (!sr.read_string(skey) || !sr.read(svt)) { close(); return false; }
                    if (skey == "general.alignment" && (svt == GGUF_UINT32 || svt == GGUF_UINT64)) {
                        uint64_t av = 0;
                        if (!read_scalar_u64(sr, svt, av)) { close(); return false; }
                        if (av > 0) s_align = av;
                    } else {
                        if (!skip_val(sr, svt)) { close(); return false; }
                    }
                }
                const size_t base_idx = tensors_.size();
                tensors_.resize(base_idx + (size_t) s_nt);
                for (uint64_t i = 0; i < s_nt; ++i) {
                    auto & ti = tensors_[base_idx + (size_t) i];
                    if (!sr.read_string(ti.name) || !sr.read(ti.n_dims)) { close(); return false; }
                    for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
                        uint64_t v = 1;
                        if (!sr.read(v)) { close(); return false; }
                        ti.ne[d] = (int64_t) v;
                    }
                    uint32_t t_raw = 0;
                    if (!sr.read(t_raw) || !sr.read(ti.rel_offset)) { close(); return false; }
                    ti.type      = (TensorType) t_raw;
                    ti.shard_idx = cur_shard_idx;
                    const size_t n_rows = (size_t) (ti.ne[1] * ti.ne[2] * ti.ne[3]);
                    ti.nbytes    = row_nbytes(ti.type, ti.ne[0]) * n_rows;
                    tensor_index_[ti.name] = base_idx + (size_t) i;
                }
                const uint64_t s_doff = (sr.pos + s_align - 1) & ~(s_align - 1);
                for (uint64_t i = 0; i < s_nt; ++i) {
                    tensors_[base_idx + (size_t) i].abs_offset = s_doff + tensors_[base_idx + (size_t) i].rel_offset;
                }
            }
        }
    }
    if (!extra_ple_path.empty()) {
        if (!attach_extra_gguf_shard(extra_ple_path, use_mmap)) {
            close();
            return false;
        }
    }

    // Populate universal ModelConfig from ${arch}.* keys.
    const std::string p = cfg_.architecture + ".";
    auto get_u = [&](const std::string & k, uint32_t def = 0) -> uint32_t {
        auto it = kv_u64.find(k);
        return it != kv_u64.end() ? (uint32_t) it->second : def;
    };
    auto get_f = [&](const std::string & k, float def = 0.0f) -> float {
        auto it = kv_f64.find(k);
        return it != kv_f64.end() ? (float) it->second : def;
    };

    cfg_.n_layer_all   = get_u(p + "block_count", 0);
    cfg_.n_layer_nextn = get_u(p + "nextn_predict_layers", 0);
    cfg_.n_layer       = cfg_.n_layer_all > cfg_.n_layer_nextn ? (cfg_.n_layer_all - cfg_.n_layer_nextn) : cfg_.n_layer_all;
    cfg_.n_ctx_train   = get_u(p + "context_length", 4096);
    cfg_.n_embd        = get_u(p + "embedding_length", 0);
    cfg_.n_ff          = get_u(p + "feed_forward_length", 0);
    cfg_.n_head        = get_u(p + "attention.head_count", 0);
    cfg_.n_head_kv     = get_u(p + "attention.head_count_kv", cfg_.n_head);
    cfg_.head_dim_k    = get_u(p + "attention.key_length", cfg_.n_head > 0 ? cfg_.n_embd / cfg_.n_head : 0);
    cfg_.head_dim_v    = get_u(p + "attention.value_length", cfg_.head_dim_k);
    cfg_.rope_dim      = get_u(p + "rope.dimension_count", cfg_.head_dim_k);
    cfg_.rope_freq_base = get_f(p + "rope.freq_base", 10000.0f);
    cfg_.rope_local_freq_base = get_f(p + "rope.freq_base_swa", 0.0f);
    cfg_.rope_factor   = get_f(p + "rope.scaling.factor", 1.0f);
    cfg_.rope_orig_ctx = get_u(p + "rope.scaling.original_context_length", 0);
    cfg_.rope_beta_fast = get_f(p + "rope.scaling.yarn_beta_fast", 32.0f);
    cfg_.rope_beta_slow = get_f(p + "rope.scaling.yarn_beta_slow", 1.0f);
    if (kv_str.count(p + "rope.scaling.type")) {
        const std::string & rst = kv_str[p + "rope.scaling.type"];
        if (rst == "linear")      cfg_.rope_scaling_type = RopeScalingType::LINEAR;
        else if (rst == "llama3") cfg_.rope_scaling_type = RopeScalingType::LLAMA3;
        else if (rst == "yarn")   cfg_.rope_scaling_type = RopeScalingType::YARN;
    }
    cfg_.rms_eps       = get_f(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.attn_logit_softcap  = get_f(p + "attn_logit_softcapping", 0.0f);
    cfg_.final_logit_softcap = get_f(p + "final_logit_softcapping", 0.0f);
    cfg_.sliding_window      = get_u(p + "attention.sliding_window", 0);
    cfg_.kv_lora_rank        = get_u(p + "attention.kv_lora_rank", 0);
    cfg_.q_lora_rank         = get_u(p + "attention.q_lora_rank", 0);
    cfg_.use_mla             = (cfg_.kv_lora_rank > 0);
    if (cfg_.use_mla && cfg_.head_dim_k > cfg_.rope_dim && cfg_.rope_dim > 0) {
        cfg_.qk_rope_head_dim = cfg_.rope_dim;
        cfg_.qk_nope_head_dim = cfg_.head_dim_k - cfg_.rope_dim;
        cfg_.v_head_dim       = cfg_.head_dim_v;
        cfg_.rope_interleaved = true;
    }
    cfg_.moe_n_group         = get_u(p + "expert_group_count", 1);
    cfg_.moe_topk_group      = get_u(p + "expert_group_used_count", 1);
    cfg_.first_k_dense_replace = get_u(p + "leading_dense_block_count", 0);
    const bool is_gemma_gguf = (cfg_.architecture == "gemma" || cfg_.architecture == "gemma2" || cfg_.architecture == "gemma3");
    cfg_.use_geglu           = is_gemma_gguf;
    cfg_.embed_scale         = is_gemma_gguf ? std::sqrt((float) std::max<uint32_t>(1, cfg_.n_embd)) : 1.0f;
    cfg_.is_sliding_window.assign(cfg_.n_layer_all, 0);
    if (cfg_.sliding_window > 0) {
        if (cfg_.architecture == "gemma3") {
            for (uint32_t i = 0; i < cfg_.n_layer_all; ++i) cfg_.is_sliding_window[i] = (((i + 1) % 6) != 0) ? 1 : 0;
        } else if (cfg_.architecture == "gemma2") {
            for (uint32_t i = 0; i < cfg_.n_layer_all; ++i) cfg_.is_sliding_window[i] = ((i % 2) == 0) ? 1 : 0;
        } else {
            cfg_.is_sliding_window.assign(cfg_.n_layer_all, 1);
        }
    }

    cfg_.n_expert          = get_u(p + "expert_count", 0);
    cfg_.n_expert_used     = get_u(p + "expert_used_count", 0);
    cfg_.n_ff_exp          = get_u(p + "expert_feed_forward_length", 0);
    cfg_.n_ff_shexp        = get_u(p + "expert_shared_feed_forward_length", 0);
    cfg_.moe_routed_scale  = get_f(p + "expert_weights_scale", 1.0f);
    cfg_.moe_norm_topk_prob = kv_u64.count(p + "expert_weights_norm") ? (kv_u64[p + "expert_weights_norm"] != 0) : true;
    const uint32_t gating_func = get_u(p + "expert_gating_func", 0);
    cfg_.moe_use_sigmoid      = (gating_func == 2) || (cfg_.architecture == "minicpm5_moe");
    cfg_.moe_use_sqrtsoftplus = (gating_func == 4);
    if (swiglu_clamp_exp_val > 0.0f) {
        cfg_.swiglu_limit = swiglu_clamp_exp_val;
    }

    cfg_.ssm_conv_kernel = get_u(p + "ssm.conv_kernel", 0);
    cfg_.ssm_state_size  = get_u(p + "ssm.state_size", 0);
    cfg_.ssm_group_count = get_u(p + "ssm.group_count", 0);
    cfg_.ssm_dt_rank     = get_u(p + "ssm.time_step_rank", 0);
    cfg_.ssm_inner_size  = get_u(p + "ssm.inner_size", 0);
    cfg_.full_attn_interval = get_u(p + "full_attention_interval", 0);
    cfg_.hc_count        = get_u(p + "hyper_connection.count", 1);
    cfg_.hc_low_rank     = get_u(p + "hyper_connection.low_rank", 0);
    cfg_.hc_sinkhorn_iters = get_u(p + "hyper_connection.sinkhorn_iterations", 0);
    cfg_.hc_eps          = get_f(p + "hyper_connection.epsilon", 1e-6f);

    // DeepSeek-V4.1 & DSpark (dflash) CSA2 + Indexer + mHC + Engram metadata
    cfg_.is_deepseek41            = (cfg_.architecture == "deepseek41");
    cfg_.o_groups                 = get_u(p + "attention.output_group_count", 0);
    cfg_.o_lora_rank              = get_u(p + "attention.output_lora_rank", 0);
    cfg_.compress_rope_freq_base  = get_f(p + "attention.compress_rope_freq_base", 0.0f);
    cfg_.compress_ratios          = std::move(compress_ratios);
    cfg_.kv_source_layers         = std::move(kv_source_layers);
    cfg_.index_source_layers      = std::move(index_source_layers);
    cfg_.index_n_heads            = get_u(p + "attention.indexer.head_count", 0);
    cfg_.index_head_dim           = get_u(p + "attention.indexer.key_length", 0);
    cfg_.index_topk               = get_u(p + "attention.indexer.top_k", 0);
    cfg_.candidate_source_layer   = kv_u64.count(p + "attention.indexer.candidate_source_layer")
                                      ? (int32_t) kv_u64[p + "attention.indexer.candidate_source_layer"] : -1;
    cfg_.candidate_topk_blocks    = get_u(p + "attention.indexer.candidate_top_k_blocks", 0);
    cfg_.candidate_block_size     = get_u(p + "attention.indexer.candidate_block_size", 0);
    cfg_.engram_token_map         = std::move(engram_token_map);
    cfg_.engram_pad_token_id      = (int32_t) get_u(p + "engram.pad_token_id", 2);
    cfg_.dspark_block_size        = get_u(p + "dspark.block_size", get_u("dflash.block_size", 0));
    cfg_.dspark_noise_token_id    = kv_u64.count(p + "dspark.noise_token_id")
                                      ? (int32_t) kv_u64[p + "dspark.noise_token_id"] : -1;
    cfg_.dspark_target_layers     = std::move(dspark_target_layers);
    cfg_.dspark_sample_from_anchor = kv_u64.count("dflash.sample_from_anchor") && kv_u64["dflash.sample_from_anchor"] != 0;
    cfg_.dspark_has_conf_head      = kv_u64.count("dflash.has_confidence_head") && kv_u64["dflash.has_confidence_head"] != 0;
    if (cfg_.is_deepseek41 || cfg_.architecture == "dflash") {
        cfg_.rope_interleaved = true;
        cfg_.learnable_sink   = true;
    }

    // PLE (Per-Layer Embeddings) / Engram n-gram hash table metadata
    if (!ple_layers.empty()) {
        cfg_.ple_layer = (int32_t) ple_layers[0];
        cfg_.ple_layers.clear();
        for (uint64_t pl : ple_layers) cfg_.ple_layers.push_back((int32_t) pl);
        cfg_.ple_ngram_size      = get_u(p + "ple.ngram_size", 0);
        cfg_.ple_heads_per_ngram = get_u(p + "ple.heads_per_ngram", 0);
        cfg_.ple_n_heads         = cfg_.ple_ngram_size >= 2 ? (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram : 0;
        cfg_.ple_head_dim        = get_u(p + "embedding_length_per_layer_input", 0);
        cfg_.ple_conv_kernel     = get_u(p + "ple.conv_kernel", 0);
        cfg_.ple_eos_token_id    = (int32_t) get_u(p + "ple.eos_token_id", 0);
        cfg_.ple_multipliers     = std::move(ple_mults);
        cfg_.ple_head_offsets    = std::move(ple_offsets);
        cfg_.ple_head_vocab_sizes = std::move(ple_vocabs);
    }

    cfg_.is_recurrent.assign(cfg_.n_layer_all, 0);
    if (!recr_flags.empty()) {
        for (size_t i = 0; i < std::min(recr_flags.size(), cfg_.is_recurrent.size()); ++i) {
            cfg_.is_recurrent[i] = recr_flags[i];
        }
    } else if (cfg_.ssm_inner_size > 0 && cfg_.full_attn_interval > 0) {
        for (uint32_t i = 0; i < cfg_.n_layer; ++i) {
            cfg_.is_recurrent[i] = ((i + 1) % cfg_.full_attn_interval != 0) ? 1 : 0;
        }
    }

    // Prism Hadamard-256 sign vectors.
    cfg_.hadamard_block_size = get_u("prism.hadamard.block_size", 0);
    size_t sign_off = 0;
    for (uint32_t w : had_widths) {
        if (sign_off + w <= had_signs.size()) {
            cfg_.hadamard_signs[w] = std::vector<int8_t>(had_signs.begin() + sign_off, had_signs.begin() + sign_off + w);
            sign_off += w;
        }
    }
    for (const auto & wn : had_weights) {
        cfg_.hadamard_weights.insert(wn);
    }

    // Infer vocab size, tied embeddings, and attention gate directly from tensor shapes.
    if (const auto * te = find_tensor("token_embd.weight")) {
        cfg_.n_vocab = (uint32_t) te->ne[1];
    } else if (!vocab_tokens.empty()) {
        cfg_.n_vocab = (uint32_t) vocab_tokens.size();
    }
    cfg_.tied_embeddings = (find_tensor("output.weight") == nullptr);

    // Detect Qwen3.5/Qwen4 joint Q+gate projection OR MiniCPM5 separate attn_gate.weight,
    // and infer n_ff_shexp / sigmoid exp_probs_b routing directly from tensors if omitted in KV!
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const std::string lp = "blk." + std::to_string(il) + ".";
        if (!cfg_.is_recurrent[il]) {
            if (!cfg_.has_attn_gate) {
                if (const auto * wq = find_tensor(lp + "attn_q.weight")) {
                    cfg_.has_attn_gate = (wq->ne[1] == (int64_t) (cfg_.n_head * cfg_.head_dim_k * 2));
                }
            }
            if (!cfg_.has_sep_attn_gate && find_tensor(lp + "attn_gate.weight") != nullptr) {
                cfg_.has_sep_attn_gate = true;
            }
        }
        if (cfg_.n_ff_shexp == 0) {
            if (const auto * sh = find_tensor(lp + "ffn_gate_shexp.weight")) {
                cfg_.n_ff_shexp = (uint32_t) sh->ne[1];
            }
        }
        if (!cfg_.moe_use_sigmoid && !cfg_.moe_use_sqrtsoftplus && find_tensor(lp + "exp_probs_b.bias") != nullptr) {
            cfg_.moe_use_sigmoid = true;
        }
    }

    cfg_.bos_token_id = kv_u64.count("tokenizer.ggml.bos_token_id") ? (int32_t) kv_u64["tokenizer.ggml.bos_token_id"] : -1;
    cfg_.eos_token_id = kv_u64.count("tokenizer.ggml.eos_token_id") ? (int32_t) kv_u64["tokenizer.ggml.eos_token_id"] : -1;
    cfg_.pad_token_id = kv_u64.count("tokenizer.ggml.padding_token_id") ? (int32_t) kv_u64["tokenizer.ggml.padding_token_id"] : -1;
    cfg_.add_bos      = kv_u64.count("tokenizer.ggml.add_bos_token") && kv_u64["tokenizer.ggml.add_bos_token"] != 0;

    // Gemma stores (w - 1) in GGUF; Qwen3.5/Qwen4 store full w (already +1 baked by llama.cpp converter).
    cfg_.rms_weight_plus1 = false;

    const bool byte_level = (tok_model == "gpt2");
    tok_.init_from_vocab(std::move(vocab_tokens), std::move(vocab_merges), cfg_.bos_token_id, cfg_.eos_token_id,
                         byte_level, std::move(vocab_special_flags));

    if (!use_mmap) {
        for (auto & s : shards_) {
            if (s.mmap_base) { fpx::unmap(s.mmap_base, s.map_len); s.mmap_base = nullptr; s.map_len = 0; }
        }
        mmap_base_ = nullptr;
    }
    return true;
}

const GgufTensorInfo * GgufFile::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const void * GgufFile::mapped_ptr(const GgufTensorInfo & ti) const {
    if (!ti.virtual_slices.empty()) return nullptr;
    if (ti.shard_idx < 0 || (size_t) ti.shard_idx >= shards_.size()) return nullptr;
    const auto & s = shards_[(size_t) ti.shard_idx];
    if (!s.mmap_base || ti.abs_offset + ti.nbytes > s.map_len) return nullptr;
    return (const uint8_t *) s.mmap_base + ti.abs_offset;
}

bool GgufFile::read_slice(uint64_t abs_off, void * dst, size_t nbytes, int shard_idx) const {
    if (shard_idx < 0 || (size_t) shard_idx >= shards_.size()) return false;
    const auto & s = shards_[(size_t) shard_idx];
    if (s.mmap_base && abs_off + nbytes <= s.map_len) {
        std::memcpy(dst, (const uint8_t *) s.mmap_base + abs_off, nbytes);
        return true;
    }
    uint8_t * out = (uint8_t *) dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = fpx::pread_some(s.fd, out + done, nbytes - done, (int64_t) (abs_off + done));
        if (n <= 0) return false;
        done += (size_t) n;
    }
    return true;
}

bool GgufFile::read_tensor_slice(const GgufTensorInfo & ti, uint64_t rel_off, void * dst, size_t nbytes) const {
    if (rel_off + nbytes > ti.nbytes) return false;
    if (!ti.virtual_slices.empty()) {
        uint8_t * out = (uint8_t *) dst;
        uint64_t cur = 0;
        uint64_t want_beg = rel_off;
        uint64_t want_end = rel_off + nbytes;
        for (const auto & sl : ti.virtual_slices) {
            const uint64_t sl_beg = cur;
            const uint64_t sl_end = cur + sl.nbytes;
            cur = sl_end;
            if (sl_end <= want_beg) continue;
            if (sl_beg >= want_end) break;
            const uint64_t copy_beg = std::max(want_beg, sl_beg);
            const uint64_t copy_end = std::min(want_end, sl_end);
            const size_t   len      = (size_t) (copy_end - copy_beg);
            if (!read_slice(sl.abs_offset + (copy_beg - sl_beg), out + (copy_beg - want_beg), len, sl.shard_idx)) {
                return false;
            }
        }
        return true;
    }
    return read_slice(ti.abs_offset + rel_off, dst, nbytes, ti.shard_idx);
}

} // namespace rocmfpx
