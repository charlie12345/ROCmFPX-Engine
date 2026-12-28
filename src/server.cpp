#include "win_compat.h"

#include "rocmfpx/server.hpp"
#include "rocmfpx/jinja.hpp"
#include "rocmfpx/json.hpp"
#include "rocmfpx/vision.hpp"
#include "rocmfpx/webui.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocmfpx {

namespace {

std::atomic<bool> g_stop_server{ false };

void handle_sig() {
    g_stop_server.store(true, std::memory_order_relaxed);
}

int64_t unix_now_s() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

// ============================================================================================================
// 1. Helpers (JSON parser/serializer imported from include/rocmfpx/json.hpp)
// ============================================================================================================

std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Parse strict JSON first; if that fails for a typed non-string parameter (e.g., MiniCPM5 Python-style
// single-quoted list/dict literals like "[{'id': '1', 'done': True}]"), normalize to strict JSON and re-parse.
bool parse_json_or_py_literal(const std::string & raw, Json & out) {
    const std::string s = trim_ws(raw);
    if (s.empty()) return false;
    {
        JsonParser jp(s);
        if (jp.parse(out)) return true;
    }
    auto is_ident = [](char c) -> bool {
        return std::isalnum((unsigned char) c) || c == '_';
    };
    std::string norm;
    norm.reserve(s.size() + 32);
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '"') {
            norm.push_back('"');
            ++i;
            while (i < s.size()) {
                const char sc = s[i++];
                norm.push_back(sc);
                if (sc == '\\' && i < s.size()) {
                    norm.push_back(s[i++]);
                } else if (sc == '"') {
                    break;
                }
            }
        } else if (c == '\'') {
            norm.push_back('"');
            ++i;
            while (i < s.size()) {
                const char sc = s[i++];
                if (sc == '\\' && i < s.size()) {
                    const char esc = s[i++];
                    if (esc == '\'') {
                        norm.push_back('\'');
                    } else if (esc == '"') {
                        norm += "\\\"";
                    } else {
                        norm.push_back('\\');
                        norm.push_back(esc);
                    }
                } else if (sc == '\'') {
                    break;
                } else if (sc == '"') {
                    norm += "\\\"";
                } else if (sc == '\n') {
                    norm += "\\n";
                } else if (sc == '\r') {
                    norm += "\\r";
                } else if (sc == '\t') {
                    norm += "\\t";
                } else {
                    norm.push_back(sc);
                }
            }
            norm.push_back('"');
        } else if (std::isalpha((unsigned char) c) && (i == 0 || !is_ident(s[i - 1]))) {
            if (s.compare(i, 4, "True") == 0 && (i + 4 == s.size() || !is_ident(s[i + 4]))) {
                norm += "true"; i += 4;
            } else if (s.compare(i, 5, "False") == 0 && (i + 5 == s.size() || !is_ident(s[i + 5]))) {
                norm += "false"; i += 5;
            } else if (s.compare(i, 4, "None") == 0 && (i + 4 == s.size() || !is_ident(s[i + 4]))) {
                norm += "null"; i += 4;
            } else {
                norm.push_back(c);
                ++i;
            }
        } else {
            norm.push_back(c);
            ++i;
        }
    }
    JsonParser jp2(std::move(norm));
    return jp2.parse(out);
}

// ============================================================================================================
// 2. Official Qwen4 Chat & Tool-Calling Formatter (exact match to GGUF tokenizer.chat_template!)
// ============================================================================================================
using ParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

std::string render_content_field(const Json * content) {
    if (!content || content->is_null()) return "";
    if (content->is_str()) return content->sval;
    if (content->is_arr()) {
        std::string out;
        for (const auto & item : content->arr) {
            if (item.is_str()) {
                out += item.sval;
            } else if (item.is_obj()) {
                const std::string tp = item.str_or("type", "");
                if (tp == "text" || tp == "input_text" || tp == "output_text" || tp.empty()) {
                    out += item.str_or("text", "");
                }
            }
        }
        return out;
    }
    return json_dump(*content);
}

std::string render_tools_block(const Json * tools, ParamTypeMap & param_types, bool is_minicpm5 = false, bool is_qwen38 = false) {
    if (!tools || !tools->is_arr() || tools->arr.empty()) return "";
    std::string out = is_minicpm5
        ? "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        : (is_qwen38
            ? "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            : "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const auto & tool : tools->arr) {
        if (!tool.is_obj()) continue;
        const Json * fn = tool.get("function");
        Json wrapped;
        if (tool.str_or("type") == "function" && fn && fn->is_obj()) {
            wrapped = tool;
        } else if (fn && fn->is_obj()) {
            wrapped = Json::make_obj();
            wrapped.set("type", Json::make_str("function"));
            wrapped.set("function", *fn);
        } else {
            wrapped = Json::make_obj();
            wrapped.set("type", Json::make_str("function"));
            wrapped.set("function", tool);
            fn = &tool;
        }
        out += json_dump(wrapped);
        out.push_back('\n');

        // Record parameter schema types for schema-exact XML -> JSON argument conversion!
        if (fn && fn->is_obj()) {
            const std::string fname = fn->str_or("name");
            const Json * params = fn->get("parameters");
            const Json * props  = (params && params->is_obj()) ? params->get("properties") : nullptr;
            if (!fname.empty() && props && props->is_obj()) {
                auto resolve_schema_type = [](const Json & spec) -> std::string {
                    if (!spec.is_obj()) return "string";
                    if (const Json * tp = spec.get("type")) {
                        if (tp->is_str() && !tp->sval.empty()) return tp->sval;
                        if (tp->is_arr()) {
                            for (const auto & e : tp->arr) {
                                if (e.is_str() && e.sval != "null" && !e.sval.empty()) return e.sval;
                            }
                        }
                    }
                    for (const char * k : { "anyOf", "oneOf" }) {
                        if (const Json * u = spec.get(k); u && u->is_arr()) {
                            for (const auto & opt : u->arr) {
                                if (opt.is_obj()) {
                                    const std::string t = opt.str_or("type", "");
                                    if (!t.empty() && t != "null") return t;
                                }
                            }
                        }
                    }
                    if (spec.get("items"))      return "array";
                    if (spec.get("properties")) return "object";
                    return "string";
                };
                for (size_t i = 0; i < props->keys.size(); ++i) {
                    if (props->vals[i].is_obj()) {
                        param_types[fname][props->keys[i]] = resolve_schema_type(props->vals[i]);
                    }
                }
            }
        }
    }
    if (is_minicpm5) {
        out += "</tools>\n\nTool usage guidelines:\n"
               "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
               "- When calling a function, return an XML object within <function ... </function> using:\n"
               "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
               "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    } else if (is_qwen38) {
        out += "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
               "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
    } else {
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    return out;
}

// ============================================================================================================
// 2b. Native Multimodal Vision Cache & Prompt Extractor (Ling-3.3-flash Qwen3-MoE-ViT)
// ============================================================================================================

int vision_max_pixels() {
    static const int val = []() {
        int px = 1048576; // default 1024x1024 = 1024 vis tokens (override via ROCMFPX_VISION_MAX_PIXELS up to 4194304)
        if (const char * e = std::getenv("ROCMFPX_VISION_MAX_PIXELS"); e && *e) {
            const int v = std::atoi(e);
            if (v >= 4096) px = std::min(v, 4194304);
        }
        return px;
    }();
    return val;
}

struct CachedVisionImage {
    uint64_t              hash      = 0;
    int                   grid_t    = 1;
    int                   grid_h    = 0;
    int                   grid_w    = 0;
    uint64_t              last_used = 0;
    std::vector<uint16_t> embeds_bf16;
};

struct VisionEmbedCache {
    static constexpr size_t MAX_ENTRIES = 16;
    std::mutex mtx;
    uint64_t clock = 0;
    std::vector<CachedVisionImage> entries;

    bool lookup(uint64_t hash, int & gt, int & gh, int & gw, std::vector<uint16_t> & embeds) {
        std::lock_guard<std::mutex> lk(mtx);
        for (auto & e : entries) {
            if (e.hash == hash) {
                e.last_used = ++clock;
                gt = e.grid_t;
                gh = e.grid_h;
                gw = e.grid_w;
                embeds = e.embeds_bf16;
                return true;
            }
        }
        return false;
    }

    void put(uint64_t hash, int gt, int gh, int gw, const std::vector<uint16_t> & embeds) {
        std::lock_guard<std::mutex> lk(mtx);
        for (auto & e : entries) {
            if (e.hash == hash) {
                e.grid_t = gt; e.grid_h = gh; e.grid_w = gw;
                e.embeds_bf16 = embeds;
                e.last_used = ++clock;
                return;
            }
        }
        if (entries.size() >= MAX_ENTRIES) {
            size_t victim = 0;
            for (size_t i = 1; i < entries.size(); ++i) {
                if (entries[i].last_used < entries[victim].last_used) victim = i;
            }
            entries.erase(entries.begin() + (ptrdiff_t) victim);
        }
        CachedVisionImage e;
        e.hash = hash; e.grid_t = gt; e.grid_h = gh; e.grid_w = gw;
        e.last_used = ++clock;
        e.embeds_bf16 = embeds;
        entries.push_back(std::move(e));
    }
};

VisionEmbedCache g_vis_cache;

bool extract_image_url_from_part(const Json & item, std::string & out_url) {
    if (!item.is_obj()) return false;
    const std::string tp = item.str_or("type", "");
    if (tp == "image_url" || tp == "input_image") {
        if (const Json * iu = item.get("image_url")) {
            if (iu->is_str() && !iu->sval.empty()) { out_url = iu->sval; return true; }
            if (iu->is_obj()) {
                const std::string u = iu->str_or("url", "");
                if (!u.empty()) { out_url = u; return true; }
            }
        }
        if (const Json * u = item.get("url"); u && u->is_str() && !u->sval.empty()) {
            out_url = u->sval;
            return true;
        }
        return false;
    }
    if (tp == "image") {
        if (const Json * src = item.get("source"); src && src->is_obj()) {
            const std::string data = src->str_or("data", "");
            if (!data.empty()) { out_url = data; return true; }
            const std::string u = src->str_or("url", "");
            if (!u.empty()) { out_url = u; return true; }
        }
        if (const Json * iu = item.get("image_url")) {
            if (iu->is_str() && !iu->sval.empty()) { out_url = iu->sval; return true; }
            if (iu->is_obj()) {
                const std::string u = iu->str_or("url", "");
                if (!u.empty()) { out_url = u; return true; }
            }
        }
        for (const char * k : { "image", "url", "data" }) {
            if (const Json * v = item.get(k); v && v->is_str() && !v->sval.empty()) {
                out_url = v->sval;
                return true;
            }
        }
    }
    return false;
}

struct PendingVisionImage {
    uint64_t              hash       = 0;
    int                   grid_t     = 1;
    int                   grid_h     = 0;
    int                   grid_w     = 0;
    int                   n_tokens   = 0;
    bool                  from_cache = false;
    VisionPatches         patches;            // populated on cache miss
    std::vector<uint16_t> cached_embeds_bf16; // populated on cache hit
};

struct PromptBuildResult {
    std::vector<int32_t>            tokens;
    int                             prefix_ckpt_len  = 0;
    bool                            thinking_active  = false;
    bool                            thinking_allowed = true;
    ParamTypeMap                    param_types;
    std::vector<VisionPromptSpan>   vision_spans;
    std::vector<PendingVisionImage> vision_images;
    std::string                     vision_error;
};

bool prepare_ling33_vision_for_request(InferenceEngine & engine, const PromptBuildResult & pbr, std::string & err) {
    if (!engine.is_ling33()) return true;
    if (pbr.vision_spans.empty()) {
        engine.reset_ling33_mrope_if_active();
        return true;
    }
    if (!engine.has_vision()) {
        err = "Vision encoder is not loaded on this server (missing vision.rfx)";
        return false;
    }

    std::vector<int32_t>  all_syn_ids;
    std::vector<uint16_t> all_embeds_bf16;
    std::unordered_map<uint64_t, bool> added_hashes;

    for (const auto & pvi : pbr.vision_images) {
        if (added_hashes.count(pvi.hash)) continue;
        added_hashes[pvi.hash] = true;

        std::vector<uint16_t> emb;
        if (pvi.from_cache && !pvi.cached_embeds_bf16.empty()) {
            emb = pvi.cached_embeds_bf16;
        } else {
            int gt = 0, gh = 0, gw = 0;
            if (!g_vis_cache.lookup(pvi.hash, gt, gh, gw, emb)) {
                if (!engine.encode_ling33_image(pvi.patches, emb)) {
                    err = "GPU ViT vision encoding failed";
                    return false;
                }
                g_vis_cache.put(pvi.hash, pvi.grid_t, pvi.grid_h, pvi.grid_w, emb);
            }
        }
        const int nv = pvi.n_tokens;
        all_syn_ids.reserve(all_syn_ids.size() + (size_t) nv);
        for (int k = 0; k < nv; ++k) {
            all_syn_ids.push_back(make_vision_syn_token_id(pvi.hash, k));
        }
        all_embeds_bf16.insert(all_embeds_bf16.end(), emb.begin(), emb.end());
    }

    const double theta = (engine.config().rope_freq_base > 0.0f)
                             ? (double) engine.config().rope_freq_base : 20000000.0;
    std::vector<float> mcos, msin;
    int mrope_delta = 0;
    compute_ling33_mrope_tables((int) pbr.tokens.size(), pbr.vision_spans, theta, mcos, msin, mrope_delta);
    engine.set_ling33_vision_context(all_syn_ids, all_embeds_bf16, mcos, msin,
                                     (int) pbr.tokens.size(), mrope_delta);
    return true;
}

void extract_param_types_from_tools(const Json * tools_json, ParamTypeMap & param_types) {
    if (!tools_json || !tools_json->is_arr()) return;
    for (const auto & item : tools_json->arr) {
        if (!item.is_obj()) continue;
        const Json * fn = item.get("function");
        if (!fn || !fn->is_obj()) fn = &item;
        const std::string name = fn->str_or("name");
        if (name.empty()) continue;
        const Json * params = fn->get("parameters");
        if (params && params->is_obj()) {
            const Json * props = params->get("properties");
            if (props && props->is_obj()) {
                for (size_t pi = 0; pi < props->keys.size(); ++pi) {
                    const std::string & pname = props->keys[pi];
                    const Json & pval = props->vals[pi];
                    if (pval.is_obj()) {
                        param_types[name][pname] = pval.str_or("type", "string");
                    }
                }
            }
        }
    }
}

PromptBuildResult build_chat_prompt(const SimpleTokenizer & tok,
                                    const ModelConfig & cfg,
                                    const ChatTemplateProfile & prof,
                                    const Json & req,
                                    bool vision_enabled = false) {
    PromptBuildResult res;
    extract_param_types_from_tools(req.get("tools"), res.param_types);

    const bool is_qwen38    = (cfg.architecture == "qwen4exp");
    const bool is_minicpm5  = (cfg.architecture == "minicpm5_moe");
    const bool is_nemochonk = cfg.is_nemochonk || (cfg.architecture == "nemochonk");
    const bool is_legacy_qwen4 = (cfg.architecture == "qwen4" || cfg.architecture == "qwen35");

    const bool add_gen_prompt = req.bool_or("add_generation_prompt", true);
    bool continue_final = req.bool_or("continue_final_message", false);
    if (!continue_final && !add_gen_prompt) {
        if (const Json * jm = req.get("messages"); jm && jm->is_arr() && !jm->arr.empty() &&
            jm->arr.back().is_obj() && jm->arr.back().str_or("role") == "assistant") {
            continue_final = true;
        }
    }

    // Official Mistral 5 / NemoChonk v15 (InstructTokenizerV15) chat + reasoning + tool-calling format!
    if (is_nemochonk && prof.family != "custom-jinja") {
        auto push_text = [&](const std::string & s, bool allow_special = false) {
            if (s.empty()) return;
            auto ids = tok.encode(s, false, allow_special);
            res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
        };
        auto push_tok = [&](int32_t id, const char * fb) {
            if (id >= 0) res.tokens.push_back(id);
            else push_text(fb, true);
        };
        const int32_t id_bos   = tok.find_token_id("<s>");
        const int32_t id_eos   = tok.find_token_id("</s>");
        const int32_t id_inst  = tok.find_token_id("[INST]");
        const int32_t id_einst = tok.find_token_id("[/INST]");
        const int32_t id_sys   = tok.find_token_id("[SYSTEM_PROMPT]");
        const int32_t id_esys  = tok.find_token_id("[/SYSTEM_PROMPT]");
        const int32_t id_at    = tok.find_token_id("[AVAILABLE_TOOLS]");
        const int32_t id_eat   = tok.find_token_id("[/AVAILABLE_TOOLS]");
        const int32_t id_tr    = tok.find_token_id("[TOOL_RESULTS]");
        const int32_t id_etr   = tok.find_token_id("[/TOOL_RESULTS]");
        const int32_t id_tc    = tok.find_token_id("[TOOL_CALLS]");
        const int32_t id_args  = tok.find_token_id("[ARGS]");
        const int32_t id_th    = tok.find_token_id("[THINK]");
        const int32_t id_eth   = tok.find_token_id("[/THINK]");
        const int32_t id_ms    = tok.find_token_id("[MODEL_SETTINGS]");
        const int32_t id_ems   = tok.find_token_id("[/MODEL_SETTINGS]");

        // Resolve reasoning_effort ("low", "high", "max") & enable_thinking
        const Json * ctk  = req.get("chat_template_kwargs");
        const Json * j_et = (ctk && ctk->is_obj() && ctk->get("enable_thinking")) ? ctk->get("enable_thinking") : req.get("enable_thinking");
        const Json * j_re = (ctk && ctk->is_obj() && ctk->get("reasoning_effort")) ? ctk->get("reasoning_effort") : req.get("reasoning_effort");
        if (!j_re) {
            if (const Json * jro = req.get("reasoning"); jro && jro->is_obj()) j_re = jro->get("effort");
        }
        bool enable_think = true;
        std::string effort = "high";
        if (j_re && j_re->is_str() && !j_re->sval.empty()) {
            const std::string & e = j_re->sval;
            if (e == "none" || e == "off") enable_think = false;
            else if (e == "low" || e == "minimal") effort = "low";
            else if (e == "max" || e == "xhigh")   effort = "max";
            else effort = "high";
        }
        if (j_et && j_et->is_bool()) enable_think = j_et->bval;
        res.thinking_active  = false; // Model emits [THINK] itself after [/INST]
        res.thinking_allowed = enable_think;

        push_tok(id_bos, "<s>");
        if (enable_think) {
            push_tok(id_ms, "[MODEL_SETTINGS]");
            push_text("{\"reasoning_effort\": \"" + effort + "\"}", false);
            push_tok(id_ems, "[/MODEL_SETTINGS]");
        }

        std::vector<const Json *> msgs;
        if (const Json * j_msgs = req.get("messages"); j_msgs && j_msgs->is_arr()) {
            for (const auto & m : j_msgs->arr) if (m.is_obj()) msgs.push_back(&m);
        }

        size_t num_sys = 0;
        std::string merged_sys;
        while (num_sys < msgs.size()) {
            const std::string r = msgs[num_sys]->str_or("role");
            if (r != "system" && r != "developer") break;
            const std::string sc = trim_ws(render_content_field(msgs[num_sys]->get("content")));
            if (!sc.empty()) {
                if (!merged_sys.empty()) merged_sys += "\n\n";
                merged_sys += sc;
            }
            ++num_sys;
        }
        if (!merged_sys.empty()) {
            push_tok(id_sys, "[SYSTEM_PROMPT]");
            push_text(merged_sys, false);
            push_tok(id_esys, "[/SYSTEM_PROMPT]");
        }
        if (const Json * jtools = req.get("tools"); jtools && jtools->is_arr() && !jtools->arr.empty()) {
            push_tok(id_at, "[AVAILABLE_TOOLS]");
            push_text(json_dump(*jtools), false);
            push_tok(id_eat, "[/AVAILABLE_TOOLS]");
        }
        res.prefix_ckpt_len = (int) res.tokens.size();

        for (size_t i = num_sys; i < msgs.size(); ++i) {
            const Json & m = *msgs[i];
            const std::string role = m.str_or("role");
            const std::string content = render_content_field(m.get("content"));
            if (role == "user" || role == "system" || role == "developer") {
                push_tok(id_inst, "[INST]");
                push_text(content, false);
                push_tok(id_einst, "[/INST]");
            } else if (role == "assistant") {
                std::string reasoning;
                if (const Json * rc = m.get("reasoning_content")) reasoning = render_content_field(rc);
                else if (const Json * r = m.get("reasoning"))     reasoning = render_content_field(r);
                if (!reasoning.empty()) {
                    push_tok(id_th, "[THINK]");
                    push_text(reasoning, false);
                    push_tok(id_eth, "[/THINK]");
                }
                if (!content.empty()) push_text(content, false);
                if (const Json * tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (const auto & tc : tcs->arr) {
                        if (!tc.is_obj()) continue;
                        const Json * fn = tc.get("function");
                        const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                        const Json * ja = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                        std::string astr = "{}";
                        if (ja) astr = ja->is_str() ? ja->sval : json_dump(*ja);
                        push_tok(id_tc, "[TOOL_CALLS]");
                        push_text(name, false);
                        push_tok(id_args, "[ARGS]");
                        push_text(astr, false);
                    }
                }
                if (continue_final && i + 1 == msgs.size()) {
                    return res;
                }
                push_tok(id_eos, "</s>");
            } else if (role == "tool") {
                push_tok(id_tr, "[TOOL_RESULTS]");
                push_text(content, false);
                push_tok(id_etr, "[/TOOL_RESULTS]");
            }
        }
        if (!enable_think) {
            // Prefill empty think block so NemoChonk answers directly without thinking!
            push_tok(id_th, "[THINK]");
            push_tok(id_eth, "[/THINK]");
        }
        return res;
    }

    // Use the model's real Jinja2 chat_template whenever embedded/custom, OR for any general LLM architecture!
    // (Legacy pre-packed rocmfpx_v1 files without an embedded template still use their exact built-in fast paths.)
    const bool use_jinja = (prof.family == "custom-jinja" || prof.family == "embedded-jinja") ||
                           (!is_qwen38 && !is_minicpm5 && !is_legacy_qwen4 && !is_nemochonk);
    if (use_jinja && !prof.effective_tmpl.empty()) {
        const Json * j_msgs = req.get("messages");
        Json empty_msgs = Json::make_arr();
        const Json & orig_msgs = (j_msgs && j_msgs->is_arr()) ? *j_msgs : empty_msgs;

        // If native vision is enabled and any message contains image parts, decode + preprocess them and
        // emit canonical <|vision_start|><|image_pad|><|vision_end|> markers before Jinja rendering!
        bool has_vis_parts = false;
        if (vision_enabled) {
            for (const auto & m : orig_msgs.arr) {
                if (!m.is_obj()) continue;
                const Json * c = m.get("content");
                if (!c || !c->is_arr()) continue;
                for (const auto & part : c->arr) {
                    std::string tmp_url;
                    if (extract_image_url_from_part(part, tmp_url)) { has_vis_parts = true; break; }
                }
                if (has_vis_parts) break;
            }
        }

        Json clean_msgs;
        if (has_vis_parts) {
            clean_msgs = orig_msgs;
            const int max_px = vision_max_pixels();
            for (auto & m : clean_msgs.arr) {
                if (!m.is_obj()) continue;
                const Json * c = m.get("content");
                if (!c || !c->is_arr()) continue;
                Json new_c = Json::make_arr();
                new_c.arr.reserve(c->arr.size());
                for (const auto & part : c->arr) {
                    std::string img_url;
                    if (extract_image_url_from_part(part, img_url)) {
                        VisionImageRGB rgb;
                        std::string derr;
                        if (!decode_image_url(img_url, rgb, derr)) {
                            res.vision_error = "Failed to decode image: " + derr;
                            return res;
                        }
                        PendingVisionImage pvi;
                        pvi.hash = rgb.hash;
                        if (g_vis_cache.lookup(rgb.hash, pvi.grid_t, pvi.grid_h, pvi.grid_w, pvi.cached_embeds_bf16)) {
                            pvi.n_tokens   = (pvi.grid_t * pvi.grid_h * pvi.grid_w) / 4;
                            pvi.from_cache = true;
                        } else {
                            if (!preprocess_ling33_image(rgb, 4096, max_px, pvi.patches, derr)) {
                                res.vision_error = "Failed to preprocess image: " + derr;
                                return res;
                            }
                            pvi.grid_t     = pvi.patches.grid_t;
                            pvi.grid_h     = pvi.patches.grid_h;
                            pvi.grid_w     = pvi.patches.grid_w;
                            pvi.n_tokens   = pvi.patches.n_vis_tokens;
                            pvi.from_cache = false;
                        }
                        res.vision_images.push_back(std::move(pvi));
                        Json marker = Json::make_obj();
                        marker.set("type", Json::make_str("text"));
                        marker.set("text", Json::make_str("<|vision_start|><|image_pad|><|vision_end|>"));
                        new_c.arr.push_back(std::move(marker));
                    } else {
                        new_c.arr.push_back(part);
                    }
                }
                m.set("content", std::move(new_c));
            }
        }
        const Json & msgs_ref = has_vis_parts ? clean_msgs : orig_msgs;

        Json extra_kw = Json::make_obj();
        if (const Json * ctk = req.get("chat_template_kwargs"); ctk && ctk->is_obj()) {
            extra_kw = *ctk;
        }
        if (const Json * je = req.get("enable_thinking"); je && !extra_kw.get("enable_thinking")) {
            extra_kw.set("enable_thinking", *je);
        }
        if (const Json * jr = req.get("reasoning_effort"); jr && !extra_kw.get("reasoning_effort")) {
            extra_kw.set("reasoning_effort", *jr);
            if (jr->is_str() && !extra_kw.get("enable_thinking")) {
                if (jr->sval == "none" || jr->sval == "off") {
                    extra_kw.set("enable_thinking", Json::make_bool(false));
                } else if (prof.effective_tmpl.find("enable_thinking") != std::string::npos &&
                           prof.effective_tmpl.find("reasoning_effort") == std::string::npos) {
                    extra_kw.set("enable_thinking", Json::make_bool(true));
                }
            }
        } else if (const Json * jro = req.get("reasoning"); jro && jro->is_obj() && !extra_kw.get("reasoning_effort")) {
            if (const Json * jeff = jro->get("effort"); jeff && jeff->is_str()) {
                extra_kw.set("reasoning_effort", *jeff);
                if (!extra_kw.get("enable_thinking")) {
                    if (jeff->sval == "none" || jeff->sval == "off") {
                        extra_kw.set("enable_thinking", Json::make_bool(false));
                    } else if (prof.effective_tmpl.find("enable_thinking") != std::string::npos &&
                               prof.effective_tmpl.find("reasoning_effort") == std::string::npos) {
                        extra_kw.set("enable_thinking", Json::make_bool(true));
                    }
                }
            }
        }

        const std::string bos_str = (cfg.bos_token_id >= 0 && (size_t) cfg.bos_token_id < tok.id_to_token.size())
                                        ? tok.id_to_token[(size_t) cfg.bos_token_id] : "";
        const std::string eos_str = (cfg.eos_token_id >= 0 && (size_t) cfg.eos_token_id < tok.id_to_token.size())
                                        ? tok.id_to_token[(size_t) cfg.eos_token_id] : "";

        JinjaRenderResult jres = render_chat_template(
            prof.effective_tmpl, msgs_ref, req.get("tools"), /*add_generation_prompt=*/(!continue_final && add_gen_prompt),
            bos_str, eos_str, &extra_kw);
        if (jres.ok) {
            if (continue_final) {
                // Strip trailing assistant end-of-turn delimiter so generation continues the partial assistant reply.
                static const char * kEotSuf[] = {
                    "<|im_end|>\n", "<|im_end|>", "<|eot_id|>", "<end_of_turn>\n", "<end_of_turn>",
                    "<turn|>\n", "<turn|>", "<|role_end|>\n", "<|role_end|>", "</s>\n", "</s>", "<|endoftext|>\n", "<|endoftext|>",
                };
                bool stripped = false;
                for (const char * suf : kEotSuf) {
                    const size_t slen = std::strlen(suf);
                    if (jres.text.size() >= slen && jres.text.compare(jres.text.size() - slen, slen, suf) == 0) {
                        jres.text.resize(jres.text.size() - slen);
                        stripped = true;
                        break;
                    }
                }
                if (!stripped && !eos_str.empty() && jres.text.size() >= eos_str.size() &&
                    jres.text.compare(jres.text.size() - eos_str.size(), eos_str.size(), eos_str) == 0) {
                    jres.text.resize(jres.text.size() - eos_str.size());
                }
                jres.thinking_open = false;
            }
            if (cfg.add_bos && cfg.bos_token_id >= 0 &&
                (bos_str.empty() || jres.text.compare(0, bos_str.size(), bos_str) != 0)) {
                res.tokens.push_back(cfg.bos_token_id);
            }
            auto ids = tok.encode(jres.text, false, /*parse_special=*/true);
            if (!res.vision_images.empty()) {
                int32_t id_img_pad   = tok.find_token_id("<|image_pad|>");
                int32_t id_vis_start = tok.find_token_id("<|vision_start|>");
                if (id_img_pad < 0) id_img_pad = 157157;
                size_t img_i = 0;
                for (size_t k = 0; k < ids.size(); ++k) {
                    const bool prev_ok = (id_vis_start < 0) || (k > 0 && ids[k - 1] == id_vis_start);
                    if (ids[k] == id_img_pad && prev_ok && img_i < res.vision_images.size()) {
                        const auto & pvi = res.vision_images[img_i++];
                        VisionPromptSpan sp;
                        sp.start_pos = (int) res.tokens.size();
                        sp.grid_t    = pvi.grid_t;
                        sp.grid_h    = pvi.grid_h;
                        sp.grid_w    = pvi.grid_w;
                        sp.n_tokens  = pvi.n_tokens;
                        sp.hash      = pvi.hash;
                        res.vision_spans.push_back(sp);
                        for (int vi = 0; vi < pvi.n_tokens; ++vi) {
                            res.tokens.push_back(make_vision_syn_token_id(pvi.hash, vi));
                        }
                    } else {
                        res.tokens.push_back(ids[k]);
                    }
                }
            } else {
                res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
            }
            res.thinking_active  = jres.thinking_open;
            const bool closed_empty_think =
                (!prof.think_end.empty() && jres.text.size() >= prof.think_end.size() &&
                 jres.text.compare(jres.text.size() - prof.think_end.size(), prof.think_end.size(), prof.think_end) == 0);
            const bool explicit_no_think = (extra_kw.get("enable_thinking") && extra_kw.get("enable_thinking")->is_bool() &&
                                            !extra_kw.get("enable_thinking")->bval);
            res.thinking_allowed = res.thinking_active || (!closed_empty_think && !explicit_no_think);

            // Locate end of leading system+tools turn for 0.15ms multi-turn KV prefix checkpointing.
            static const char * kTurnEnds[] = { "<|im_end|>\n", "<|eot_id|>", "<end_of_turn>\n", "<turn|>\n", "<|role_end|>", "[/AVAILABLE_TOOLS]", "<|user|>", "<\xef\xbd\x9c" "User\xef\xbd\x9c>" };
            for (const char * te : kTurnEnds) {
                size_t p = jres.text.find(te);
                if (p != std::string::npos) {
                    const size_t cut = p + std::strlen(te);
                    if (cut > 64 && cut < jres.text.size() &&
                        jres.text.find("<|image_pad|>", 0) >= cut) {
                        auto pfx_ids = tok.encode(jres.text.substr(0, cut), false, /*parse_special=*/true);
                        const int base_off = (cfg.add_bos && cfg.bos_token_id >= 0 &&
                                              (bos_str.empty() || jres.text.compare(0, bos_str.size(), bos_str) != 0)) ? 1 : 0;
                        const int plen = base_off + (int) pfx_ids.size();
                        if (plen > 32 && plen < (int) res.tokens.size()) {
                            res.prefix_ckpt_len = plen;
                        }
                    }
                    break;
                }
            }
            return res;
        }
        std::fprintf(stderr, "rocmfpx: Jinja chat_template render error (%s) — falling back to built-in preset\n",
                     jres.error.c_str());
    }

    const int32_t id_im_start  = tok.find_token_id("<|im_start|>");
    const int32_t id_im_end    = tok.find_token_id("<|im_end|>");
    const int32_t id_think_s   = tok.find_token_id("<think>");
    const int32_t id_think_e   = tok.find_token_id("</think>");
    const int32_t id_tc_s      = tok.find_token_id("<tool_call>");
    const int32_t id_tc_e      = tok.find_token_id("</tool_call>");

    auto push_text = [&](const std::string & s, bool allow_special = false) {
        if (s.empty()) return;
        auto ids = tok.encode(s, false, allow_special);
        res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
    };
    auto push_ctrl = [&](int32_t id, const char * fallback) {
        if (id >= 0) res.tokens.push_back(id);
        else push_text(fallback, true);
    };

    if (cfg.add_bos && cfg.bos_token_id >= 0) {
        res.tokens.push_back(cfg.bos_token_id);
    }

    // Resolve enable_thinking & reasoning_effort (checking top-level, reasoning.effort, and chat_template_kwargs).
    const Json * ctk = req.get("chat_template_kwargs");
    const Json * j_et = (ctk && ctk->is_obj() && ctk->get("enable_thinking")) ? ctk->get("enable_thinking")
                                                                              : req.get("enable_thinking");
    const Json * j_re = (ctk && ctk->is_obj() && ctk->get("reasoning_effort")) ? ctk->get("reasoning_effort")
                                                                               : req.get("reasoning_effort");
    if (!j_re) {
        if (const Json * jro = req.get("reasoning"); jro && jro->is_obj()) j_re = jro->get("effort");
    }
    bool preserve_thinking = true;
    if (ctk && ctk->is_obj() && ctk->get("preserve_thinking") && ctk->get("preserve_thinking")->is_bool()) {
        preserve_thinking = ctk->get("preserve_thinking")->bval;
    }

    std::string effort = is_qwen38 ? "xhigh" : "high";
    if (j_re && j_re->is_str() && !j_re->sval.empty()) {
        effort = j_re->sval;
        if (is_qwen38) {
            if (effort == "high") effort = "xhigh";
            if (effort == "none") effort = "off";
            if (effort != "xhigh" && effort != "medium" && effort != "low" && effort != "off") effort = "xhigh";
        } else {
            if (effort == "medium") effort = "high";
            if (effort == "none")   effort = "off";
        }
    }
    if (j_et && j_et->is_bool()) {
        if (!j_et->bval) effort = "off";
        else if (effort == "off") effort = is_qwen38 ? "xhigh" : "high";
    }
    res.thinking_active  = (effort != "off");
    res.thinking_allowed = res.thinking_active;

    if (is_qwen38) {
        // Exact official Qwen3.8-Flash-Next (qwen4exp) GGUF tokenizer.chat_template!
        const std::string tools_str = render_tools_block(req.get("tools"), res.param_types, /*is_minicpm5=*/false, /*is_qwen38=*/true);
        std::vector<const Json *> msgs;
        if (const Json * j_msgs = req.get("messages"); j_msgs && j_msgs->is_arr()) {
            for (const auto & m : j_msgs->arr) {
                if (m.is_obj()) msgs.push_back(&m);
            }
        }

        // Merge leading system/developer messages into one system block.
        size_t num_sys = 0;
        std::string merged_system;
        while (num_sys < msgs.size()) {
            const std::string r = msgs[num_sys]->str_or("role");
            if (r != "system" && r != "developer") break;
            const std::string sc = trim_ws(render_content_field(msgs[num_sys]->get("content")));
            if (!sc.empty()) {
                if (!merged_system.empty()) merged_system.push_back('\n');
                merged_system += sc;
            }
            ++num_sys;
        }

        std::string reasoning_instr;
        if (res.thinking_active) {
            if (effort == "xhigh") {
                reasoning_instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            } else if (effort == "low") {
                reasoning_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
            // effort == "medium" intentionally leaves reasoning_instr empty per official template!
        }

        if (!tools_str.empty() || !merged_system.empty() || !reasoning_instr.empty()) {
            push_ctrl(id_im_start, "<|im_start|>");
            std::string sys_body = "system\n";
            if (!tools_str.empty()) {
                if (!reasoning_instr.empty()) sys_body += reasoning_instr + "\n\n";
                sys_body += tools_str;
                if (!merged_system.empty()) sys_body += "\n\n" + merged_system;
            } else if (!merged_system.empty()) {
                if (!reasoning_instr.empty()) sys_body += reasoning_instr + "\n\n";
                sys_body += merged_system;
            } else {
                sys_body += reasoning_instr;
            }
            push_text(sys_body, false);
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        }
        res.prefix_ckpt_len = (int) res.tokens.size();

        int last_query_idx = (int) msgs.size() - 1;
        for (int i = (int) msgs.size() - 1; i >= (int) num_sys; --i) {
            if (msgs[(size_t) i]->str_or("role") == "user") {
                const std::string c = trim_ws(render_content_field(msgs[(size_t) i]->get("content")));
                const bool is_tr = (c.size() >= 31 && c.compare(0, 15, "<tool_response>") == 0 &&
                                    c.compare(c.size() - 16, 16, "</tool_response>") == 0);
                if (!is_tr) {
                    last_query_idx = i;
                    break;
                }
            }
        }

        for (size_t i = num_sys; i < msgs.size(); ++i) {
            const Json & m = *msgs[i];
            std::string role = m.str_or("role");
            if (role == "developer") role = "system";
            const std::string content = trim_ws(render_content_field(m.get("content")));

            if (role == "user" || role == "system") {
                push_ctrl(id_im_start, "<|im_start|>");
                push_text(role + "\n" + content, false);
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
            } else if (role == "assistant") {
                std::string reasoning;
                if (const Json * rc = m.get("reasoning_content")) reasoning = trim_ws(render_content_field(rc));
                else if (const Json * r = m.get("reasoning"))     reasoning = trim_ws(render_content_field(r));

                push_ctrl(id_im_start, "<|im_start|>");
                push_text("assistant\n", false);
                if (preserve_thinking || (int) i > last_query_idx) {
                    push_ctrl(id_think_s, "<think>");
                    push_text("\n" + reasoning + "\n", false);
                    push_ctrl(id_think_e, "</think>");
                    push_text("\n\n" + content, false);
                } else {
                    push_text(content, false);
                }

                if (const Json * tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (size_t ti = 0; ti < tcs->arr.size(); ++ti) {
                        const Json & tc = tcs->arr[ti];
                        if (!tc.is_obj()) continue;
                        const Json * fn = tc.get("function");
                        const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                        const Json * jargs = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                        Json parsed_args;
                        const Json * args_obj = nullptr;
                        if (jargs && jargs->is_obj()) {
                            args_obj = jargs;
                        } else if (jargs && jargs->is_str() && !trim_ws(jargs->sval).empty()) {
                            JsonParser jp(jargs->sval);
                            if (jp.parse(parsed_args) && parsed_args.is_obj()) args_obj = &parsed_args;
                        }
                        if (ti == 0 && !content.empty()) push_text("\n\n", false);
                        else if (ti > 0)                 push_text("\n", false);
                        push_ctrl(id_tc_s, "<tool_call>");
                        std::string body = "\n<function=" + name + ">\n";
                        if (args_obj) {
                            for (size_t k = 0; k < args_obj->keys.size(); ++k) {
                                body += "<parameter=" + args_obj->keys[k] + ">\n";
                                body += args_obj->vals[k].is_str() ? args_obj->vals[k].sval : json_dump(args_obj->vals[k]);
                                body += "\n</parameter>\n";
                            }
                        }
                        body += "</function>\n";
                        push_text(body, false);
                        push_ctrl(id_tc_e, "</tool_call>");
                    }
                }
                if (continue_final && i + 1 == msgs.size()) {
                    res.thinking_active = false;
                    return res;
                }
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
            } else if (role == "tool") {
                const bool first_in_run = (i == num_sys || msgs[i - 1]->str_or("role") != "tool");
                const bool last_in_run  = (i + 1 == msgs.size() || msgs[i + 1]->str_or("role") != "tool");
                if (first_in_run) {
                    push_ctrl(id_im_start, "<|im_start|>");
                    push_text("user", false);
                }
                push_text("\n<tool_response>\n" + content + "\n</tool_response>", false);
                if (last_in_run) {
                    push_ctrl(id_im_end, "<|im_end|>");
                    push_text("\n", false);
                }
            }
        }

        push_ctrl(id_im_start, "<|im_start|>");
        push_text("assistant\n", false);
        push_ctrl(id_think_s, "<think>");
        if (res.thinking_active) {
            push_text("\n", false);
        } else {
            push_text("\n\n", false);
            push_ctrl(id_think_e, "</think>");
            push_text("\n\n", false);
        }
        return res;
    }

    if (is_minicpm5) {
        // Official MiniCPM5-15B-A2.5B chat & XML tool-calling template (exact match to GGUF tokenizer.chat_template!)
        const std::string tools_str = render_tools_block(req.get("tools"), res.param_types, /*is_minicpm5=*/true);
        std::vector<const Json *> msgs;
        if (const Json * j_msgs = req.get("messages"); j_msgs && j_msgs->is_arr()) {
            for (const auto & m : j_msgs->arr) {
                if (m.is_obj()) msgs.push_back(&m);
            }
        }

        size_t start_idx = 0;
        const bool first_is_sys = !msgs.empty() && (msgs[0]->str_or("role") == "system" || msgs[0]->str_or("role") == "developer");
        if (!tools_str.empty() || first_is_sys) {
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("system\n", false);
            if (first_is_sys) {
                std::string sc = render_content_field(msgs[0]->get("content"));
                if (!tools_str.empty()) {
                    const size_t sep = sc.find("<tool_def_sep>");
                    if (sep != std::string::npos) {
                        push_text(sc.substr(0, sep), false);
                        push_text(tools_str, true);
                        push_text(sc.substr(sep + 14), false);
                    } else {
                        push_text(sc + "\n\n", false);
                        push_text(tools_str, true);
                    }
                } else {
                    push_text(sc, false);
                }
                start_idx = 1;
            } else {
                push_text(tools_str, true);
            }
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        }
        res.prefix_ckpt_len = (int) res.tokens.size();

        const int32_t id_tr_s = tok.find_token_id("<tool_response>");
        const int32_t id_tr_e = tok.find_token_id("</tool_response>");
        const int32_t id_fn_s = tok.find_token_id("<function");
        const int32_t id_fn_e = tok.find_token_id("</function>");
        const int32_t id_pm_s = tok.find_token_id("<param");
        const int32_t id_pm_e = tok.find_token_id("</param>");

        bool in_leading_system = true;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const Json & m = *msgs[i];
            std::string role = m.str_or("role");
            if (role == "developer") role = "system";

            if (role == "user" || role == "system") {
                if (role != "system") in_leading_system = false;
                push_ctrl(id_im_start, "<|im_start|>");
                push_text(role + "\n", false);
                push_text(render_content_field(m.get("content")), false);
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
                if (in_leading_system) res.prefix_ckpt_len = (int) res.tokens.size();
            } else if (role == "assistant") {
                in_leading_system = false;
                std::string reasoning;
                if (const Json * rc = m.get("reasoning_content")) reasoning = render_content_field(rc);
                else if (const Json * r = m.get("reasoning"))     reasoning = render_content_field(r);
                while (!reasoning.empty() && reasoning.front() == '\n') reasoning.erase(reasoning.begin());
                while (!reasoning.empty() && reasoning.back() == '\n')  reasoning.pop_back();
                std::string content = render_content_field(m.get("content"));
                while (!content.empty() && content.front() == '\n') content.erase(content.begin());

                push_ctrl(id_im_start, "<|im_start|>");
                push_text("assistant\n", false);
                push_ctrl(id_think_s, "<think>");
                if (!reasoning.empty()) {
                    push_text("\n" + reasoning + "\n", false);
                } else {
                    push_text("\n\n", false);
                }
                push_ctrl(id_think_e, "</think>");
                push_text("\n\n", false);
                if (!content.empty()) push_text(content, false);

                if (const Json * tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (size_t ti = 0; ti < tcs->arr.size(); ++ti) {
                        const Json & tc = tcs->arr[ti];
                        if (!tc.is_obj()) continue;
                        if ((ti == 0 && !content.empty()) || ti > 0) push_text("\n", false);
                        const Json * fn = tc.get("function");
                        const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                        const Json * jargs = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                        Json parsed_args;
                        const Json * args_obj = nullptr;
                        if (jargs && jargs->is_obj()) {
                            args_obj = jargs;
                        } else if (jargs && jargs->is_str() && !trim_ws(jargs->sval).empty()) {
                            JsonParser jp(jargs->sval);
                            if (jp.parse(parsed_args) && parsed_args.is_obj()) args_obj = &parsed_args;
                        }
                        push_ctrl(id_fn_s, "<function");
                        push_text(" name=\"" + name + "\">", false);
                        if (args_obj) {
                            for (size_t k = 0; k < args_obj->keys.size(); ++k) {
                                const std::string val_str = args_obj->vals[k].is_str()
                                    ? args_obj->vals[k].sval : json_dump(args_obj->vals[k]);
                                push_ctrl(id_pm_s, "<param");
                                push_text(" name=\"" + args_obj->keys[k] + "\">", false);
                                if (val_str.find('<') != std::string::npos || val_str.find('&') != std::string::npos ||
                                    val_str.find('\n') != std::string::npos) {
                                    push_text("<![CDATA[" + val_str + "]]>", false);
                                } else {
                                    push_text(val_str, false);
                                }
                                push_ctrl(id_pm_e, "</param>");
                            }
                        }
                        push_ctrl(id_fn_e, "</function>");
                    }
                }
                if (continue_final && i + 1 == msgs.size()) {
                    res.thinking_active = false;
                    return res;
                }
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
            } else if (role == "tool") {
                in_leading_system = false;
                const bool first_in_run = (i == start_idx || msgs[i - 1]->str_or("role") != "tool");
                const bool last_in_run  = (i + 1 == msgs.size() || msgs[i + 1]->str_or("role") != "tool");
                if (first_in_run) {
                    push_ctrl(id_im_start, "<|im_start|>");
                    push_text("user", false);
                }
                push_text("\n", false);
                push_ctrl(id_tr_s, "<tool_response>");
                push_text("\n" + render_content_field(m.get("content")) + "\n", false);
                push_ctrl(id_tr_e, "</tool_response>");
                if (last_in_run) {
                    push_ctrl(id_im_end, "<|im_end|>");
                    push_text("\n", false);
                }
            }
        }

        push_ctrl(id_im_start, "<|im_start|>");
        push_text("assistant\n", false);
        push_ctrl(id_think_s, "<think>");
        if (res.thinking_active) {
            push_text("\n", false);
        } else {
            push_text("\n\n", false);
            push_ctrl(id_think_e, "</think>");
            push_text("\n\n", false);
        }
        return res;
    }

    // 1. Qwen4 System Preamble + Tools Block
    const std::string tools_str = render_tools_block(req.get("tools"), res.param_types);
    push_ctrl(id_im_start, "<|im_start|>");
    std::string sys_pre = "system\nReasoning effort is set to " + effort + ".";
    if (!tools_str.empty()) {
        sys_pre += "\n\n" + tools_str;
    }
    push_text(sys_pre, false);
    push_ctrl(id_im_end, "<|im_end|>");
    push_text("\n", false);

    // 2. Gather & sort contiguous tool responses by matching tool_call_id order from preceding assistant turn.
    std::vector<const Json *> ordered_msgs;
    const Json * j_msgs = req.get("messages");
    if (j_msgs && j_msgs->is_arr()) {
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; const Json * msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;
        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool & a, const PendingTool & b) { return a.pos < b.pos; });
            }
            for (const auto & p : pending) ordered_msgs.push_back(p.msg);
            pending.clear();
            unresolved = false;
        };
        for (const auto & m : j_msgs->arr) {
            if (!m.is_obj()) continue;
            const std::string role = m.str_or("role");
            if (role != "tool") {
                flush_pending();
                if (role == "assistant") {
                    call_ids.clear();
                    const Json * tcs = m.get("tool_calls");
                    if (tcs && tcs->is_arr()) {
                        for (const auto & c : tcs->arr) {
                            if (c.is_obj() && c.get("id") && c.get("id")->is_str()) {
                                call_ids.push_back(c.get("id")->sval);
                            }
                        }
                    }
                }
                ordered_msgs.push_back(&m);
            } else {
                const std::string cid = m.str_or("tool_call_id");
                int match_pos = -1;
                if (!cid.empty()) {
                    for (size_t i = 0; i < call_ids.size(); ++i) {
                        if (call_ids[i] == cid) { match_pos = (int) i; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({ match_pos, &m });
            }
        }
        flush_pending();
    }

    int last_user_idx = -1;
    if (!preserve_thinking) {
        for (int i = 0; i < (int) ordered_msgs.size(); ++i) {
            if (ordered_msgs[(size_t) i]->str_or("role") == "user") last_user_idx = i;
        }
    }

    // 3. Render every message (saving prefix_ckpt_len right after leading system/developer messages!)
    bool in_leading_system = true;
    res.prefix_ckpt_len = (int) res.tokens.size();

    for (int idx = 0; idx < (int) ordered_msgs.size(); ++idx) {
        const Json & m = *ordered_msgs[(size_t) idx];
        std::string role = m.str_or("role");
        if (role == "developer") role = "system";

        if (role == "system" || role == "user") {
            if (role != "system") in_leading_system = false;
            push_ctrl(id_im_start, "<|im_start|>");
            push_text(role + "\n", false);
            push_text(render_content_field(m.get("content")), false);
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
            if (in_leading_system) res.prefix_ckpt_len = (int) res.tokens.size();
        } else if (role == "assistant") {
            in_leading_system = false;
            std::string reasoning;
            if (preserve_thinking || idx >= last_user_idx) {
                if (const Json * rc = m.get("reasoning_content")) reasoning = trim_ws(render_content_field(rc));
                else if (const Json * r = m.get("reasoning"))     reasoning = trim_ws(render_content_field(r));
            }
            const std::string content = trim_ws(render_content_field(m.get("content")));
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("assistant\n", false);
            push_ctrl(id_think_s, "<think>");
            push_text(reasoning, false);
            push_ctrl(id_think_e, "</think>");
            push_text(content, false);

            const Json * tcs = m.get("tool_calls");
            if (tcs && tcs->is_arr()) {
                for (const auto & tc : tcs->arr) {
                    if (!tc.is_obj()) continue;
                    const Json * fn = tc.get("function");
                    const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                    const Json * jargs = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                    Json parsed_args;
                    const Json * args_obj = nullptr;
                    if (jargs && jargs->is_obj()) {
                        args_obj = jargs;
                    } else if (jargs && jargs->is_str() && !trim_ws(jargs->sval).empty()) {
                        JsonParser jp(jargs->sval);
                        if (jp.parse(parsed_args) && parsed_args.is_obj()) args_obj = &parsed_args;
                    }
                    push_ctrl(id_tc_s, "<tool_call>");
                    std::string body = "\n<function=" + name + ">\n";
                    if (args_obj) {
                        for (size_t i = 0; i < args_obj->keys.size(); ++i) {
                            body += "<parameter=" + args_obj->keys[i] + ">\n";
                            body += args_obj->vals[i].is_str() ? args_obj->vals[i].sval : json_dump(args_obj->vals[i]);
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    push_text(body, false);
                    push_ctrl(id_tc_e, "</tool_call>");
                }
            }
            if (continue_final && idx + 1 == (int) ordered_msgs.size()) {
                res.thinking_active = false;
                return res;
            }
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        } else if (role == "tool") {
            in_leading_system = false;
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("tool\n", false);
            push_text(render_content_field(m.get("content")) + "\n", false);
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        }
    }

    // 4. Generation prompt
    push_ctrl(id_im_start, "<|im_start|>");
    push_text("assistant\n", false);
    push_ctrl(id_think_s, "<think>");
    if (!res.thinking_active) {
        push_ctrl(id_think_e, "</think>");
    }
    return res;
}

// ============================================================================================================
// 3. Real-Time Streaming Parser (UTF-8 safe + <think> reasoning + Qwen4 XML & JSON <tool_call> parser!)
// ============================================================================================================
struct ParsedToolCall {
    int         index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolCallDelta {
    int         index = 0;
    std::string id;        // populated when is_start == true
    std::string name;      // populated when is_start == true
    std::string arguments; // incremental JSON arguments fragment
    bool        is_start = false;
};

size_t utf8_complete_prefix_len(const std::string & s) {
    if (s.empty()) return 0;
    // Scan at most the last 3 bytes to see if an incomplete multibyte UTF-8 sequence trails at the end.
    size_t n = s.size();
    size_t check = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check; ++back) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0x80u) == 0) return n; // ASCII at end -> complete
        if ((c & 0xC0u) == 0xC0u) {
            size_t need = 1;
            if ((c & 0xE0u) == 0xC0u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u) need = 4;
            return (back < need) ? (n - back) : n;
        }
    }
    return n;
}

// Returns length of longest suffix of `s` that is a proper prefix of `tag` (so tags never leak across deltas!).
size_t partial_tag_suffix(const std::string & s, const std::string & tag) {
    const size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

std::string next_tool_call_id(int call_index) {
    static std::atomic<uint64_t> seq{0};
    char id_buf[80];
    std::snprintf(id_buf, sizeof(id_buf), "call_rocmfpx_%lld_%llu_%d",
                  (long long) unix_now_s(), (unsigned long long) ++seq, call_index);
    return id_buf;
}

bool parse_tool_call_block(const std::string & raw,
                           const ParamTypeMap & param_types,
                           int call_index,
                           ParsedToolCall & out) {
    const std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return false;

    out.index = call_index;
    out.id    = next_tool_call_id(call_index);

    // Format 1: Official Qwen4 XML format:
    //   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
    const std::string fn_tag = "<function=";
    size_t fpos = trimmed.find(fn_tag);
    if (fpos != std::string::npos) {
        size_t name_beg = fpos + fn_tag.size();
        size_t name_end = trimmed.find('>', name_beg);
        if (name_end == std::string::npos) return false;
        out.name = trim_ws(trimmed.substr(name_beg, name_end - name_beg));
        if (out.name.empty()) return false;

        size_t body_end = trimmed.rfind("</function>");
        if (body_end == std::string::npos || body_end < name_end) body_end = trimmed.size();
        const std::string body = trimmed.substr(name_end + 1, body_end - (name_end + 1));

        Json args = Json::make_obj();
        const std::string p_tag = "<parameter=";
        const std::string p_end_tag = "</parameter>";
        size_t cur = 0;
        while (true) {
            size_t pb = body.find(p_tag, cur);
            if (pb == std::string::npos) break;
            size_t k_beg = pb + p_tag.size();
            size_t k_end = body.find('>', k_beg);
            if (k_end == std::string::npos) break;
            const std::string key = trim_ws(body.substr(k_beg, k_end - k_beg));
            size_t v_beg = k_end + 1;
            size_t v_end = body.find(p_end_tag, v_beg);
            if (v_end == std::string::npos) v_end = body.size();
            std::string val = body.substr(v_beg, v_end - v_beg);
            // Strip exactly the single template newline after <parameter=...> and before </parameter>
            if (!val.empty() && val.front() == '\n') val.erase(val.begin());
            if (!val.empty() && val.back() == '\n')  val.pop_back();

            // Schema-aware JSON typing so string params stay strings and int/bool/object/array parse cleanly!
            std::string expected_type = "string";
            auto fit = param_types.find(out.name);
            if (fit != param_types.end()) {
                auto pit = fit->second.find(key);
                if (pit != fit->second.end()) expected_type = pit->second;
            }
            if (expected_type != "string") {
                Json parsed_v;
                if (parse_json_or_py_literal(val, parsed_v)) {
                    args.set(key, std::move(parsed_v));
                } else {
                    args.set(key, Json::make_str(val));
                }
            } else {
                args.set(key, Json::make_str(val));
            }
            cur = (v_end < body.size()) ? (v_end + p_end_tag.size()) : body.size();
        }
        out.arguments_json = json_dump(args);
        return true;
    }

    // Format 1b: Official MiniCPM5 XML format:
    //   <function name="NAME"><param name="KEY">VALUE</param></function> (optional <![CDATA[...]]>)
    const std::string mc_fn_tag = "<function name=\"";
    size_t mc_fpos = trimmed.find(mc_fn_tag);
    if (mc_fpos != std::string::npos) {
        size_t nb = mc_fpos + mc_fn_tag.size();
        size_t ne = trimmed.find('"', nb);
        if (ne == std::string::npos) return false;
        out.name = trim_ws(trimmed.substr(nb, ne - nb));
        if (out.name.empty()) return false;
        size_t gt = trimmed.find('>', ne);
        if (gt == std::string::npos) return false;
        size_t body_end = trimmed.rfind("</function>");
        if (body_end == std::string::npos || body_end < gt) body_end = trimmed.size();
        const std::string body = trimmed.substr(gt + 1, body_end - (gt + 1));

        Json args = Json::make_obj();
        const std::string pm_tag = "<param name=\"";
        const std::string pm_end = "</param>";
        size_t cur = 0;
        while (true) {
            size_t pb = body.find(pm_tag, cur);
            if (pb == std::string::npos) break;
            size_t kb = pb + pm_tag.size();
            size_t ke = body.find('"', kb);
            if (ke == std::string::npos) break;
            const std::string key = trim_ws(body.substr(kb, ke - kb));
            size_t pgt = body.find('>', ke);
            if (pgt == std::string::npos) break;
            size_t vb = pgt + 1;
            size_t ve = body.find(pm_end, vb);
            if (ve == std::string::npos) ve = body.size();
            std::string val = body.substr(vb, ve - vb);
            // Unwrap optional <![CDATA[...]]> block
            if (val.size() >= 12 && val.compare(0, 9, "<![CDATA[") == 0 && val.compare(val.size() - 3, 3, "]]>") == 0) {
                val = val.substr(9, val.size() - 12);
            }

            std::string expected_type = "string";
            auto fit = param_types.find(out.name);
            if (fit != param_types.end()) {
                auto pit = fit->second.find(key);
                if (pit != fit->second.end()) expected_type = pit->second;
            }
            if (expected_type != "string") {
                Json parsed_v;
                if (parse_json_or_py_literal(val, parsed_v)) args.set(key, std::move(parsed_v));
                else                                         args.set(key, Json::make_str(val));
            } else {
                args.set(key, Json::make_str(val));
            }
            cur = (ve < body.size()) ? (ve + pm_end.size()) : body.size();
        }
        out.arguments_json = json_dump(args);
        return true;
    }

    // Format 1c: GLM XML format:
    //   NAME\n<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>
    if (trimmed.find("<arg_key>") != std::string::npos) {
        size_t ak = trimmed.find("<arg_key>");
        out.name = trim_ws(trimmed.substr(0, ak));
        if (!out.name.empty()) {
            Json args = Json::make_obj();
            size_t cur = ak;
            while (true) {
                size_t kb = trimmed.find("<arg_key>", cur);
                if (kb == std::string::npos) break;
                kb += 9;
                size_t ke = trimmed.find("</arg_key>", kb);
                if (ke == std::string::npos) break;
                const std::string key = trim_ws(trimmed.substr(kb, ke - kb));
                size_t vb = trimmed.find("<arg_value>", ke + 10);
                if (vb == std::string::npos) break;
                vb += 11;
                size_t ve = trimmed.find("</arg_value>", vb);
                if (ve == std::string::npos) ve = trimmed.size();
                std::string val = trim_ws(trimmed.substr(vb, ve - vb));
                std::string expected_type = "string";
                if (auto fit = param_types.find(out.name); fit != param_types.end()) {
                    if (auto pit = fit->second.find(key); pit != fit->second.end()) expected_type = pit->second;
                }
                if (expected_type != "string") {
                    Json pv;
                    if (parse_json_or_py_literal(val, pv)) args.set(key, std::move(pv));
                    else                                   args.set(key, Json::make_str(val));
                } else {
                    args.set(key, Json::make_str(val));
                }
                cur = (ve < trimmed.size()) ? (ve + 12) : trimmed.size();
            }
            out.arguments_json = json_dump(args);
            return true;
        }
    }

    // Format 1d: DeepSeek tool_call format:
    //   function<｜tool▁sep｜>NAME\n```json\n{...}\n```
    const std::string ds_sep = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>";
    if (size_t sp = trimmed.find(ds_sep); sp != std::string::npos) {
        size_t nb = sp + ds_sep.size();
        size_t nl = trimmed.find('\n', nb);
        out.name = trim_ws(nl == std::string::npos ? trimmed.substr(nb) : trimmed.substr(nb, nl - nb));
        if (!out.name.empty()) {
            std::string body = (nl == std::string::npos) ? "{}" : trim_ws(trimmed.substr(nl + 1));
            if (body.rfind("```json", 0) == 0) body = trim_ws(body.substr(7));
            else if (body.rfind("```", 0) == 0) body = trim_ws(body.substr(3));
            if (body.size() >= 3 && body.compare(body.size() - 3, 3, "```") == 0) {
                body = trim_ws(body.substr(0, body.size() - 3));
            }
            Json jargs;
            JsonParser jp(body);
            out.arguments_json = (jp.parse(jargs) && jargs.is_obj()) ? json_dump(jargs) : "{}";
            return true;
        }
    }

    // Format 1e: Gemma 4 tool_call format:
    //   call:NAME{key1:<|"|>val1<|"|>,key2:123,nested:{a:<|"|>b<|"|>}}
    if (trimmed.rfind("call:", 0) == 0) {
        size_t lb = trimmed.find('{', 5);
        out.name = trim_ws(lb == std::string::npos ? trimmed.substr(5) : trimmed.substr(5, lb - 5));
        if (!out.name.empty()) {
            if (lb == std::string::npos) {
                out.arguments_json = "{}";
                return true;
            }
            size_t rb = trimmed.rfind('}');
            const std::string body = (rb != std::string::npos && rb >= lb) ? trimmed.substr(lb, rb - lb + 1) : trimmed.substr(lb);
            // Convert Gemma 4 custom JSON-like syntax (<|"|> strings + unquoted object keys) -> strict JSON!
            const std::string g4q = "<|\"|>";
            std::string js;
            js.reserve(body.size() + 32);
            size_t i = 0, n = body.size();
            auto is_key_char = [](char c) -> bool {
                return std::isalnum((unsigned char) c) || c == '_' || c == '-' || c == '$';
            };
            while (i < n) {
                if (body.compare(i, g4q.size(), g4q) == 0) {
                    i += g4q.size();
                    size_t endq = body.find(g4q, i);
                    std::string sv = (endq == std::string::npos) ? body.substr(i) : body.substr(i, endq - i);
                    js += json_escape(sv);
                    i = (endq == std::string::npos) ? n : (endq + g4q.size());
                } else if (body[i] == '"') {
                    js.push_back('"');
                    ++i;
                    while (i < n) {
                        char sc = body[i++];
                        js.push_back(sc);
                        if (sc == '\\' && i < n) js.push_back(body[i++]);
                        else if (sc == '"') break;
                    }
                } else if (is_key_char(body[i])) {
                    size_t b = i;
                    while (i < n && is_key_char(body[i])) ++i;
                    size_t sp = i;
                    while (sp < n && std::isspace((unsigned char) body[sp])) ++sp;
                    if (sp < n && body[sp] == ':') {
                        js += json_escape(body.substr(b, i - b));
                    } else {
                        js.append(body, b, i - b);
                    }
                } else {
                    js.push_back(body[i++]);
                }
            }
            Json jargs;
            JsonParser gjp(js);
            out.arguments_json = (gjp.parse(jargs) && jargs.is_obj()) ? json_dump(jargs) : "{}";
            return true;
        }
    }

    // Format 2: Fallback JSON format: {"name": "...", "arguments": {...}} or {"name": "...", "parameters": {...}}
    Json j;
    JsonParser jp(trimmed);
    if (jp.parse(j) && j.is_obj()) {
        out.name = j.str_or("name");
        if (out.name.empty()) return false;
        const Json * a = j.get("arguments");
        if (!a) a = j.get("parameters");
        if (!a || a->is_null()) out.arguments_json = "{}";
        else if (a->is_str())   out.arguments_json = a->sval;
        else                    out.arguments_json = json_dump(*a);
        return true;
    }

    // Format 3: Zero-argument GLM bare identifier (<tool_call>fn_name</tool_call>)
    bool is_bare_ident = !trimmed.empty() && trimmed.size() <= 128;
    for (char c : trimmed) {
        if (!(std::isalnum((unsigned char) c) || c == '_' || c == '-' || c == '.')) {
            is_bare_ident = false;
            break;
        }
    }
    if (is_bare_ident) {
        out.name = trimmed;
        out.arguments_json = "{}";
        return true;
    }
    return false;
}

bool parse_tool_call_blocks(const std::string & raw,
                            const ParamTypeMap & param_types,
                            int start_index,
                            std::vector<ParsedToolCall> & out_list) {
    const std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return false;
    // Handle DeepSeek-V4.1 DSML multi-invoke tool call block:
    //   <｜DSML｜ invoke name="FN">
    //   <｜DSML｜ parameter name="K" string="true|false">VAL</｜DSML｜ parameter>
    //   </｜DSML｜ invoke>
    static const std::string kDsmlMark = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
    if (trimmed.find(kDsmlMark) != std::string::npos) {
        size_t pos = 0;
        int idx = start_index;
        while (pos < trimmed.size()) {
            size_t m = trimmed.find(kDsmlMark, pos);
            if (m == std::string::npos) break;
            // Must be an opening tag '<｜DSML｜ invoke ...' (not '</｜DSML｜ ...')
            if (m == 0 || trimmed[m - 1] != '<') { pos = m + kDsmlMark.size(); continue; }
            size_t p = m + kDsmlMark.size();
            while (p < trimmed.size() && std::isspace((unsigned char) trimmed[p])) ++p;
            if (trimmed.compare(p, 6, "invoke") != 0) { pos = p; continue; }
            p += 6;
            size_t gt = trimmed.find('>', p);
            if (gt == std::string::npos) break;
            const std::string hdr = trimmed.substr(p, gt - p);
            std::string fn_name;
            if (size_t np = hdr.find("name=\""); np != std::string::npos) {
                size_t nb = np + 6;
                size_t ne = hdr.find('"', nb);
                if (ne != std::string::npos) fn_name = trim_ws(hdr.substr(nb, ne - nb));
            }
            // Find matching </｜DSML｜ invoke> (with or without space after DSML｜)
            size_t body_beg = gt + 1;
            size_t scan = body_beg;
            size_t body_end = trimmed.size();
            size_t next_pos = trimmed.size();
            while (scan < trimmed.size()) {
                size_t cm = trimmed.find("</" + kDsmlMark, scan);
                if (cm == std::string::npos) break;
                size_t cp = cm + 2 + kDsmlMark.size();
                while (cp < trimmed.size() && std::isspace((unsigned char) trimmed[cp])) ++cp;
                if (trimmed.compare(cp, 6, "invoke") == 0) {
                    body_end = cm;
                    size_t cgt = trimmed.find('>', cp + 6);
                    next_pos = (cgt == std::string::npos) ? trimmed.size() : (cgt + 1);
                    break;
                }
                scan = cp;
            }
            if (!fn_name.empty()) {
                const std::string ibody = trimmed.substr(body_beg, body_end - body_beg);
                Json args = Json::make_obj();
                size_t pcur = 0;
                while (pcur < ibody.size()) {
                    size_t pm = ibody.find("<" + kDsmlMark, pcur);
                    if (pm == std::string::npos) break;
                    size_t pp = pm + 1 + kDsmlMark.size();
                    while (pp < ibody.size() && std::isspace((unsigned char) ibody[pp])) ++pp;
                    if (ibody.compare(pp, 9, "parameter") != 0) { pcur = pp; continue; }
                    pp += 9;
                    size_t pgt = ibody.find('>', pp);
                    if (pgt == std::string::npos) break;
                    const std::string phdr = ibody.substr(pp, pgt - pp);
                    std::string pkey;
                    if (size_t kn = phdr.find("name=\""); kn != std::string::npos) {
                        size_t kb = kn + 6;
                        size_t ke = phdr.find('"', kb);
                        if (ke != std::string::npos) pkey = trim_ws(phdr.substr(kb, ke - kb));
                    }
                    bool is_str_attr = true;
                    bool has_str_attr = false;
                    if (size_t sn = phdr.find("string=\""); sn != std::string::npos) {
                        size_t sb = sn + 8;
                        size_t se = phdr.find('"', sb);
                        if (se != std::string::npos) {
                            has_str_attr = true;
                            is_str_attr = (trim_ws(phdr.substr(sb, se - sb)) != "false");
                        }
                    }
                    size_t vbeg = pgt + 1;
                    size_t vend = ibody.size();
                    size_t pnext = ibody.size();
                    size_t pscan = vbeg;
                    while (pscan < ibody.size()) {
                        size_t pcm = ibody.find("</" + kDsmlMark, pscan);
                        if (pcm == std::string::npos) break;
                        size_t pcp = pcm + 2 + kDsmlMark.size();
                        while (pcp < ibody.size() && std::isspace((unsigned char) ibody[pcp])) ++pcp;
                        if (ibody.compare(pcp, 9, "parameter") == 0) {
                            vend = pcm;
                            size_t pcgt = ibody.find('>', pcp + 9);
                            pnext = (pcgt == std::string::npos) ? ibody.size() : (pcgt + 1);
                            break;
                        }
                        pscan = pcp;
                    }
                    if (!pkey.empty()) {
                        const std::string raw_val = ibody.substr(vbeg, vend - vbeg);
                        bool parse_as_json = has_str_attr ? !is_str_attr : false;
                        if (!has_str_attr) {
                            auto fit = param_types.find(fn_name);
                            if (fit != param_types.end()) {
                                auto pit = fit->second.find(pkey);
                                if (pit != fit->second.end() && pit->second != "string") parse_as_json = true;
                            }
                        }
                        if (parse_as_json) {
                            Json pv;
                            if (parse_json_or_py_literal(trim_ws(raw_val), pv)) args.set(pkey, std::move(pv));
                            else                                                args.set(pkey, Json::make_str(raw_val));
                        } else {
                            args.set(pkey, Json::make_str(raw_val));
                        }
                    }
                    pcur = pnext;
                }
                ParsedToolCall tc;
                tc.index          = idx;
                tc.id             = next_tool_call_id(idx);
                tc.name           = fn_name;
                tc.arguments_json = json_dump(args);
                out_list.push_back(std::move(tc));
                ++idx;
            }
            pos = next_pos;
        }
        if (!out_list.empty()) return true;
    }

    // Handle Mistral v13/v15 [TOOL_CALLS]name[ARGS]{...} (supports multiple parallel calls!)
    if (trimmed.find("[ARGS]") != std::string::npos) {
        int idx = start_index;
        size_t pos = 0;
        while (pos < trimmed.size()) {
            const size_t ap = trimmed.find("[ARGS]", pos);
            if (ap == std::string::npos) break;
            std::string name = trim_ws(trimmed.substr(pos, ap - pos));
            const std::string pfx = "[TOOL_CALLS]";
            if (name.rfind(pfx, 0) == 0) name = trim_ws(name.substr(pfx.size()));
            const size_t val_start = ap + 6;
            size_t next_tc = trimmed.find("[TOOL_CALLS]", val_start);
            std::string raw_args = trim_ws(trimmed.substr(val_start, (next_tc == std::string::npos) ? std::string::npos : (next_tc - val_start)));
            if (!name.empty()) {
                ParsedToolCall tc;
                tc.index = idx;
                tc.id    = next_tool_call_id(idx);
                tc.name  = name;
                Json parsed;
                if (!raw_args.empty() && parse_json_or_py_literal(raw_args, parsed)) {
                    tc.arguments_json = json_dump(parsed);
                } else {
                    tc.arguments_json = raw_args.empty() ? "{}" : raw_args;
                }
                out_list.push_back(std::move(tc));
                ++idx;
            }
            if (next_tc == std::string::npos) break;
            pos = next_tc + pfx.size();
        }
        if (!out_list.empty()) return true;
    }

    // Handle JSON array of tool calls (e.g. Mistral [TOOL_CALLS][{"name":...}, ...])
    if (trimmed.front() == '[') {
        Json arr;
        JsonParser jp(trimmed);
        if (jp.parse(arr) && arr.is_arr()) {
            int idx = start_index;
            for (const auto & item : arr.arr) {
                if (!item.is_obj()) continue;
                const Json * fn = (item.get("function") && item.get("function")->is_obj()) ? item.get("function") : &item;
                const std::string name = fn->str_or("name");
                if (name.empty()) continue;
                ParsedToolCall tc;
                tc.index = idx;
                tc.id    = next_tool_call_id(idx);
                tc.name  = name;
                const Json * a = fn->get("arguments");
                if (!a) a = fn->get("parameters");
                if (!a || a->is_null()) tc.arguments_json = "{}";
                else if (a->is_str())   tc.arguments_json = a->sval;
                else                    tc.arguments_json = json_dump(*a);
                out_list.push_back(std::move(tc));
                ++idx;
            }
            if (!out_list.empty()) return true;
        }
    }
    ParsedToolCall single;
    if (parse_tool_call_block(trimmed, param_types, start_index, single)) {
        out_list.push_back(std::move(single));
        return true;
    }
    return false;
}

class Qwen4StreamParser {
public:
    enum State { ST_THINK, ST_CONTENT, ST_TOOL_CALL };
    enum ToolState { TS_DETECT, TS_AWAIT_PARAM, TS_PARAM_STR, TS_PARAM_TYPED, TS_CLOSED, TS_JSON_FALLBACK };

    Qwen4StreamParser(bool starts_in_think,
                      int32_t id_think_end, int32_t id_tc_start, int32_t id_tc_end,
                      const ParamTypeMap & param_types,
                      std::function<bool(const std::string &)> on_reasoning,
                      std::function<bool(const std::string &)> on_content,
                      std::function<bool(const ParsedToolCall &)> on_tool_call,
                      std::function<bool(const ToolCallDelta &)> on_tool_delta = nullptr,
                      bool is_minicpm5 = false,
                      const ChatTemplateProfile * prof = nullptr,
                      bool allow_tool_calls = true,
                      bool think_disabled = false)
        : state_(starts_in_think ? ST_THINK : ST_CONTENT),
          id_think_end_(id_think_end),
          id_tc_start_(id_tc_start),
          id_tc_end_(id_tc_end),
          is_minicpm5_(is_minicpm5),
          allow_tool_calls_(allow_tool_calls),
          think_closed_(think_disabled),
          think_start_tag_(prof ? prof->think_start : "<think>"),
          think_end_tag_(prof ? prof->think_end : "</think>"),
          uses_llama_py_(prof && prof->uses_llama_python),
          uses_mistral_tc_(prof && prof->uses_mistral_tc),
          uses_deepseek_tc_(prof && prof->uses_deepseek_tc),
          uses_dsml_tc_(prof && prof->uses_dsml_tc),
          uses_glm_tc_(prof && prof->uses_glm_tc),
          uses_gemma4_tc_(prof && prof->uses_gemma4_tc),
          param_types_(param_types),
          on_reasoning_(std::move(on_reasoning)),
          on_content_(std::move(on_content)),
          on_tool_call_(std::move(on_tool_call)),
          on_tool_delta_(std::move(on_tool_delta)) {}

    bool feed(int32_t tok_id, const std::string & raw_piece) {
        // Handle exact special control tokens first (zero string ambiguity!)
        if (state_ == ST_THINK && id_think_end_ >= 0 && tok_id == id_think_end_) {
            if (!flush_utf8_pending(true)) return false;
            if (!pending_.empty()) {
                if (!emit_reasoning(pending_)) return false;
                pending_.clear();
            }
            state_ = ST_CONTENT;
            think_closed_ = true;
            strip_lead_nl_ = true;
            return true;
        }
        if (allow_tool_calls_ && (state_ == ST_CONTENT || state_ == ST_THINK) && id_tc_start_ >= 0 && tok_id == id_tc_start_) {
            const bool was_think = (state_ == ST_THINK);
            if (!flush_utf8_pending(true)) return false;
            if (!pending_.empty()) {
                if (was_think) {
                    if (!emit_reasoning(pending_)) return false;
                } else {
                    if (!emit_content(pending_)) return false;
                }
                pending_.clear();
            }
            enter_tool_call();
            if (is_minicpm5_) tool_buf_ = "<function";
            return true;
        }
        if (state_ == ST_TOOL_CALL && id_tc_end_ >= 0 && tok_id == id_tc_end_) {
            if (!flush_utf8_pending(true)) return false;
            if (is_minicpm5_) tool_buf_ += "</function>";
            return commit_tool_call();
        }

        utf8_buf_ += raw_piece;
        const size_t ok_len = utf8_complete_prefix_len(utf8_buf_);
        if (ok_len == 0) return true;
        std::string chunk = utf8_buf_.substr(0, ok_len);
        utf8_buf_.erase(0, ok_len);
        return process_text(chunk);
    }

    bool finish(bool truncated = false) {
        if (!utf8_buf_.empty()) {
            std::string rem = std::move(utf8_buf_);
            utf8_buf_.clear();
            if (!process_text(rem)) return false;
        }
        if (state_ == ST_THINK && !pending_.empty()) {
            if (!emit_reasoning(pending_)) return false;
            pending_.clear();
        } else if (state_ == ST_CONTENT && !pending_.empty()) {
            if (!emit_content(pending_)) return false;
            pending_.clear();
        } else if (state_ == ST_TOOL_CALL && (!tool_buf_.empty() || tool_streamed_ || dsml_in_calls_stream_)) {
            if (truncated) {
                // Never synthetically close or commit an unclosed tool call cut off by max_tokens/loop-abort!
                // Leaving it uncommitted and preserving finish_reason="length" prevents coding agents from
                // writing truncated files or executing half-written shell commands with unmatched quotes.
                has_truncated_tool_call_ = true;
                reset_tool_state();
                state_ = ST_CONTENT;
                return true;
            }
            if (dsml_in_calls_stream_ && !tool_streamed_) {
                // One or more DSML invokes already completed and closed cleanly; drop trailing whitespace/unclosed calls wrapper.
                reset_tool_state();
                state_ = ST_CONTENT;
                return true;
            }
            if (!commit_tool_call()) return false;
        }
        return true;
    }

    int  tool_call_count() const { return tool_count_; }
    bool had_truncated_tool_call() const { return has_truncated_tool_call_; }

private:
    void reset_tool_state() {
        tool_buf_.clear();
        tool_state_ = TS_DETECT;
        tool_streamed_ = false;
        dsml_in_calls_stream_ = false;
        tool_param_count_ = 0;
        param_lead_nl_pending_ = false;
        cur_tool_id_.clear();
        cur_tool_name_.clear();
        cur_param_key_.clear();
    }

    void enter_tool_call() {
        state_ = ST_TOOL_CALL;
        active_tc_open_  = is_minicpm5_ ? "<function name=\"" : (uses_gemma4_tc_ ? "<|tool_call>" : "<tool_call>");
        active_tc_close_ = is_minicpm5_ ? "</function>"       : (uses_gemma4_tc_ ? "<tool_call|>" : "</tool_call>");
        reset_tool_state();
    }

    bool emit_tool_args_delta(const std::string & frag) {
        if (frag.empty() || !on_tool_delta_) return true;
        ToolCallDelta d;
        d.index     = tool_count_;
        d.arguments = frag;
        d.is_start  = false;
        return on_tool_delta_(d);
    }

    bool emit_typed_param(const std::string & key, const std::string & val) {
        Json parsed_v;
        const std::string vjson = parse_json_or_py_literal(val, parsed_v) ? json_dump(parsed_v) : json_escape(val);
        std::string frag;
        if (tool_param_count_ > 0) frag.push_back(',');
        frag += json_escape(key);
        frag.push_back(':');
        frag += vjson;
        ++tool_param_count_;
        return emit_tool_args_delta(frag);
    }

    bool flush_utf8_pending(bool force) {
        if (!force || utf8_buf_.empty()) return true;
        std::string rem = std::move(utf8_buf_);
        utf8_buf_.clear();
        return process_text(rem);
    }

    bool emit_reasoning(const std::string & s) {
        if (s.empty()) return true;
        return on_reasoning_ ? on_reasoning_(s) : true;
    }

    bool emit_content(std::string s) {
        if (strip_lead_nl_) {
            size_t k = 0;
            while (k < s.size() && (s[k] == '\n' || s[k] == '\r')) ++k;
            if (k > 0) s.erase(0, k);
            if (!s.empty()) strip_lead_nl_ = false;
        }
        if (s.empty()) return true;
        for (char c : s) {
            if (!std::isspace((unsigned char) c)) { think_closed_ = true; break; }
        }
        return on_content_ ? on_content_(s) : true;
    }

    bool commit_tool_call() {
        if (tool_streamed_) {
            if (tool_state_ == TS_PARAM_STR) {
                std::string tail = tool_buf_;
                if (!dsml_in_calls_stream_) {
                    if (param_lead_nl_pending_ && !tail.empty() && tail.front() == '\n') tail.erase(0, 1);
                    if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                }
                if (!emit_tool_args_delta(json_escape_inner(tail) + "\"")) return false;
            } else if (tool_state_ == TS_PARAM_TYPED) {
                std::string val = tool_buf_;
                if (!dsml_in_calls_stream_) {
                    if (!val.empty() && val.front() == '\n') val.erase(val.begin());
                    if (!val.empty() && val.back() == '\n')  val.pop_back();
                } else {
                    val = trim_ws(val);
                }
                if (!emit_typed_param(cur_param_key_, val)) return false;
            }
            if (!emit_tool_args_delta("}")) return false;
            ++tool_count_;
            reset_tool_state();
            state_ = ST_CONTENT;
            strip_lead_nl_ = true;
            return true;
        }

        std::vector<ParsedToolCall> tcs;
        if (parse_tool_call_blocks(tool_buf_, param_types_, tool_count_, tcs)) {
            tool_count_ += (int) tcs.size();
            reset_tool_state();
            state_ = ST_CONTENT;
            strip_lead_nl_ = true;
            for (const auto & tc : tcs) {
                if (on_tool_delta_) {
                    ToolCallDelta d;
                    d.index     = tc.index;
                    d.id        = tc.id;
                    d.name      = tc.name;
                    d.arguments = tc.arguments_json;
                    d.is_start  = true;
                    if (!on_tool_delta_(d)) return false;
                } else if (on_tool_call_) {
                    if (!on_tool_call_(tc)) return false;
                }
            }
            return true;
        }
        // If malformed, emit raw text so nothing is silently lost.
        const std::string fallback = is_minicpm5_ ? tool_buf_ : (active_tc_open_ + tool_buf_);
        reset_tool_state();
        state_ = ST_CONTENT;
        return emit_content(fallback);
    }

    bool process_tool_streaming() {
        static const std::string kFnTag      = "<function=";
        static const std::string kFnEndTag   = "</function>";
        static const std::string kParamTag   = "<parameter=";
        static const std::string kParamEnd   = "</parameter>";
        static const std::string kNlParamEnd = "\n</parameter>";
        static const std::string kTcEnd      = "</tool_call>";
        static const std::string kNlTcEnd    = "\n</tool_call>";

        while (!tool_buf_.empty()) {
            if (tool_state_ == TS_DETECT) {
                const size_t pos_tc = tool_buf_.find(kTcEnd);
                const size_t pos_fn = tool_buf_.find(kFnTag);
                if (pos_tc != std::string::npos && (pos_fn == std::string::npos || pos_tc < pos_fn)) {
                    std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                    tool_buf_.resize(pos_tc);
                    if (!commit_tool_call()) return false;
                    return process_text(rest);
                }
                if (pos_fn != std::string::npos) {
                    const size_t gt = tool_buf_.find('>', pos_fn + kFnTag.size());
                    if (gt == std::string::npos) return true;
                    cur_tool_name_ = trim_ws(tool_buf_.substr(pos_fn + kFnTag.size(), gt - (pos_fn + kFnTag.size())));
                    tool_buf_.erase(0, gt + 1);
                    if (cur_tool_name_.empty()) {
                        tool_state_ = TS_JSON_FALLBACK;
                        continue;
                    }
                    cur_tool_id_      = next_tool_call_id(tool_count_);
                    tool_streamed_    = true;
                    tool_param_count_ = 0;
                    tool_state_       = TS_AWAIT_PARAM;

                    ToolCallDelta start;
                    start.index     = tool_count_;
                    start.id        = cur_tool_id_;
                    start.name      = cur_tool_name_;
                    start.arguments = "{";
                    start.is_start  = true;
                    if (!on_tool_delta_(start)) return false;
                    continue;
                }
                // Check if non-whitespace starts with '{' -> JSON tool call fallback
                size_t first_nw = 0;
                while (first_nw < tool_buf_.size() &&
                       (tool_buf_[first_nw] == ' ' || tool_buf_[first_nw] == '\t' ||
                        tool_buf_[first_nw] == '\n' || tool_buf_[first_nw] == '\r')) {
                    ++first_nw;
                }
                if (first_nw < tool_buf_.size() && tool_buf_[first_nw] == '{') {
                    tool_state_ = TS_JSON_FALLBACK;
                    continue;
                }
                return true;
            }

            if (tool_state_ == TS_AWAIT_PARAM) {
                const size_t pos_p  = tool_buf_.find(kParamTag);
                const size_t pos_f  = tool_buf_.find(kFnEndTag);
                const size_t pos_tc = tool_buf_.find(kTcEnd);
                const size_t earliest = std::min(pos_p, std::min(pos_f, pos_tc));
                if (earliest == std::string::npos) return true;

                if (earliest == pos_tc) {
                    std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                    tool_buf_.clear();
                    if (!commit_tool_call()) return false;
                    return process_text(rest);
                }
                if (earliest == pos_f) {
                    tool_buf_.erase(0, pos_f + kFnEndTag.size());
                    tool_state_ = TS_CLOSED;
                    continue;
                }
                // earliest == pos_p
                const size_t gt = tool_buf_.find('>', pos_p + kParamTag.size());
                if (gt == std::string::npos) return true;
                cur_param_key_ = trim_ws(tool_buf_.substr(pos_p + kParamTag.size(), gt - (pos_p + kParamTag.size())));
                tool_buf_.erase(0, gt + 1);

                std::string expected_type = "string";
                auto fit = param_types_.find(cur_tool_name_);
                if (fit != param_types_.end()) {
                    auto pit = fit->second.find(cur_param_key_);
                    if (pit != fit->second.end()) expected_type = pit->second;
                }
                param_lead_nl_pending_ = true;
                if (expected_type == "string") {
                    std::string frag;
                    if (tool_param_count_ > 0) frag.push_back(',');
                    frag += json_escape(cur_param_key_);
                    frag += ":\"";
                    ++tool_param_count_;
                    tool_state_ = TS_PARAM_STR;
                    if (!emit_tool_args_delta(frag)) return false;
                } else {
                    tool_state_ = TS_PARAM_TYPED;
                }
                continue;
            }

            if (tool_state_ == TS_PARAM_STR) {
                if (param_lead_nl_pending_) {
                    if (tool_buf_.front() == '\n') tool_buf_.erase(0, 1);
                    param_lead_nl_pending_ = false;
                    if (tool_buf_.empty()) return true;
                }
                const size_t pos_end = tool_buf_.find(kParamEnd);
                if (pos_end != std::string::npos) {
                    std::string tail = tool_buf_.substr(0, pos_end);
                    if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                    tool_buf_.erase(0, pos_end + kParamEnd.size());
                    tool_state_ = TS_AWAIT_PARAM;
                    if (!emit_tool_args_delta(json_escape_inner(tail) + "\"")) return false;
                    continue;
                }
                if (id_tc_end_ < 0) {
                    const size_t pos_tc = tool_buf_.find(kTcEnd);
                    if (pos_tc != std::string::npos) {
                        std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                        tool_buf_.resize(pos_tc);
                        if (!commit_tool_call()) return false;
                        return process_text(rest);
                    }
                }
                size_t hold = std::max(partial_tag_suffix(tool_buf_, kNlParamEnd),
                                       partial_tag_suffix(tool_buf_, kParamEnd));
                if (id_tc_end_ < 0) {
                    hold = std::max(hold, std::max(partial_tag_suffix(tool_buf_, kNlTcEnd),
                                                   partial_tag_suffix(tool_buf_, kTcEnd)));
                }
                if (tool_buf_.size() > hold) {
                    const size_t emit_n = tool_buf_.size() - hold;
                    const std::string chunk = tool_buf_.substr(0, emit_n);
                    tool_buf_.erase(0, emit_n);
                    if (!emit_tool_args_delta(json_escape_inner(chunk))) return false;
                }
                return true;
            }

            if (tool_state_ == TS_PARAM_TYPED) {
                const size_t pos_end = tool_buf_.find(kParamEnd);
                if (pos_end != std::string::npos) {
                    std::string val = tool_buf_.substr(0, pos_end);
                    if (!val.empty() && val.front() == '\n') val.erase(val.begin());
                    if (!val.empty() && val.back() == '\n')  val.pop_back();
                    tool_buf_.erase(0, pos_end + kParamEnd.size());
                    tool_state_ = TS_AWAIT_PARAM;
                    if (!emit_typed_param(cur_param_key_, val)) return false;
                    continue;
                }
                if (id_tc_end_ < 0) {
                    const size_t pos_tc = tool_buf_.find(kTcEnd);
                    if (pos_tc != std::string::npos) {
                        std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                        tool_buf_.resize(pos_tc);
                        if (!commit_tool_call()) return false;
                        return process_text(rest);
                    }
                }
                return true;
            }

            // TS_CLOSED or TS_JSON_FALLBACK: wait for </tool_call>
            const size_t pos_tc = tool_buf_.find(kTcEnd);
            if (pos_tc != std::string::npos) {
                std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                if (tool_state_ == TS_CLOSED) tool_buf_.clear();
                else                          tool_buf_.resize(pos_tc);
                if (!commit_tool_call()) return false;
                return process_text(rest);
            }
            return true;
        }
        return true;
    }

    // Live token-by-token OpenAI SSE tool-call streamer for DeepSeek-V4.1 DSML blocks:
    //   <｜DSML｜ calls> / <｜DSML｜ invoke name="FN"> / <｜DSML｜ parameter name="K" string="true|false">VAL</｜DSML｜ parameter>
    // Streams string="true" parameter bodies incrementally so coding agents (Pi / Hermes) show live progress
    // on multi-thousand-token file writes instead of appearing frozen for 10+ minutes.
    bool process_dsml_tool_streaming() {
        static const std::string kDsmlMark = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        const bool is_bare_invoke = (active_tc_close_.find("invoke") != std::string::npos);

        struct DsmlTagMatch {
            bool   found     = false;
            bool   has_gt    = false;
            bool   is_close  = false;
            size_t pos       = std::string::npos;
            size_t attr_beg  = 0;
            size_t gt        = std::string::npos;
            int    kind      = 0; // 1=invoke, 2=parameter, 3=calls/function_calls/tool_calls
        };
        auto find_next_dsml_tag = [&](const std::string & buf, bool want_open_inv, bool want_close_inv,
                                      bool want_open_par, bool want_close_par, bool want_close_calls) -> DsmlTagMatch {
            DsmlTagMatch best;
            size_t scan = 0;
            while (scan < buf.size()) {
                const size_t m = buf.find(kDsmlMark, scan);
                if (m == std::string::npos) break;
                bool is_cl = false;
                size_t tpos = std::string::npos;
                if (m >= 2 && buf[m - 2] == '<' && buf[m - 1] == '/') {
                    is_cl = true;
                    tpos = m - 2;
                } else if (m >= 1 && buf[m - 1] == '<') {
                    is_cl = false;
                    tpos = m - 1;
                } else {
                    scan = m + kDsmlMark.size();
                    continue;
                }
                size_t p = m + kDsmlMark.size();
                while (p < buf.size() && (buf[p] == ' ' || buf[p] == '\t')) ++p;
                auto match_word = [&](const char * w, size_t wlen) -> bool {
                    if (p + wlen > buf.size()) return false;
                    if (buf.compare(p, wlen, w) != 0) return false;
                    if (p + wlen == buf.size()) return true;
                    const char nc = buf[p + wlen];
                    return nc == '>' || nc == ' ' || nc == '\t' || nc == '\n' || nc == '\r' || nc == '/';
                };
                int kind = 0;
                size_t wlen = 0;
                if (!is_cl && want_open_inv && match_word("invoke", 6)) {
                    kind = 1; wlen = 6;
                } else if (is_cl && want_close_inv && match_word("invoke", 6)) {
                    kind = 1; wlen = 6;
                } else if (!is_cl && want_open_par && match_word("parameter", 9)) {
                    kind = 2; wlen = 9;
                } else if (is_cl && want_close_par && match_word("parameter", 9)) {
                    kind = 2; wlen = 9;
                } else if (is_cl && want_close_calls) {
                    if (match_word("calls", 5))               { kind = 3; wlen = 5; }
                    else if (match_word("function_calls", 14)) { kind = 3; wlen = 14; }
                    else if (match_word("tool_calls", 10))     { kind = 3; wlen = 10; }
                }
                if (kind != 0) {
                    best.found    = true;
                    best.is_close = is_cl;
                    best.pos      = tpos;
                    best.attr_beg = p + wlen;
                    best.kind     = kind;
                    best.gt       = buf.find('>', best.attr_beg);
                    best.has_gt   = (best.gt != std::string::npos);
                    return best;
                }
                scan = m + kDsmlMark.size();
            }
            return best;
        };

        while (!tool_buf_.empty()) {
            if (tool_state_ == TS_DETECT) {
                const DsmlTagMatch tm = find_next_dsml_tag(
                    tool_buf_, /*want_open_inv=*/true, /*want_close_inv=*/false,
                    /*want_open_par=*/false, /*want_close_par=*/false,
                    /*want_close_calls=*/!is_bare_invoke);
                if (!tm.found || !tm.has_gt) return true;
                if (tm.is_close && tm.kind == 3) {
                    std::string rest = tool_buf_.substr(tm.gt + 1);
                    reset_tool_state();
                    state_ = ST_CONTENT;
                    strip_lead_nl_ = true;
                    return process_text(rest);
                }
                if (!tm.is_close && tm.kind == 1) {
                    const std::string hdr = tool_buf_.substr(tm.attr_beg, tm.gt - tm.attr_beg);
                    std::string fn_name;
                    if (size_t np = hdr.find("name=\""); np != std::string::npos) {
                        const size_t nb = np + 6;
                        const size_t ne = hdr.find('"', nb);
                        if (ne != std::string::npos) fn_name = trim_ws(hdr.substr(nb, ne - nb));
                    }
                    tool_buf_.erase(0, tm.gt + 1);
                    if (fn_name.empty()) continue;
                    cur_tool_name_        = std::move(fn_name);
                    cur_tool_id_          = next_tool_call_id(tool_count_);
                    tool_streamed_        = true;
                    dsml_in_calls_stream_ = true;
                    tool_param_count_     = 0;
                    tool_state_           = TS_AWAIT_PARAM;

                    ToolCallDelta start;
                    start.index     = tool_count_;
                    start.id        = cur_tool_id_;
                    start.name      = cur_tool_name_;
                    start.arguments = "{";
                    start.is_start  = true;
                    if (!on_tool_delta_(start)) return false;
                    continue;
                }
                return true;
            }

            if (tool_state_ == TS_AWAIT_PARAM) {
                const DsmlTagMatch tm = find_next_dsml_tag(
                    tool_buf_, /*want_open_inv=*/false, /*want_close_inv=*/true,
                    /*want_open_par=*/true, /*want_close_par=*/false,
                    /*want_close_calls=*/!is_bare_invoke);
                if (!tm.found || !tm.has_gt) return true;
                if (tm.is_close && tm.kind == 1) {
                    // </｜DSML｜ invoke> closes the current tool call cleanly.
                    tool_buf_.erase(0, tm.gt + 1);
                    if (!emit_tool_args_delta("}")) return false;
                    ++tool_count_;
                    tool_streamed_    = false;
                    tool_param_count_ = 0;
                    cur_tool_id_.clear();
                    cur_tool_name_.clear();
                    cur_param_key_.clear();
                    if (is_bare_invoke) {
                        std::string rest = std::move(tool_buf_);
                        reset_tool_state();
                        state_ = ST_CONTENT;
                        strip_lead_nl_ = true;
                        return process_text(rest);
                    }
                    tool_state_ = TS_DETECT;
                    continue;
                }
                if (tm.is_close && tm.kind == 3) {
                    // Outer </｜DSML｜ calls> without explicit </｜DSML｜ invoke>
                    std::string rest = tool_buf_.substr(tm.gt + 1);
                    if (!emit_tool_args_delta("}")) return false;
                    ++tool_count_;
                    reset_tool_state();
                    state_ = ST_CONTENT;
                    strip_lead_nl_ = true;
                    return process_text(rest);
                }
                if (!tm.is_close && tm.kind == 2) {
                    const std::string phdr = tool_buf_.substr(tm.attr_beg, tm.gt - tm.attr_beg);
                    std::string pkey;
                    if (size_t kn = phdr.find("name=\""); kn != std::string::npos) {
                        const size_t kb = kn + 6;
                        const size_t ke = phdr.find('"', kb);
                        if (ke != std::string::npos) pkey = trim_ws(phdr.substr(kb, ke - kb));
                    }
                    bool is_str_attr  = true;
                    bool has_str_attr = false;
                    if (size_t sn = phdr.find("string=\""); sn != std::string::npos) {
                        const size_t sb = sn + 8;
                        const size_t se = phdr.find('"', sb);
                        if (se != std::string::npos) {
                            has_str_attr = true;
                            is_str_attr  = (trim_ws(phdr.substr(sb, se - sb)) != "false");
                        }
                    }
                    tool_buf_.erase(0, tm.gt + 1);
                    if (pkey.empty()) continue;
                    cur_param_key_ = std::move(pkey);
                    bool parse_as_json = has_str_attr ? !is_str_attr : false;
                    if (!has_str_attr) {
                        auto fit = param_types_.find(cur_tool_name_);
                        if (fit != param_types_.end()) {
                            auto pit = fit->second.find(cur_param_key_);
                            if (pit != fit->second.end() && pit->second != "string") parse_as_json = true;
                        }
                    }
                    param_lead_nl_pending_ = false;
                    if (!parse_as_json) {
                        std::string frag;
                        if (tool_param_count_ > 0) frag.push_back(',');
                        frag += json_escape(cur_param_key_);
                        frag += ":\"";
                        ++tool_param_count_;
                        tool_state_ = TS_PARAM_STR;
                        if (!emit_tool_args_delta(frag)) return false;
                    } else {
                        tool_state_ = TS_PARAM_TYPED;
                    }
                    continue;
                }
                return true;
            }

            if (tool_state_ == TS_PARAM_STR) {
                const DsmlTagMatch tm = find_next_dsml_tag(
                    tool_buf_, /*want_open_inv=*/false, /*want_close_inv=*/true,
                    /*want_open_par=*/false, /*want_close_par=*/true,
                    /*want_close_calls=*/!is_bare_invoke);
                if (tm.found) {
                    if (tm.kind == 2 && !tm.has_gt) {
                        // Hold from tm.pos onward until closing '>' arrives; emit everything before tm.pos now!
                        if (tm.pos > 0) {
                            const std::string chunk = tool_buf_.substr(0, tm.pos);
                            tool_buf_.erase(0, tm.pos);
                            if (!emit_tool_args_delta(json_escape_inner(chunk))) return false;
                        }
                        return true;
                    }
                    const std::string tail = tool_buf_.substr(0, tm.pos);
                    if (tm.kind == 2) {
                        tool_buf_.erase(0, tm.gt + 1);
                    } else {
                        // Unexpected </｜DSML｜ invoke> or </｜DSML｜ calls> before </｜DSML｜ parameter>: close string & let TS_AWAIT_PARAM handle the outer tag.
                        tool_buf_.erase(0, tm.pos);
                    }
                    tool_state_ = TS_AWAIT_PARAM;
                    if (!emit_tool_args_delta(json_escape_inner(tail) + "\"")) return false;
                    continue;
                }
                static const char * kDsmlClosePats[] = {
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c parameter>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "parameter>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>",
                };
                size_t hold = 0;
                for (const char * pat : kDsmlClosePats) {
                    hold = std::max(hold, partial_tag_suffix(tool_buf_, pat));
                }
                if (tool_buf_.size() > hold) {
                    const size_t emit_n = tool_buf_.size() - hold;
                    const std::string chunk = tool_buf_.substr(0, emit_n);
                    tool_buf_.erase(0, emit_n);
                    if (!emit_tool_args_delta(json_escape_inner(chunk))) return false;
                }
                return true;
            }

            if (tool_state_ == TS_PARAM_TYPED) {
                const DsmlTagMatch tm = find_next_dsml_tag(
                    tool_buf_, /*want_open_inv=*/false, /*want_close_inv=*/true,
                    /*want_open_par=*/false, /*want_close_par=*/true,
                    /*want_close_calls=*/!is_bare_invoke);
                if (!tm.found || (tm.kind == 2 && !tm.has_gt)) return true;
                const std::string val = trim_ws(tool_buf_.substr(0, tm.pos));
                if (tm.kind == 2) tool_buf_.erase(0, tm.gt + 1);
                else              tool_buf_.erase(0, tm.pos);
                tool_state_ = TS_AWAIT_PARAM;
                if (!emit_typed_param(cur_param_key_, val)) return false;
                continue;
            }

            return true;
        }
        return true;
    }

    bool process_text(const std::string & s) {
        if (s.empty()) return true;
        if (state_ == ST_THINK) {
            pending_ += s;
            const std::string & tag = think_end_tag_;
            // Detect closing think tag OR an unexpected direct tool call emitted without closing think tag!
            std::vector<std::pair<std::string, std::string>> direct_tc;
            if (allow_tool_calls_) {
                if (is_minicpm5_)      direct_tc.push_back({ "<function name=\"", "</function>" });
                else                   direct_tc.push_back({ "<tool_call>\n<function=", "</tool_call>" });
                if (uses_llama_py_)    direct_tc.push_back({ "<|python_tag|>", "" });
                if (uses_mistral_tc_)  direct_tc.push_back({ "[TOOL_CALLS]", "" });
                if (uses_deepseek_tc_) direct_tc.push_back({ "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>",
                                                             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>" });
                if (uses_dsml_tc_) {
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>" });
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>" });
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>" });
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>" });
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>" });
                    direct_tc.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke>" });
                }
                if (uses_gemma4_tc_)   direct_tc.push_back({ "<|tool_call>", "<tool_call|>" });
            }

            size_t pos_th = pending_.find(tag);
            size_t best_tc = std::string::npos;
            size_t best_idx = 0;
            for (size_t i = 0; i < direct_tc.size(); ++i) {
                size_t p = pending_.find(direct_tc[i].first);
                if (p != std::string::npos && p < best_tc) { best_tc = p; best_idx = i; }
            }
            if (pos_th != std::string::npos && (best_tc == std::string::npos || pos_th <= best_tc)) {
                if (!emit_reasoning(pending_.substr(0, pos_th))) return false;
                std::string rest = pending_.substr(pos_th + tag.size());
                pending_.clear();
                state_ = ST_CONTENT;
                think_closed_ = true;
                strip_lead_nl_ = true;
                return process_text(rest);
            }
            if (best_tc != std::string::npos) {
                if (!emit_reasoning(pending_.substr(0, best_tc))) return false;
                const std::string & open_t = direct_tc[best_idx].first;
                const bool keep_open = is_minicpm5_ ||
                    (open_t.find("DSML") != std::string::npos && open_t.find("invoke") != std::string::npos);
                const size_t skip = keep_open ? 0 : (open_t.rfind("<tool_call>", 0) == 0 ? std::strlen("<tool_call>") : open_t.size());
                std::string rest = pending_.substr(best_tc + skip);
                pending_.clear();
                enter_tool_call();
                active_tc_open_  = open_t;
                active_tc_close_ = direct_tc[best_idx].second;
                return process_text(rest);
            }
            size_t hold = partial_tag_suffix(pending_, tag);
            for (const auto & dt : direct_tc) {
                hold = std::max(hold, partial_tag_suffix(pending_, dt.first));
            }
            if (pending_.size() > hold) {
                const size_t emit_n = pending_.size() - hold;
                if (!emit_reasoning(pending_.substr(0, emit_n))) return false;
                pending_.erase(0, emit_n);
            }
            return true;
        }
        if (state_ == ST_CONTENT) {
            pending_ += s;
            // Support opening a thinking block at start of response (for templates that don't prefill <think>)
            // AND universal tool tags (only when the request actually supplied tools!).
            std::vector<std::pair<std::string, std::string>> tc_tags;
            if (allow_tool_calls_) {
                if (is_minicpm5_) {
                    tc_tags.push_back({ "<function name=\"", "</function>" });
                } else {
                    tc_tags.push_back({ "<tool_call>", "</tool_call>" });
                }
                if (uses_llama_py_)    tc_tags.push_back({ "<|python_tag|>", "" });
                if (uses_mistral_tc_)  tc_tags.push_back({ "[TOOL_CALLS]", "" });
                if (uses_deepseek_tc_) tc_tags.push_back({ "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>",
                                                           "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>" });
                if (uses_dsml_tc_) {
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>" });
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>" });
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>" });
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>" });
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>" });
                    tc_tags.push_back({ "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke", "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke>" });
                }
                if (uses_gemma4_tc_)   tc_tags.push_back({ "<|tool_call>", "<tool_call|>" });
            }

            // Strip any stray closing </｜DSML｜ calls> / </｜DSML｜function_calls> after a bare <｜DSML｜ invoke> tool call!
            if (uses_dsml_tc_ && tool_count_ > 0) {
                static const char * kStrayDsmlClose[] = {
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>",
                    "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls>",
                };
                for (const char * sc : kStrayDsmlClose) {
                    const size_t scl = std::strlen(sc);
                    size_t sp_pos = 0;
                    while ((sp_pos = pending_.find(sc, sp_pos)) != std::string::npos) {
                        pending_.erase(sp_pos, scl);
                    }
                }
            }
            const bool can_enter_think = (!think_closed_ && !think_start_tag_.empty() && tool_count_ == 0);
            size_t pos_ts = can_enter_think ? pending_.find(think_start_tag_) : std::string::npos;
            size_t best_tc = std::string::npos;
            size_t best_idx = 0;
            for (size_t i = 0; i < tc_tags.size(); ++i) {
                size_t p = pending_.find(tc_tags[i].first);
                if (p != std::string::npos && p < best_tc) { best_tc = p; best_idx = i; }
            }
            if (pos_ts != std::string::npos && (best_tc == std::string::npos || pos_ts < best_tc)) {
                if (!emit_content(pending_.substr(0, pos_ts))) return false;
                std::string rest = pending_.substr(pos_ts + think_start_tag_.size());
                pending_.clear();
                state_ = ST_THINK;
                return process_text(rest);
            }
            if (best_tc != std::string::npos) {
                if (!emit_content(pending_.substr(0, best_tc))) return false;
                const std::string & open_t  = tc_tags[best_idx].first;
                const std::string & close_t = tc_tags[best_idx].second;
                std::string rest = pending_.substr(best_tc + open_t.size());
                pending_.clear();
                enter_tool_call();
                active_tc_open_  = open_t;
                active_tc_close_ = close_t;
                const bool keep_open = (is_minicpm5_ && open_t == "<function name=\"") ||
                    (open_t.find("DSML") != std::string::npos && open_t.find("invoke") != std::string::npos);
                if (keep_open) tool_buf_ = open_t;
                return process_text(rest);
            }
            size_t hold = can_enter_think ? partial_tag_suffix(pending_, think_start_tag_) : 0;
            for (const auto & tt : tc_tags) hold = std::max(hold, partial_tag_suffix(pending_, tt.first));
            if (uses_dsml_tc_ && tool_count_ > 0) {
                hold = std::max(hold, partial_tag_suffix(pending_, "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>"));
                hold = std::max(hold, partial_tag_suffix(pending_, "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>"));
            }
            if (pending_.size() > hold) {
                const size_t emit_n = pending_.size() - hold;
                if (!emit_content(pending_.substr(0, emit_n))) return false;
                pending_.erase(0, emit_n);
            }
            return true;
        }
        // ST_TOOL_CALL
        tool_buf_ += s;
        if (on_tool_delta_ && !is_minicpm5_ && !uses_glm_tc_ && active_tc_close_ == "</tool_call>") {
            return process_tool_streaming();
        }
        if (on_tool_delta_ && uses_dsml_tc_ &&
            active_tc_close_.find("\xef\xbd\x9c" "DSML\xef\xbd\x9c") != std::string::npos) {
            return process_dsml_tool_streaming();
        }
        const std::string & close_tag = active_tc_close_;
        if (!close_tag.empty()) {
            size_t pos = tool_buf_.find(close_tag);
            if (pos != std::string::npos) {
                std::string rest = tool_buf_.substr(pos + close_tag.size());
                const bool keep_close = is_minicpm5_ ||
                    (active_tc_open_.find("DSML") != std::string::npos && active_tc_open_.find("invoke") != std::string::npos);
                tool_buf_.resize(keep_close ? (pos + close_tag.size()) : pos);
                if (!commit_tool_call()) return false;
                return process_text(rest);
            }
        }
        return true;
    }

    State state_;
    int32_t id_think_end_ = -1;
    int32_t id_tc_start_  = -1;
    int32_t id_tc_end_    = -1;
    bool    is_minicpm5_      = false;
    bool    allow_tool_calls_ = true;
    bool    think_closed_     = false;
    std::string think_start_tag_ = "<think>";
    std::string think_end_tag_   = "</think>";
    bool    uses_llama_py_       = false;
    bool    uses_mistral_tc_     = false;
    bool    uses_deepseek_tc_    = false;
    bool    uses_dsml_tc_        = false;
    bool    uses_glm_tc_         = false;
    bool    uses_gemma4_tc_      = false;
    std::string active_tc_open_  = "<tool_call>";
    std::string active_tc_close_ = "</tool_call>";
    const ParamTypeMap & param_types_;
    std::function<bool(const std::string &)> on_reasoning_;
    std::function<bool(const std::string &)> on_content_;
    std::function<bool(const ParsedToolCall &)> on_tool_call_;
    std::function<bool(const ToolCallDelta &)> on_tool_delta_;
    std::string utf8_buf_;
    std::string pending_;
    std::string tool_buf_;
    bool strip_lead_nl_ = false;
    int tool_count_ = 0;
    bool has_truncated_tool_call_ = false;
    ToolState tool_state_ = TS_DETECT;
    bool tool_streamed_ = false;
    bool dsml_in_calls_stream_ = false;
    int tool_param_count_ = 0;
    bool param_lead_nl_pending_ = false;
    std::string cur_tool_id_;
    std::string cur_tool_name_;
    std::string cur_param_key_;
};

// ============================================================================================================
// 4. POSIX HTTP/1.1 + SSE Helpers
// ============================================================================================================
bool send_all(fpx::sock_t fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, fpx::k_msg_no_signal);
        if (n <= 0) return false;
        sent += (size_t) n;
    }
    return true;
}

bool send_str(fpx::sock_t fd, const std::string & s) {
    return send_all(fd, s.data(), s.size());
}

bool is_lan_or_tailscale_ipv4(uint32_t ip_h) {
    // Allow ONLY Loopback (127.0.0.0/8), RFC-1918 LAN (10/8, 172.16/12, 192.168/16),
    // Tailscale CGNAT (100.64.0.0/10), and link-local (169.254.0.0/16). Block all public internet IPs!
    if ((ip_h & 0xFF000000u) == 0x7F000000u) return true; // 127.0.0.0/8
    if ((ip_h & 0xFF000000u) == 0x0A000000u) return true; // 10.0.0.0/8
    if ((ip_h & 0xFFF00000u) == 0xAC100000u) return true; // 172.16.0.0/12
    if ((ip_h & 0xFFFF0000u) == 0xC0A80000u) return true; // 192.168.0.0/16
    if ((ip_h & 0xFFC00000u) == 0x64400000u) return true; // 100.64.0.0/10 (Tailscale)
    if ((ip_h & 0xFFFF0000u) == 0xA9FE0000u) return true; // 169.254.0.0/16 (link-local)
    return false;
}

bool is_private_origin(const std::string & origin) {
    if (origin.empty()) return true;
    std::string s = origin;
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    size_t pos = s.find("://");
    if (pos == std::string::npos) return false;
    s = s.substr(pos + 3);
    size_t slash = s.find('/');
    if (slash != std::string::npos) s.resize(slash);
    if (!s.empty() && s[0] == '[') {
        return s.rfind("[::1]", 0) == 0;
    }
    size_t colon = s.rfind(':');
    if (colon != std::string::npos) s.resize(colon);
    if (s == "localhost" || s == "::1" || s == "host.docker.internal" || s == "host.containers.internal") return true;
    if (s.size() > 7 && s.compare(s.size() - 7, 7, ".ts.net") == 0) return true;
    if (s.size() > 6 && s.compare(s.size() - 6, 6, ".local") == 0) return true;
    if (s.size() > 9 && s.compare(s.size() - 9, 9, ".internal") == 0) return true;
    // Allow single-label LAN/container hostnames (no dots, e.g. http://openwebui:8080 or http://myserver:3000)
    if (!s.empty() && s.find('.') == std::string::npos) {
        bool valid_label = true;
        for (char c : s) {
            if (!std::isalnum((unsigned char) c) && c != '-' && c != '_') { valid_label = false; break; }
        }
        if (valid_label) return true;
    }
    in_addr ia{};
    if (fpx::inet_pton4(s.c_str(), &ia) == 1) {
        return is_lan_or_tailscale_ipv4(ntohl(ia.s_addr));
    }
    return false;
}

std::string sanitize_cors_headers(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum((unsigned char) c) || c == '-' || c == '_' || c == ',' || c == ' ') out.push_back(c);
    }
    return trim_ws(out);
}

bool send_json_response(fpx::sock_t fd, int status, const char * reason, const std::string & body,
                        const std::string & cors_origin = std::string(),
                        const std::string & cors_allow_headers = std::string(),
                        bool keep_alive = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "X-Frame-Options: DENY\r\n";
    if (!cors_origin.empty()) {
        const std::string hdrs = cors_allow_headers.empty()
            ? "Authorization, Content-Type, Accept, Cache-Control, X-Filename, X-OpenWebUI-User-Name, X-OpenWebUI-User-Id, X-OpenWebUI-User-Email, X-OpenWebUI-User-Role, X-OpenWebUI-Chat-Id, X-OpenWebUI-Message-Id"
            : cors_allow_headers;
        oss << "Access-Control-Allow-Origin: " << cors_origin << "\r\n"
            << "Vary: Origin\r\n"
            << "Access-Control-Allow-Headers: " << hdrs << "\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    }
    oss << "Content-Length: " << body.size() << "\r\n";
    if (keep_alive) {
        oss << "Connection: keep-alive\r\n"
            << "Keep-Alive: timeout=15, max=256\r\n\r\n";
    } else {
        oss << "Connection: close\r\n\r\n";
    }
    oss << body;
    return send_str(fd, oss.str());
}

bool send_html_response(fpx::sock_t fd, const char * html, bool keep_alive = false) {
    const size_t len = std::strlen(html);
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/html; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "X-Frame-Options: DENY\r\n"
        << "Content-Length: " << len << "\r\n";
    if (keep_alive) {
        oss << "Connection: keep-alive\r\n"
            << "Keep-Alive: timeout=15, max=256\r\n\r\n";
    } else {
        oss << "Connection: close\r\n\r\n";
    }
    const std::string hdr = oss.str();
    return send_all(fd, hdr.data(), hdr.size()) && send_all(fd, html, len);
}

// ============================================================================================================
// 4. Web UI Backend: AMD GPU Telemetry, Local Models, HF Downloader, Streaming Upload & Quantizer JobManager
// ============================================================================================================

struct RecentRun {
    int    prompt = 0;
    int    cached = 0;
    int    gen    = 0;
    double prefill_tok_s = 0.0;
    double decode_tok_s  = 0.0;
    std::string finish;
};

struct BgJob {
    std::string id;
    std::string kind;        // "quantize" | "hf_download" | "bench"
    std::string status = "running"; // "running" | "done" | "failed" | "cancelled"
    int64_t     created_at = 0;
    double      pct    = 0.0;
    int64_t     done   = 0;
    int64_t     total  = 0;
    uint64_t    bytes_done  = 0;
    uint64_t    bytes_total = 0;
    double      mb_s   = 0.0;
    std::string detail;
    std::string output_path;
    std::string error;
    fpx::process_id child_pid = 0;
    std::mutex  mtx;

    Json snapshot_obj() {
        std::lock_guard<std::mutex> lk(mtx);
        Json j = Json::make_obj();
        j.set("id", Json::make_str(id));
        j.set("kind", Json::make_str(kind));
        j.set("status", Json::make_str(status));
        j.set("created_at", Json::make_int(created_at));
        j.set("pct", Json::make_num(pct));
        j.set("done", Json::make_int(done));
        j.set("total", Json::make_int(total));
        j.set("bytes_done", Json::make_int((int64_t) bytes_done));
        j.set("bytes_total", Json::make_int((int64_t) bytes_total));
        j.set("mb_s", Json::make_num(mb_s));
        j.set("detail", Json::make_str(detail));
        j.set("output_path", Json::make_str(output_path));
        j.set("error", Json::make_str(error));
        return j;
    }

    std::string snapshot_json() {
        return json_dump(snapshot_obj());
    }
};

struct JobManager {
    std::mutex mtx;
    std::atomic<uint64_t> seq{ 0 };
    std::unordered_map<std::string, std::shared_ptr<BgJob>> jobs;
    std::vector<std::string> order;

    std::shared_ptr<BgJob> create(const std::string & kind, const std::string & out_path) {
        auto j = std::make_shared<BgJob>();
        j->created_at = unix_now_s();
        j->id = "job_" + std::to_string(j->created_at) + "_" + std::to_string(++seq);
        j->kind = kind;
        j->output_path = out_path;
        std::lock_guard<std::mutex> lk(mtx);
        jobs[j->id] = j;
        order.push_back(j->id);
        return j;
    }

    std::shared_ptr<BgJob> find(const std::string & id) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = jobs.find(id);
        return (it != jobs.end()) ? it->second : nullptr;
    }

    std::string list_snapshots_json(size_t max_items = 50) {
        std::vector<std::shared_ptr<BgJob>> list;
        {
            std::lock_guard<std::mutex> lk(mtx);
            const size_t n = order.size();
            const size_t take = std::min(n, max_items);
            list.reserve(take);
            for (size_t i = 0; i < take; ++i) {
                auto it = jobs.find(order[n - 1 - i]);
                if (it != jobs.end()) list.push_back(it->second);
            }
        }
        Json arr = Json::make_arr();
        arr.arr.reserve(list.size());
        for (const auto & j : list) arr.arr.push_back(j->snapshot_obj());
        Json root = Json::make_obj();
        root.set("jobs", std::move(arr));
        return json_dump(root);
    }
};

static bool read_sysfs_i64(const std::string & p, int64_t & out) {
    std::ifstream f(p);
    if (!f) return false;
    f >> out;
    return !f.fail();
}

static Json collect_gpu_telemetry() {
    Json arr = Json::make_arr();
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) {
        Json root = Json::make_obj();
        root.set("gpus", std::move(arr));
        return root;
    }

    // Build PCI BDF -> sysfs drm card path map for live temp, power, and gpu_busy_percent.
    // (Linux-only sysfs; on other platforms the directory simply does not exist.)
    std::unordered_map<std::string, std::string> bdf_to_dev;
    {
        std::error_code ec;
        const std::filesystem::path drm_root("/sys/class/drm");
        if (std::filesystem::is_directory(drm_root, ec)) {
            for (const auto & ent : std::filesystem::directory_iterator(drm_root, ec)) {
                const std::string name = ent.path().filename().string();
                if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
                const std::string dev_dir = (drm_root / name / "device").string();
                std::string uevent;
                std::ifstream uf(dev_dir + "/uevent");
                while (std::getline(uf, uevent)) {
                    if (uevent.rfind("PCI_SLOT_NAME=", 0) == 0) {
                        bdf_to_dev[trim_ws(uevent.substr(14))] = dev_dir;
                    }
                }
            }
        }
    }

    int saved_dev = 0;
    (void) hipGetDevice(&saved_dev);
    for (int i = 0; i < n_dev; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
        (void) hipSetDevice(i);
        size_t free_b = 0, total_b = 0;
        (void) hipMemGetInfo(&free_b, &total_b);

        std::string arch = prop.gcnArchName;
        auto colon = arch.find(':');
        if (colon != std::string::npos) arch.resize(colon);

        double temp_c = 0.0, power_w = 0.0;
        int64_t busy_pct = -1;
        char bdf[32];
        std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        auto it = bdf_to_dev.find(bdf);
        if (it != bdf_to_dev.end()) {
            const std::string & ddir = it->second;
            int64_t busy = 0;
            if (read_sysfs_i64(ddir + "/gpu_busy_percent", busy)) busy_pct = busy;
            std::error_code ec;
            const std::filesystem::path hwmon_dir(ddir + "/hwmon");
            if (std::filesystem::is_directory(hwmon_dir, ec)) {
                for (const auto & he : std::filesystem::directory_iterator(hwmon_dir, ec)) {
                    const std::string hname = he.path().filename().string();
                    if (hname.empty() || hname[0] == '.') continue;
                    const std::string hdir = he.path().string();
                    int64_t v = 0;
                    if (read_sysfs_i64(hdir + "/temp1_input", v)) temp_c = (double) v / 1000.0;
                    if (read_sysfs_i64(hdir + "/power1_average", v) || read_sysfs_i64(hdir + "/power1_input", v)) {
                        power_w = (double) v / 1000000.0;
                    }
                    break;
                }
            }
        }

        Json g = Json::make_obj();
        g.set("id", Json::make_int(i));
        g.set("name", Json::make_str(prop.name));
        g.set("arch", Json::make_str(arch));
        g.set("is_uma", Json::make_bool(prop.integrated != 0));
        g.set("vram_total_mb", Json::make_num((double) total_b / (1024.0 * 1024.0)));
        g.set("vram_used_mb", Json::make_num((double) (total_b >= free_b ? total_b - free_b : 0) / (1024.0 * 1024.0)));
        g.set("temp_c", Json::make_num(temp_c));
        g.set("power_w", Json::make_num(power_w));
        g.set("busy_pct", Json::make_int(busy_pct));
        arr.arr.push_back(std::move(g));
    }
    (void) hipSetDevice(saved_dev);

    Json root = Json::make_obj();
    root.set("gpus", std::move(arr));
    return root;
}

static std::string sniff_model_format(const std::string & path) {
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) return "gguf";
    fpx::file_t fd = fpx::open_read(path.c_str());
    if (fd < 0) return "safetensors";
    uint64_t hlen = 0;
    if (fpx::pread_some(fd, &hlen, 8, 0) == 8 && hlen > 2 && hlen < 16ull * 1024 * 1024) {
        size_t rd = std::min<size_t>((size_t) hlen, 262144);
        std::string head(rd, '\0');
        ssize_t n1 = fpx::pread_some(fd, head.data(), rd, 8);
        if (n1 > 0 && head.find("rocmfpx_v1") != std::string::npos) { fpx::close_file(fd); return "rocmfpx_safetensors"; }
        if (hlen > rd) {
            size_t tail_rd = std::min<size_t>((size_t) hlen, 262144);
            std::string tail(tail_rd, '\0');
            ssize_t n2 = fpx::pread_some(fd, tail.data(), tail_rd, (int64_t) (8 + hlen - tail_rd));
            if (n2 > 0 && tail.find("rocmfpx_v1") != std::string::npos) { fpx::close_file(fd); return "rocmfpx_safetensors"; }
        }
        fpx::close_file(fd);
        return "hf_safetensors";
    }
    fpx::close_file(fd);
    return "safetensors";
}

static void scan_models_recursive(const std::string & dir, int depth, Json & out_arr, std::unordered_map<std::string, bool> & seen) {
    if (depth < 0) return;
    std::error_code ec;
    if (!std::filesystem::is_directory(std::filesystem::path(dir), ec)) return;
    for (const auto & ent : std::filesystem::directory_iterator(std::filesystem::path(dir), ec)) {
        const std::string name = ent.path().filename().string();
        if (name.empty() || name[0] == '.') continue;
        const std::string full = ent.path().string();
        std::error_code fec;
        if (ent.is_directory(fec)) {
            if (depth > 0) scan_models_recursive(full, depth - 1, out_arr, seen);
        } else if (ent.is_regular_file(fec)) {
            const bool is_gg = name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0;
            const bool is_st = name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0;
            if ((is_gg || is_st) && !seen[full]) {
                seen[full] = true;
                Json m = Json::make_obj();
                m.set("name", Json::make_str(name));
                m.set("path", Json::make_str(full));
                m.set("size_bytes", Json::make_int((int64_t) ent.file_size(fec)));
                m.set("format", Json::make_str(sniff_model_format(full)));
                out_arr.arr.push_back(std::move(m));
            }
        }
    }
}

static bool is_safe_hf_repo(const std::string & s) {
    if (s.empty() || s.size() > 200 || s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.')) return false;
    }
    return s.find('/') != std::string::npos;
}

static bool is_safe_rel_filename(const std::string & s) {
    if (s.empty() || s.size() > 300 || s[0] == '/' || s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (c < 0x20 || c == '\\' || c == '\'' || c == '"' || c == ';' || c == '|' || c == '&' || c == '$') return false;
    }
    return true;
}

static bool run_exec_capture(const std::vector<std::string> & args, std::string & stdout_out, int & exit_code) {
    fpx::child_process cp;
    if (!fpx::spawn_child(args, fpx::stdio_mode::capture, /*merge_stderr=*/false, cp)) return false;
    stdout_out.clear();
    char buf[4096];
    ssize_t n = 0;
    while ((n = fpx::read_some(cp.read_fd, buf, sizeof(buf))) > 0) stdout_out.append(buf, (size_t) n);
    exit_code = fpx::child_wait(cp);
    return true;
}

static void mkdir_p(const std::string & path) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path), ec);
}

bool send_sse_headers(fpx::sock_t fd, const std::string & cors_origin = std::string()) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "X-Content-Type-Options: nosniff\r\n";
    if (!cors_origin.empty()) {
        oss << "Access-Control-Allow-Origin: " << cors_origin << "\r\n"
            << "Vary: Origin\r\n"
            << "Access-Control-Allow-Headers: Authorization, Content-Type, Accept, Cache-Control, X-Filename, X-OpenWebUI-User-Name, X-OpenWebUI-User-Id, X-OpenWebUI-User-Email, X-OpenWebUI-User-Role, X-OpenWebUI-Chat-Id, X-OpenWebUI-Message-Id\r\n";
    }
    oss << "Connection: close\r\n\r\n";
    return send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string http_version;
    std::unordered_map<std::string, std::string> headers; // lowercased keys
    std::string body;
    std::string initial_rest; // buffered bytes after \r\n\r\n (for streaming uploads / pipelining)
};

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool read_http_headers(fpx::sock_t fd, HttpRequest & req, std::string & carry) {
    constexpr size_t MAX_HDR_BYTES = 64ull * 1024;
    std::string buf = std::move(carry);
    carry.clear();
    buf.reserve(4096);
    char tmp[4096];

    size_t hdr_end = buf.find("\r\n\r\n");
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t) n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > MAX_HDR_BYTES && hdr_end == std::string::npos) return false;
    }

    const std::string hdr_str = buf.substr(0, hdr_end);
    req.initial_rest = buf.substr(hdr_end + 4);

    size_t line_end = hdr_str.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_str : hdr_str.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method       = req_line.substr(0, sp1);
    req.path         = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    req.http_version = trim_ws(req_line.substr(sp2 + 1));
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t pos = (line_end == std::string::npos) ? hdr_str.size() : (line_end + 2);
    while (pos < hdr_str.size()) {
        size_t eol = hdr_str.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdr_str.size();
        const std::string line = hdr_str.substr(pos, eol - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            req.headers[to_lower_ascii(trim_ws(line.substr(0, col)))] = trim_ws(line.substr(col + 1));
        }
        pos = eol + 2;
    }
    return true;
}

bool read_http_body(fpx::sock_t fd, HttpRequest & req, std::string & carry) {
    constexpr size_t MAX_HDR_BYTES  = 64ull * 1024;
    constexpr size_t MAX_BODY_BYTES = 64ull * 1024 * 1024;
    char tmp[4096];
    std::string rest = std::move(req.initial_rest);

    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        std::string raw = std::move(rest);
        req.body.clear();
        auto ensure_bytes = [&](size_t need) -> bool {
            while (raw.size() < need) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t) n);
                if (req.body.size() + raw.size() > MAX_BODY_BYTES) return false;
            }
            return true;
        };
        for (;;) {
            size_t crlf = std::string::npos;
            while ((crlf = raw.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t) n);
                if (raw.size() > MAX_HDR_BYTES) return false;
            }
            size_t chunk_sz = (size_t) std::strtoull(raw.substr(0, crlf).c_str(), nullptr, 16);
            raw.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                // Consume final empty trailer line (\r\n) or trailing headers (\r\n\r\n) cleanly for keep-alive reuse.
                if (raw.size() < 2) {
                    if (!ensure_bytes(2)) return false;
                }
                if (raw.compare(0, 2, "\r\n") == 0) {
                    raw.erase(0, 2);
                } else {
                    size_t tr_end = raw.find("\r\n\r\n");
                    while (tr_end == std::string::npos) {
                        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                        if (n <= 0) return false;
                        raw.append(tmp, (size_t) n);
                        if (raw.size() > MAX_HDR_BYTES) return false;
                        tr_end = raw.find("\r\n\r\n");
                    }
                    raw.erase(0, tr_end + 4);
                }
                carry = std::move(raw);
                break;
            }
            if (req.body.size() + chunk_sz > MAX_BODY_BYTES) return false;
            if (!ensure_bytes(chunk_sz + 2)) return false;
            req.body.append(raw, 0, chunk_sz);
            raw.erase(0, chunk_sz + 2);
        }
        return true;
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        content_len = (size_t) std::strtoull(cl_it->second.c_str(), nullptr, 10);
        if (content_len > MAX_BODY_BYTES) return false;
    }
    req.body = std::move(rest);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, (size_t) n);
    }
    if (req.body.size() > content_len) {
        carry = req.body.substr(content_len);
        req.body.resize(content_len);
    }
    return true;
}

std::string make_sse_chunk(const std::string & id, int64_t created, const std::string & model,
                           const std::string & delta_json, const char * finish_reason,
                           const std::string * usage_json = nullptr,
                           const std::string * timings_json = nullptr) {
    std::string out = "data: {\"id\":";
    out += json_escape(id);
    out += ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created);
    out += ",\"model\":" + json_escape(model);
    if (!delta_json.empty() || finish_reason != nullptr) {
        out += ",\"choices\":[{\"index\":0,\"delta\":";
        out += delta_json.empty() ? "{}" : delta_json;
        out += ",\"finish_reason\":";
        out += finish_reason ? json_escape(finish_reason) : "null";
        out += "}]";
    } else {
        out += ",\"choices\":[]";
    }
    if (usage_json && !usage_json->empty()) {
        out += ",\"usage\":" + *usage_json;
    }
    if (timings_json && !timings_json->empty()) {
        out += ",\"timings\":" + *timings_json;
    }
    out += "}\n\n";
    return out;
}

Json make_timings_json(const RunMetrics & m) {
    Json timings = Json::make_obj();
    timings.set("prompt_n", Json::make_int(m.prompt_tokens));
    timings.set("prompt_ms", Json::make_num(m.prefill_ms));
    timings.set("prompt_per_second", Json::make_num(m.prefill_tok_s));
    timings.set("predicted_n", Json::make_int(m.generated_tokens));
    timings.set("predicted_ms", Json::make_num(m.decode_ms));
    timings.set("predicted_per_second", Json::make_num(m.decode_tok_s));
    timings.set("prefill_ms", Json::make_num(m.prefill_ms));
    timings.set("prefill_tok_s", Json::make_num(m.prefill_tok_s));
    timings.set("decode_ms", Json::make_num(m.decode_ms));
    timings.set("decode_tok_s", Json::make_num(m.decode_tok_s));
    if (m.spec.rounds > 0) {
        timings.set("spec_rounds", Json::make_int((int64_t) m.spec.rounds));
        timings.set("spec_drafted", Json::make_int((int64_t) m.spec.total_drafted));
        timings.set("spec_accepted", Json::make_int((int64_t) m.spec.total_accepted));
        timings.set("spec_accept_len", Json::make_num(m.spec.mean_accepted_len()));
        timings.set("spec_accept_rate", Json::make_num(m.spec.acceptance_rate()));
        timings.set("spec_draft_ms", Json::make_num(m.spec.draft_time_ms));
        timings.set("spec_verify_ms", Json::make_num(m.spec.verify_time_ms));
    }
    return timings;
}

} // namespace

bool run_openai_server(InferenceEngine & engine, const ServerOptions & opts) {
    fpx::socket_init();
    fpx::install_stop_handler(handle_sig);
    g_stop_server.store(false, std::memory_order_relaxed);

    fpx::sock_t listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (!fpx::socket_valid(listen_fd)) {
        std::fprintf(stderr, "rocmfpx-server: socket() failed\n");
        return false;
    }
    fpx::set_reuseaddr(listen_fd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) opts.port);
    if (fpx::inet_pton4(opts.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(listen_fd, (const sockaddr *) &addr, sizeof(addr)) != 0) {
        std::fprintf(stderr, "rocmfpx-server: bind(%s:%d) failed\n", opts.host.c_str(), opts.port);
        fpx::socket_close(listen_fd);
        return false;
    }
    if (::listen(listen_fd, 256) != 0) {
        std::fprintf(stderr, "rocmfpx-server: listen() failed\n");
        fpx::socket_close(listen_fd);
        return false;
    }

    // 1-second accept timeout so SIGINT/SIGTERM wakes cleanly.
    fpx::set_recv_timeout(listen_fd, 1000);

    std::string custom_tmpl;
    if (!opts.chat_template_path.empty()) {
        std::ifstream ifs(opts.chat_template_path, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            custom_tmpl = oss.str();
        } else {
            std::fprintf(stderr, "rocmfpx-server: WARNING could not open --chat-template '%s'\n",
                         opts.chat_template_path.c_str());
        }
    }
    std::mutex meta_mtx;
    std::string cur_model_alias = opts.model_alias;
    ChatTemplateProfile cur_tmpl_profile = build_chat_template_profile(engine.config(), engine.tokenizer(), custom_tmpl);
    std::vector<int32_t> cur_breaker_ids = ThinkLoopGuard::default_breaker_ids(
        (int) engine.config().n_vocab, [&](int32_t id) { return engine.tokenizer().decode_token(id); });
    auto get_model_alias = [&]() -> std::string {
        std::lock_guard<std::mutex> lk(meta_mtx);
        return cur_model_alias;
    };
    auto get_tmpl_profile = [&]() -> ChatTemplateProfile {
        std::lock_guard<std::mutex> lk(meta_mtx);
        return cur_tmpl_profile;
    };
    auto get_breaker_ids = [&]() -> std::vector<int32_t> {
        std::lock_guard<std::mutex> lk(meta_mtx);
        return cur_breaker_ids;
    };
    auto configure_think_guard = [&](const Json & req_body,
                                     const ChatTemplateProfile & prof,
                                     bool starts_in_think,
                                     bool think_allowed,
                                     ThinkGuardConfig & tg) {
        const bool has_tlg_flag = (req_body.get("think_loop_guard") && req_body.get("think_loop_guard")->is_bool());
        const bool has_dry_mult = (req_body.get("dry_multiplier") && req_body.get("dry_multiplier")->is_num());
        const bool has_budget   = (req_body.get("think_budget") && req_body.get("think_budget")->is_num()) ||
                                  (req_body.get("thinking_budget") && req_body.get("thinking_budget")->is_num());
        const bool has_tail     = (req_body.get("answer_tail_tokens") && req_body.get("answer_tail_tokens")->is_num()) ||
                                  (req_body.get("answer_tail") && req_body.get("answer_tail")->is_num());
        const float req_dry     = has_dry_mult ? (float) req_body.num_or("dry_multiplier", opts.dry_multiplier)
                                               : opts.dry_multiplier;
        const bool enable_tg    = has_tlg_flag ? req_body.bool_or("think_loop_guard", opts.think_loop_guard)
                                               : (opts.think_loop_guard || (has_dry_mult && req_dry > 0.0f) || has_budget || has_tail);
        tg.enabled = enable_tg;
        if (!enable_tg) return;

        tg.in_thinking_initially = starts_in_think;
        tg.span_aware_think_only = req_body.bool_or("dry_span_aware", !(has_dry_mult && !think_allowed));
        tg.dry_multiplier        = std::max(0.0f, req_dry);
        tg.dry_base              = std::max(1.01f, (float) req_body.num_or("dry_base", opts.dry_base));
        tg.dry_allowed_length    = std::max(1, (int) req_body.int_or("dry_allowed_length", opts.dry_allowed_length));
        tg.dry_penalty_last_n    = std::max(0, (int) req_body.int_or("dry_penalty_last_n", 2048));
        tg.loop_break_hits       = std::max(0, (int) req_body.int_or("loop_break_hits", 12));
        tg.loop_min_span         = std::max(3, (int) req_body.int_or("loop_min_span", 12));
        const int def_budget     = opts.think_budget_tokens;
        tg.think_budget_tokens   = std::max(0, (int) (req_body.get("think_budget")
                                                          ? req_body.int_or("think_budget", def_budget)
                                                          : req_body.int_or("thinking_budget", def_budget)));
        const int def_tail       = opts.answer_tail_tokens;
        tg.answer_tail_tokens    = std::max(0, (int) (req_body.get("answer_tail_tokens")
                                                          ? req_body.int_or("answer_tail_tokens", def_tail)
                                                          : req_body.int_or("answer_tail", def_tail)));
        tg.breaker_ids = get_breaker_ids();
        const auto & tk = engine.tokenizer();
        if (!prof.think_start.empty()) {
            const int32_t ts_id = tk.find_token_id(prof.think_start);
            if (ts_id >= 0) tg.think_start_ids = { ts_id };
            else            tg.think_start_ids = tk.encode(prof.think_start, false);
        }
        if (prof.id_think_end >= 0) {
            tg.think_end_ids = { prof.id_think_end };
        } else if (!prof.think_end.empty()) {
            tg.think_end_ids = tk.encode(prof.think_end, false);
        }
        if (!tg.think_end_ids.empty()) {
            tg.think_exit_suffix_ids = tk.encode("\n\n", false);
        }
    };

    std::printf("ROCmFPX %s listening on http://%s:%d (API: /v1, model='%s', template=%s, ctx=%d, parallel=%d, spec=%s, think_guard=%s, webui=%s, access=%s)\n",
                opts.enable_webui ? "OpenAI Server & Studio v2 Dashboard" : "OpenAI API Server (headless)",
                opts.host.c_str(), opts.port, cur_model_alias.c_str(),
                cur_tmpl_profile.family.c_str(),
                engine.max_seq_len(), engine.parallel_slots(), spec_mode_name(engine.options().spec.mode),
                opts.think_loop_guard ? "ON" : "OFF",
                opts.enable_webui ? "ON" : "OFF",
                opts.allow_public ? "PUBLIC" : "LAN+Tailscale-only");
    std::fflush(stdout);

    std::mutex gpu_mtx;
    std::mutex stats_mtx;
    std::mutex reload_mtx;
    std::condition_variable reload_cv;
    int  active_infer = 0;
    bool reloading    = false;

    struct InferGuard {
        std::mutex & mtx;
        std::condition_variable & cv;
        int & active;
        bool acquired = false;
        InferGuard(std::mutex & m, std::condition_variable & c, int & a, bool & rel)
            : mtx(m), cv(c), active(a) {
            std::lock_guard<std::mutex> lk(mtx);
            if (!rel) {
                ++active;
                acquired = true;
            }
        }
        ~InferGuard() {
            if (acquired) {
                std::lock_guard<std::mutex> lk(mtx);
                --active;
                if (active == 0) cv.notify_all();
            }
        }
    };

    std::deque<RecentRun> recent_runs;
    JobManager job_mgr;
    std::atomic<uint64_t> req_seq{ 0 };

    auto record_run = [&](const RunMetrics & m, const std::string & fr) {
        std::lock_guard<std::mutex> lk(stats_mtx);
        recent_runs.push_back({ m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens, m.prefill_tok_s, m.decode_tok_s, fr });
        if (recent_runs.size() > 32) recent_runs.pop_front();
    };

    auto build_status_json = [&]() -> std::string {
        bool is_reloading = false;
        {
            std::lock_guard<std::mutex> rlk(reload_mtx);
            is_reloading = reloading;
        }
        Json st = Json::make_obj();
        st.set("reloading", Json::make_bool(is_reloading));
        st.set("model_alias", Json::make_str(get_model_alias()));
        st.set("model_dir", Json::make_str(opts.model_dir));
        st.set("access_policy", Json::make_str(opts.allow_public ? "public" : "lan_tailscale_only"));
        st.set("bind_host", Json::make_str(opts.host));
        st.set("port", Json::make_int(opts.port));
        if (!is_reloading) {
            const auto & cfg = engine.config();
            const LiveBatchMetrics bm = engine.batch_metrics();
            const ChatTemplateProfile tp = get_tmpl_profile();
            st.set("model_name", Json::make_str(cfg.name));
            st.set("architecture", Json::make_str(cfg.architecture));
            st.set("template_family", Json::make_str(tp.family));
            st.set("container_format", Json::make_str(engine.container_format()));
            st.set("model_path", Json::make_str(engine.options().model_path));
            st.set("draft_model_path", Json::make_str(engine.options().draft_model_path));
            st.set("n_layer", Json::make_int(cfg.n_layer));
            st.set("n_embd", Json::make_int(cfg.n_embd));
            st.set("n_head", Json::make_int(cfg.n_head));
            st.set("n_head_kv", Json::make_int(cfg.n_head_kv));
            st.set("n_expert", Json::make_int(cfg.n_expert));
            st.set("n_expert_used", Json::make_int(cfg.n_expert_used));
            st.set("max_seq_len", Json::make_int(engine.max_seq_len()));
            st.set("context_native", Json::make_int(cfg.n_ctx_train));
            st.set("kv_type", Json::make_str(engine.options().kv_type == KvCacheType::Q8_0 ? "Q8_0" : "F16"));
            st.set("spec_mode", Json::make_str(spec_mode_name(engine.options().spec.mode)));
            st.set("draft_mode", Json::make_str(engine.has_dflash2() ? "DFlash2" : (engine.has_mtp() ? "MTP" : "OFF")));
            st.set("data_parallel", Json::make_bool(engine.is_dp()));
            st.set("dp_replicas", Json::make_int(engine.dp_size()));
            st.set("parallel_slots", Json::make_int(bm.parallel_slots));
            st.set("active_slots", Json::make_int(bm.active_slots));
            st.set("queued_requests", Json::make_int(bm.queued_requests));
            st.set("kv_pages_used", Json::make_int(bm.kv_pages_used));
            st.set("kv_pages_total", Json::make_int(bm.kv_pages_total));
            st.set("kv_tokens_used", Json::make_int(bm.kv_tokens_used));
            st.set("kv_tokens_total", Json::make_int(bm.kv_tokens_total));
            st.set("lazy_state_slots_alloc", Json::make_int(bm.lazy_state_slots_alloc));
            st.set("lazy_state_mib", Json::make_num(bm.lazy_state_mib));
            st.set("live_agg_tok_s", Json::make_num(bm.live_agg_tok_s));
            st.set("live_per_stream_tok_s", Json::make_num(bm.live_per_stream_tok_s));
            st.set("last_ttft_ms", Json::make_num(bm.last_ttft_ms));
            st.set("batch_steps_total", Json::make_int((int64_t) bm.batch_steps_total));
            st.set("solo_spec_drafted", Json::make_int((int64_t) bm.solo_spec_drafted));
            st.set("solo_spec_accepted", Json::make_int((int64_t) bm.solo_spec_accepted));
            Json devs = Json::make_arr();
            for (int d : bm.device_ids) devs.arr.push_back(Json::make_int(d));
            st.set("devices", std::move(devs));

            Json batch = Json::make_obj();
            batch.set("parallel_slots", Json::make_int(bm.parallel_slots));
            batch.set("active_slots", Json::make_int(bm.active_slots));
            batch.set("queued_requests", Json::make_int(bm.queued_requests));
            batch.set("kv_pages_used", Json::make_int(bm.kv_pages_used));
            batch.set("kv_pages_total", Json::make_int(bm.kv_pages_total));
            batch.set("kv_tokens_used", Json::make_int(bm.kv_tokens_used));
            batch.set("kv_tokens_total", Json::make_int(bm.kv_tokens_total));
            batch.set("lazy_state_slots_alloc", Json::make_int(bm.lazy_state_slots_alloc));
            batch.set("lazy_state_mib", Json::make_num(bm.lazy_state_mib));
            batch.set("live_agg_tok_s", Json::make_num(bm.live_agg_tok_s));
            batch.set("live_per_stream_tok_s", Json::make_num(bm.live_per_stream_tok_s));
            batch.set("last_ttft_ms", Json::make_num(bm.last_ttft_ms));
            batch.set("batch_steps_total", Json::make_int((int64_t) bm.batch_steps_total));
            batch.set("solo_spec_drafted", Json::make_int((int64_t) bm.solo_spec_drafted));
            batch.set("solo_spec_accepted", Json::make_int((int64_t) bm.solo_spec_accepted));
            st.set("batch", std::move(batch));
        }
        Json runs = Json::make_arr();
        {
            std::lock_guard<std::mutex> lk(stats_mtx);
            for (const auto & r : recent_runs) {
                Json ro = Json::make_obj();
                ro.set("prompt", Json::make_int(r.prompt));
                ro.set("cached", Json::make_int(r.cached));
                ro.set("gen", Json::make_int(r.gen));
                ro.set("prefill_tok_s", Json::make_num(r.prefill_tok_s));
                ro.set("decode_tok_s", Json::make_num(r.decode_tok_s));
                ro.set("finish", Json::make_str(r.finish));
                runs.arr.push_back(std::move(ro));
            }
        }
        st.set("recent_runs", std::move(runs));
        return json_dump(st);
    };

    auto handle_one = [&](fpx::sock_t cfd, std::string & carry, bool is_reused, bool allow_ka) -> bool {
        // Override the 1-second accept timeout inherited from listen_fd on Linux so large/slow requests
        // and Expect: 100-continue handshakes never time out prematurely; idle keep-alive waits up to 15s!
        fpx::set_recv_timeout(cfd, is_reused ? 15000 : 60000);
        HttpRequest req;
        if (!read_http_headers(cfd, req, carry)) {
            return false;
        }
        if (is_reused) {
            fpx::set_recv_timeout(cfd, 60000);
        }
        // Normalize trailing slash (e.g. /v1/models/ -> /v1/models)
        if (req.path.size() > 1 && req.path.back() == '/') {
            req.path.pop_back();
        }

        // Determine HTTP/1.1 persistent connection eligibility (disabled for SSE, uploads, and error paths).
        bool wants_ka = false;
        if (allow_ka && !g_stop_server.load(std::memory_order_relaxed)) {
            std::string conn_hdr;
            if (auto cit = req.headers.find("connection"); cit != req.headers.end()) {
                conn_hdr = to_lower_ascii(cit->second);
            }
            const bool has_close = (conn_hdr.find("close") != std::string::npos);
            const bool has_ka    = (conn_hdr.find("keep-alive") != std::string::npos);
            if (req.http_version == "HTTP/1.1") wants_ka = !has_close;
            else if (req.http_version == "HTTP/1.0") wants_ka = has_ka && !has_close;
        }
        auto has_no_req_body = [&]() -> bool {
            if (req.headers.count("transfer-encoding")) return false;
            auto cl = req.headers.find("content-length");
            return (cl == req.headers.end() || std::strtoull(cl->second.c_str(), nullptr, 10) == 0);
        };

        // Cross-origin defense: block public websites from making browser CSRF/CORS calls to local/LAN engine.
        std::string cors_origin;
        auto oit = req.headers.find("origin");
        if (oit != req.headers.end() && !oit->second.empty()) {
            if (!opts.allow_public && !is_private_origin(oit->second)) {
                (void) send_json_response(cfd, 403, "Forbidden",
                                          "{\"error\":{\"message\":\"Cross-origin access from public origins is blocked (LAN & Tailscale only)\"}}");
                return false;
            }
            cors_origin = oit->second;
        } else if (opts.allow_public) {
            cors_origin = "*";
        }

        if (req.method == "OPTIONS") {
            std::string req_hdrs;
            if (auto h = req.headers.find("access-control-request-headers"); h != req.headers.end()) {
                req_hdrs = sanitize_cors_headers(h->second);
            }
            const bool ka_ok = wants_ka && has_no_req_body();
            if (ka_ok) carry = std::move(req.initial_rest);
            return send_json_response(cfd, 200, "OK", "{}", cors_origin, req_hdrs, ka_ok) && ka_ok;
        }

        // Embedded Alpha Web Dashboard (served at GET / without requiring Bearer header; disabled via --no-webui)
        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            if (!opts.enable_webui) {
                (void) send_json_response(cfd, 404, "Not Found",
                                          "{\"error\":{\"message\":\"Web Dashboard is disabled (--no-webui). OpenAI API is available at /v1 and /health.\"}}",
                                          cors_origin);
                return false;
            }
            const bool ka_ok = wants_ka && has_no_req_body();
            if (ka_ok) carry = std::move(req.initial_rest);
            return send_html_response(cfd, ROCMFPX_WEBUI_HTML, ka_ok) && ka_ok;
        }

        // Disable all dashboard management endpoints (/api/*) when --no-webui is active
        if (!opts.enable_webui && req.path.rfind("/api/", 0) == 0) {
            (void) send_json_response(cfd, 404, "Not Found",
                                      "{\"error\":{\"message\":\"Web Dashboard /api endpoints are disabled (--no-webui).\"}}",
                                      cors_origin);
            return false;
        }

        // Optional API key check
        if (!opts.api_key.empty() && req.path != "/health") {
            auto ait = req.headers.find("authorization");
            const std::string expected = "Bearer " + opts.api_key;
            if (ait == req.headers.end() || ait->second != expected) {
                (void) send_json_response(cfd, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid API key\"}}");
                return false;
            }
        }

        // Honor HTTP/1.1 Expect: 100-continue before reading request body (required by curl >1KB, aiohttp, proxies!)
        if (auto exp_it = req.headers.find("expect");
            exp_it != req.headers.end() && to_lower_ascii(exp_it->second).find("100-continue") != std::string::npos) {
            (void) send_str(cfd, "HTTP/1.1 100 Continue\r\n\r\n");
        }

        // Direct-to-disk streaming upload for drag-and-drop .safetensors / .gguf (256 KiB constant RAM!)
        if (req.method == "POST" && req.path == "/api/upload") {
            auto fn_it = req.headers.find("x-filename");
            std::string raw_fn = (fn_it != req.headers.end()) ? fn_it->second : "uploaded.safetensors";
            auto sl = raw_fn.find_last_of("/\\");
            std::string fname = (sl != std::string::npos) ? raw_fn.substr(sl + 1) : raw_fn;
            if (!is_safe_rel_filename(fname)) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid filename\"}");
                return false;
            }
            size_t content_len = 0;
            if (auto cl = req.headers.find("content-length"); cl != req.headers.end()) {
                content_len = (size_t) std::strtoull(cl->second.c_str(), nullptr, 10);
            }
            if (content_len == 0) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Missing Content-Length\"}");
                return false;
            }
            const std::string up_dir = (opts.model_dir.empty() ? "." : opts.model_dir) + "/uploads";
            mkdir_p(up_dir);
            const std::string dst_path = up_dir + "/" + fname;
            FILE * fp = std::fopen(dst_path.c_str(), "wb");
            if (!fp) {
                (void) send_json_response(cfd, 500, "Internal Server Error", "{\"error\":\"Cannot open destination file\"}");
                return false;
            }
            size_t written = 0;
            if (!req.initial_rest.empty()) {
                size_t w0 = std::min(req.initial_rest.size(), content_len);
                if (std::fwrite(req.initial_rest.data(), 1, w0, fp) != w0) { std::fclose(fp); return false; }
                written += w0;
            }
            std::vector<char> chunk(256 * 1024);
            while (written < content_len) {
                size_t want = std::min(chunk.size(), content_len - written);
                ssize_t n = ::recv(cfd, chunk.data(), want, 0);
                if (n <= 0) break;
                if (std::fwrite(chunk.data(), 1, (size_t) n, fp) != (size_t) n) break;
                written += (size_t) n;
            }
            std::fclose(fp);
            if (written != content_len) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Upload interrupted\"}");
            } else {
                Json resp = Json::make_obj();
                resp.set("path", Json::make_str(dst_path));
                resp.set("bytes", Json::make_int((int64_t) written));
                (void) send_json_response(cfd, 200, "OK", json_dump(resp));
            }
            return false;
        }

        if (!read_http_body(cfd, req, carry)) {
            return false;
        }

        if (req.method == "GET" && req.path == "/api/gpus") {
            return send_json_response(cfd, 200, "OK", json_dump(collect_gpu_telemetry()), cors_origin, "", wants_ka) && wants_ka;
        }

        if (req.method == "GET" && req.path == "/api/status") {
            return send_json_response(cfd, 200, "OK", build_status_json(), cors_origin, "", wants_ka) && wants_ka;
        }

        if (req.method == "GET" && req.path == "/api/jobs") {
            return send_json_response(cfd, 200, "OK", job_mgr.list_snapshots_json(50), cors_origin, "", wants_ka) && wants_ka;
        }

        // One-click live Model Hot-Swap: drains active inference, unloads VRAM cleanly, loads new model!
        if (req.method == "POST" && req.path == "/api/model/load") {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid JSON\"}", cors_origin);
                return false;
            }
            const std::string mpath = trim_ws(body.str_or("model_path"));
            if (mpath.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"model_path is required\"}", cors_origin);
                return false;
            }
            std::error_code ec;
            if (!std::filesystem::exists(std::filesystem::path(mpath), ec)) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Model path does not exist on disk\"}", cors_origin);
                return false;
            }
            {
                std::unique_lock<std::mutex> rlk(reload_mtx);
                if (reloading) {
                    (void) send_json_response(cfd, 409, "Conflict", "{\"error\":\"Another model reload is already in progress\"}", cors_origin);
                    return false;
                }
                reloading = true;
                reload_cv.wait(rlk, [&]() { return active_infer == 0; });
            }
            struct ReloadExitGuard {
                std::mutex & mtx;
                std::condition_variable & cv;
                bool & flag;
                ~ReloadExitGuard() {
                    std::lock_guard<std::mutex> lk(mtx);
                    flag = false;
                    cv.notify_all();
                }
            } reload_guard{ reload_mtx, reload_cv, reloading };

            std::lock_guard<std::mutex> glk(gpu_mtx);
            EngineOptions new_opts = engine.options();
            new_opts.model_path = mpath;
            if (body.get("draft_model_path") && body.get("draft_model_path")->is_str()) {
                new_opts.draft_model_path = trim_ws(body.str_or("draft_model_path"));
            } else {
                new_opts.draft_model_path.clear();
            }
            if (const Json * jdevs = body.get("devices"); jdevs && jdevs->is_arr() && !jdevs->arr.empty()) {
                std::vector<int> devs;
                for (const auto & d : jdevs->arr) {
                    if (d.is_num()) devs.push_back((int) d.nval);
                }
                if (!devs.empty()) new_opts.mem.device_ids = std::move(devs);
            }
            if (body.get("data_parallel") && body.get("data_parallel")->is_bool()) {
                new_opts.data_parallel = body.bool_or("data_parallel", false);
            }
            if (new_opts.mem.device_ids.size() <= 1 || new_opts.data_parallel) {
                new_opts.mem.parallel_mode = ParallelMode::SINGLE_GPU;
            } else {
                new_opts.mem.parallel_mode = ParallelMode::TENSOR_PARALLEL;
            }
            if (body.get("ctx") && body.get("ctx")->is_num()) {
                new_opts.max_seq_len = std::max(512, (int) body.int_or("ctx", new_opts.max_seq_len));
            }
            if (body.get("parallel_slots") && body.get("parallel_slots")->is_num()) {
                const int max_slots = new_opts.data_parallel ? 128 : 64;
                new_opts.parallel_slots = std::max(1, std::min(max_slots, (int) body.int_or("parallel_slots", new_opts.parallel_slots)));
            }
            if (body.get("batch") && body.get("batch")->is_num()) {
                new_opts.max_batch_tokens = std::max(256, std::min(8192, (int) body.int_or("batch", new_opts.max_batch_tokens)));
            }
            if (body.get("kv_type") && body.get("kv_type")->is_str()) {
                const std::string kv = to_lower_ascii(trim_ws(body.str_or("kv_type")));
                new_opts.kv_type = (kv == "q8_0" || kv == "q8") ? KvCacheType::Q8_0 : KvCacheType::F16;
                new_opts.kv_type_auto = false;
            }
            if (body.get("spec_mode") && body.get("spec_mode")->is_str()) {
                new_opts.spec.mode = parse_spec_mode(trim_ws(body.str_or("spec_mode")));
            }
            if (body.get("kv_pool_mb") && body.get("kv_pool_mb")->is_num()) {
                new_opts.kv_pool_mb = (size_t) std::max<int64_t>(0, body.int_or("kv_pool_mb", 0));
            }

            std::fprintf(stderr, "[STUDIO] Hot-swapping model -> %s (ctx=%d, parallel=%d, kv=%s, spec=%s, gpus=%zu)\n",
                         new_opts.model_path.c_str(), new_opts.max_seq_len, new_opts.parallel_slots,
                         new_opts.kv_type == KvCacheType::Q8_0 ? "Q8_0" : "F16",
                         spec_mode_name(new_opts.spec.mode), new_opts.mem.device_ids.size());
            if (!engine.load(new_opts)) {
                (void) send_json_response(cfd, 500, "Internal Server Error",
                                          "{\"error\":\"Failed to load model checkpoint (verify path, format, and available VRAM)\"}",
                                          cors_origin);
                return false;
            }
            std::string new_alias = trim_ws(body.str_or("model_alias"));
            if (new_alias.empty()) {
                new_alias = std::filesystem::path(mpath).stem().string();
                if (new_alias.empty()) new_alias = "rocmfpx-model";
            }
            {
                std::lock_guard<std::mutex> mlk(meta_mtx);
                cur_model_alias = new_alias;
                cur_tmpl_profile = build_chat_template_profile(engine.config(), engine.tokenizer(), custom_tmpl);
                cur_breaker_ids = ThinkLoopGuard::default_breaker_ids(
                    (int) engine.config().n_vocab, [&](int32_t id) { return engine.tokenizer().decode_token(id); });
            }
            {
                std::lock_guard<std::mutex> slk(stats_mtx);
                recent_runs.clear();
            }
            // Clear reloading flag before building status response so reloading=false in returned snapshot!
            {
                std::lock_guard<std::mutex> rlk(reload_mtx);
                reloading = false;
                reload_cv.notify_all();
            }
            return send_json_response(cfd, 200, "OK", build_status_json(), cors_origin, "", wants_ka) && wants_ka;
        }

        // Quick Benchmark Job: in-process (zero extra VRAM) for currently loaded model, subprocess for other checkpoints!
        if (req.method == "POST" && req.path == "/api/bench/quick") {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid JSON\"}", cors_origin);
                return false;
            }
            std::string mpath = trim_ws(body.str_or("model_path"));
            if (mpath.empty()) mpath = engine.options().model_path;
            const int pp   = std::max(16, std::min(4096, (int) body.int_or("prompt_len", 128)));
            const int tg   = std::max(16, std::min(512,  (int) body.int_or("gen_len", 64)));
            const int reps = std::max(1,  std::min(5,    (int) body.int_or("reps", 2)));
            int dev_id     = (int) body.int_or("device_id", -1);
            if (dev_id < 0) {
                const auto & cur_devs = engine.options().mem.device_ids;
                dev_id = cur_devs.empty() ? 0 : cur_devs[0];
            }
            std::error_code ec;
            if (mpath.empty() || !std::filesystem::exists(std::filesystem::path(mpath), ec)) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Model file not found\"}", cors_origin);
                return false;
            }
            const bool is_loaded_model = (mpath == engine.options().model_path);
            auto job = job_mgr.create("bench", mpath);
            {
                std::lock_guard<std::mutex> lk(job->mtx);
                job->total  = reps;
                job->detail = is_loaded_model ? "Running in-process benchmark on loaded model..."
                                              : ("Launching subprocess benchmark on GPU[" + std::to_string(dev_id) + "]...");
            }
            if (is_loaded_model) {
                std::thread([job, pp, tg, reps, &engine, &gpu_mtx, &reload_mtx, &reload_cv, &active_infer, &reloading]() {
                    InferGuard ig(reload_mtx, reload_cv, active_infer, reloading);
                    if (!ig.acquired) {
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->status = "failed";
                        job->error  = "Model reload in progress";
                        return;
                    }
                    const int vocab = std::max(1024, (int) engine.config().n_vocab);
                    std::vector<int32_t> prompt((size_t) pp);
                    for (int i = 0; i < pp; ++i) prompt[(size_t) i] = 100 + ((i * 131 + 17) % std::min(vocab - 200, 30000));
                    SamplingParams sp;
                    sp.temperature  = 0.0f;
                    sp.cache_prompt = false;
                    double sum_pp = 0.0, sum_tg = 0.0;
                    int ok_reps = 0;
                    for (int rep = 0; rep < reps; ++rep) {
                        {
                            std::lock_guard<std::mutex> lk(job->mtx);
                            if (job->status == "cancelled") return;
                        }
                        RunMetrics m;
                        bool ok = false;
                        {
                            std::unique_lock<std::mutex> glk(gpu_mtx, std::defer_lock);
                            if (engine.parallel_slots() <= 1 && !engine.is_dp()) glk.lock();
                            ok = engine.generate_tokens(prompt, tg, sp, m);
                        }
                        if (!ok) {
                            std::lock_guard<std::mutex> lk(job->mtx);
                            job->status = "failed";
                            job->error  = "In-process benchmark failed";
                            return;
                        }
                        sum_pp += m.prefill_tok_s;
                        sum_tg += m.decode_tok_s;
                        ++ok_reps;
                        char buf[256];
                        std::snprintf(buf, sizeof(buf), "Rep %d/%d | PP%d=%.1f tok/s | TG%d=%.2f tok/s (avg TG=%.2f tok/s)",
                                      rep + 1, reps, pp, m.prefill_tok_s, tg, m.decode_tok_s, sum_tg / ok_reps);
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->done   = rep + 1;
                        job->pct    = 100.0 * (double) (rep + 1) / (double) reps;
                        job->detail = buf;
                    }
                    char fin[256];
                    std::snprintf(fin, sizeof(fin), "PP%d = %.1f tok/s  |  TG%d = %.2f tok/s  (%d reps, live engine)",
                                  pp, sum_pp / std::max(1, ok_reps), tg, sum_tg / std::max(1, ok_reps), ok_reps);
                    std::lock_guard<std::mutex> lk(job->mtx);
                    if (job->status != "cancelled") {
                        job->pct    = 100.0;
                        job->status = "done";
                        job->detail = fin;
                    }
                }).detach();
            } else {
                const std::string ebin = fpx::executable_path().empty() ? "rocmfpx-engine" : fpx::executable_path();
                std::thread([job, ebin, mpath, dev_id, pp, tg, reps]() {
                    const int ctx_sz = std::max(1024, pp + tg + 128);
                    std::vector<std::string> cmd = {
                        ebin, "-m", mpath, "--devices", std::to_string(dev_id),
                        "--ctx", std::to_string(ctx_sz), "--bench", std::to_string(pp), std::to_string(tg),
                        "--reps", std::to_string(reps), "--no-webui"
                    };
                    fpx::child_process cp;
                    if (!fpx::spawn_child(cmd, fpx::stdio_mode::capture, /*merge_stderr=*/true, cp)) {
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->status = "failed";
                        job->error  = "Failed to start benchmark process";
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->child_pid = fpx::child_id(cp);
                    }
                    FILE * f = (cp.read_fd >= 0) ? ::fdopen(cp.read_fd, "r") : nullptr;
                    if (f) cp.read_fd = -1;
                    char line_buf[2048];
                    std::string summary, last_line;
                    int seen_reps = 0;
                    while (f && std::fgets(line_buf, sizeof(line_buf), f)) {
                        std::string line = trim_ws(line_buf);
                        if (line.empty()) continue;
                        last_line = line;
                        if (line.find("ROCmFPX Engine Loaded") != std::string::npos) {
                            std::lock_guard<std::mutex> lk(job->mtx);
                            job->pct    = 20.0;
                            job->detail = "Loaded checkpoint on GPU[" + std::to_string(dev_id) + "] — warming up...";
                        } else if (line.find("BENCH") != std::string::npos || line.find("Prefill") != std::string::npos ||
                                   line.find("tok/s") != std::string::npos) {
                            ++seen_reps;
                            summary = line;
                            std::lock_guard<std::mutex> lk(job->mtx);
                            job->done   = std::min<int64_t>(reps, seen_reps);
                            job->pct    = std::min(95.0, 25.0 + 70.0 * (double) job->done / (double) reps);
                            job->detail = line;
                        }
                    }
                    if (f) std::fclose(f);
                    const int rc = fpx::child_wait(cp);
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->child_pid = 0;
                    if (job->status == "cancelled") return;
                    if (rc == 0) {
                        job->pct    = 100.0;
                        job->done   = reps;
                        job->status = "done";
                        if (!summary.empty()) job->detail = summary;
                    } else {
                        job->status = "failed";
                        job->error  = last_line.empty() ? "Benchmark exited with error (check VRAM availability)" : last_line;
                    }
                }).detach();
            }
            Json resp = Json::make_obj();
            resp.set("job_id", Json::make_str(job->id));
            return send_json_response(cfd, 200, "OK", json_dump(resp), cors_origin, "", wants_ka) && wants_ka;
        }

        if (req.method == "GET" && req.path == "/api/models/local") {
            Json models = Json::make_arr();
            Json dirs   = Json::make_arr();
            std::unordered_map<std::string, bool> seen;
            std::string d0 = opts.model_dir.empty() ? "." : opts.model_dir;
            dirs.arr.push_back(Json::make_str(d0));
            scan_models_recursive(d0, 2, models, seen);
            Json root = Json::make_obj();
            root.set("dirs", std::move(dirs));
            root.set("models", std::move(models));
            return send_json_response(cfd, 200, "OK", json_dump(root), cors_origin, "", wants_ka) && wants_ka;
        }

        if (req.method == "POST" && req.path == "/api/hf/inspect") {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid JSON\"}");
                return false;
            }
            std::string repo = trim_ws(body.str_or("repo_id"));
            std::string tok  = trim_ws(body.str_or("token"));
            if (!is_safe_hf_repo(repo)) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid Hugging Face repo_id (expected org/name)\"}");
                return false;
            }
            std::vector<std::string> cmd = { "curl", "-sS", "-f", "--max-time", "20" };
            if (!tok.empty()) { cmd.push_back("-H"); cmd.push_back("Authorization: Bearer " + tok); }
            cmd.push_back("https://huggingface.co/api/models/" + repo + "?blobs=true");
            std::string out;
            int rc = -1;
            if (!run_exec_capture(cmd, out, rc) || rc != 0) {
                (void) send_json_response(cfd, 502, "Bad Gateway", "{\"error\":\"Failed to fetch repo metadata from Hugging Face\"}");
                return false;
            }
            Json meta;
            JsonParser mp(out);
            if (!mp.parse(meta) || !meta.is_obj()) {
                (void) send_json_response(cfd, 502, "Bad Gateway", "{\"error\":\"Malformed Hugging Face API response\"}");
                return false;
            }
            Json files = Json::make_arr();
            if (const Json * sibs = meta.get("siblings"); sibs && sibs->is_arr()) {
                for (const auto & s : sibs->arr) {
                    if (!s.is_obj()) continue;
                    std::string fn = s.str_or("rfilename");
                    const bool is_gg = fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0;
                    const bool is_st = fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0;
                    if (!is_gg && !is_st) continue;
                    int64_t sz = s.int_or("size", 0);
                    if (sz == 0) {
                        if (const Json * lfs = s.get("lfs"); lfs && lfs->is_obj()) sz = lfs->int_or("size", 0);
                    }
                    Json fi = Json::make_obj();
                    fi.set("filename", Json::make_str(fn));
                    fi.set("size", Json::make_int(sz));
                    files.arr.push_back(std::move(fi));
                }
            }
            Json resp = Json::make_obj();
            resp.set("repo_id", Json::make_str(repo));
            resp.set("files", std::move(files));
            return send_json_response(cfd, 200, "OK", json_dump(resp), "", "", wants_ka) && wants_ka;
        }

        if (req.method == "POST" && req.path == "/api/hf/download") {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid JSON\"}");
                return false;
            }
            std::string repo = trim_ws(body.str_or("repo_id"));
            std::string fn   = trim_ws(body.str_or("filename"));
            std::string dest = trim_ws(body.str_or("dest_dir", opts.model_dir));
            std::string tok  = trim_ws(body.str_or("token"));
            if (!is_safe_hf_repo(repo) || !is_safe_rel_filename(fn) || dest.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid download parameters\"}");
                return false;
            }
            mkdir_p(dest);
            auto sl = fn.find_last_of('/');
            std::string base = (sl != std::string::npos) ? fn.substr(sl + 1) : fn;
            std::string out_path = dest + "/" + base;
            auto job = job_mgr.create("hf_download", out_path);

            std::thread([job, repo, fn, out_path, tok]() {
                const std::string url = "https://huggingface.co/" + repo + "/resolve/main/" + fn;
                // Probe Content-Length via curl HEAD first
                int64_t expected_bytes = 0;
                {
                    std::vector<std::string> hcmd = { "curl", "-sSI", "-L", "--max-time", "15" };
                    if (!tok.empty()) { hcmd.push_back("-H"); hcmd.push_back("Authorization: Bearer " + tok); }
                    hcmd.push_back(url);
                    std::string hdrs;
                    int hrc = -1;
                    if (run_exec_capture(hcmd, hdrs, hrc) && hrc == 0) {
                        std::istringstream iss(hdrs);
                        std::string line;
                        while (std::getline(iss, line)) {
                            std::string lo = to_lower_ascii(line);
                            if (lo.rfind("content-length:", 0) == 0) {
                                int64_t v = std::atoll(trim_ws(line.substr(15)).c_str());
                                if (v > 0) expected_bytes = v;
                            }
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->bytes_total = (uint64_t) std::max<int64_t>(0, expected_bytes);
                }

                std::vector<std::string> cmd = { "curl", "-f", "-L", "-o", out_path };
                if (!tok.empty()) { cmd.push_back("-H"); cmd.push_back("Authorization: Bearer " + tok); }
                cmd.push_back(url);
                fpx::child_process cp;
                if (!fpx::spawn_child(cmd, fpx::stdio_mode::discard, /*merge_stderr=*/false, cp)) {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->status = "failed";
                    job->error = "failed to start download process";
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->child_pid = fpx::child_id(cp);
                }
                auto t0 = std::chrono::steady_clock::now();
                while (fpx::child_running(cp)) {
                    std::error_code fec;
                    const auto fsz = std::filesystem::file_size(std::filesystem::path(out_path), fec);
                    const uint64_t sz = fec ? 0 : (uint64_t) fsz;
                    double dt = std::max(0.05, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    {
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->bytes_done = sz;
                        job->mb_s = ((double) sz / (1024.0 * 1024.0)) / dt;
                        job->pct = (job->bytes_total > 0) ? std::min(100.0, 100.0 * (double) sz / (double) job->bytes_total) : 0.0;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->child_pid = 0;
                }
                const int exit_code = fpx::child_wait(cp);
                std::error_code fec;
                const auto fsz = std::filesystem::file_size(std::filesystem::path(out_path), fec);
                const uint64_t sz = fec ? 0 : (uint64_t) fsz;
                std::lock_guard<std::mutex> lk(job->mtx);
                job->bytes_done = sz;
                if (job->status == "cancelled") return;
                if (exit_code == 0) {
                    job->pct = 100.0;
                    if (job->bytes_total == 0) job->bytes_total = sz;
                    job->status = "done";
                } else {
                    job->status = "failed";
                    job->error = "Download failed (HTTP or network error)";
                }
            }).detach();

            Json resp = Json::make_obj();
            resp.set("job_id", Json::make_str(job->id));
            return send_json_response(cfd, 200, "OK", json_dump(resp), "", "", wants_ka) && wants_ka;
        }

        if (req.method == "POST" && req.path == "/api/quantize") {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"Invalid JSON\"}");
                return false;
            }
            const std::string in_p   = trim_ws(body.str_or("input_path"));
            const std::string out_p  = trim_ws(body.str_or("output_path"));
            const std::string qtype  = trim_ws(body.str_or("quant_type", "FPX-4"));
            const bool preswizzle    = body.bool_or("preswizzle", true);
            const int  hadamard      = (int) body.int_or("hadamard", 0);
            const bool lm_head_q4    = body.bool_or("lm_head_q4", false);
            if (in_p.empty() || out_p.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":\"input_path and output_path required\"}");
                return false;
            }
            auto job = job_mgr.create("quantize", out_p);
            const std::string qbin = opts.quantizer_bin.empty() ? "rocmfpx-quantize" : opts.quantizer_bin;

            std::thread([job, qbin, in_p, out_p, qtype, preswizzle, hadamard, lm_head_q4]() {
                std::vector<std::string> cmd = { qbin, "-i", in_p, "-o", out_p, "-t", qtype, "--json-progress" };
                if (!preswizzle) cmd.push_back("--no-preswizzle");
                if (hadamard == 256) { cmd.push_back("--hadamard"); cmd.push_back("256"); }
                if (lm_head_q4) cmd.push_back("--lm-head-q4");
                fpx::child_process cp;
                if (!fpx::spawn_child(cmd, fpx::stdio_mode::capture, /*merge_stderr=*/true, cp)) {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->status = "failed"; job->error = "failed to start quantizer process";
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->child_pid = fpx::child_id(cp);
                }
                FILE * f = (cp.read_fd >= 0) ? ::fdopen(cp.read_fd, "r") : nullptr;
                if (f) cp.read_fd = -1; // the FILE* owns the pipe fd from here on
                char line_buf[2048];
                std::string last_err;
                while (f && std::fgets(line_buf, sizeof(line_buf), f)) {
                    std::string line = trim_ws(line_buf);
                    if (line.empty()) continue;
                    Json ev;
                    JsonParser ep(line);
                    if (ep.parse(ev) && ev.is_obj()) {
                        const std::string et = ev.str_or("event");
                        std::lock_guard<std::mutex> lk(job->mtx);
                        if (et == "start") {
                            job->total       = ev.int_or("total_tensors", 0);
                            job->bytes_total = (uint64_t) std::max<int64_t>(0, ev.int_or("total_bytes", 0));
                        } else if (et == "progress") {
                            job->done        = ev.int_or("done", 0);
                            job->total       = ev.int_or("total", job->total);
                            job->pct         = ev.num_or("pct", job->pct);
                            job->bytes_done  = (uint64_t) std::max<int64_t>(0, ev.int_or("bytes_done", 0));
                            job->bytes_total = (uint64_t) std::max<int64_t>(0, ev.int_or("bytes_total", (int64_t) job->bytes_total));
                            job->mb_s        = ev.num_or("mb_s", 0.0);
                            job->detail      = ev.str_or("tensor");
                        } else if (et == "done") {
                            job->pct         = 100.0;
                            job->bytes_done  = (uint64_t) std::max<int64_t>(0, ev.int_or("bytes_written", (int64_t) job->bytes_done));
                            job->output_path = ev.str_or("output", out_p);
                            job->detail      = "Finished in " + std::to_string(ev.num_or("elapsed_s", 0.0)).substr(0, 5) + "s";
                        }
                    } else {
                        last_err = line;
                    }
                }
                if (f) std::fclose(f);
                const int exit_code = fpx::child_wait(cp);
                std::lock_guard<std::mutex> lk(job->mtx);
                job->child_pid = 0;
                if (job->status == "cancelled") return;
                if (exit_code == 0) {
                    job->pct = 100.0;
                    job->status = "done";
                } else {
                    job->status = "failed";
                    job->error = last_err.empty() ? "rocmfpx-quantize exited with error" : last_err;
                }
            }).detach();

            Json resp = Json::make_obj();
            resp.set("job_id", Json::make_str(job->id));
            return send_json_response(cfd, 200, "OK", json_dump(resp), "", "", wants_ka) && wants_ka;
        }

        // SSE live job progress stream: GET /api/jobs/<id>/stream
        if (req.method == "GET" && req.path.rfind("/api/jobs/", 0) == 0 &&
            req.path.size() > 17 && req.path.compare(req.path.size() - 7, 7, "/stream") == 0) {
            std::string jid = req.path.substr(10, req.path.size() - 17);
            auto job = job_mgr.find(jid);
            if (!job) {
                (void) send_json_response(cfd, 404, "Not Found", "{\"error\":\"Unknown job_id\"}");
                return false;
            }
            if (!send_sse_headers(cfd, cors_origin)) return false;
            for (;;) {
                std::string snap = job->snapshot_json();
                if (!send_str(cfd, "data: " + snap + "\n\n")) break;
                bool done = false;
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    done = (job->status != "running");
                }
                if (done) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            return false;
        }

        // Cancel running job: POST /api/jobs/<id>/cancel
        if (req.method == "POST" && req.path.rfind("/api/jobs/", 0) == 0 &&
            req.path.size() > 17 && req.path.compare(req.path.size() - 7, 7, "/cancel") == 0) {
            std::string jid = req.path.substr(10, req.path.size() - 17);
            auto job = job_mgr.find(jid);
            if (!job) {
                (void) send_json_response(cfd, 404, "Not Found", "{\"error\":\"Unknown job_id\"}");
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(job->mtx);
                job->status = "cancelled";
                if (job->child_pid != 0) fpx::terminate_process(job->child_pid);
            }
            return send_json_response(cfd, 200, "OK", "{\"status\":\"cancelled\"}", "", "", wants_ka) && wants_ka;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            bool is_rel = false;
            {
                std::lock_guard<std::mutex> rlk(reload_mtx);
                is_rel = reloading;
            }
            Json h = Json::make_obj();
            h.set("status", Json::make_str(is_rel ? "reloading" : "ok"));
            h.set("model", Json::make_str(get_model_alias()));
            h.set("max_seq_len", Json::make_num((double) (is_rel ? 0 : engine.max_seq_len())));
            h.set("vision", Json::make_bool(!is_rel && engine.has_vision()));
            return send_json_response(cfd, is_rel ? 503 : 200, is_rel ? "Service Unavailable" : "OK",
                                      json_dump(h), cors_origin, "", wants_ka && !is_rel) && (wants_ka && !is_rel);
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            Json m = Json::make_obj();
            m.set("id", Json::make_str(get_model_alias()));
            m.set("object", Json::make_str("model"));
            m.set("created", Json::make_num((double) unix_now_s()));
            m.set("owned_by", Json::make_str("rocmfpx-engine"));
            m.set("max_model_len", Json::make_int(engine.max_seq_len()));
            if (engine.has_vision()) m.set("vision", Json::make_bool(true));
            Json data = Json::make_arr();
            data.arr.push_back(std::move(m));
            Json root = Json::make_obj();
            root.set("object", Json::make_str("list"));
            root.set("data", std::move(data));
            return send_json_response(cfd, 200, "OK", json_dump(root), cors_origin, "", wants_ka) && wants_ka;
        }

        if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
            InferGuard ig(reload_mtx, reload_cv, active_infer, reloading);
            if (!ig.acquired) {
                (void) send_json_response(cfd, 503, "Service Unavailable",
                                          "{\"error\":{\"message\":\"Model reload in progress, please retry shortly\"}}", cors_origin);
                return false;
            }
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
                return false;
            }

            const std::string cur_alias = get_model_alias();
            const ChatTemplateProfile tmpl_profile = get_tmpl_profile();
            const std::string req_model = body.str_or("model", cur_alias);
            const bool stream = body.bool_or("stream", false);
            bool include_usage = true;
            if (const Json * so = body.get("stream_options"); so && so->is_obj() && so->get("include_usage")) {
                include_usage = so->bool_or("include_usage", true);
            }

            int max_tokens = 32768;
            int req_mt = 0;
            if (body.get("max_completion_tokens") && body.get("max_completion_tokens")->is_num()) {
                req_mt = (int) body.int_or("max_completion_tokens", 0);
            } else if (body.get("max_tokens") && body.get("max_tokens")->is_num()) {
                req_mt = (int) body.int_or("max_tokens", 0);
            } else if (body.get("num_predict") && body.get("num_predict")->is_num()) {
                req_mt = (int) body.int_or("num_predict", 0);
            }
            // Treat <= 0 (e.g. Open WebUI / Ollama max_tokens = -1 or 0 for "unlimited") as engine default!
            if (req_mt > 0) max_tokens = req_mt;
            max_tokens = std::max(1, std::min(max_tokens, engine.max_seq_len() - 64));

            // Build exact model chat + tool-call token prompt first so we know whether thinking is active.
            const SimpleTokenizer & tok = engine.tokenizer();
            PromptBuildResult pbr = build_chat_prompt(tok, engine.config(), tmpl_profile, body, engine.has_vision());
            if (!pbr.vision_error.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request",
                                          "{\"error\":{\"message\":" + json_escape(pbr.vision_error) + "}}", cors_origin);
                return false;
            }
            if ((int) pbr.tokens.size() >= engine.max_seq_len() - 32) {
                (void) send_json_response(cfd, 400, "Bad Request",
                                          "{\"error\":{\"message\":\"Prompt exceeds engine max_seq_len\"}}");
                return false;
            }
            const int avail = std::max(1, engine.max_seq_len() - (int) pbr.tokens.size() - 32);
            max_tokens = std::min(max_tokens, avail);

            SamplingParams sp;
            const bool is_minicpm5 = (engine.config().architecture == "minicpm5_moe");
            const bool is_qwen38   = (engine.config().architecture == "qwen4exp");
            const bool is_gemma4   = (engine.config().architecture == "gemma4" || engine.config().architecture == "gemma4_text");
            const bool is_ds41     = engine.is_deepseek41() || (engine.config().architecture == "deepseek41");
            const bool is_ling33   = engine.is_ling33()     || (engine.config().architecture == "ling33");
            const bool has_temp    = (body.get("temperature") && body.get("temperature")->is_num());
            const double def_temp  = (is_gemma4 || is_ling33) ? 1.0 : (is_qwen38 ? (pbr.thinking_active ? 0.6 : 0.7) : 0.6);
            const double req_temp  = body.num_or("temperature", def_temp);
            const bool   is_zero_t = (has_temp && req_temp <= 1e-6);
            // Official sampling defaults when client omits parameters; explicit temperature=0 runs exact greedy.
            // DeepSeek-V4.1 & Ling-3.3-flash MUST default to presence_penalty=0.0 (Qwen's 1.5 penalty hurts coding & DSpark!).
            sp.temperature        = (float) req_temp;
            sp.top_p              = (float) body.num_or("top_p", is_zero_t ? 1.0 : ((is_ds41 || is_ling33) ? 0.95 : (is_gemma4 ? 0.95 : (is_qwen38 ? (pbr.thinking_active ? 0.95 : 0.80) : (has_temp ? 1.0 : 0.95)))));
            sp.top_k              = (int)   body.int_or("top_k", is_zero_t ? 0   : (is_ds41 ? 0 : (is_ling33 ? 20 : (is_gemma4 ? 64 : (is_qwen38 ? 20 : (has_temp ? 0 : 20))))));
            sp.min_p              = (float) body.num_or("min_p", 0.0);
            const double rep_pen  = (body.get("repetition_penalty") && body.get("repetition_penalty")->is_num())
                                        ? body.num_or("repetition_penalty", 1.0)
                                        : body.num_or("repeat_penalty", 1.0);
            sp.repetition_penalty = (float) rep_pen;
            sp.presence_penalty   = (float) body.num_or("presence_penalty",
                                                        (has_temp || is_ds41 || is_ling33 || is_minicpm5 || is_gemma4) ? 0.0 : (is_qwen38 ? (pbr.thinking_active ? 0.0 : 1.5) : 1.5));
            sp.frequency_penalty  = (float) body.num_or("frequency_penalty", 0.0);
            sp.seed               = (uint64_t) std::max<int64_t>(0, body.int_or("seed", 0));
            sp.cache_prompt       = body.bool_or("cache_prompt", true);
            configure_think_guard(body, tmpl_profile, pbr.thinking_active, pbr.thinking_allowed, sp.think_guard);

            if (const Json * jstop = body.get("stop")) {
                if (jstop->is_str() && !jstop->sval.empty()) {
                    sp.stop_strings.push_back(jstop->sval);
                } else if (jstop->is_arr()) {
                    for (const auto & s : jstop->arr) {
                        if (s.is_str() && !s.sval.empty()) sp.stop_strings.push_back(s.sval);
                    }
                }
            }

            const int32_t id_think_end = tmpl_profile.id_think_end;
            const int32_t id_tc_start  = tmpl_profile.uses_minicpm_xml ? tok.find_token_id("<function")
                                       : (tmpl_profile.uses_gemma4_tc  ? tok.find_token_id("<|tool_call>")
                                                                       : tok.find_token_id("<tool_call>"));
            const int32_t id_tc_end    = tmpl_profile.uses_minicpm_xml ? tok.find_token_id("</function>")
                                       : (tmpl_profile.uses_gemma4_tc  ? tok.find_token_id("<tool_call|>")
                                                                       : tok.find_token_id("</tool_call>"));
            for (int32_t sid : tmpl_profile.stop_token_ids) {
                sp.stop_token_ids.push_back(sid);
            }

            const int64_t created = unix_now_s();
            const uint64_t seq = ++req_seq;
            char cid_buf[64];
            std::snprintf(cid_buf, sizeof(cid_buf), "chatcmpl-rocmfpx-%lld-%llu",
                          (long long) created, (unsigned long long) seq);
            const std::string cmpl_id = cid_buf;

            const bool has_req_tools = (body.get("tools") && body.get("tools")->is_arr() && !body.get("tools")->arr.empty());
            const bool think_disabled = !pbr.thinking_allowed;

            std::unique_lock<std::mutex> lk(gpu_mtx, std::defer_lock);
            if (engine.parallel_slots() <= 1 && !engine.is_dp()) lk.lock();

            {
                std::string vis_err;
                if (!prepare_ling33_vision_for_request(engine, pbr, vis_err)) {
                    (void) send_json_response(cfd, 500, "Internal Server Error",
                                              "{\"error\":{\"message\":" + json_escape(vis_err) + "}}", cors_origin);
                    return false;
                }
            }

            if (stream) {
                if (!send_sse_headers(cfd, cors_origin)) return false;
                // Opening role delta (standard OpenAI SSE convention expected by pi / OpenAI SDKs)
                if (!send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                  "{\"role\":\"assistant\",\"content\":\"\"}", nullptr))) {
                    return false;
                }

                bool sock_ok = true;
                auto last_ka = std::chrono::steady_clock::now();
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool {
                        if (!sock_ok) return false;
                        last_ka = std::chrono::steady_clock::now();
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                               "{\"reasoning_content\":" + json_escape(rtxt) + "}", nullptr));
                        return sock_ok;
                    },
                    [&](const std::string & ctxt) -> bool {
                        if (!sock_ok) return false;
                        last_ka = std::chrono::steady_clock::now();
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                               "{\"content\":" + json_escape(ctxt) + "}", nullptr));
                        return sock_ok;
                    },
                    nullptr,
                    [&](const ToolCallDelta & td) -> bool {
                        if (!sock_ok) return false;
                        last_ka = std::chrono::steady_clock::now();
                        Json fn = Json::make_obj();
                        if (td.is_start) {
                            fn.set("name", Json::make_str(td.name));
                        }
                        fn.set("arguments", Json::make_str(td.arguments));
                        Json item = Json::make_obj();
                        item.set("index", Json::make_num((double) td.index));
                        if (td.is_start) {
                            item.set("id", Json::make_str(td.id));
                            item.set("type", Json::make_str("function"));
                        }
                        item.set("function", std::move(fn));
                        Json tcs = Json::make_arr();
                        tcs.arr.push_back(std::move(item));
                        Json delta = Json::make_obj();
                        delta.set("tool_calls", std::move(tcs));
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, json_dump(delta), nullptr));
                        return sock_ok;
                    },
                    tmpl_profile.uses_minicpm_xml,
                    &tmpl_profile,
                    has_req_tools,
                    think_disabled);

                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool {
                        if (!parser.feed(tid, piece)) return false;
                        // Emit valid empty OpenAI delta chunk every >=4s while silently buffering large tool calls
                        // (e.g. DSML write_file with thousands of tokens) so client stream watchdogs never time out!
                        const auto now_ka = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double>(now_ka - last_ka).count() >= 4.0) {
                            last_ka = now_ka;
                            sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "{}", nullptr));
                            if (!sock_ok) return false;
                        }
                        return true;
                    },
                    pbr.prefix_ckpt_len,
                    [&](int /*done_tok*/, int /*tot_tok*/) -> bool {
                        if (!sock_ok) return false;
                        // Emit a valid empty OpenAI delta chunk every >=4s during long prefills so
                        // BOTH socket-level AND OpenAI-SDK async-iterator watchdogs stay alive & detect disconnects!
                        const auto now_ka = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double>(now_ka - last_ka).count() >= 4.0) {
                            last_ka = now_ka;
                            sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "{}", nullptr));
                        } else {
                            sock_ok = send_str(cfd, ": keepalive\n\n");
                        }
                        return sock_ok;
                    });
                if (gen_ok && sock_ok) {
                    const bool was_trunc = (m.finish_reason == "length");
                    (void) parser.finish(was_trunc);
                    const std::string fr = (was_trunc && parser.had_truncated_tool_call())
                                               ? std::string("length")
                                               : ((parser.tool_call_count() > 0) ? std::string("tool_calls") : m.finish_reason);
                    (void) send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "{}", fr.c_str()));
                    if (include_usage) {
                        Json ptd = Json::make_obj();
                        ptd.set("cached_tokens", Json::make_num((double) m.cached_prefix_tokens));
                        Json u = Json::make_obj();
                        u.set("prompt_tokens", Json::make_num((double) m.prompt_tokens));
                        u.set("completion_tokens", Json::make_num((double) m.generated_tokens));
                        u.set("total_tokens", Json::make_num((double) (m.prompt_tokens + m.generated_tokens)));
                        u.set("prompt_tokens_details", std::move(ptd));
                        const std::string uj = json_dump(u);
                        const std::string tj = json_dump(make_timings_json(m));
                        (void) send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "", nullptr, &uj, &tj));
                    }
                    (void) send_str(cfd, "data: [DONE]\n\n");
                    record_run(m, fr);
                    std::fprintf(stderr,
                                 "[HTTP] POST %s (SSE) | prompt=%d (cached=%d) | gen=%d | prefill=%.0f tok/s (%.1f ms) | decode=%.1f tok/s | spec_al=%.2f (%llu/%llu) | tools=%d | finish=%s\n",
                                 req.path.c_str(), m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens,
                                 m.prefill_tok_s, m.prefill_ms, m.decode_tok_s,
                                 m.spec.mean_accepted_len(), (unsigned long long) m.spec.total_accepted, (unsigned long long) m.spec.total_drafted,
                                 parser.tool_call_count(), fr.c_str());
                    if (engine.is_deepseek41()) (void) engine.rebalance_ds41_hot_experts(0, 0);
                } else {
                    std::fprintf(stderr,
                                 "[HTTP] POST %s (SSE) ABORTED | prompt=%d (cached=%d) | gen=%d | gen_ok=%d sock_ok=%d\n",
                                 req.path.c_str(), m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens,
                                 (int) gen_ok, (int) sock_ok);
                }
            } else {
                std::string full_reasoning;
                std::string full_content;
                std::vector<ParsedToolCall> full_tools;
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool { full_reasoning += rtxt; return true; },
                    [&](const std::string & ctxt) -> bool { full_content   += ctxt; return true; },
                    [&](const ParsedToolCall & tc) -> bool { full_tools.push_back(tc); return true; },
                    nullptr,
                    tmpl_profile.uses_minicpm_xml,
                    &tmpl_profile,
                    has_req_tools,
                    think_disabled);

                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool {
                        return parser.feed(tid, piece);
                    },
                    pbr.prefix_ckpt_len);
                if (!gen_ok) {
                    (void) send_json_response(cfd, 500, "Internal Server Error",
                                              "{\"error\":{\"message\":\"Inference failed\"}}");
                    return false;
                }
                const bool was_trunc = (m.finish_reason == "length");
                (void) parser.finish(was_trunc);
                const std::string fr = (was_trunc && parser.had_truncated_tool_call())
                                           ? std::string("length")
                                           : ((!full_tools.empty()) ? std::string("tool_calls") : m.finish_reason);

                Json msg = Json::make_obj();
                msg.set("role", Json::make_str("assistant"));
                if (!full_content.empty() || full_tools.empty()) {
                    msg.set("content", Json::make_str(full_content));
                } else {
                    msg.set("content", Json::make_null());
                }
                if (!full_reasoning.empty()) {
                    msg.set("reasoning_content", Json::make_str(full_reasoning));
                }
                if (!full_tools.empty()) {
                    Json tcs = Json::make_arr();
                    for (const auto & tc : full_tools) {
                        Json fn = Json::make_obj();
                        fn.set("name", Json::make_str(tc.name));
                        fn.set("arguments", Json::make_str(tc.arguments_json));
                        Json item = Json::make_obj();
                        item.set("id", Json::make_str(tc.id));
                        item.set("type", Json::make_str("function"));
                        item.set("function", std::move(fn));
                        tcs.arr.push_back(std::move(item));
                    }
                    msg.set("tool_calls", std::move(tcs));
                }

                Json choice = Json::make_obj();
                choice.set("index", Json::make_num(0));
                choice.set("message", std::move(msg));
                choice.set("finish_reason", Json::make_str(fr));
                Json choices = Json::make_arr();
                choices.arr.push_back(std::move(choice));

                Json ptd = Json::make_obj();
                ptd.set("cached_tokens", Json::make_num((double) m.cached_prefix_tokens));
                Json usage = Json::make_obj();
                usage.set("prompt_tokens", Json::make_num((double) m.prompt_tokens));
                usage.set("completion_tokens", Json::make_num((double) m.generated_tokens));
                usage.set("total_tokens", Json::make_num((double) (m.prompt_tokens + m.generated_tokens)));
                usage.set("prompt_tokens_details", std::move(ptd));

                Json timings = make_timings_json(m);

                Json resp = Json::make_obj();
                resp.set("id", Json::make_str(cmpl_id));
                resp.set("object", Json::make_str("chat.completion"));
                resp.set("created", Json::make_num((double) created));
                resp.set("model", Json::make_str(req_model));
                resp.set("choices", std::move(choices));
                resp.set("usage", std::move(usage));
                resp.set("timings", std::move(timings));

                const bool sent_ok = send_json_response(cfd, 200, "OK", json_dump(resp), cors_origin, "", wants_ka);
                record_run(m, fr);
                std::fprintf(stderr,
                             "[HTTP] POST %s | prompt=%d (cached=%d) | gen=%d | prefill=%.0f tok/s (%.1f ms) | decode=%.1f tok/s | spec_al=%.2f (%llu/%llu) | tools=%zu | finish=%s\n",
                             req.path.c_str(), m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens,
                             m.prefill_tok_s, m.prefill_ms, m.decode_tok_s,
                             m.spec.mean_accepted_len(), (unsigned long long) m.spec.total_accepted, (unsigned long long) m.spec.total_drafted,
                             full_tools.size(), fr.c_str());
                if (engine.is_deepseek41()) (void) engine.rebalance_ds41_hot_experts(0, 0);
                return sent_ok && wants_ka;
            }

            return false;
        }

        // OpenAI Responses API endpoint (/v1/responses, used by Open WebUI "API Type: Responses" and newer SDKs!)
        if (req.method == "POST" && (req.path == "/v1/responses" || req.path == "/responses")) {
            InferGuard ig(reload_mtx, reload_cv, active_infer, reloading);
            if (!ig.acquired) {
                (void) send_json_response(cfd, 503, "Service Unavailable",
                                          "{\"error\":{\"message\":\"Model reload in progress, please retry shortly\"}}", cors_origin);
                return false;
            }
            const std::string cur_alias = get_model_alias();
            const ChatTemplateProfile tmpl_profile = get_tmpl_profile();
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}", cors_origin);
                return false;
            }

            // Translate Responses API payload (instructions + input + flat tools) into canonical Chat Completions JSON.
            Json chat_req = body;
            Json msgs = Json::make_arr();
            if (const Json * inst = body.get("instructions"); inst && inst->is_str() && !inst->sval.empty()) {
                Json sm = Json::make_obj();
                sm.set("role", Json::make_str("system"));
                sm.set("content", Json::make_str(inst->sval));
                msgs.arr.push_back(std::move(sm));
            }
            if (const Json * inp = body.get("input")) {
                if (inp->is_str()) {
                    Json um = Json::make_obj();
                    um.set("role", Json::make_str("user"));
                    um.set("content", Json::make_str(inp->sval));
                    msgs.arr.push_back(std::move(um));
                } else if (inp->is_arr()) {
                    for (const auto & item : inp->arr) {
                        if (item.is_str()) {
                            Json um = Json::make_obj();
                            um.set("role", Json::make_str("user"));
                            um.set("content", Json::make_str(item.sval));
                            msgs.arr.push_back(std::move(um));
                        } else if (item.is_obj()) {
                            const std::string tp = item.str_or("type", "");
                            if (tp == "function_call") {
                                Json fn = Json::make_obj();
                                fn.set("name", Json::make_str(item.str_or("name")));
                                fn.set("arguments", Json::make_str(item.str_or("arguments", "{}")));
                                Json tc = Json::make_obj();
                                tc.set("id", Json::make_str(item.str_or("call_id", item.str_or("id"))));
                                tc.set("type", Json::make_str("function"));
                                tc.set("function", std::move(fn));
                                if (!msgs.arr.empty() && msgs.arr.back().str_or("role") == "assistant" &&
                                    msgs.arr.back().get("tool_calls") && msgs.arr.back().get("tool_calls")->is_arr()) {
                                    Json tcs = *msgs.arr.back().get("tool_calls");
                                    tcs.arr.push_back(std::move(tc));
                                    msgs.arr.back().set("tool_calls", std::move(tcs));
                                } else {
                                    Json tcs = Json::make_arr();
                                    tcs.arr.push_back(std::move(tc));
                                    Json am = Json::make_obj();
                                    am.set("role", Json::make_str("assistant"));
                                    am.set("content", Json::make_str(""));
                                    am.set("tool_calls", std::move(tcs));
                                    msgs.arr.push_back(std::move(am));
                                }
                            } else if (tp == "function_call_output") {
                                Json tm = Json::make_obj();
                                tm.set("role", Json::make_str("tool"));
                                tm.set("tool_call_id", Json::make_str(item.str_or("call_id")));
                                tm.set("content", Json::make_str(render_content_field(item.get("output"))));
                                msgs.arr.push_back(std::move(tm));
                            } else if (tp == "reasoning") {
                                continue;
                            } else {
                                Json m = Json::make_obj();
                                m.set("role", Json::make_str(item.str_or("role", "user")));
                                if (const Json * ic = item.get("content"); ic && ic->is_arr()) {
                                    m.set("content", *ic);
                                } else {
                                    m.set("content", Json::make_str(render_content_field(item.get("content"))));
                                }
                                msgs.arr.push_back(std::move(m));
                            }
                        }
                    }
                }
            }
            chat_req.set("messages", std::move(msgs));
            if (const Json * rt = body.get("tools"); rt && rt->is_arr()) {
                Json ctools = Json::make_arr();
                for (const auto & t : rt->arr) {
                    if (!t.is_obj()) continue;
                    if (t.get("function") && t.get("function")->is_obj()) {
                        ctools.arr.push_back(t);
                    } else if (t.str_or("type") == "function" && !t.str_or("name").empty()) {
                        Json fn = Json::make_obj();
                        fn.set("name", Json::make_str(t.str_or("name")));
                        if (t.get("description")) fn.set("description", *t.get("description"));
                        if (t.get("parameters"))  fn.set("parameters",  *t.get("parameters"));
                        Json wrapped = Json::make_obj();
                        wrapped.set("type", Json::make_str("function"));
                        wrapped.set("function", std::move(fn));
                        ctools.arr.push_back(std::move(wrapped));
                    }
                }
                if (!ctools.arr.empty()) chat_req.set("tools", std::move(ctools));
            }

            const std::string req_model = body.str_or("model", cur_alias);
            const bool stream = body.bool_or("stream", false);
            int max_tokens = 32768;
            int req_mt = 0;
            if (body.get("max_output_tokens") && body.get("max_output_tokens")->is_num()) {
                req_mt = (int) body.int_or("max_output_tokens", 0);
            } else if (body.get("max_tokens") && body.get("max_tokens")->is_num()) {
                req_mt = (int) body.int_or("max_tokens", 0);
            }
            if (req_mt > 0) max_tokens = req_mt;
            max_tokens = std::max(1, std::min(max_tokens, engine.max_seq_len() - 64));

            const SimpleTokenizer & tok = engine.tokenizer();
            PromptBuildResult pbr = build_chat_prompt(tok, engine.config(), tmpl_profile, chat_req, engine.has_vision());
            if (!pbr.vision_error.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request",
                                          "{\"error\":{\"message\":" + json_escape(pbr.vision_error) + "}}", cors_origin);
                return false;
            }
            if ((int) pbr.tokens.size() >= engine.max_seq_len() - 32) {
                (void) send_json_response(cfd, 400, "Bad Request",
                                          "{\"error\":{\"message\":\"Prompt exceeds engine max_seq_len\"}}", cors_origin);
                return false;
            }
            max_tokens = std::min(max_tokens, std::max(1, engine.max_seq_len() - (int) pbr.tokens.size() - 32));

            SamplingParams sp;
            const bool is_minicpm5 = (engine.config().architecture == "minicpm5_moe");
            const bool is_qwen38   = (engine.config().architecture == "qwen4exp");
            const bool is_gemma4   = (engine.config().architecture == "gemma4" || engine.config().architecture == "gemma4_text");
            const bool is_ds41     = engine.is_deepseek41() || (engine.config().architecture == "deepseek41");
            const bool is_ling33   = engine.is_ling33()     || (engine.config().architecture == "ling33");
            const bool has_temp    = (body.get("temperature") && body.get("temperature")->is_num());
            const double def_temp  = (is_gemma4 || is_ling33) ? 1.0 : (is_qwen38 ? (pbr.thinking_active ? 0.6 : 0.7) : 0.6);
            const double req_temp  = body.num_or("temperature", def_temp);
            const bool   is_zero_t = (has_temp && req_temp <= 1e-6);
            sp.temperature        = (float) req_temp;
            sp.top_p              = (float) body.num_or("top_p", is_zero_t ? 1.0 : ((is_ds41 || is_ling33) ? 0.95 : (is_gemma4 ? 0.95 : (is_qwen38 ? (pbr.thinking_active ? 0.95 : 0.80) : (has_temp ? 1.0 : 0.95)))));
            sp.top_k              = (int)   body.int_or("top_k", is_zero_t ? 0   : (is_ds41 ? 0 : (is_ling33 ? 20 : (is_gemma4 ? 64 : (is_qwen38 ? 20 : (has_temp ? 0 : 20))))));
            sp.repetition_penalty = (float) body.num_or("repetition_penalty", body.num_or("repeat_penalty", 1.0));
            sp.presence_penalty   = (float) body.num_or("presence_penalty", (has_temp || is_ds41 || is_ling33 || is_minicpm5 || is_gemma4) ? 0.0 : (is_qwen38 ? (pbr.thinking_active ? 0.0 : 1.5) : 1.5));
            sp.seed               = (uint64_t) std::max<int64_t>(0, body.int_or("seed", 0));
            sp.cache_prompt       = body.bool_or("cache_prompt", true);
            for (int32_t sid : tmpl_profile.stop_token_ids) sp.stop_token_ids.push_back(sid);
            configure_think_guard(body, tmpl_profile, pbr.thinking_active, pbr.thinking_allowed, sp.think_guard);

            const int32_t id_think_end = tmpl_profile.id_think_end;
            const int32_t id_tc_start  = tmpl_profile.uses_minicpm_xml ? tok.find_token_id("<function")
                                       : (tmpl_profile.uses_gemma4_tc  ? tok.find_token_id("<|tool_call>")
                                                                       : tok.find_token_id("<tool_call>"));
            const int32_t id_tc_end    = tmpl_profile.uses_minicpm_xml ? tok.find_token_id("</function>")
                                       : (tmpl_profile.uses_gemma4_tc  ? tok.find_token_id("<tool_call|>")
                                                                       : tok.find_token_id("</tool_call>"));
            const bool has_req_tools   = (chat_req.get("tools") && chat_req.get("tools")->is_arr() && !chat_req.get("tools")->arr.empty());

            const int64_t created = unix_now_s();
            const uint64_t seq    = ++req_seq;
            char rid_buf[64];
            std::snprintf(rid_buf, sizeof(rid_buf), "resp_rocmfpx_%lld_%llu", (long long) created, (unsigned long long) seq);
            const std::string resp_id = rid_buf;
            const std::string rsn_id  = "rs_" + std::to_string(seq);
            const std::string msg_id  = "msg_" + std::to_string(seq);

            std::unique_lock<std::mutex> lk(gpu_mtx, std::defer_lock);
            if (engine.parallel_slots() <= 1 && !engine.is_dp()) lk.lock();
            {
                std::string vis_err;
                if (!prepare_ling33_vision_for_request(engine, pbr, vis_err)) {
                    (void) send_json_response(cfd, 500, "Internal Server Error",
                                              "{\"error\":{\"message\":" + json_escape(vis_err) + "}}", cors_origin);
                    return false;
                }
            }
            if (stream) {
                if (!send_sse_headers(cfd, cors_origin)) return false;
                bool sock_ok = true;
                int out_idx = 0;
                int rsn_idx = -1, msg_idx = -1;
                std::string full_reasoning, full_content;
                struct RespTc { int out_idx; std::string id; std::string name; std::string args; };
                std::vector<RespTc> tcs_seen;

                auto send_ev = [&](const std::string & etype, const Json & payload) -> bool {
                    if (!sock_ok) return false;
                    sock_ok = send_str(cfd, "event: " + etype + "\ndata: " + json_dump(payload) + "\n\n");
                    return sock_ok;
                };
                {
                    Json r0 = Json::make_obj();
                    r0.set("id", Json::make_str(resp_id));
                    r0.set("object", Json::make_str("response"));
                    r0.set("created_at", Json::make_int(created));
                    r0.set("status", Json::make_str("in_progress"));
                    r0.set("model", Json::make_str(req_model));
                    r0.set("output", Json::make_arr());
                    Json ev = Json::make_obj();
                    ev.set("type", Json::make_str("response.created"));
                    ev.set("response", std::move(r0));
                    (void) send_ev("response.created", ev);
                }
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool {
                        if (!sock_ok) return false;
                        if (rsn_idx < 0) {
                            rsn_idx = out_idx++;
                            Json it = Json::make_obj();
                            it.set("id", Json::make_str(rsn_id));
                            it.set("type", Json::make_str("reasoning"));
                            it.set("status", Json::make_str("in_progress"));
                            it.set("summary", Json::make_arr());
                            it.set("content", Json::make_arr());
                            Json ev = Json::make_obj();
                            ev.set("type", Json::make_str("response.output_item.added"));
                            ev.set("output_index", Json::make_int(rsn_idx));
                            ev.set("item", std::move(it));
                            if (!send_ev("response.output_item.added", ev)) return false;
                        }
                        full_reasoning += rtxt;
                        Json ev = Json::make_obj();
                        ev.set("type", Json::make_str("response.reasoning_text.delta"));
                        ev.set("item_id", Json::make_str(rsn_id));
                        ev.set("output_index", Json::make_int(rsn_idx));
                        ev.set("content_index", Json::make_int(0));
                        ev.set("delta", Json::make_str(rtxt));
                        return send_ev("response.reasoning_text.delta", ev);
                    },
                    [&](const std::string & ctxt) -> bool {
                        if (!sock_ok) return false;
                        if (msg_idx < 0) {
                            msg_idx = out_idx++;
                            Json it = Json::make_obj();
                            it.set("id", Json::make_str(msg_id));
                            it.set("type", Json::make_str("message"));
                            it.set("status", Json::make_str("in_progress"));
                            it.set("role", Json::make_str("assistant"));
                            it.set("content", Json::make_arr());
                            Json ev = Json::make_obj();
                            ev.set("type", Json::make_str("response.output_item.added"));
                            ev.set("output_index", Json::make_int(msg_idx));
                            ev.set("item", std::move(it));
                            if (!send_ev("response.output_item.added", ev)) return false;
                            Json pt = Json::make_obj();
                            pt.set("type", Json::make_str("output_text"));
                            pt.set("text", Json::make_str(""));
                            Json ev2 = Json::make_obj();
                            ev2.set("type", Json::make_str("response.content_part.added"));
                            ev2.set("item_id", Json::make_str(msg_id));
                            ev2.set("output_index", Json::make_int(msg_idx));
                            ev2.set("content_index", Json::make_int(0));
                            ev2.set("part", std::move(pt));
                            if (!send_ev("response.content_part.added", ev2)) return false;
                        }
                        full_content += ctxt;
                        Json ev = Json::make_obj();
                        ev.set("type", Json::make_str("response.output_text.delta"));
                        ev.set("item_id", Json::make_str(msg_id));
                        ev.set("output_index", Json::make_int(msg_idx));
                        ev.set("content_index", Json::make_int(0));
                        ev.set("delta", Json::make_str(ctxt));
                        return send_ev("response.output_text.delta", ev);
                    },
                    nullptr,
                    [&](const ToolCallDelta & td) -> bool {
                        if (!sock_ok) return false;
                        if (td.is_start) {
                            int tidx = out_idx++;
                            tcs_seen.push_back({ tidx, td.id, td.name, "" });
                            Json it = Json::make_obj();
                            it.set("id", Json::make_str(td.id));
                            it.set("type", Json::make_str("function_call"));
                            it.set("status", Json::make_str("in_progress"));
                            it.set("call_id", Json::make_str(td.id));
                            it.set("name", Json::make_str(td.name));
                            it.set("arguments", Json::make_str(""));
                            Json ev = Json::make_obj();
                            ev.set("type", Json::make_str("response.output_item.added"));
                            ev.set("output_index", Json::make_int(tidx));
                            ev.set("item", std::move(it));
                            if (!send_ev("response.output_item.added", ev)) return false;
                        }
                        if (!tcs_seen.empty() && !td.arguments.empty()) {
                            auto & cur = tcs_seen.back();
                            cur.args += td.arguments;
                            Json ev = Json::make_obj();
                            ev.set("type", Json::make_str("response.function_call_arguments.delta"));
                            ev.set("item_id", Json::make_str(cur.id));
                            ev.set("output_index", Json::make_int(cur.out_idx));
                            ev.set("delta", Json::make_str(td.arguments));
                            return send_ev("response.function_call_arguments.delta", ev);
                        }
                        return true;
                    },
                    tmpl_profile.uses_minicpm_xml, &tmpl_profile, has_req_tools, !pbr.thinking_allowed);

                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool { return parser.feed(tid, piece); },
                    pbr.prefix_ckpt_len,
                    [&](int /*done_tok*/, int /*tot_tok*/) -> bool {
                        if (!sock_ok) return false;
                        sock_ok = send_str(cfd, ": keepalive\n\n");
                        return sock_ok;
                    });
                if (gen_ok && sock_ok) {
                    (void) parser.finish(m.finish_reason == "length");
                    Json out_arr = Json::make_arr();
                    if (rsn_idx >= 0) {
                        Json rp = Json::make_obj();
                        rp.set("type", Json::make_str("reasoning_text"));
                        rp.set("text", Json::make_str(full_reasoning));
                        Json rc = Json::make_arr(); rc.arr.push_back(std::move(rp));
                        Json ri = Json::make_obj();
                        ri.set("id", Json::make_str(rsn_id));
                        ri.set("type", Json::make_str("reasoning"));
                        ri.set("status", Json::make_str("completed"));
                        ri.set("summary", Json::make_arr());
                        ri.set("content", std::move(rc));
                        out_arr.arr.push_back(std::move(ri));
                    }
                    if (msg_idx >= 0) {
                        Json mp = Json::make_obj();
                        mp.set("type", Json::make_str("output_text"));
                        mp.set("text", Json::make_str(full_content));
                        Json mc = Json::make_arr(); mc.arr.push_back(std::move(mp));
                        Json mi = Json::make_obj();
                        mi.set("id", Json::make_str(msg_id));
                        mi.set("type", Json::make_str("message"));
                        mi.set("status", Json::make_str("completed"));
                        mi.set("role", Json::make_str("assistant"));
                        mi.set("content", std::move(mc));
                        out_arr.arr.push_back(std::move(mi));
                    }
                    for (const auto & tc : tcs_seen) {
                        Json fi = Json::make_obj();
                        fi.set("id", Json::make_str(tc.id));
                        fi.set("type", Json::make_str("function_call"));
                        fi.set("status", Json::make_str("completed"));
                        fi.set("call_id", Json::make_str(tc.id));
                        fi.set("name", Json::make_str(tc.name));
                        fi.set("arguments", Json::make_str(tc.args));
                        out_arr.arr.push_back(std::move(fi));
                    }
                    Json u = Json::make_obj();
                    u.set("input_tokens", Json::make_int(m.prompt_tokens));
                    u.set("output_tokens", Json::make_int(m.generated_tokens));
                    u.set("total_tokens", Json::make_int(m.prompt_tokens + m.generated_tokens));
                    const bool is_incomp = (m.finish_reason == "length" && parser.tool_call_count() == 0);
                    const std::string fin_status = is_incomp ? "incomplete" : "completed";
                    const std::string fin_ev     = is_incomp ? "response.incomplete" : "response.completed";
                    Json fin = Json::make_obj();
                    fin.set("id", Json::make_str(resp_id));
                    fin.set("object", Json::make_str("response"));
                    fin.set("created_at", Json::make_int(created));
                    fin.set("status", Json::make_str(fin_status));
                    if (is_incomp) {
                        Json inc = Json::make_obj();
                        inc.set("reason", Json::make_str("max_output_tokens"));
                        fin.set("incomplete_details", std::move(inc));
                    }
                    fin.set("model", Json::make_str(req_model));
                    fin.set("output", std::move(out_arr));
                    fin.set("usage", std::move(u));
                    fin.set("timings", make_timings_json(m));
                    Json ev = Json::make_obj();
                    ev.set("type", Json::make_str(fin_ev));
                    ev.set("response", std::move(fin));
                    (void) send_ev(fin_ev, ev);
                    record_run(m, (parser.tool_call_count() > 0) ? "tool_calls" : m.finish_reason);
                }
            } else {
                std::string full_reasoning, full_content;
                std::vector<ParsedToolCall> full_tools;
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool { full_reasoning += rtxt; return true; },
                    [&](const std::string & ctxt) -> bool { full_content   += ctxt; return true; },
                    [&](const ParsedToolCall & tc) -> bool { full_tools.push_back(tc); return true; },
                    nullptr, tmpl_profile.uses_minicpm_xml, &tmpl_profile, has_req_tools, !pbr.thinking_allowed);
                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool { return parser.feed(tid, piece); },
                    pbr.prefix_ckpt_len);
                if (!gen_ok) {
                    (void) send_json_response(cfd, 500, "Internal Server Error",
                                              "{\"error\":{\"message\":\"Inference failed\"}}", cors_origin);
                    return false;
                }
                (void) parser.finish(m.finish_reason == "length");
                Json out_arr = Json::make_arr();
                if (!full_reasoning.empty()) {
                    Json rp = Json::make_obj();
                    rp.set("type", Json::make_str("reasoning_text"));
                    rp.set("text", Json::make_str(full_reasoning));
                    Json rc = Json::make_arr(); rc.arr.push_back(std::move(rp));
                    Json ri = Json::make_obj();
                    ri.set("id", Json::make_str(rsn_id));
                    ri.set("type", Json::make_str("reasoning"));
                    ri.set("status", Json::make_str("completed"));
                    ri.set("summary", Json::make_arr());
                    ri.set("content", std::move(rc));
                    out_arr.arr.push_back(std::move(ri));
                }
                if (!full_content.empty() || full_tools.empty()) {
                    Json mp = Json::make_obj();
                    mp.set("type", Json::make_str("output_text"));
                    mp.set("text", Json::make_str(full_content));
                    Json mc = Json::make_arr(); mc.arr.push_back(std::move(mp));
                    Json mi = Json::make_obj();
                    mi.set("id", Json::make_str(msg_id));
                    mi.set("type", Json::make_str("message"));
                    mi.set("status", Json::make_str("completed"));
                    mi.set("role", Json::make_str("assistant"));
                    mi.set("content", std::move(mc));
                    out_arr.arr.push_back(std::move(mi));
                }
                for (const auto & tc : full_tools) {
                    Json fi = Json::make_obj();
                    fi.set("id", Json::make_str(tc.id));
                    fi.set("type", Json::make_str("function_call"));
                    fi.set("status", Json::make_str("completed"));
                    fi.set("call_id", Json::make_str(tc.id));
                    fi.set("name", Json::make_str(tc.name));
                    fi.set("arguments", Json::make_str(tc.arguments_json));
                    out_arr.arr.push_back(std::move(fi));
                }
                Json u = Json::make_obj();
                u.set("input_tokens", Json::make_int(m.prompt_tokens));
                u.set("output_tokens", Json::make_int(m.generated_tokens));
                u.set("total_tokens", Json::make_int(m.prompt_tokens + m.generated_tokens));
                const bool is_incomp = (m.finish_reason == "length" && full_tools.empty());
                Json resp = Json::make_obj();
                resp.set("id", Json::make_str(resp_id));
                resp.set("object", Json::make_str("response"));
                resp.set("created_at", Json::make_int(created));
                resp.set("status", Json::make_str(is_incomp ? "incomplete" : "completed"));
                if (is_incomp) {
                    Json inc = Json::make_obj();
                    inc.set("reason", Json::make_str("max_output_tokens"));
                    resp.set("incomplete_details", std::move(inc));
                }
                resp.set("model", Json::make_str(req_model));
                resp.set("output_text", Json::make_str(full_content));
                resp.set("output", std::move(out_arr));
                resp.set("usage", std::move(u));
                resp.set("timings", make_timings_json(m));
                const bool sent_ok = send_json_response(cfd, 200, "OK", json_dump(resp), cors_origin, "", wants_ka);
                record_run(m, !full_tools.empty() ? "tool_calls" : m.finish_reason);
                return sent_ok && wants_ka;
            }
            return false;
        }

        // Exact model BPE tokenizer helper (for scientific log-likelihood evaluation & token boundary alignment)
        if (req.method == "POST" && (req.path == "/v1/tokenize" || req.path == "/tokenize")) {
            InferGuard ig(reload_mtx, reload_cv, active_infer, reloading);
            if (!ig.acquired) {
                (void) send_json_response(cfd, 503, "Service Unavailable",
                                          "{\"error\":{\"message\":\"Model reload in progress, please retry shortly\"}}", cors_origin);
                return false;
            }
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}", cors_origin);
                return false;
            }
            const std::string text = body.str_or("content", body.str_or("text", body.str_or("prompt", "")));
            const bool add_special = body.bool_or("add_special", false);
            const std::vector<int32_t> ids = engine.tokenizer().encode(text, add_special);
            Json arr = Json::make_arr();
            arr.arr.reserve(ids.size());
            for (int32_t id : ids) arr.arr.push_back(Json::make_num((double) id));
            Json out = Json::make_obj();
            out.set("tokens", std::move(arr));
            out.set("count", Json::make_num((double) ids.size()));
            return send_json_response(cfd, 200, "OK", json_dump(out), cors_origin, "", wants_ka) && wants_ka;
        }

        // Standard OpenAI /v1/completions endpoint (supports echo=true, logprobs, max_tokens=0 for lm-evaluation-harness!)
        if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
            InferGuard ig(reload_mtx, reload_cv, active_infer, reloading);
            if (!ig.acquired) {
                (void) send_json_response(cfd, 503, "Service Unavailable",
                                          "{\"error\":{\"message\":\"Model reload in progress, please retry shortly\"}}", cors_origin);
                return false;
            }
            const std::string cur_alias = get_model_alias();
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                (void) send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}", cors_origin);
                return false;
            }

            const std::string req_model = body.str_or("model", cur_alias);
            const bool echo             = body.bool_or("echo", false);
            const bool add_bos          = body.bool_or("add_special_tokens", false);
            int max_tokens = 16;
            if (const Json * jm = body.get("max_tokens"); jm && jm->is_num()) {
                max_tokens = std::max(0, std::min((int) jm->nval, engine.max_seq_len() - 32));
            }
            bool want_logprobs = false;
            if (const Json * jl = body.get("logprobs")) {
                if (jl->is_num() && jl->nval >= 0) want_logprobs = true;
                else if (jl->is_bool() && jl->bval) want_logprobs = true;
            }

            const SimpleTokenizer & tok = engine.tokenizer();
            struct PromptItem {
                std::vector<int32_t> tokens;
                std::string          text;
                int                  eval_from = 1;
            };
            std::vector<PromptItem> items;
            auto parse_prompt_node = [&](const Json & node) -> bool {
                PromptItem pi;
                if (node.is_str()) {
                    pi.text   = node.sval;
                    pi.tokens = tok.encode(pi.text, add_bos);
                    items.push_back(std::move(pi));
                    return true;
                }
                if (node.is_arr() && !node.arr.empty() && node.arr[0].is_num()) {
                    pi.tokens.reserve(node.arr.size());
                    for (const auto & v : node.arr) {
                        if (!v.is_num()) return false;
                        pi.tokens.push_back((int32_t) v.nval);
                    }
                    pi.text = tok.decode(pi.tokens);
                    items.push_back(std::move(pi));
                    return true;
                }
                return false;
            };
            const Json * jp_node = body.get("prompt");
            bool prompt_ok = false;
            if (jp_node) {
                if (jp_node->is_str()) {
                    prompt_ok = parse_prompt_node(*jp_node);
                } else if (jp_node->is_arr() && !jp_node->arr.empty()) {
                    if (jp_node->arr[0].is_num()) {
                        prompt_ok = parse_prompt_node(*jp_node);
                    } else {
                        prompt_ok = true;
                        for (const auto & elem : jp_node->arr) {
                            if (!parse_prompt_node(elem)) { prompt_ok = false; break; }
                        }
                    }
                }
            }
            if (!prompt_ok || items.empty()) {
                (void) send_json_response(cfd, 400, "Bad Request",
                                          "{\"error\":{\"message\":\"prompt must be a string, token array, or list of prompts\"}}",
                                          cors_origin);
                return false;
            }
            if (const Json * jef = body.get("eval_from")) {
                if (jef->is_num()) {
                    for (auto & it : items) it.eval_from = std::max(1, (int) jef->nval);
                } else if (jef->is_arr() && jef->arr.size() == items.size()) {
                    for (size_t i = 0; i < items.size(); ++i) {
                        if (jef->arr[i].is_num()) items[i].eval_from = std::max(1, (int) jef->arr[i].nval);
                    }
                }
            }

            const int64_t created = unix_now_s();
            const uint64_t seq    = ++req_seq;
            char cid_buf[64];
            std::snprintf(cid_buf, sizeof(cid_buf), "cmpl-rocmfpx-%lld-%llu",
                          (long long) created, (unsigned long long) seq);

            Json choices = Json::make_arr();
            int total_prompt_toks = 0;
            int total_comp_toks   = 0;

            std::unique_lock<std::mutex> lk(gpu_mtx, std::defer_lock);
            if ((engine.parallel_slots() <= 1 && !engine.is_dp()) || want_logprobs) lk.lock();
            for (size_t ci = 0; ci < items.size(); ++ci) {
                auto & pi = items[ci];
                if ((int) pi.tokens.size() >= engine.max_seq_len() - 16) {
                    (void) send_json_response(cfd, 400, "Bad Request",
                                              "{\"error\":{\"message\":\"Prompt exceeds engine max_seq_len\"}}", cors_origin);
                    return false;
                }
                total_prompt_toks += (int) pi.tokens.size();

                std::vector<int32_t> all_toks = pi.tokens;
                std::string gen_text;
                std::string finish_reason = "length";
                if (max_tokens > 0) {
                    SamplingParams sp;
                    sp.temperature  = (float) body.num_or("temperature", 0.0);
                    sp.top_p        = (float) body.num_or("top_p", 1.0);
                    sp.top_k        = (int) body.int_or("top_k", 0);
                    sp.seed         = (uint64_t) std::max<int64_t>(0, body.int_or("seed", 0));
                    sp.cache_prompt = body.bool_or("cache_prompt", false);
                    RunMetrics m;
                    const bool gok = engine.generate_tokens(
                        pi.tokens, max_tokens, sp, m,
                        [&](int32_t tid, const std::string & piece) -> bool {
                            all_toks.push_back(tid);
                            gen_text += piece;
                            return true;
                        });
                    if (!gok) {
                        (void) send_json_response(cfd, 500, "Internal Server Error",
                                                  "{\"error\":{\"message\":\"Completion generation failed\"}}", cors_origin);
                        return false;
                    }
                    total_comp_toks += m.generated_tokens;
                    finish_reason = m.finish_reason;
                }

                Json choice = Json::make_obj();
                choice.set("index", Json::make_num((double) ci));
                choice.set("text", Json::make_str(echo ? (pi.text + gen_text) : gen_text));
                choice.set("finish_reason", Json::make_str(finish_reason));

                if (want_logprobs) {
                    const int ef = echo ? pi.eval_from : std::max(1, (int) pi.tokens.size());
                    InferenceEngine::TokenLogprobResult lpr;
                    if (!engine.eval_token_logprobs(all_toks, ef, lpr)) {
                        (void) send_json_response(cfd, 500, "Internal Server Error",
                                                  "{\"error\":{\"message\":\"Logprob evaluation failed\"}}", cors_origin);
                        return false;
                    }
                    const size_t start_i = echo ? 0 : pi.tokens.size();
                    Json j_toks = Json::make_arr();
                    Json j_lps  = Json::make_arr();
                    Json j_tops = Json::make_arr();
                    Json j_offs = Json::make_arr();
                    int byte_off = 0;
                    for (size_t k = 0; k < start_i; ++k) byte_off += (int) tok.decode_token(all_toks[k]).size();
                    for (size_t k = start_i; k < all_toks.size(); ++k) {
                        const std::string piece = tok.decode_token(all_toks[k]);
                        j_toks.arr.push_back(Json::make_str(piece));
                        j_offs.arr.push_back(Json::make_num((double) byte_off));
                        byte_off += (int) piece.size();
                        const float lp = lpr.logprobs[k];
                        if (std::isfinite(lp)) {
                            j_lps.arr.push_back(Json::make_num((double) lp));
                            Json top_obj = Json::make_obj();
                            if (lpr.top_ids[k] >= 0 && std::isfinite(lpr.top_logprobs[k])) {
                                top_obj.set(tok.decode_token(lpr.top_ids[k]), Json::make_num((double) lpr.top_logprobs[k]));
                            }
                            j_tops.arr.push_back(std::move(top_obj));
                        } else {
                            j_lps.arr.push_back(Json::make_null());
                            j_tops.arr.push_back(Json::make_null());
                        }
                    }
                    Json lp_obj = Json::make_obj();
                    lp_obj.set("tokens", std::move(j_toks));
                    lp_obj.set("token_logprobs", std::move(j_lps));
                    lp_obj.set("top_logprobs", std::move(j_tops));
                    lp_obj.set("text_offset", std::move(j_offs));
                    choice.set("logprobs", std::move(lp_obj));
                } else {
                    choice.set("logprobs", Json::make_null());
                }
                choices.arr.push_back(std::move(choice));
            }

            Json usage = Json::make_obj();
            usage.set("prompt_tokens", Json::make_num((double) total_prompt_toks));
            usage.set("completion_tokens", Json::make_num((double) total_comp_toks));
            usage.set("total_tokens", Json::make_num((double) (total_prompt_toks + total_comp_toks)));

            Json resp = Json::make_obj();
            resp.set("id", Json::make_str(cid_buf));
            resp.set("object", Json::make_str("text_completion"));
            resp.set("created", Json::make_num((double) created));
            resp.set("model", Json::make_str(req_model));
            resp.set("choices", std::move(choices));
            resp.set("usage", std::move(usage));
            return send_json_response(cfd, 200, "OK", json_dump(resp), cors_origin, "", wants_ka) && wants_ka;
        }

        (void) send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        return false;
    };

    auto handle_client = [&](fpx::sock_t cfd) {
        fpx::set_nodelay(cfd);
        std::string carry;
        for (int req_i = 0; req_i < 256 && !g_stop_server.load(std::memory_order_relaxed); ++req_i) {
            if (!handle_one(cfd, carry, req_i > 0, req_i < 255)) break;
        }
        fpx::socket_close(cfd);
    };

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        fpx::sock_t cfd = ::accept(listen_fd, (sockaddr *) &caddr, &clen);
        if (!fpx::socket_valid(cfd)) continue;
        if (!opts.allow_public) {
            const uint32_t peer_ip = ntohl(caddr.sin_addr.s_addr);
            if (!is_lan_or_tailscale_ipv4(peer_ip)) {
                char ip_str[INET_ADDRSTRLEN] = {};
                (void) fpx::inet_ntop4(&caddr.sin_addr, ip_str, sizeof(ip_str));
                std::fprintf(stderr, "[SECURITY] Blocked non-LAN/Tailscale peer %s\n", ip_str);
                send_json_response(cfd, 403, "Forbidden",
                                   "{\"error\":{\"message\":\"Access restricted to localhost, LAN, and Tailscale networks\"}}");
                fpx::socket_close(cfd);
                continue;
            }
        }
        std::thread(handle_client, cfd).detach();
    }

    fpx::socket_close(listen_fd);
    std::fprintf(stderr, "\nROCmFPX OpenAI Server stopped cleanly.\n");
    return true;
}

} // namespace rocmfpx
