#pragma once

// Copyright (c) ROCmFPX-Engine contributors. MIT License.
// Standalone, zero-dependency Jinja2 chat-template renderer for Hugging Face & GGUF LLMs.

#include "gguf.hpp"
#include "json.hpp"

#include <string>
#include <vector>

namespace rocmfpx {

struct JinjaRenderResult {
    bool        ok            = false;
    std::string text;
    bool        thinking_open = false; // True if rendered prompt ends inside an unclosed thinking block
    std::string error;
};

// Render an arbitrary Jinja2 template with explicit top-level JSON context variables.
JinjaRenderResult render_jinja_template(const std::string & tmpl, const Json & context);

// Render an OpenAI-style chat conversation using a Hugging Face / GGUF Jinja2 chat template.
// Automatically normalizes OpenAI message formats (content arrays, tool_calls JSON arguments -> dict,
// reasoning/reasoning_content, tool responses) and injects bos_token, eos_token, messages, tools,
// add_generation_prompt, and any extra chat_template_kwargs (enable_thinking, reasoning_effort, etc.).
JinjaRenderResult render_chat_template(const std::string & tmpl,
                                       const Json & messages,
                                       const Json * tools,
                                       bool add_generation_prompt,
                                       const std::string & bos_token,
                                       const std::string & eos_token,
                                       const Json * extra_kwargs = nullptr);

// Detect an appropriate fallback Jinja2 chat template when a model file has no embedded chat_template.
std::string select_fallback_chat_template(const ModelConfig & cfg, const SimpleTokenizer & tok);

// Auto-detected reasoning + tool-calling + stop-token profile for any model family.
struct ChatTemplateProfile {
    std::string          family;          // "embedded-jinja", "chatml", "llama3", "mistral", "gemma", "deepseek", "glm"
    std::string          effective_tmpl;  // Active Jinja2 template string (embedded, override, or fallback)
    std::string          think_start = "<think>";
    std::string          think_end   = "</think>";
    int32_t              id_think_start = -1;
    int32_t              id_think_end   = -1;
    std::vector<int32_t> stop_token_ids;
    bool                 uses_minicpm_xml  = false;
    bool                 uses_llama_python = false;
    bool                 uses_mistral_tc   = false;
    bool                 uses_deepseek_tc  = false;
    bool                 uses_dsml_tc      = false;
    bool                 uses_glm_tc       = false;
    bool                 uses_gemma4_tc    = false;
};

ChatTemplateProfile build_chat_template_profile(const ModelConfig & cfg,
                                                const SimpleTokenizer & tok,
                                                const std::string & override_tmpl = "");

} // namespace rocmfpx
