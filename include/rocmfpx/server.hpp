#pragma once

#include "engine.hpp"

#include <string>

namespace rocmfpx {

struct ServerOptions {
    std::string host        = "127.0.0.1";
    int         port        = 8095;
    std::string model_alias = "qwen4-35b-a3b-rocmfpx";
    std::string api_key;       // optional bearer token; empty = allow any
    std::string model_dir;     // local model directory for Web UI browser/uploads/downloads
    std::string quantizer_bin; // path to rocmfpx-quantize binary (auto-detected if empty)
    std::string chat_template_path; // optional Jinja2 .jinja chat template override file
    bool        allow_public = false; // false = enforce localhost / RFC-1918 LAN / Tailscale CGNAT only
    bool        enable_webui = true;  // false (--no-webui) = headless OpenAI API only, disables dashboard & /api/*
    // Clean-room ThinkLoopGuard server-wide defaults (overridable per-request via JSON)
    bool        think_loop_guard    = false;
    float       dry_multiplier      = 0.8f;
    float       dry_base            = 1.75f;
    int         dry_allowed_length  = 2;
    int         think_budget_tokens = 0;
    int         answer_tail_tokens  = 256;
};

// Blocking OpenAI-compatible HTTP/1.1 + SSE streaming server (handles SIGINT/SIGTERM cleanly).
bool run_openai_server(InferenceEngine & engine, const ServerOptions & opts);

} // namespace rocmfpx
