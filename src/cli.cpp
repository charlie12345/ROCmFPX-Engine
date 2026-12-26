#include "win_compat.h"

#include "rocmfpx/engine.hpp"
#include "rocmfpx/server.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct StatSummary {
    double median = 0.0;
    double mean   = 0.0;
    double stdev  = 0.0;
    double vmin   = 0.0;
    double vmax   = 0.0;
};

StatSummary compute_stats(const std::vector<double> & vals) {
    StatSummary s;
    if (vals.empty()) return s;
    std::vector<double> sorted = vals;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    s.vmin   = sorted.front();
    s.vmax   = sorted.back();
    s.median = (n & 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / (double) n;
    double sq = 0.0;
    for (double v : vals) sq += (v - s.mean) * (v - s.mean);
    s.stdev = (n > 1) ? std::sqrt(sq / (double) (n - 1)) : 0.0;
    return s;
}

std::string tsv_unescape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[++i];
            if (c == 'n') out.push_back('\n');
            else if (c == 'r') out.push_back('\r');
            else if (c == 't') out.push_back('\t');
            else if (c == '\\') out.push_back('\\');
            else { out.push_back('\\'); out.push_back(c); }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::string tsv_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

std::vector<rocmfpx::SpecMode> parse_spec_modes(const std::string & s) {
    std::vector<rocmfpx::SpecMode> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(rocmfpx::parse_spec_mode(tok));
    }
    if (out.empty()) out.push_back(rocmfpx::SpecMode::NONE);
    return out;
}

std::vector<int> parse_devices(const std::string & s) {
    auto out = parse_ints(s);
    if (out.empty()) out.push_back(0);
    return out;
}

std::vector<float> parse_floats(const std::string & s) {
    std::vector<float> out;
    if (s == "auto" || s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((float) std::atof(tok.c_str()));
    }
    return out;
}

void print_usage() {
    std::printf(
        "rocmfpx-engine - Dedicated AMD ROCmFPX/ROCmTrellis Inference Engine\n"
        "Usage:\n"
        "  rocmfpx-engine -m <model.gguf> [options]\n"
        "Options:\n"
        "  -m <path>             Path to GGUF model (Q2_T/Q3_T/Q4_T/ROCmI4/ROCmFP6/Q4_K/Q5_K/Q6_K/Q8_0/IQ*/MXFP4/BF16/F16)\n"
        "  --ple <path>          Optional external Engram/PLE GGUF shard (e.g. shared Q5_K Engram for DeepSeek-V4.1)\n"
        "  -md <path>            Optional draft GGUF model (MTP/DFlash/DFlash2/DSpark)\n"
        "  --devices <0|1|0,1>   AMD GPU indices (0, 1, or 0,1 for dual-GPU RCCL TP)\n"
        "  --parallel <tp|pp|dp|N> Multi-GPU mode (tp/pp/dp) OR integer N (2..128) for concurrent batching slots\n"
        "  --dp                  Enable Multi-GPU Data Parallelism (1 full replica per GPU, ZERO PCIe AllReduce)\n"
        "  --parallel-slots <N>  Number of concurrent continuous-batching slots (1..128, default 1)\n"
        "  --kv-type <f16|q8_0|k8v4> KV cache dtype (alias: --kv-cache; k8v4=Q8 K + Q4 V for 2.46x context)\n"
        "  --kv-cache-dir <dir>  Optional NVMe directory for persistent agent session checkpoints (or ROCMFPX_CKPT_DIR)\n"
        "  --kv-pool-mb <N>      Optional cap on paged KV pool size in MiB (0 = auto-size from VRAM)\n"
        "  --tp-split <r0,r1|auto> Asymmetric TP MoE split ratio (default auto on uneven VRAM)\n"
        "  --usb4 <spec>         Dual-USB4 2-node TP: auto (/dev/tbstream*), /dev/tbstream0,..., tcp[:N], or ip0:p0,ip1:p1\n"
        "  --dist-master <h:p>   Control-plane coordinator address (e.g. 192.168.1.10:29500)\n"
        "  --dist-rank <0|1>     Global distributed rank (0=coordinator, 1=worker)\n"
        "  --dist-world <N>      Distributed world size (default 2 when --usb4 is set)\n"
        "  --worker              Start headless rank-1 worker (shorthand for --dist-rank 1 --dist-world 2)\n"
        "  --usb4-sync           Host-direct stream missing model file from rank 0 -> rank 1 over USB4 on startup\n"
        "  --usb4-f32            Use full FP32 wire AllReduce over USB4 instead of BF16-wire compression\n"
        "  --usb4-ring-mb <N>    Per-slot coherent USB4 ring buffer size in MiB (default 32)\n"
        "  --no-preswizzle       Disable load-time AMD Tile-16 weight preswizzling\n"
        "  --uma                 Enable Unified-Memory APU mode (auto-detected on Strix/Halo/Gorgon)\n"
        "  --ram-offload-mb <N>  Pinned host RAM offload budget in MiB (hybrid tier-1)\n"
        "  --moe-vram-cache-mb <N> 3-tier MoE L1 VRAM expert cache budget per GPU in MiB\n"
        "  --moe-ram-cache-mb <N>  3-tier MoE L2 bounded Host RAM LRU expert cache in MiB (never mlocked)\n"
        "  --ssd-cache-mb <N>    Pinned LRU SSD cache size in MiB for PLE/lazy tables (default 2048)\n"
        "  --cold-ssd            Clear SSD LRU cache + OS page cache before each run (cold NVMe test)\n"
        "  --spec <mode>         none | mtp | mtp-greedy | dflash | dflash2 | dspark | ngram | hybrid\n"
        "  --draft-len <N>       Draft tokens for mtp/mtp-greedy (default 4)\n"
        "  --block-size <N>      Parallel block width for dflash/dflash2 (default 12)\n"
        "  --ngram-n <N>         Min n-gram match size (default 3)\n"
        "  --ngram-m <N>         Max n-gram draft size (default 31)\n"
        "  -p <prompt>           Text prompt for live generation\n"
        "  -n <N>                Max tokens to generate (default 128)\n"
        "  --ctx <N>             Max sequence length (default 4096)\n"
        "  --batch <N>           Max prefill batch chunk size (default 2048, e.g. 4096 for 8K+)\n"
        "  --exact-prefill       Use 0-ULP batch-invariant non-FP8 prefill while keeping full-speed decode\n"
        "  --bench <pp> <tg>     Run pure prefill/decode benchmark (prompt_len, gen_len)\n"
        "  --bench-concurrency <C_list> <pp> <tg>  Benchmark concurrent batching (e.g. 1,16,32,48,63 128 128)\n"
        "  --reps <N>            Repeat benchmark/generation N times and report median/stdev (default 1)\n"
        "  --ppl <file>          Evaluate exact FP32 perplexity on raw text or pre-tokenized .tok file\n"
        "  --chunks <N>          Number of 512-token chunks for --ppl (default 32)\n"
        "  --server              Start OpenAI-compatible HTTP/SSE server for pi / coding agents\n"
        "  --host <addr>         Server bind address (default 127.0.0.1)\n"
        "  --port <N>            Server listen port (default 8095)\n"
        "  --alias <name>        Model ID advertised at /v1/models (default qwen4-35b-a3b-rocmfpx)\n"
        "  --api-key <key>       Optional Bearer token required by server\n"
        "  --no-webui            Disable the embedded alpha Web Dashboard & /api/* routes (headless OpenAI API only)\n"
        "  --allow-public        Allow non-LAN/non-Tailscale public IPs (disabled by default)\n"
        "  --model-dir <path>    Local models folder for Web UI browser, HF downloads & uploads\n"
        "  --quantizer <path>    Path to rocmfpx-quantize binary (auto-detected next to engine)\n"
        "  --chat-template <f>   Optional custom Jinja2 chat template file (.jinja) overriding model metadata\n"
        "  --think-loop-guard    Enable clean-room span-aware <think> DRY + Recall loop brake + answer-tail protection\n"
        "  --dry-multiplier <f>  DRY suffix-match penalty multiplier when guard enabled (default 0.8)\n"
        "  --dry-base <f>        DRY exponential base (default 1.75)\n"
        "  --dry-allowed-length <N> Min repeated suffix tokens before DRY triggers (default 4)\n"
        "  --think-budget <N>    Optional max tokens inside <think> before clean exit (default 0 = off)\n"
        "  --answer-tail <N>     Reserve final N tokens of max_tokens for final answer (default 256)\n"
    );
}

} // namespace

int main(int argc, char ** argv) {
    rocmfpx::EngineOptions opts;
    std::string prompt;
    std::string ppl_file;
    std::string eval_in_file;
    std::string eval_out_file;
    int max_new = 128;
    bool run_bench = false;
    bool run_conc_bench = false;
    bool run_server = false;
    bool ctx_explicit = false;
    bool batch_explicit = false;
    rocmfpx::ServerOptions srv_opts;
    bool cold_ssd = false;
    std::vector<int> bench_pps = { 512 };
    std::vector<int> bench_tgs = { 128 };
    std::vector<int> conc_list = { 1 };
    int conc_pp = 128, conc_tg = 128;
    std::vector<rocmfpx::SpecMode> spec_list = { rocmfpx::SpecMode::NONE };
    int reps = 1;
    int ppl_chunks = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "-m" && need(1))                opts.model_path = argv[++i];
        else if (a == "--ple" && need(1))             opts.ple_model_path = argv[++i];
        else if ((a == "-md" || a == "--draft-model") && need(1)) opts.draft_model_path = argv[++i];
        else if (a == "--devices" && need(1))         opts.mem.device_ids = parse_devices(argv[++i]);
        else if (a == "--dp" || a == "--data-parallel") {
            opts.data_parallel = true;
        }
        else if (a == "--parallel" && need(1)) {
            std::string pm = argv[++i];
            if (!pm.empty() && pm[0] >= '0' && pm[0] <= '9') {
                opts.parallel_slots = std::max(1, std::min(128, std::atoi(pm.c_str())));
            } else if (pm == "dp") {
                opts.data_parallel = true;
            } else {
                opts.mem.parallel_mode = (pm == "pp") ? rocmfpx::ParallelMode::LAYER_PARALLEL
                                                      : rocmfpx::ParallelMode::TENSOR_PARALLEL;
            }
        }
        else if (a == "--parallel-slots" && need(1))  opts.parallel_slots = std::max(1, std::min(128, std::atoi(argv[++i])));
        else if (a == "--kv-pool-mb" && need(1))      opts.kv_pool_mb = (size_t) std::max<long long>(0, std::atoll(argv[++i]));
        else if (a == "--tp-split" && need(1))        opts.mem.tp_split = parse_floats(argv[++i]);
        else if (a == "--usb4" && need(1)) {
            opts.dist.usb4_spec = argv[++i];
            if (opts.dist.world_size < 2) opts.dist.world_size = 2;
        }
        else if (a == "--dist-master" && need(1)) {
            opts.dist.master_addr = argv[++i];
            if (opts.dist.world_size < 2) opts.dist.world_size = 2;
        }
        else if (a == "--dist-rank" && need(1))       opts.dist.rank = std::atoi(argv[++i]);
        else if (a == "--dist-world" && need(1))      opts.dist.world_size = std::max(1, std::atoi(argv[++i]));
        else if (a == "--worker") {
            opts.dist.is_worker = true;
            if (opts.dist.rank == 0) opts.dist.rank = 1;
            if (opts.dist.world_size < 2) opts.dist.world_size = 2;
        }
        else if (a == "--usb4-sync")                  opts.dist.sync_model = true;
        else if (a == "--usb4-f32")                   opts.dist.bf16_wire = false;
        else if (a == "--usb4-ring-mb" && need(1))    opts.dist.ring_cap_mb = (size_t) std::max(1, std::atoi(argv[++i]));
        else if (a == "--no-preswizzle")              opts.mem.preswizzle_amd = false;
        else if (a == "--uma")                        opts.mem.force_uma = true;
        else if (a == "--verbose" || a == "-v")       opts.verbose = true;
        else if (a == "--cold-ssd")                   cold_ssd = true;
        else if (a == "--vram-budget-mb" && need(1))  opts.mem.vram_budget_mb = (size_t) std::atoll(argv[++i]);
        else if (a == "--ram-offload-mb" && need(1))  opts.mem.ram_offload_mb = (size_t) std::atoll(argv[++i]);
        else if (a == "--moe-vram-cache-mb" && need(1)) opts.mem.moe_vram_cache_mb = (size_t) std::atoll(argv[++i]);
        else if (a == "--moe-ram-cache-mb" && need(1))  opts.mem.moe_ram_cache_mb  = (size_t) std::atoll(argv[++i]);
        else if (a == "--ssd-cache-mb" && need(1))    opts.mem.ssd_cache_mb = (size_t) std::atoll(argv[++i]);
        else if (a == "--spec" && need(1)) {
            spec_list = parse_spec_modes(argv[++i]);
            opts.spec.mode = spec_list[0];
            for (auto sm : spec_list) {
                if (sm != rocmfpx::SpecMode::NONE && sm != rocmfpx::SpecMode::NGRAM) {
                    opts.spec.mode = sm; // Ensure MTP + snap buffers are loaded when sweeping neural modes!
                    break;
                }
            }
        }
        else if (a == "--draft-len" && need(1))       opts.spec.draft_len = std::atoi(argv[++i]);
        else if (a == "--block-size" && need(1))      opts.spec.block_size = std::atoi(argv[++i]);
        else if (a == "--ngram-n" && need(1))         opts.spec.ngram_n = std::atoi(argv[++i]);
        else if (a == "--ngram-m" && need(1))         opts.spec.ngram_m = std::atoi(argv[++i]);
        else if (a == "-p" && need(1))                prompt = argv[++i];
        else if (a == "-n" && need(1))                max_new = std::atoi(argv[++i]);
        else if (a == "--ctx" && need(1)) {
            std::string cv = argv[++i];
            opts.max_seq_len = (cv == "native" || cv == "max") ? 0 : std::atoi(cv.c_str());
            ctx_explicit = true;
        }
        else if ((a == "--kv-type" || a == "--kv-cache") && need(1)) {
            std::string kt = argv[++i];
            if (kt == "k8v4" || kt == "q8q4" || kt == "k8_v4") {
                opts.kv_type = rocmfpx::KvCacheType::K8V4;
                opts.kv_type_auto = false;
            } else if (kt == "q8_0" || kt == "q8" || kt == "int8") {
                opts.kv_type = rocmfpx::KvCacheType::Q8_0;
                opts.kv_type_auto = false;
            } else if (kt == "f16" || kt == "fp16") {
                opts.kv_type = rocmfpx::KvCacheType::F16;
                opts.kv_type_auto = false;
            } else {
                opts.kv_type_auto = true;
            }
        }
        else if (a == "--kv-cache-dir" && need(1))    opts.kv_cache_dir = argv[++i];
        else if (a == "--batch" && need(1))           { opts.max_batch_tokens = std::atoi(argv[++i]); batch_explicit = true; }
        else if (a == "--exact-prefill")              opts.exact_prefill = true;
        else if (a == "--no-exact-prefill")           opts.exact_prefill = false;
        else if (a == "--server")                     run_server = true;
        else if (a == "--host" && need(1))            srv_opts.host = argv[++i];
        else if (a == "--port" && need(1))            srv_opts.port = std::atoi(argv[++i]);
        else if (a == "--alias" && need(1))           srv_opts.model_alias = argv[++i];
        else if (a == "--api-key" && need(1))         srv_opts.api_key = argv[++i];
        else if (a == "--no-webui" || a == "--no-dashboard") srv_opts.enable_webui = false;
        else if (a == "--allow-public")               srv_opts.allow_public = true;
        else if (a == "--model-dir" && need(1))       srv_opts.model_dir = argv[++i];
        else if (a == "--quantizer" && need(1))       srv_opts.quantizer_bin = argv[++i];
        else if (a == "--chat-template" && need(1))   srv_opts.chat_template_path = argv[++i];
        else if (a == "--think-loop-guard")           srv_opts.think_loop_guard = true;
        else if (a == "--no-think-loop-guard")        srv_opts.think_loop_guard = false;
        else if (a == "--dry-multiplier" && need(1))  srv_opts.dry_multiplier = (float) std::atof(argv[++i]);
        else if (a == "--dry-base" && need(1))        srv_opts.dry_base = (float) std::atof(argv[++i]);
        else if (a == "--dry-allowed-length" && need(1)) srv_opts.dry_allowed_length = std::max(1, std::atoi(argv[++i]));
        else if ((a == "--think-budget" || a == "--thinking-budget") && need(1))
            srv_opts.think_budget_tokens = std::max(0, std::atoi(argv[++i]));
        else if ((a == "--answer-tail" || a == "--answer-tail-tokens") && need(1))
            srv_opts.answer_tail_tokens = std::max(0, std::atoi(argv[++i]));
        else if (a == "--reps" && need(1))            reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ppl" && need(1))             ppl_file = argv[++i];
        else if (a == "--chunks" && need(1))          ppl_chunks = std::max(1, std::atoi(argv[++i]));
        else if (a == "--eval-prompts" && need(1))    eval_in_file = argv[++i];
        else if (a == "--eval-out" && need(1))        eval_out_file = argv[++i];
        else if (a == "--bench-concurrency" && need(3)) {
            run_conc_bench = true;
            conc_list = parse_ints(argv[++i]);
            conc_pp   = std::max(1, std::atoi(argv[++i]));
            conc_tg   = std::max(1, std::atoi(argv[++i]));
            int max_c = 1;
            for (int c : conc_list) max_c = std::max(max_c, c);
            if (opts.parallel_slots < max_c) opts.parallel_slots = std::min(128, std::max(2, max_c));
            if (!ctx_explicit && opts.max_seq_len < conc_pp + conc_tg + 64) {
                opts.max_seq_len = conc_pp + conc_tg + 64;
            }
        }
        else if (a == "--bench" && need(2)) {
            run_bench = true;
            bench_pps = parse_ints(argv[++i]);
            bench_tgs = parse_ints(argv[++i]);
            if (bench_pps.empty()) bench_pps.push_back(512);
            if (bench_tgs.empty()) bench_tgs.push_back(128);
            int max_pp = 0, max_tg = 0;
            for (int v : bench_pps) max_pp = std::max(max_pp, v);
            for (int v : bench_tgs) max_tg = std::max(max_tg, v);
            if (!ctx_explicit && opts.max_seq_len < max_pp + max_tg + 64) {
                opts.max_seq_len = max_pp + max_tg + 64;
            } else if (ctx_explicit && opts.max_seq_len > 0 && opts.max_seq_len < max_pp + max_tg + 64) {
                opts.max_seq_len = max_pp + max_tg + 64;
            }
        }
    }

    if (const char * tlg = std::getenv("ROCMFPX_THINK_LOOP_GUARD"); tlg && std::atoi(tlg) != 0) {
        srv_opts.think_loop_guard = true;
    }
    if (const char * epf = std::getenv("ROCMFPX_EXACT_PREFILL"); epf && std::atoi(epf) != 0) {
        opts.exact_prefill = true;
    }

    if (opts.model_path.empty()) {
        print_usage();
        return 1;
    }
    if (run_server) {
        if (opts.parallel_slots > 1) {
            if (!ctx_explicit && opts.max_seq_len < 4096) opts.max_seq_len = 4096;
            if (!batch_explicit && opts.max_batch_tokens > 2048) opts.max_batch_tokens = 2048;
        } else {
            if (!ctx_explicit && opts.max_seq_len < 65536) opts.max_seq_len = 65536;
            if (!batch_explicit && opts.max_batch_tokens < 4096) opts.max_batch_tokens = 4096;
        }
        if (srv_opts.model_dir.empty()) {
            const std::filesystem::path mp(opts.model_path);
            srv_opts.model_dir = mp.has_parent_path() ? mp.parent_path().string() : ".";
        }
        if (srv_opts.quantizer_bin.empty()) {
            const std::string exe_p = fpx::executable_path();
            if (!exe_p.empty()) {
                const std::filesystem::path qbin = std::filesystem::path(exe_p).parent_path() / "rocmfpx-quantize";
                srv_opts.quantizer_bin = qbin.string();
            }
            if (srv_opts.quantizer_bin.empty()) srv_opts.quantizer_bin = "rocmfpx-quantize";
        }
    }
    if (opts.dist.world_size > 1) {
        opts.mem.parallel_mode = rocmfpx::ParallelMode::TENSOR_PARALLEL;
        if (opts.dist.usb4_spec.empty()) opts.dist.usb4_spec = "auto";
        if (opts.dist.rank != 0) opts.dist.is_worker = true;
    } else if (opts.mem.device_ids.size() == 1) {
        opts.mem.parallel_mode = rocmfpx::ParallelMode::SINGLE_GPU;
    } else if (opts.mem.parallel_mode == rocmfpx::ParallelMode::SINGLE_GPU) {
        opts.mem.parallel_mode = rocmfpx::ParallelMode::TENSOR_PARALLEL;
    }

    rocmfpx::InferenceEngine engine;
    if (!engine.load(opts)) {
        std::fprintf(stderr, "rocmfpx-engine: failed to load model %s\n", opts.model_path.c_str());
        return 1;
    }

    const auto & cfg = engine.config();
    const auto & ms  = engine.mem_stats();
    std::printf("ROCmFPX Engine Loaded: arch=%s name='%s' layers=%u embd=%u heads=%u/%u experts=%u/%u hadamard=%u\n",
                cfg.architecture.c_str(), cfg.name.c_str(), cfg.n_layer, cfg.n_embd,
                cfg.n_head, cfg.n_head_kv, cfg.n_expert, cfg.n_expert_used, cfg.hadamard_block_size);
    std::printf("GPUs=%zu (%s%s%s, Transport=%s, P2P=%s%s%s, Preswizzled=%zu tensors, Draft=%s, KV=%s, ctx=%d/%u) | Tier1 HostRAM=%.1f MiB | Tier2 SSD=%.1f MiB\n",
                opts.mem.device_ids.size(),
                ms.gpu_arch[0].empty() ? "unknown" : ms.gpu_arch[0].c_str(),
                ms.gpu_is_uma[0] ? " UMA" : "",
                ms.gpu_name[0].empty() ? "" : (" " + ms.gpu_name[0]).c_str(),
                engine.comm().transport_desc().c_str(),
                engine.comm().p2p_enabled() ? "ON" : "OFF",
                ms.tp_moe_split_desc.empty() ? "" : ", TP-MoE=",
                ms.tp_moe_split_desc.c_str(),
                ms.preswizzled_tensors,
                engine.has_dflash2() ? "DFlash2" : (engine.has_mtp() ? "MTP" : "OFF"),
                engine.options().kv_type == rocmfpx::KvCacheType::K8V4 ? "K8V4" : (engine.options().kv_type == rocmfpx::KvCacheType::Q8_0 ? "Q8_0" : "F16"),
                engine.max_seq_len(), cfg.n_ctx_train,
                ms.host_pinned_bytes / 1048576.0,
                ms.ssd_backed_bytes / 1048576.0);
    for (size_t r = 0; r < opts.mem.device_ids.size(); ++r) {
        std::printf("  GPU[%d] VRAM allocated: %.1f MiB\n", opts.mem.device_ids[r], ms.vram_bytes_per_gpu[r] / 1048576.0);
    }

    if (engine.is_distributed_worker()) {
        return engine.run_worker_loop() ? 0 : 1;
    }

    if (run_conc_bench) {
        bool all_ok = true;
        for (int c : conc_list) {
            if (!engine.benchmark_concurrency(c, conc_pp, conc_tg)) {
                std::fprintf(stderr, "rocmfpx-engine: concurrency benchmark failed for C=%d\n", c);
                all_ok = false;
            }
            std::fflush(stdout);
        }
        return all_ok ? 0 : 1;
    }

    if (run_server) {
        return rocmfpx::run_openai_server(engine, srv_opts) ? 0 : 1;
    }

    if (!ppl_file.empty()) {
        double ppl = 0.0, se = 0.0, ms_elapsed = 0.0;
        int scored = 0;
        if (!engine.eval_perplexity(ppl_file, ppl_chunks, 512, ppl, se, ms_elapsed, scored)) {
            std::fprintf(stderr, "rocmfpx-engine: perplexity evaluation failed\n");
            return 1;
        }
        std::printf("PPL (%d chunks, %d scored tokens) | PPL = %.4f +/- %.4f | Time: %.1f ms\n",
                    ppl_chunks, scored, ppl, se, ms_elapsed);
        return 0;
    }

    if (!eval_in_file.empty()) {
        std::ifstream ifs(eval_in_file);
        if (!ifs) {
            std::fprintf(stderr, "rocmfpx-engine: cannot open eval prompts file %s\n", eval_in_file.c_str());
            return 1;
        }
        std::ofstream ofs(eval_out_file.empty() ? (eval_in_file + ".out.tsv") : eval_out_file);
        if (!ofs) {
            std::fprintf(stderr, "rocmfpx-engine: cannot open eval output file\n");
            return 1;
        }
        std::string line;
        int n_done = 0;
        double sum_tok_s = 0.0, sum_gen_ms = 0.0;
        uint64_t total_toks = 0, total_acc = 0, total_draft = 0;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string tid = line.substr(0, tab);
            std::string prm = tsv_unescape(line.substr(tab + 1));
            rocmfpx::RunMetrics em;
            if (!engine.generate(prm, max_new, em)) {
                std::fprintf(stderr, "rocmfpx-engine: generation failed on %s\n", tid.c_str());
                return 1;
            }
            ofs << tid << '\t' << tsv_escape(em.generated_text) << '\t'
                << em.generated_tokens << '\t' << em.decode_tok_s << '\t'
                << em.spec.acceptance_rate() << '\n';
            ofs.flush();
            ++n_done;
            total_toks  += (uint64_t) em.generated_tokens;
            sum_gen_ms  += em.decode_ms;
            sum_tok_s   += em.decode_tok_s;
            total_acc   += em.spec.total_accepted;
            total_draft += em.spec.total_drafted;
            if (n_done % 20 == 0 || n_done == 1) {
                std::printf("  [eval %d] %s | %d tok @ %.1f tok/s | avg=%.1f tok/s\n",
                            n_done, tid.c_str(), em.generated_tokens, em.decode_tok_s,
                            sum_gen_ms > 0.0 ? (1000.0 * total_toks / sum_gen_ms) : 0.0);
                std::fflush(stdout);
            }
        }
        const double agg_ts = sum_gen_ms > 0.0 ? (1000.0 * total_toks / sum_gen_ms) : 0.0;
        const double agg_acc = total_draft > 0 ? (100.0 * total_acc / total_draft) : 0.0;
        std::printf("EVAL COMPLETE: %d prompts | %llu tokens in %.1f s | Aggregate Decode: %.2f tok/s | Spec Acc: %.1f%%\n",
                    n_done, (unsigned long long) total_toks, sum_gen_ms / 1000.0, agg_ts, agg_acc);
        return 0;
    }

    rocmfpx::RunMetrics m;
    if (run_bench) {
        for (int bench_pp : bench_pps) {
            for (int bench_tg : bench_tgs) {
                if (reps > 1) {
                    if (!engine.benchmark_throughput(cold_ssd ? 1 : bench_pp, std::min(bench_tg, 8), m, false)) {
                        std::fprintf(stderr, "rocmfpx-engine: benchmark warmup failed\n");
                        return 1;
                    }
                }
                std::vector<double> pp_ts, pp_ms, tg_ts, tg_ms;
                for (int rep = 0; rep < reps; ++rep) {
                    if (cold_ssd) engine.reset_ple_cache(true);
                    if (!engine.benchmark_throughput(bench_pp, bench_tg, m, /*skip_warmup=*/(reps > 1))) {
                        std::fprintf(stderr, "rocmfpx-engine: benchmark failed on rep %d\n", rep + 1);
                        return 1;
                    }
                    pp_ts.push_back(m.prefill_tok_s);
                    pp_ms.push_back(m.ttft_ms);
                    tg_ts.push_back(m.decode_tok_s);
                    tg_ms.push_back(m.decode_ms);
                    if (reps == 1) {
                        std::printf("BENCH pp%d / tg%d | Load: %.1f ms | TTFT: %.2f ms | Prefill: %.2f tok/s | Decode: %.2f tok/s\n",
                                    bench_pp, bench_tg, m.load_time_ms, m.ttft_ms, m.prefill_tok_s, m.decode_tok_s);
                    } else {
                        std::printf("  [rep %d/%d] pp%d: %.2f tok/s (%.2f ms) | tg%d: %.2f tok/s (%.2f ms) | SSD hits=%llu misses=%llu\n",
                                    rep + 1, reps, bench_pp, m.prefill_tok_s, m.ttft_ms,
                                    bench_tg, m.decode_tok_s, m.decode_ms,
                                    (unsigned long long) m.mem.ssd_cache_hits, (unsigned long long) m.mem.ssd_cache_misses);
                    }
                }
                if (reps > 1) {
                    auto sp = compute_stats(pp_ts), spm = compute_stats(pp_ms);
                    auto sg = compute_stats(tg_ts), sgm = compute_stats(tg_ms);
                    std::printf("SUMMARY (%d reps%s) pp%d / tg%d:\n", reps, cold_ssd ? ", cold-ssd" : ", warm-cache", bench_pp, bench_tg);
                    std::printf("  Prefill: median=%.2f tok/s (mean=%.2f +/- %.2f, range=[%.2f, %.2f]) | TTFT median=%.2f ms (+/- %.2f ms)\n",
                                sp.median, sp.mean, sp.stdev, sp.vmin, sp.vmax, spm.median, spm.stdev);
                    std::printf("  Decode : median=%.2f tok/s (mean=%.2f +/- %.2f, range=[%.2f, %.2f]) | Lat  median=%.2f ms (+/- %.2f ms)\n",
                                sg.median, sg.mean, sg.stdev, sg.vmin, sg.vmax, sgm.median, sgm.stdev);
                }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    if (prompt.empty()) {
        prompt = "Explain in one clear paragraph how GPU cache hierarchies speed up matrix multiplication.";
    }
    for (auto sm : spec_list) {
        engine.set_spec_mode(sm);
        if (reps > 1) {
            if (!engine.generate(prompt, std::min(max_new, 32), m)) {
                std::fprintf(stderr, "rocmfpx-engine: generation warmup failed for spec=%s\n", rocmfpx::spec_mode_name(sm));
                return 1;
            }
        }
        std::vector<double> gen_ts, gen_ms, pre_ms;
        for (int rep = 0; rep < reps; ++rep) {
            if (cold_ssd) engine.reset_ple_cache(true);
            if (!engine.generate(prompt, max_new, m)) {
                std::fprintf(stderr, "rocmfpx-engine: generation failed on rep %d\n", rep + 1);
                return 1;
            }
            gen_ts.push_back(m.decode_tok_s);
            gen_ms.push_back(m.decode_ms);
            pre_ms.push_back(m.prefill_ms);
            if (reps > 1) {
                std::printf("  [rep %d/%d] spec=%s | Gen: %d tok %.2f tok/s (%.2f ms) | acc=%.1f%% mean_len=%.2f\n",
                            rep + 1, reps, rocmfpx::spec_mode_name(sm),
                            m.generated_tokens, m.decode_tok_s, m.decode_ms,
                            100.0 * m.spec.acceptance_rate(), m.spec.mean_accepted_len());
            }
        }
        if (spec_list.size() == 1) {
            std::printf("\n--- Output (%d tokens, spec=%s) ---\n%s\n",
                        m.generated_tokens, rocmfpx::spec_mode_name(sm), m.generated_text.c_str());
        }
        std::printf("\n--- Timings (spec=%s) ---\n", rocmfpx::spec_mode_name(sm));
        std::printf("Load: %.1f ms | Prompt: %d tok (%.2f ms, %.2f tok/s) | Gen: %d tok (%.2f ms, %.2f tok/s)\n",
                    m.load_time_ms, m.prompt_tokens, m.prefill_ms, m.prefill_tok_s,
                    m.generated_tokens, m.decode_ms, m.decode_tok_s);
        if (reps > 1) {
            auto sg = compute_stats(gen_ts), sgm = compute_stats(gen_ms), spm = compute_stats(pre_ms);
            std::printf("SUMMARY (%d reps%s, spec=%s): Decode median=%.2f tok/s (mean=%.2f +/- %.2f, range=[%.2f, %.2f]) | GenLat median=%.2f ms (+/- %.2f ms) | TTFT median=%.2f ms\n",
                        reps, cold_ssd ? ", cold-ssd" : ", warm-cache", rocmfpx::spec_mode_name(sm),
                        sg.median, sg.mean, sg.stdev, sg.vmin, sg.vmax, sgm.median, sgm.stdev, spm.median);
        }
        if (sm != rocmfpx::SpecMode::NONE) {
            std::printf("Spec (%s): rounds=%llu drafted=%llu accepted=%llu (%.1f%%) mean_len=%.2f neural=%llu ngram=%llu | draft=%.1fms verify=%.1fms\n",
                        rocmfpx::spec_mode_name(sm),
                        (unsigned long long) m.spec.rounds,
                        (unsigned long long) m.spec.total_drafted,
                        (unsigned long long) m.spec.total_accepted,
                        100.0 * m.spec.acceptance_rate(),
                        m.spec.mean_accepted_len(),
                        (unsigned long long) m.spec.neural_proposals,
                        (unsigned long long) m.spec.ngram_hits,
                        m.spec.draft_time_ms,
                        m.spec.verify_time_ms);
        }
        if (m.mem.ssd_cache_hits + m.mem.ssd_cache_misses > 0) {
            std::printf("SSD LRU Cache: hits=%llu misses=%llu\n",
                        (unsigned long long) m.mem.ssd_cache_hits,
                        (unsigned long long) m.mem.ssd_cache_misses);
        }
        std::fflush(stdout);
    }
    return 0;
}
