// ROCmFPX-Engine Verified Benchmark Catalog
// To add a new tested model, append one entry to `models` below.
// All metrics are sourced verbatim from README.md and BENCHMARK_REPORT.md.
window.ROCMFPX_BENCHMARKS = {
  meta: {
    repoUrl: "https://github.com/charlie12345/ROCmFPX-Engine",
    reportUrl: "https://github.com/charlie12345/ROCmFPX-Engine/blob/main/BENCHMARK_REPORT.md",
    hfProfileUrl: "https://huggingface.co/clownz",
    updated: "2026-12-21",
    hardware: "AMD Radeon AI PRO R9700 (gfx1201, 32 GiB GDDR6, 640 GB/s, PCIe Gen5 x16 P2P)",
    host: "AMD Ryzen Threadripper 9980X · 128 GiB DDR5 · NVMe SSD · Stock 300 W TDP",
    kernelsTotal: 1071,
    kernelsSpilled: 0,
    selfTestsPass: 24,
    selfTestsTotal: 24
  },

  quantTiers: [
    { tier: "FPX-1.8", bpw: "~1.85 bpw", codec: "ROCmTrellis Q1_5 gate/up + Q2_T down + Q6_0 trunk", use: "Frontier 400B-600B+ MoEs (DeepSeek-V4.1-Flash)", flags: "-t FPX-1.8 --imatrix <fpxi>" },
    { tier: "FPX-2", bpw: "~2.50 bpw", codec: "E8 Lattice Q2_0_ROCME8 MoE + Q4_0_ROCMI4 trunk + Q8_0 core", use: "Large 100B-300B MoEs needing tight VRAM", flags: "-t FPX-2" },
    { tier: "FPX-3", bpw: "~3.05 bpw", codec: "Hybrid Q2_0_ROCME8 gate/up + Q4_0_ROCMI4 down/shared/attn", use: "Balanced high-throughput MoE (Qwen3.8 / Qwen4 2x TP)", flags: "-t FPX-3" },
    { tier: "FPX-4", bpw: "~4.25 bpw", codec: "Native AMD INT4 Q4_0_ROCMI4 + auto .scale + Q8_0 core", use: "Everyday default: peak decode, prefill & concurrency", flags: "-t FPX-4" },
    { tier: "FPX-4-HQ", bpw: "~4.30 bpw", codec: "ROCmTrellis 4-bit Q4_T_ROCMFPX + Hadamard-256 + Q8_0 core", use: "Lowest 4-bit PPL & KLD (near-lossless vs BF16)", flags: "-t FPX-4-HQ --hadamard 256 --trellis-beam 8" },
    { tier: "FPX-6", bpw: "~6.25 bpw", codec: "Branchless SWAR 6-bit Q6_0_ROCMFPX + auto .scale + Q8_0 core", use: "Near-lossless quality at 22% smaller size than Q8_0", flags: "-t FPX-6" },
    { tier: "FPX-8", bpw: "~8.50 bpw", codec: "Pre-swizzled Q8_0 (AMD_TILE16_SWIZ)", use: "Reference baseline & speculative drafters (DSpark/MTP)", flags: "-t FPX-8" }
  ],

  models: [
    {
      id: "qwen4-35b-a3b",
      name: "Qwen4-35B-A3B",
      vendor: "Qwen",
      badge: "Fastest Overall · 1M Ctx",
      archShort: "40L Hybrid GDN + Full-Attn + 256E/8A MoE + PLE + Built-In MTP",
      paramsTotalB: 56.4,
      paramsCoreB: 35.9,
      paramsActiveB: 3.0,
      paramsLabel: "35.9B (+20.5B PLE) / 3B active",
      contextMax: 1048576,
      contextLabel: "1M native",
      gpuFit: "1x",
      gpuFitLabel: "1x or 2x R9700",
      gpuFitNote: "18.96 GiB (1x Q4_0_ROCMI4) · Full 1M ctx on 2x TP",
      recommendedQuant: "HYBRID-I4-E8 (2x TP) / Q4_0_ROCMI4 (1x) / Q4_T-HQ",
      hfRepo: "https://huggingface.co/clownz/Qwen4-35B-A3B-ROCmFPX",
      hfLabel: "clownz/Qwen4-35B-A3B-ROCmFPX",
      drafterRepo: null,
      tags: ["1x-r9700", "2x-r9700", "dflash2", "mtp", "1m-ctx", "hf-ready", "concurrency"],
      headline: {
        plainDecode: 175.3,
        plainDecodeNote: "1x R9700 Q4_0_ROCMI4 (pp128/tg128, peak 175.6)",
        specDecode: 387.3,
        specDecodeLabel: "387.3 tok/s",
        specDecodeNote: "2x TP HYBRID-I4-E8 + DFlash2 BetterBench v1.0 15-pass med (5-pass: 395.6 · edit burst: 593.7)",
        prefill: 18129,
        prefillNote: "2x TP PP16K cold (8K: 18,028 · 32K: 16,846 · 1x FP8 FA2 8K: 11,741)",
        concurrency: 1327.9,
        concurrencyNote: "1x R9700 C=63 steady (63/63 exact) · 2x TP DFlash2 C=8: 999.0 tok/s",
        vramGb: 18.96,
        vramLabel: "18.96 GiB (1x) · 19.0+16.8 GiB (2x 1M)",
        qualityBadge: "HumanEval+ 89.63% · PPL 6.00 vs 6.03 BF16"
      },
      summaryBullets: [
        "Unified BetterBench v1.0 (344 measured requests, Wave 10, 2x R9700 TP + DFlash2): 387.3 tok/s weighted C=1 median, 8.4-8.5 ms update cadence, 29 ms TTFT p50, and 999.0 tok/s at C=8 (48/48 ok).",
        "Single-R9700 Wave 6C hits 175.3 tok/s plain C=1 decode, 11,741 tok/s PP8K / 9,450 tok/s PP32K via zero-spill FP8-E4M3 WMMA FA2, and 1,327.9 tok/s steady aggregate at C=63 with 63/63 bit-exact SHA-256 parity.",
        "Q4_T_ROCMFPX-ldlq-had256 scores 93.29% HumanEval / 89.63% HumanEval+ with WikiText-2 PPL 6.0040 (vs 6.0325 BF16, KLD 0.0557) and 100% NIAH pass verified up to 330,527 tokens."
      ],
      quantsTable: {
        headers: ["Quant", "Disk Size (incl. PLE)", "VRAM (1x / 2x TP)", "HumanEval / HE+", "WikiText-2 PPL", "BF16 KLD / Top-1"],
        rows: [
          ["BF16 Reference", "106 GiB", "~68 GiB", "—", "6.0325 ± 0.1724", "0.0000 / 100.0%"],
          ["Q4_T_ROCMFPX-ldlq-had256", "37.91 GiB", "19.20 / 10.4+10.4 GiB", "93.29% / 89.63%", "6.0040 ± 0.1741", "0.0557 / 90.78%"],
          ["Q4_0_ROCMI4 (built-in MTP)", "37.67 GiB", "18.96 / 10.1+10.1 GiB", "93.90% / 88.41%", "6.3951 ± 0.1873", "0.1742 / 83.97%"],
          ["Q3_T_ROCMFPX-ldlq-had256", "33.84 GiB", "15.10 / 8.3+8.3 GiB", "90.24%* / —", "6.0844 ± 0.1775", "0.1133 / 87.27%"],
          ["HYBRID-I4-E8 (Wave 10 TP)", "33.41 GiB", "2x TP w/ DFlash2", "—", "3.14 bpw core + Q8 PLE", "Bit-exact C=1,4,8"]
        ]
      },
      throughputTable: {
        headers: ["Benchmark / Workload", "Hardware & Mode", "Measured Speed", "Latency / Notes"],
        rows: [
          ["BetterBench v1.0 C=1 (15 passes/cat)", "2x TP HYBRID-I4-E8 + DFlash2", "387.3 tok/s", "json 526.1 · math 510.4 · code 419.8 · summ 392.9 · edit 385.9"],
          ["BetterBench v1.0 Cold Prefill", "2x TP HYBRID-I4-E8", "18,128.5 tok/s (16K)", "2K: 16,180 · 8K: 18,028 · 32K: 16,846 tok/s"],
          ["BetterBench v1.0 Concurrency C=8", "2x TP HYBRID-I4-E8 + DFlash2", "999.0 tok/s (48/48)", "TTFT p50 45.1 ms · 152.9 tok/s per stream"],
          ["Single-GPU Plain Decode (Wave 6C)", "1x R9700 Q4_0_ROCMI4", "175.31 tok/s", "pp128/tg128 (peak 175.56 tok/s)"],
          ["Single-GPU FP8 WMMA FA2 Prefill", "1x R9700 Q4_0_ROCMI4", "11,741 tok/s (8K)", "PP16K: 10,809 · PP32K: 9,450 tok/s (Q8 KV)"],
          ["Single-GPU Concurrency C=63", "1x R9700 Q4_0_ROCMI4 (--parallel 64)", "1,327.90 tok/s", "26.15 GiB VRAM · 63/63 bit-exact SHA-256"],
          ["Edit Spec Burst (Hybrid N-gram M=31)", "1x R9700 Q4_0_ROCMI4", "593.7 tok/s", "12/12 bit-exact parity across none/mtp/ngram/hybrid"]
        ]
      },
      parityNotes: [
        "100% bit-exact 64-hex SHA-256 parity across C=1..63 solo concurrency (1x R9700) and C=1, 4, 8 on 2x TP DFlash2 hybrid (ROCMFPX_EXACT_PARITY=1).",
        "Full native 1,048,576 context verified on 2x TP (Q8_0 KV) with 100% Needle-in-a-Haystack retrieval up to 330,527 tokens.",
        "0 B private register spills across 100% of compiled gfx1201 kernels; lossless Block Verification verified over 200K Monte Carlo trials ([TEST 19])."
      ],
      runCommands: [
        {
          label: "2x R9700 TP + Hybrid DFlash2 (Unified Server, 387 tok/s C=1 / 999 tok/s C=8)",
          cmd: `./build/rocmfpx-engine \\
  -m /path/to/Qwen4-35B-A3B-HYBRID-I4-E8.safetensors \\
  -md /path/to/DFlash2 \\
  --devices 0,1 --parallel tp --spec hybrid --parallel-slots 16 \\
  --ctx 32768 --batch 4096 \\
  --server --host 127.0.0.1 --port 8095 --alias qwen4-35b-a3b-rocmfpx`
        },
        {
          label: "1x R9700 Continuous Batching Server (Q4_0_ROCMI4, up to C=63)",
          cmd: `./build/rocmfpx-engine \\
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.safetensors \\
  --devices 0 --parallel 64 --kv-type q8_0 --ctx 32768 --batch 4096 \\
  --server --host 127.0.0.1 --port 8095 --alias qwen4-35b-a3b-rocmfpx`
        }
      ]
    },

    {
      id: "nemochonk-nano-95b-a7b",
      name: "NemoChonk-Nano-95B-A7B",
      vendor: "Mistral 5",
      badge: "New · Lossless MXFP4",
      archShort: "40L Hybrid GDP (H=3) + DSA Sparse MQA + 28L 512E/10A MXFP4 MoE + MTP",
      paramsTotalB: 95.2,
      paramsCoreB: 95.2,
      paramsActiveB: 6.7,
      paramsLabel: "95.2B total / 6.7B active",
      contextMax: 1048576,
      contextLabel: "1M native (128K VRAM)",
      gpuFit: "2x",
      gpuFitLabel: "2x R9700 TP",
      gpuFitNote: "100% VRAM-resident (29.57 + 28.46 GiB @ 64K + DFlash2, 0 RAM/SSD)",
      recommendedQuant: "Lossless OCP MXFP4 MoE + Q8_0 Trunk (51.40 GiB, 2 shards)",
      hfRepo: "https://huggingface.co/clownz/NemoChonk-Nano-95B-A7B-ROCmFPX",
      hfLabel: "clownz/NemoChonk-Nano-95B-A7B-ROCmFPX",
      drafterRepo: "https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
      drafterLabel: "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
      tags: ["2x-r9700", "dflash2", "mtp", "1m-ctx", "hf-ready"],
      headline: {
        plainDecode: 98.5,
        plainDecodeNote: "2x TP pp=64 (10.15 ms/tok · 83.0 tok/s @ 4K sparse top-2048)",
        specDecode: 180.9,
        specDecodeLabel: "180.9 / 164.6 tok/s",
        specDecodeNote: "DFlash2 B=8 CLI (180.9) · 5-domain server mean 164.6 greedy / 155.7 live (267.1 tools) · Built-in MTP 154-162",
        prefill: 1638,
        prefillNote: "pp=4096 cold (2.50 s) · pp=64: 1,175 tok/s (54.5 ms TTFT) · 10.3x warm prefix cache",
        concurrency: null,
        concurrencyNote: "Single-stream TP=2 + 10.3x multi-turn prefix cache (23.5 ms warm vs 241.7 ms cold)",
        vramGb: 58.03,
        vramLabel: "29.57 + 28.46 GiB (64K + DFlash2)",
        qualityBadge: "0-ULP MXFP4 Repack · FP64 Logits cos=0.9994"
      },
      summaryBullets: [
        "100% lossless 0-ULP nibble repack of Mistral's native OCP MXFP4 (E2M1+E8M0) routed experts into AMD_TILE16_SWIZ decoded via 6-cycle RDNA4 v_perm_b32 pure-register ALU (0 LUT stalls) + Q8_0 trunk + F32 norms/gates/routers/GDP.",
        "Beats Apple M5 Ultra Tree-DFlash2 mean (150.2 tok/s) at 164.6 tok/s greedy / 155.7 tok/s Mistral 5 live sampling (T=1.0, min_p=0.005) across 5 live server domains, peaking at 267.1 tok/s on parallel tool calling.",
        "Ships as two native <28 GB rocmfpx_v1 shards (51.40 GiB total, zero reassembly) with embedded Tekken v15 (262,144 vocab), built-in 3-step MTP (154-162 tok/s), and optional external DFlash2 B=8."
      ],
      quantsTable: {
        headers: ["Configuration (2x R9700 TP=2)", "GPU[0] VRAM", "GPU[1] VRAM", "Load Time", "Host RAM / SSD Offload"],
        rows: [
          ["--ctx 8192 + Built-In 3-Step MTP", "28.48 GiB", "28.56 GiB", "~10.3 s", "0 RAM / 0 SSD"],
          ["--ctx 65536 + External DFlash2 (B=8)", "29.57 GiB", "28.46 GiB", "~11.0 s", "0 RAM / 0 SSD"],
          ["--ctx 131072 + External DFlash2 (B=8)", "30.18 GiB", "29.10 GiB", "~11.0 s", "0 RAM / 0 SSD"]
        ]
      },
      throughputTable: {
        headers: ["Workload / Mode (2x R9700 TP=2)", "Greedy (T=0)", "Live (T=1.0, min_p=0.005)", "Notes"],
        rows: [
          ["Plain Decode (pp=64 / 4K sparse top-2048)", "98.5 / 83.0 tok/s", "—", "8-warp zero-barrier Split-K Flash-MQA + MSB Radix Top-K"],
          ["Cold Prefill (pp=64 / pp=4096)", "1,175 / 1,638 tok/s", "—", "54.5 ms / 2.50 s TTFT · 10.3x warm prefix cache"],
          ["Built-In 3-Step MTP (--spec mtp / hybrid)", "154.1 / 162.0 tok/s", "—", "mean_len = 2.63-2.88 tok/rd (zero external downloads)"],
          ["External DFlash2 B=8 (CLI Python+Think)", "180.9 tok/s", "—", "mean_len = 3.56 tok/rd (draft 3.30 ms, verify 15.95 ms)"],
          ["Live Server (128K): Parallel Tool Calling", "267.1 tok/s", "261.2 tok/s", "Structured [TOOL_CALLS]name[ARGS]{...} JSON"],
          ["Live Server (128K): SQL Window Functions", "166.6 tok/s", "154.0 tok/s", "no-think · TTFT 31.0 ms"],
          ["Live Server (128K): Math Reasoning (low)", "164.9 tok/s", "161.3 tok/s", "Clean [THINK]/[/THINK] -> reasoning_content"],
          ["Live Server (128K): Python LRU (low)", "140.3 tok/s", "119.2 tok/s", "Full thread-safe OrderedDict implementation"],
          ["Live Server (128K): Prose (no-think)", "83.8 tok/s", "82.8 tok/s", "TTFT 27.7 ms"],
          ["Live Server 5-Domain Mean (DFlash2 B=8)", "164.6 tok/s", "155.7 tok/s", "100% lossless target verification"]
        ]
      },
      parityNotes: [
        "Layer-by-layer FP64 oracle parity vs raw official BF16 + OCP MXFP4 weights: H_B00 cos=0.999969, H_B03 (DSA) cos=0.999972, H_B04 (512E MoE) cos=0.999969, H_B39 cos=0.999792, last_logits (262,144 vocab) cos=0.999379 with top-8 tokens in exact rank order.",
        "Lossless speculative parity (ROCMFPX_EXACT_PARITY=1): none == mtp == dflash2 == hybrid — 100% bit-identical SHA-256 (3e98d1350991c0d1).",
        "0 compiler warnings, 24/24 self-tests passing ([TEST 24] NemoChonk), and 0 B private register spills across all 32 NemoChonk HIP kernels. Base weights licensed under Mistral 5 Ecosystem Open-Weight License (2026 - Mistral)."
      ],
      runCommands: [
        {
          label: "Fastest: 2x R9700 TP + External DFlash2 B=8 (165-267 tok/s)",
          cmd: `hf download clownz/NemoChonk-Nano-95B-A7B-ROCmFPX --include "FPX/*" --local-dir ./nemochonk
hf download TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir ./nemochonk/DFlash2

./build/rocmfpx-engine \\
  -m ./nemochonk/FPX -md ./nemochonk/DFlash2 \\
  --devices 0,1 --parallel tp --spec dflash2 --block-size 8 \\
  --ctx 65536 --think-loop-guard --answer-tail 4096 \\
  --server --host 127.0.0.1 --port 8095 --alias nemochonk-nano-95b-a7b-rocmfpx`
        },
        {
          label: "Zero Extra Downloads: 2x R9700 TP + Built-In 3-Step MTP (154-162 tok/s)",
          cmd: `./build/rocmfpx-engine \\
  -m ./nemochonk/FPX \\
  --devices 0,1 --parallel tp --spec hybrid \\
  --ctx 65536 --think-loop-guard --answer-tail 4096 \\
  --server --host 127.0.0.1 --port 8095 --alias nemochonk-nano-95b-a7b-rocmfpx`
        }
      ]
    },

    {
      id: "deepseek-v4.1-flash-1214",
      name: "DeepSeek-V4.1-Flash-1214",
      vendor: "DeepSeek",
      badge: "552B Frontier · 2,439 PP",
      archShort: "40L Sparse-SWA + Lightning Indexer + 384E/6A MoE + 125.9 GiB NVMe Engram + DSpark",
      paramsTotalB: 552.0,
      paramsCoreB: 552.0,
      paramsActiveB: 16.0,
      paramsLabel: "552B total / 16B active",
      contextMax: 262144,
      contextLabel: "262K ctx",
      gpuFit: "2x-ram",
      gpuFitLabel: "2x R9700 + 128G RAM",
      gpuFitNote: "100% VRAM+RAM exclusive residency (118.9 GiB FPX-1.8, 0 NVMe misses)",
      recommendedQuant: "FPX-1.8 (1.85 bpw ROCmTrellis T172 v2 + DSpark-Q8_0)",
      hfRepo: "https://huggingface.co/clownz/DeepSeek-V4.1-Flash-1214-ROCmFPX",
      hfLabel: "clownz/DeepSeek-V4.1-Flash-1214-ROCmFPX",
      drafterRepo: null,
      tags: ["2x-r9700-ram", "hf-ready"],
      headline: {
        plainDecode: 54.4,
        plainDecodeNote: "BetterBench v26.12.2.2 weighted (thinking off, DSpark conf=0.25)",
        specDecode: 79.3,
        specDecodeLabel: "54.4 BB / 79.3 EvalPlus",
        specDecodeNote: "54.4 BetterBench weighted (file_edit 67.1, math 61.9, code 60.0) · 79.3 EvalPlus med (UD-IQ1_S: 85.2)",
        prefill: 2439.2,
        prefillNote: "23.5K cold prefill (FPX-1.8, --batch 8192) — +10.1% vs Radiance 2.4.1 (2,215)",
        concurrency: null,
        concurrencyNote: "Exclusive EP=2 w/ CMA-safe pinned L2 RAM (~52-53 GiB) & DRM display guard",
        vramGb: 118.9,
        vramLabel: "118.9 GiB active (VRAM+RAM) + 125.9 GiB NVMe Engram",
        qualityBadge: "HumanEval+ 89.6% · Hermes-20 20/20 (100%)"
      },
      summaryBullets: [
        "GPU Hessian-weighted Viterbi FPX-1.8 (1.85 bpw) matches the 62 GiB larger UD-Q2_K_XL reference on Official EvalPlus HumanEval+ (147/164 = 89.6%) at 4.8x higher coding decode speed (79.3 tok/s median).",
        "Leads Unsloth UD-IQ1_S by +30% on Hermes-20 tool calling (20/20 vs 14/20) and +31.2% on 23.5K cold prefill (2,439.2 vs 1,858.6 tok/s) — beating Radiance 2.4.1 (2,215 tok/s) by +10.1%.",
        "Wave 11L engine features L3-resident FP8 Trellis prefill MoE, 0-conflict XOR-permuted WMMA Sparse+SWA, 16-lane register Sinkhorn-20, PCIe Gen5 Zero-Copy L2, and clean-room ThinkLoopGuard (0/40 stuck loops)."
      ],
      quantsTable: {
        headers: ["Quant (2x R9700 + 128G RAM)", "Active Size", "Residency", "HumanEval / HE+", "Hermes-20 / BFCL v4", "EvalPlus Decode"],
        rows: [
          ["UD-Q2_K_XL (~2.76 bpw ref)", "185.9 GiB", "57.3% (3-tier NVMe)", "97.0% / 89.6%", "—", "15.1 / 16.5 tok/s"],
          ["FPX-1.8 (1.85 bpw ROCmTrellis)", "118.9 GiB", "100.0% VRAM+RAM", "96.3% / 89.6%", "20/20 (100%) / 22/24 (91.7%)", "67.8 / 79.3 tok/s"],
          ["UD-IQ1_S (~1.77 bpw GGML)", "114.0 GiB", "100.0% VRAM+RAM", "96.3% / 89.6%", "14/20 (70%) / 22/24 (91.7%)", "80.3 / 85.2 tok/s"],
          ["FPX-1.8 (Think ON + LoopGuard)", "118.9 GiB", "100.0% VRAM+RAM", "93.9% / 89.6%", "0/40 stuck loops", "37.0 / 37.7 tok/s"]
        ]
      },
      throughputTable: {
        headers: ["BetterBench v26.12.2.2 Phase", "FPX-1.8 (1.85 bpw)", "UD-IQ1_S (~1.77 bpw)", "Notes"],
        rows: [
          ["Single-Stream Decode (Thinking OFF)", "54.4 tok/s (p99 91.2 ms)", "51.5 tok/s (p99 92.6 ms)", "FPX-1.8: file_edit 67.1 · math 61.9 · json 60.2 · code 60.0"],
          ["Cold Prefill @ 6K / 11.8K", "2,346.9 / 2,382.4 tok/s", "1,848.5 tok/s (17.4K)", "--batch 8192 L3-resident FP8 Trellis + WMMA SWA"],
          ["Cold Prefill @ 23.5K", "2,439.2 tok/s (9.68 s)", "1,858.6 tok/s", "+10.1% vs Radiance 2.4.1 (2,215) · 2.24x Maya (1,090)"],
          ["Single-Stream Decode (Think ON + Guard)", "39.6 tok/s (p99 150.7 ms)", "42.5 tok/s (p99 138.3 ms)", "40/40 answered · 0/40 stuck loops (Wave 11K ref)"]
        ]
      },
      parityNotes: [
        "All DeepSeek-V4.1 GPU primitives verified against FP64 oracle in [TEST 22] (mHC Sinkhorn-20, Engram, CSA2, Lightning Indexer WMMA, Sparse+SWA WMMA, Pointer-Table & L3-Resident FP8 Trellis MoE).",
        "Clean-room ThinkLoopGuard verified in [TEST 23] with zero overhead when thinking is off and auto-bypassed under ROCMFPX_EXACT_PARITY=1.",
        "CMA-safe pinned L2 RAM stays within Linux ttm.pages_limit (~52-53 GiB) with PCI-bus DRM display VRAM protection (0 freezes, 0 amdgpu faults)."
      ],
      runCommands: [
        {
          label: "2x R9700 + 128 GiB RAM (FPX-1.8 + DSpark, 262K ctx)",
          cmd: `hf download clownz/DeepSeek-V4.1-Flash-1214-ROCmFPX --local-dir ./ds41-fpx18

./scripts/run_ds41_2x_r9700.sh \\
  -m ./ds41-fpx18/FPX-1.8 \\
  --ctx 262144 --batch 8192 --think-loop-guard`
        }
      ]
    },

    {
      id: "qwen3.8-flash-next",
      name: "Qwen3.8-Flash-Next",
      vendor: "Qwen",
      badge: "125B+51B PLE · Asymmetric TP",
      archShort: "48L Hybrid GDN + QSA GQA-12 + 512E/10A MoE + Separate HC + 51B NVMe PLE",
      paramsTotalB: 180.0,
      paramsCoreB: 125.0,
      paramsActiveB: 6.0,
      paramsLabel: "125B (+51B PLE) / 6B active",
      contextMax: 262144,
      contextLabel: "256K native",
      gpuFit: "2x",
      gpuFitLabel: "2x R9700 TP (Asym)",
      gpuFitNote: "100% non-PLE VRAM via --tp-split auto (29.5 + 19.8 GiB @ 80K)",
      recommendedQuant: "HYBRID-I4-E8 (FPX-3: 44.8 GiB GPU + 49.2 GiB NVMe PLE)",
      hfRepo: null,
      hfLabel: null,
      drafterRepo: null,
      tags: ["2x-r9700", "dflash2", "mtp"],
      headline: {
        plainDecode: 69.5,
        plainDecodeNote: "HYBRID-I4-E8 2x TP (72.2 on Q2_0_ROCME8 · 1.59x vs llama.cpp)",
        specDecode: 145.3,
        specDecodeLabel: "105–145 / 412 burst",
        specDecodeNote: "Pure DFlash2 B=8: 105.0 CLI / 99.4-145.3 live server · Hybrid code-edit: 252.4 (T=0.7) / 412.5 (T=0)",
        prefill: 3846.9,
        prefillNote: "Q2_0_ROCME8 PP2048 (3,847) · HYBRID-I4-E8 PP17.4K: 3,129 tok/s (Q8 KV)",
        concurrency: null,
        concurrencyNote: "18-slot Host-RAM prefix checkpoints (58.8 ms post-compaction restore, 18.8x TTFT)",
        vramGb: 49.33,
        vramLabel: "29.51 + 19.82 GiB (Asym TP + DFlash2)",
        qualityBadge: "PPL 2.60 · PIQA 84.39% · NIAH 35/35"
      },
      summaryBullets: [
        "HYBRID-I4-E8 (FPX-3) eliminates pure 2-bit thinking loops (WikiText-2 PPL 2.5958 vs 11.15), achieving 84.39% official PIQA acc_norm and 35/35 (100%) 2D NIAH + 6/6 RULER MultiKey/State-Update across 4K-72K.",
        "Automatic Asymmetric TP (--tp-split auto, 60.2%/39.8%) keeps both GPUs 100% VRAM-resident with zero host spill even when ~11 GiB of GPU[0] is occupied by desktop apps (where llama.cpp RCCL TP OOMs).",
        "1.56x-2.49x faster than llama.cpp ROCmFPX on the exact same hardware and quants, with 2.62x faster cold load (18.0 s vs 47.2 s) from pre-swizzled rocmfpx_v1 safetensors."
      ],
      quantsTable: {
        headers: ["Quant (2x R9700 TP)", "Active GPU / Total Disk", "VRAM (GPU[1] / GPU[0])", "WikiText-2 PPL", "Plain Decode", "Spec Decode (DFlash2)"],
        rows: [
          ["HYBRID-I4-E8 (Recommended)", "44.82 / 94.00 GiB", "29.51 / 19.82 GiB (Asym)", "2.5958 ± 0.0553", "69.49 tok/s", "105.0 CLI · 99-145 live · 412 edit"],
          ["Q2_0_ROCME8 (Ultra-Compact)", "33.50 / 82.70 GiB", "19.91 / 18.36 GiB (Sym)", "11.1498 ± 0.3506", "72.19 (72.81 pk)", "95.8 DFlash2 · 136.6 hybrid"]
        ]
      },
      throughputTable: {
        headers: ["Benchmark (HYBRID-I4-E8 unless noted)", "ROCmFPX-Engine", "llama.cpp ROCmFPX", "Speedup"],
        rows: [
          ["Prefill PP512 (Q8_0 KV)", "3,071.3 tok/s (167 ms)", "1,232.3 tok/s", "2.49x"],
          ["Prefill PP2048 (HYBRID / Q2_E8)", "3,021.0 / 3,846.9 tok/s", "2,017.2 / 2,134.5 tok/s", "1.50x / 1.80x"],
          ["Prefill PP17428 (GQA-12 WMMA FA2)", "3,118-3,129 tok/s (5.59 s)", "—", "3.65x vs pre-GQA12"],
          ["Plain Autoregressive TG128", "69.49 tok/s (Q2: 72.81)", "43.63-44.53 tok/s", "1.56x-1.65x"],
          ["Pure DFlash2 B=8 (0 N-gram hits)", "105.04 CLI / 99-145 live", "68.43 tok/s (mtp-Q8)", "1.53x-2.12x"],
          ["Hybrid Code-Edit Burst (K=12 / K=15)", "252.4 (T=0.7) / 412.5 (T=0)", "—", "Host-RAM ckpt 18.8x TTFT"]
        ]
      },
      parityNotes: [
        "Official log-likelihood PIQA (N=1,838, lm-eval exact spec): 84.39% ± 0.85% acc_norm (83.03% acc).",
        "Scientific NIAH + RULER (non-repeating Wikipedia prose, 4K-72K): 35/35 2D NIAH (100%), 3/3 MultiKey (100%), 3/3 State-Update (100%).",
        "Pre-swizzled rocmfpx_v1 cuts load time 2.62x (18.0 s vs 47.2 s GGUF; ~10 s warm OS cache)."
      ],
      runCommands: [
        {
          label: "2x R9700 Asymmetric TP + Hybrid DFlash2 B=8",
          cmd: `ROCMFPX_QWEN38_DIR=/path/to/qwen3.8-flash-next ./start-qwen38.sh --lan`
        }
      ]
    },

    {
      id: "minicpm5-15b-a2.5b",
      name: "MiniCPM5-15B-A2.5B",
      vendor: "OpenBMB",
      badge: "Compact · 512K · Dual-USB4",
      archShort: "28L Full-Attn w/ attn_gate + 160E/16A Sigmoid MoE + Shared Expert",
      paramsTotalB: 15.0,
      paramsCoreB: 15.0,
      paramsActiveB: 2.5,
      paramsLabel: "15B total / 2.5B active",
      contextMax: 524288,
      contextLabel: "512K native",
      gpuFit: "1x",
      gpuFitLabel: "1x or 2x R9700",
      gpuFitNote: "8.3 GiB (1x) · 11.4+11.3 GiB (2x TP full 512K ctx)",
      recommendedQuant: "Q4_T_ROCMFPX (7.62 GiB) / Q4_0_ROCMI4 (7.52 GiB)",
      hfRepo: null,
      hfLabel: null,
      drafterRepo: null,
      tags: ["1x-r9700", "2x-r9700", "concurrency"],
      headline: {
        plainDecode: 202.7,
        plainDecodeNote: "2x TP Q4_0_ROCMI4 PP512 (1x: 164.2 · Q4_T 2x TP: 167.8)",
        specDecode: 276.7,
        specDecodeLabel: "276.7 tok/s",
        specDecodeNote: "1x R9700 solo-spec N-gram (--parallel 16 --spec ngram, 2.61x)",
        prefill: 8030,
        prefillNote: "2x TP Q4_0_ROCMI4 PP2048 (Q4_T 2x TP: 7,555 · 1x: 4,823)",
        concurrency: 946.1,
        concurrencyNote: "2x TP C=16 bit-exact (1x R9700 C=16: 831.2 tok/s)",
        vramGb: 8.3,
        vramLabel: "8.3 GiB (1x) · 4.4+4.4 GiB (2x TP)",
        qualityBadge: "Q4_T PPL 11.22 (+0.29 vs BF16) · 100% Exact"
      },
      summaryBullets: [
        "Fastest compact MoE on R9700: 202.7 tok/s plain decode (2x TP) / 164.2 tok/s (1x), 8,030 tok/s PP2048, and 946.1 tok/s bit-exact C=16 concurrency.",
        "Q4_T_ROCMFPX (7.62 GiB, 4.37 bpw) stays within +0.29 PPL of BF16 (11.2248 vs 10.9371) and loads in 2.67 s on 1x R9700 from pre-swizzled rocmfpx_v1 safetensors (1.84x faster than GGUF).",
        "Also hardware-verified across 2-process Dual-USB4 distributed TP (180-181 tok/s decode, 5,552 tok/s PP512, 100% bit-exact greedy text & exact PPL parity)."
      ],
      quantsTable: {
        headers: ["Quant", "Disk Size / BPW", "VRAM (1x / 2x TP)", "WikiText-2 PPL", "Delta vs BF16", "Parity"],
        rows: [
          ["BF16 Reference", "28.0 GiB / 16.01", "GPU+RAM", "10.9371 ± 0.3582", "baseline", "Reference"],
          ["Q4_T_ROCMFPX (Recommended)", "7.62 GiB / 4.37", "8.3-8.8 / 4.4-5.2 GiB", "11.2248 ± 0.3711", "+0.2877 (+2.6%)", "100% token-exact (1x, 2x, USB4)"],
          ["Q4_0_ROCMI4 (Max-Speed)", "7.52 GiB / 4.31", "8.2-8.7 / 4.3-5.1 GiB", "13.1827 ± 0.4548", "+2.2456 (+20.5%)", "100% token-exact (1x & 2x TP)"]
        ]
      },
      throughputTable: {
        headers: ["Quant & Hardware", "PP512 / Decode", "PP2048 / Decode", "PP8192 / Decode", "PP32768 / Decode"],
        rows: [
          ["Q4_0_ROCMI4 — 2x R9700 TP", "6,992 / 202.7 tok/s", "8,030 / 190.9 tok/s", "6,578 / 161.3 tok/s", "3,651 / 96.9 (117.6 @128sp)"],
          ["Q4_0_ROCMI4 — 1x R9700", "4,338 / 164.2 tok/s", "4,823 / 156.6 tok/s", "3,829 / 131.9 tok/s", "—"],
          ["Q4_T_ROCMFPX — 2x R9700 TP", "6,402 / 167.8 tok/s", "7,555 / 162.6 tok/s", "6,271 / 139.0 tok/s", "3,554 / 88.3 tok/s"],
          ["Q4_T_ROCMFPX — 1x R9700", "3,897 / 141.6 tok/s", "4,470 / 115.7 tok/s", "3,618 / 115.8 tok/s", "—"],
          ["Q4_0_ROCMI4 — Concurrency C=16", "1x: 831.2 tok/s", "2x TP: 946.1 tok/s", "Solo-Spec: 276.7 tok/s", "100% bit-exact"]
        ]
      },
      parityNotes: [
        "100% bit-identical greedy tokens between pre-swizzled rocmfpx_v1 safetensors and GGUF (1.84x faster startup: 2.67 s vs 4.93 s).",
        "Live OpenAI server verified at 512K ctx (11.5 GiB/GPU): <think> separation, nested-array XML tool calling (166.7 tok/s), and multi-turn prefix cache hits (40.9 ms TTFT).",
        "Dual-USB4 distributed TP verified: 100% exact greedy text match and exact WikiText-2 PPL (12.0448)."
      ],
      runCommands: [
        {
          label: "2x R9700 TP Server (Full 512K Context, Q4_T_ROCMFPX)",
          cmd: `./build/rocmfpx-engine \\
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.safetensors \\
  --devices 0,1 --ctx 524288 --batch 2048 --spec none \\
  --server --host 127.0.0.1 --port 8095 --alias minicpm5-15b-a2.5b-rocmfpx`
        }
      ]
    },

    {
      id: "glm-4.7-flash",
      name: "GLM-4.7-Flash",
      vendor: "Z.ai",
      badge: "1x GPU Full 202K · MLA",
      archShort: "47L Multi-Head Latent Attention (MLA) + 64E/4A MoE + Built-In MLA MTP",
      paramsTotalB: 30.0,
      paramsCoreB: 30.0,
      paramsActiveB: 3.0,
      paramsLabel: "30B total / 3B active",
      contextMax: 202752,
      contextLabel: "202K native (1x GPU!)",
      gpuFit: "1x",
      gpuFitLabel: "1x R9700 (Full 202K!)",
      gpuFitNote: "27.14 GiB incl. MTP at FULL 202,752 ctx on 1x R9700 (0 GTT spill)",
      recommendedQuant: "Q4_0_ROCMI4 (16.64 GiB) / Q6_0_ROCMFPX (24.02 GiB, lossless)",
      hfRepo: null,
      hfLabel: null,
      drafterRepo: null,
      tags: ["1x-r9700", "2x-r9700", "mtp", "concurrency"],
      headline: {
        plainDecode: 99.4,
        plainDecodeNote: "1x R9700 Q4_0_ROCMI4 short (2K: 76.4 · 8K: 50.9 · 32K: 21.4)",
        specDecode: 207.4,
        specDecodeLabel: "147.2 MTP / 207.4 N-gram",
        specDecodeNote: "Built-in blk.47 MLA MTP: 125.1-147.2 tok/s (76-85% accept) · Solo N-gram: 207.4 tok/s",
        prefill: 3909,
        prefillNote: "1x R9700 WMMA Tiled FlashMLA PP2048 (PP512: 3,518 · PP8K: 2,631 · PP32K: 1,131)",
        concurrency: 531.4,
        concurrencyNote: "1x R9700 Paged MLA C=32 bit-exact (C=16: 418.2 tok/s)",
        vramGb: 27.14,
        vramLabel: "27.14 GiB (1x GPU @ Full 202K + MTP)",
        qualityBadge: "Q6_0 Lossless (-0.028 PPL) · 12x Prefix Bounce"
      },
      summaryBullets: [
        "57x smaller compressed MLA [c_kv | k_pe] cache fits the ENTIRE 202,752 native context + built-in blk.47 MTP in 27.14 GiB on a single R9700 (0 GTT spill, 1.75 s cold load).",
        "Zero-dequant HIP-graphed MLA Matrix Absorption + 10-head cooperative Split-KV decode (8.5x faster @ 32K) + WMMA Tiled FlashMLA prefill (3,909 tok/s PP2048, 3.66x vs scalar).",
        "Q6_0_ROCMFPX (24.02 GiB) is lossless vs Q8_0 (PPL 12.1287 vs 12.1566), with 10.8x-12.0x faster TTFT on 4-session prefix bounce (4/4 bit-exact SHA-256) and 531.4 tok/s C=32 Paged MLA concurrency."
      ],
      quantsTable: {
        headers: ["Quant", "Disk Size", "Cold Load (1x)", "WikiText-2 PPL", "Delta vs Q8_0", "1x R9700 Native Context"],
        rows: [
          ["Q8_0 (lossless ref, 2x TP)", "30.91 GiB", "—", "12.1566 ± 0.6340", "baseline", "2x R9700 (20.2 / 11.7 GiB)"],
          ["Q6_0_ROCMFPX (w/ .scale)", "24.02 GiB", "2.41 s", "12.1287 ± 0.6227", "-0.028 (lossless)", "~100K on 1x · Full 202K on 2x TP"],
          ["Q4_0_ROCMI4 (w/ .scale + Q8 Attn)", "16.64 GiB", "1.75 s", "13.7560 ± 0.7408", "+1.599", "FULL 202,752 ctx (27.14 GiB incl. MTP!)"]
        ]
      },
      throughputTable: {
        headers: ["Benchmark (1x R9700, Q4_0_ROCMI4, ctx=202752)", "Measured Throughput", "Notes"],
        rows: [
          ["WMMA Tiled FlashMLA Prefill (512 / 2K / 8K / 32K)", "3,518 / 3,909 / 2,631 / 1,131 tok/s", "524 ms @ PP2048 (3.66x vs scalar)"],
          ["Plain Autoregressive Decode (short / 2K / 8K / 32K)", "99.4 / 76.4 / 50.9 / 21.4 tok/s", "10-head cooperative Split-KV (8.5x @ 32K)"],
          ["Built-In blk.47 MLA MTP (--spec mtp-greedy -d 1)", "125.1-147.2 tok/s", "75.9%-85.3% acceptance · 0.60 ms/rd HIP-graphed"],
          ["Hybrid MTP + N-gram Code Refactor", "144.2 tok/s", "89.2 ms TTFT over /v1/chat/completions"],
          ["Paged MLA Concurrency (C=16 / C=32 + Solo N-gram)", "418.2 / 531.4 tok/s (solo: 207.4)", "100% bit-exact SHA-256 parity"]
        ]
      },
      parityNotes: [
        "Verified against clean-room NumPy FP64 Layer-0/Layer-1 oracle (L1 router top-4 expert match 4/4 identical within 0.0004 weight) and 6/6 exact /v1/tokenize parity vs HF tokenizers.",
        "4-session multi-app prefix bounce (2.4K-3.1K prompts): 72.3-83.9 ms TTFT (10.8x-12.0x faster) with 4/4 100% bit-exact SHA-256 parity.",
        "Full native Jinja2 template, clean <think> separation, and XML <tool_call><arg_key> + multi-turn role=tool support."
      ],
      runCommands: [
        {
          label: "1x R9700 Full 202K Context + Built-In MLA MTP",
          cmd: `ROCMFPX_MODEL_DIR=/path/to/glm47 ./start-glm47.sh`
        }
      ]
    },

    {
      id: "gemma-4-26b-a4b-it",
      name: "Gemma-4-26B-A4B-it",
      vendor: "Google",
      badge: "1x GPU Full 262K · FPX-4 & 6",
      archShort: "30L Dual-Path Dense + 128E/8A GeGLU MoE · 25 SWA Ring + 5 Global D=512 K=V PropRoPE",
      paramsTotalB: 26.0,
      paramsCoreB: 26.0,
      paramsActiveB: 4.0,
      paramsLabel: "26B total / 4B active",
      contextMax: 262144,
      contextLabel: "262K native (1x GPU!)",
      gpuFit: "1x",
      gpuFitLabel: "1x R9700 (Full 262K!)",
      gpuFitNote: "19.56 GiB (FPX-4) & 25.67 GiB (FPX-6) at FULL 262,144 ctx on 1 GPU",
      recommendedQuant: "FPX-4 Q4_0_ROCMI4 (13.43 GiB) / FPX-6 Q6_0_ROCMFPX (19.55 GiB)",
      hfRepo: null,
      hfLabel: null,
      drafterRepo: null,
      tags: ["1x-r9700", "2x-r9700", "concurrency"],
      headline: {
        plainDecode: 99.2,
        plainDecodeNote: "1x R9700 FPX-4 @ 262K ctx (holds 87.3 tok/s @ 32K · 102.0 live SSE)",
        specDecode: 192.5,
        specDecodeLabel: "192.5 tok/s",
        specDecodeNote: "1x R9700 solo-spec N-gram (--parallel 16 --spec ngram, 2.78x)",
        prefill: 4616,
        prefillNote: "2x TP FPX-4 PP2048 (1x R9700: 3,724 PP2K · 2,565 PP32K)",
        concurrency: 564.4,
        concurrencyNote: "1x R9700 Paged Gemma-4 C=16 bit-exact (509.3 WallAgg)",
        vramGb: 19.56,
        vramLabel: "19.56 GiB (FPX-4) / 25.67 GiB (FPX-6) @ 262K",
        qualityBadge: "Zero PPL Loss (FPX-4 & FPX-6) · 0.05% FP64 RMS"
      },
      summaryBullets: [
        "Fits FULL 262,144 native F16 KV context on a single 32 GiB R9700 in BOTH FPX-4 (19.56 GiB, 1.76 s load) AND near-lossless FPX-6 (25.67 GiB, 2.07 s load) with zero GTT spill.",
        "Ring-buffered SWA (25L, D=256) + vectorized cooperative-LDS Split-KV Global Attention (5L, D=512, K=V, PropRoPE, 541 GB/s KV bandwidth) holds 87.3 tok/s decode even at 32K prompt depth!",
        "100% zero-sync GPU Q4_0_ROCMI4 & Q6_0_ROCMFPX GeGLU MoE kernels, clean <|channel>thought separation (102.0 tok/s live SSE), native <|tool_call> parsing, and 564.4 tok/s bit-exact C=16 concurrency."
      ],
      quantsTable: {
        headers: ["Quant", "Disk Size", "Cold Load (1x)", "WikiText-2 PPL (chat-framed)", "Delta vs Q8_0", "1x R9700 VRAM @ Full 262K"],
        rows: [
          ["Q8_0 (lossless ref, 2x TP)", "24.99 GiB", "—", "16.6747 ± 0.7621", "baseline", "2x R9700 TP"],
          ["FPX-6 Q6_0_ROCMFPX (w/ .scale)", "19.55 GiB", "2.07 s", "16.4931 ± 0.7529", "-0.182 (lossless)", "25.67 GiB — FULL 262K on 1x GPU!"],
          ["FPX-4 Q4_0_ROCMI4 (w/ .scale)", "13.43 GiB", "1.76 s", "15.8863 ± 0.7102", "-0.788 (zero loss)", "19.56 GiB — FULL 262K on 1x GPU!"]
        ]
      },
      throughputTable: {
        headers: ["Quant & Hardware (ctx=262144, F16 KV)", "PP512 / Decode", "PP2048 / Decode", "PP8192 / Decode", "PP32768 / Decode"],
        rows: [
          ["FPX-4 (Q4_0_ROCMI4) — 1x R9700", "3,676 / 99.2 tok/s", "3,724 / 96.4 tok/s", "3,321 / 94.0 tok/s", "2,565 / 87.3 tok/s"],
          ["FPX-6 (Q6_0_ROCMFPX) — 1x R9700", "2,439 / 81.9 tok/s", "2,839 / 79.9 tok/s", "2,599 / 78.2 tok/s", "2,102 / 73.3 tok/s"],
          ["FPX-4 (Q4_0_ROCMI4) — 2x R9700 TP", "4,428 / 87.0 tok/s", "4,616 / 86.2 tok/s", "4,170 / 85.6 tok/s", "10.42 + 10.23 GiB"],
          ["FPX-6 (Q6_0_ROCMFPX) — 2x R9700 TP", "2,707 / 80.7 tok/s", "3,315 / 79.7 tok/s", "3,085 / 78.9 tok/s", "13.48 + 13.29 GiB"],
          ["FPX-4 — Concurrency C=16 + Solo N-gram", "Solo-Spec: 192.5 tok/s", "C=16: 564.4 tok/s", "Live SSE: 102.0 tok/s", "100% bit-exact"]
        ]
      },
      parityNotes: [
        "Verified across all 30 layers against a clean-room NumPy FP64 oracle reading raw BF16 shards (L0 0.03%, L5 Global PropRoPE 0.09%, final_head_norm 0.05% RMS error).",
        "8/8 exact /v1/tokenize parity vs HF tokenizers (English, Python, JSON, Unicode/emoji/CJK, Gemma 4 turn/channel/tool tags).",
        "4-session Host-RAM prefix bounce across hybrid SWA-ring + Global layers: 4/4 bit-exact SHA-256 parity and 3.2x-4.1x faster TTFT (188 ms -> 45-58 ms)."
      ],
      runCommands: [
        {
          label: "1x R9700 Full 262K Context (FPX-4 or FPX-6)",
          cmd: `ROCMFPX_MODEL_DIR=/path/to/gemma4 ./start-gemma4.sh`
        }
      ]
    }
  ]
};
