> [!WARNING]
> **ALPHA SOFTWARE — READ BEFORE USING**
>
> - **Status:** `ROCmFPX-Engine` and its embedded Web Dashboard are **alpha software** under active development. Expect rough edges and breaking changes.
> - **Tested Hardware Only:** This engine has **only been tested on AMD Radeon AI PRO R9700 (`gfx1201`)** (single-GPU and dual-GPU) at the moment. Code paths for RDNA2, RDNA3, and Strix / Strix Halo / Gorgon (`RDNA3.5`) are included experimentally and have **not yet been verified on physical hardware**.
> - **Tested Models Only:** **Only the seven models listed in the [Tested Models](#tested-models-quants--verified-results) section below have been end-to-end hardware-tested:**
>   1. **`Qwen4-35B-A3B`**
>   2. **`MiniCPM5-15B-A2.5B`**
>   3. **`Qwen3.8-Flash-Next`**
>   4. **`GLM-4.7-Flash`** *(30B-A3B MLA + 64E/4A MoE + built-in MTP, full 202,752 native ctx on 1× R9700)*
>   5. **`Gemma-4-26B-A4B-it`** *(26B-A4B Dual-Path Dense+128E/8A GeGLU MoE, SWA ring + Global `D=512` `K=V` PropRoPE, full 262,144 native ctx on 1× R9700 in both `FPX-4` and `FPX-6`)*
>   6. **`DeepSeek-V4.1-Flash-1214`** *(552B-A16B 40L Sparse-SWA + Lightning Indexer + 384E/6A MoE + 125.9 GiB SSD Engram + DSpark drafter, full 262,144 ctx on 2× R9700 + 128 GiB RAM in `FPX-1.8`)*
>   7. **`NemoChonk-Nano-95B-A7B-Preview`** *(Mistral 5 95.2B-A6.7B 40L Hybrid Gated Delta Product `H=3` + DSA Sparse MQA top-`2048` + 28L Latent Shortcut `512E/10A` lossless OCP `MXFP4` MoE + built-in 3-step MTP + Tekken v15 `262K` vocab + external DFlash2 `B=8`, 100% VRAM-resident on 2× R9700 TP)*
>   Additional architecture paths (Qwen2/2.5, Llama-3, Mistral, Gemma 2/3, DeepSeek-V2/V3/R1 & Kimi K2 MLA, and Tencent HY4 / HY4-flash text backbones) are implemented and verified against CPU FP64 parity in `[TEST 15]`, but have **not yet been physically benchmarked end-to-end on real checkpoints**.
> - **Alpha Web Dashboard:** The built-in browser dashboard starts automatically in `--server` mode (restricted to localhost / LAN / Tailscale) and can be **turned off completely** by passing `--no-webui`.

# ROCmFPX-Engine

> **[Interactive Benchmark Hub (GitHub Pages)](https://charlie12345.github.io/ROCmFPX-Engine/)** — filterable side-by-side comparison charts, VRAM-fit matrix, quality receipts, Hugging Face download links, and copy-paste launch commands across all 7 hardware-verified R9700 models (backed by [`docs/models-data.js`](docs/models-data.js)).

**MIT-Licensed** standalone C++20 / HIP LLM inference engine, native pre-swizzled `.safetensors` quantizer, and optional embedded alpha Web Dashboard written from scratch for AMD GPUs and standardized **ROCmFPX** quantization tiers (**`FPX-1.8`**, **`FPX-2`**, **`FPX-3`**, **`FPX-4`**, **`FPX-4-HQ`**, **`FPX-6`**, **`FPX-8`** — backed by native `Q4_0_ROCMI4`, `Q2_0_ROCME8`, `Q6_0_ROCMFPX`, `Q4_T`/`Q3_T`/`Q2_T`/`Q1_5_ROCMFPX` ROCmTrellis, `Q8_0`, `BF16`, `F16`, `F32`).

Zero `llama.cpp`, `vLLM`, `Radiance`, or `TensorFold` runtime dependencies—just HIP, `rocBLAS`, `RCCL` (optional, for multi-GPU), and standard C++20.

---

## Quick Start (Install, Build & Run)

### Step 1: Install Prerequisites (Linux + AMD ROCm)

You need:
- **Linux** with **AMD ROCm** installed under `/opt/rocm` (including `hip`, `rocBLAS`, ROCm Clang `/opt/rocm/lib/llvm/bin/clang++`, and optionally `RCCL` for 2-GPU Tensor Parallelism)
- **CMake ≥ 3.21**, **Ninja** (or `make`), and **Git**
- **Tested GPU:** AMD Radeon AI PRO **R9700** (`gfx1201`) *(other RDNA2/3/3.5 GPUs are experimental and untested)*

On Ubuntu / Kubuntu / Debian, install the build tools if you don't have them:

```bash
sudo apt update && sudo apt install -y git cmake ninja-build build-essential
```

Verify ROCm sees your AMD GPU(s):

```bash
rocm-smi --showproductname
```

### Step 2: Clone & Build

First, clone the repo and (optionally) check your GPU's exact `gfxXXXX` architecture ID:

```bash
git clone https://github.com/charlie12345/ROCmFPX-Engine.git
cd ROCmFPX-Engine

# Find your GPU/APU gfx target ID:
rocminfo | grep -m1 -E "Name:.*gfx"
```

#### Tested Build — AMD Radeon AI PRO R9700 (`gfx1201`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build -j"$(nproc)"
```

#### Building for Other AMD GPUs & APUs *(Experimental — Untested on Physical Hardware)*

> [!NOTE]
> Only **Radeon AI PRO R9700 (`gfx1201`)** has been tested on real hardware so far. The builds below compile native kernels for each architecture family, but have not yet been verified on physical silicon—please open an issue with your `test-rocmfpx-engine` output if you test one!

- **Strix Point / Strix Halo / Gorgon APUs (`RDNA3.5`: `gfx1150`, `gfx1151`, `gfx1152`, `gfx1153`)**:
  ```bash
  # Pick your exact APU (Strix Point = gfx1150, Strix Halo = gfx1151, Gorgon = gfx1152/gfx1153),
  # or build all four RDNA3.5 targets together:
  cmake -S . -B build -G Ninja \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES="gfx1150;gfx1151;gfx1152;gfx1153"
  cmake --build build -j"$(nproc)"
  ```
  *APU UMA tip:* Unified-Memory APU mode (`90%` unified pool budget) is auto-detected via `hipDeviceAttributeIntegrated`. You can also force it explicitly with `--uma` (or `ROCMFPX_UMA=1`). Make sure your Linux kernel / BIOS GTT allocation exposes enough unified RAM for the model you want to load.

- **RDNA3 GPUs (`RX 7900 XTX / XT / GRE`, `W7900`, `RX 7800 / 7700 / 7600`: `gfx1100`, `gfx1101`, `gfx1102`)**:
  ```bash
  cmake -S . -B build -G Ninja \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1101;gfx1102"
  cmake --build build -j"$(nproc)"
  ```

- **RDNA2 GPUs (`RX 6900 / 6800 / 6700 / 6600`, `W6800`: `gfx1030`, `gfx1031`, `gfx1032`)**:
  ```bash
  cmake -S . -B build -G Ninja \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES="gfx1030;gfx1031;gfx1032"
  cmake --build build -j"$(nproc)"
  ```
  *RDNA2 ROCm note:* Uses Wave32 hardware `sdot4` decode + `rocBLAS` FP16/BF16 prefill. Some consumer RDNA2 cards may require setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` depending on your ROCm version.

- **Universal Multi-Arch Fat Binary (All 12 Targets: RDNA2 + RDNA3 + Strix/Halo/Gorgon RDNA3.5 + RDNA4)**:
  ```bash
  cmake -S . -B build -G Ninja \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
    -DROCMFPX_ALL_ARCHES=ON
  cmake --build build -j"$(nproc)"
  ```

Every build produces three binaries in `build/`:
- `build/rocmfpx-engine` — main CLI, benchmark, perplexity evaluator, OpenAI `/v1` API server, and alpha Web Dashboard
- `build/rocmfpx-quantize` — standalone multithreaded `.safetensors` / `.gguf` quantizer & pre-swizzler
- `build/test-rocmfpx-engine` — 24-test GPU self-test suite

### Step 3: Verify Your Build

Run the built-in GPU self-test before loading a model:

```bash
./build/test-rocmfpx-engine
```

You should see `=== ROCmFPX Engine Self-Test: ALL PASS ===` at the bottom.

### Step 4: Run a Model

**Option A — Quick one-shot text generation in the terminal:**

```bash
./build/rocmfpx-engine \
  -m /path/to/your-model.safetensors \
  --devices 0 --ctx 8192 -n 256 \
  -p "Explain how quicksort works in three clear sentences."
```

*(Use `--devices 0,1` or `--devices 1,0` for dual-GPU Tensor Parallelism; the engine automatically balances MoE layers across uneven GPUs via `--tp-split auto`.)*

**Option B — Start the OpenAI-compatible Server (+ Alpha Web Dashboard):**

```bash
./build/rocmfpx-engine \
  -m /path/to/your-model.safetensors \
  --devices 0,1 --ctx 32768 --kv-type q8_0 \
  --server --host 127.0.0.1 --port 8095 \
  --alias my-model \
  --model-dir /path/to/models
```

Then open **`http://127.0.0.1:8095/`** in your browser, or connect any OpenAI-compatible client (e.g. `pi`, Open WebUI, Continue, Python `openai` SDK) to `http://127.0.0.1:8095/v1`.

To run **headless (API only, dashboard OFF)**, simply add **`--no-webui`**:

```bash
./build/rocmfpx-engine \
  -m /path/to/your-model.safetensors \
  --devices 0,1 --ctx 32768 --kv-type q8_0 \
  --server --no-webui --host 127.0.0.1 --port 8095
```

---

## Alpha Web Dashboard (`ROCmFPX Studio v2`)

> [!NOTE]
> The embedded Web Dashboard is **alpha software**. It is compiled directly into `rocmfpx-engine` (zero Node.js, Python, or external CDN/frontend dependencies) and starts automatically whenever you run `--server`.

### What It Includes (`Studio v2`)
- **Live GPU & Continuous-Batching Telemetry**: Per-GPU VRAM/compute rings, temperature, power draw, rolling load sparklines, **Paged KV pool utilization (`pages` & `tokens`)**, active/queued batch slots, lazy exact-FP32 recurrent state MiB, solo-speculative acceptance rate, and a **dual-series live throughput sparkline** (Aggregate vs Per-Stream tok/s).
- **One-Click Live Model Hot-Swap (`POST /api/model/load`)**: Drains in-flight requests cleanly, frees VRAM, and switches checkpoints, GPUs (`1×` or `2× TP`), `--ctx`, `--parallel`, KV precision (`F16`/`Q8_0`), and `--spec` mode right from the browser without restarting the server (tested `MiniCPM5` -> `GLM-4.7-Flash` hot-swap in `~1.0 s`).
- **Multi-Chat Streaming Playground & Burst Tester**: Persistent `localStorage` chat sessions with JSON export, collapsible `<think>`/`<thought>` reasoning panel with **live elapsed timer**, zero-dependency syntax highlighting + copy buttons, structured **tool-call viewer cards**, per-reply telemetry pills (`TTFT`, `PP`, `decode tok/s`, cached tokens), Edit & Regenerate controls, and a live **Concurrency Burst Test** (`C=4/16/32`) directly from the browser.
- **Local Model Vault & Quick Bench**: Lists `.safetensors` and `.gguf` files in `--model-dir` with an `ACTIVE` badge, live **VRAM-Fit badges** (`Fits 1 GPU` / `Tight 1 GPU` / `Multi-GPU`), one-click **Load / Reconfigure**, **Quick Bench** (zero-extra-VRAM in-process benchmark for the active model or subprocess benchmark for other checkpoints), and send-to-quantizer.
- **Hugging Face Downloader & Drag-and-Drop Quantizer Studio**: Inspect any `org/repo` with live **VRAM-Fit estimation** (including estimated `Q4`/`Q3`/`Q2` footprints for BF16 repos), stream-upload `.safetensors`/`.gguf` files directly to disk (`256 KiB` RAM), quantize into all ROCmFPX/ROCmTrellis formats (including `Q2_0_ROCME8` and optional `--lm-head-q4`), and hot-swap or quick-bench the output on completion.
- **Persistent Jobs Drawer, Connect Client Modal, Light/Dark Theme & Mobile Drawer**: Background downloads, quantizations, and benchmarks persist across reloads via `GET /api/jobs` with automatic SSE re-attachment; 1-click copyable client configs for **OpenWebUI**, **`pi` (`models.json`)**, **`curl`**, and **Python (`openai`)**; full Light/Dark theme toggle and responsive mobile/tablet navigation drawer.

### How to Open and View the Dashboard
1. **On the same machine** (default `--host 127.0.0.1`):
   Open **`http://127.0.0.1:8095/`** in any browser.
2. **From another device on your home LAN or Tailscale VPN**:
   Start the server with `--host 0.0.0.0` (or pass `--lan` to `./start-qwen38.sh --lan` / `./start-server.sh --lan`):
   ```bash
   ./start-qwen38.sh --lan
   ```
   Then open **`http://<your-machine-LAN-or-Tailscale-IP>:8095/`** from any device on your local network or Tailscale tailnet.
3. **Built-in Network Protection (LAN & Tailscale Only by Default)**:
   Even when bound to `0.0.0.0`, the server blocks non-private public internet IPs and public web origins with `403 Forbidden` (allowing only `127.0.0.0/8`, RFC-1918 LAN `10/8`, `172.16/12`, `192.168/16`, and Tailscale `100.64.0.0/10`). Only pass `--allow-public` if you intentionally want public access.

### How to Turn the Dashboard OFF (`--no-webui`)
If you only want the headless OpenAI API (`/v1/chat/completions`, `/v1/models`, `/health`) with **no browser UI and no `/api/*` management endpoints**:
- Add **`--no-webui`** (or `--no-dashboard`) to `rocmfpx-engine --server ...`, **or**
- Pass **`--no-webui`** to any launcher script:
  ```bash
  ./start-qwen38.sh --no-webui
  ./start-glm47.sh --no-webui
  ./start-gemma4.sh --no-webui
  ./start-server.sh --no-webui
  ./start-minicpm5.sh --no-webui
  ```
When `--no-webui` is active, `GET /`, `GET /index.html`, and all `/api/*` dashboard routes return `404 Not Found`, and the startup banner prints `webui=OFF`.

---

## Key Features

- **Native ROCmFPX & ROCmTrellis Kernels**: Load-time or on-disk AMD Tile-16 weight preswizzling (`AMD_TILE16_SWIZ`), pure branchless SWAR register-ALU `Q6_0_ROCMFPX` decoding (zero constant-memory LUT stalls across all AMD architectures), Wave32 `sudot4`/`sdot4` register-direct decode GEMVs, fused Hadamard-256 FWHT input rotation, high-occupancy 4-warp zero-inner-sync RDNA4 INT8-WMMA `T=2..16` GEMMs + fused HC-256/320 Mix (`Q4_0_ROCMI4` / `Q6_0_ROCMFPX` / `Q8_0`, with portable Wave32 fallbacks for RDNA2/3/3.5), hybrid asymmetric MoE + Shared Expert fusion (`Q2_0_ROCME8` + `Q4_0_ROCMI4` with unequal `d_ff_exp != d_ff_sh`), and RDNA4 FP16-WMMA prefill kernels (`src/kernels.hip`).
- **Dual Container Support (`.safetensors` + `.gguf`)**:
  - **Native Pre-Swizzled ROCmFPX `.safetensors` (`rocmfpx_v1`)**: stores `AMD_TILE16_SWIZ` weights, Prism Hadamard-256 signs, scales, `ModelConfig`, and tokenizer in a single self-contained `.safetensors` file for **~1.8×–2.6× faster loading** with **100% bit-exact greedy parity** and **zero throughput loss**.
  - **Standard Hugging Face `.safetensors`** (single file or sharded directory with `config.json` + `tokenizer.json`) AND **full `.gguf` v3 support**.
  - **Standalone `rocmfpx-quantize` CLI**: lossless `.gguf -> pre-swizzled .safetensors` repacking (~1.1–1.5 GB/s) and direct BF16/F16/F32 (including per-expert sharded Hugging Face MoE checkpoints via automatic virtual 3D stacking) -> `Q4_T_ROCMFPX` / `Q6_0_ROCMFPX` / `Q4_0_ROCMI4` / `Q3_T_ROCMFPX` / `Q2_T_ROCMFPX` / `Q8_0` quantization with automatic per-tensor/per-expert `UE4M3` `.scale` dynamic-range normalization and optional **Prism Hadamard-256** (`--hadamard 256`).
- **Single-GPU, Asymmetric Dual-GPU, & Dual-USB4 Multi-Node Tensor Parallelism (`TP=2`)**: Multi-GPU TP over RCCL plus direct PCIe Gen5 P2P fused AllReduce + residual add + RMSNorm/Q8 inside full-model **2-GPU HIP Graphs**, AND **2-node Dual-USB4 distributed TP** across two desktops, Strix Point, Strix Halo, or Gorgon Halo machines over mainline Linux 7.2+ `thunderbolt_stream` (`/dev/tbstream0..3`, 4 parallel channels across 2 cables) OR multi-stream TCP / IP-over-USB4 (`--usb4 tcp:4` or dual `thunderbolt0`/`thunderbolt1` links) with HIP-Graph-capturable coherent-ring collectives, bit-identical BF16-wire compression (or `--usb4-f32`), and host-direct `--usb4-sync` model transfer. Includes automatic **Asymmetric TP MoE Sharding** (`--tp-split auto|<r0,r1,...>`) using 64-aligned per-layer Bresenham splits so mixed-headroom GPUs (e.g., `32 GiB` headless + `21 GiB` desktop GPU) stay 100% VRAM-resident with zero host spill while preserving RDNA4 INT8-WMMA prefill and zero-CPU `AMD_TILE16_SWIZ` loading.
- **Native Long Context (256K–1M Tokens)**:
  - FP16 and per-32-element `Q8_0` KV cache (`--kv-type q8_0`, auto-enabled at `ctx >= 262144`) with FP64-phase RoPE.
  - Native RDNA4 FP16-WMMA FlashAttention-2 prefill (`head_dim=256`, `GQA=1/2/4/6/8/12/16`, both FP16 and `Q8_0` KV) with **Split-KV FlashDecoding on incremental prefill turns**, portable `rocBLAS` BF16 online-softmax FA2, grouped Split-KV decode/verify kernels (`GQA=4/6/8/12/16 D=256` and `GQA=16 D=128`), Wave32-direct Split-KV DFlash2 sliding attention, and sharded GPU-side penalty + Top-K speculative verification.
  - Chunked WY Gated DeltaNet (GDN) recurrent attention for hybrid models.
- **3-Tier Hybrid Memory Residency**: Resident VRAM + async-DMA Pinned Host RAM offload (`--ram-offload-mb`) + 16-worker work-stealing NVMe SSD pinned LRU row cache (`--ssd-cache-mb`) with async background page-cache prefetching for giant Per-Layer Embedding (PLE) tables.
- **7 Speculative Decoding Modes + HIP-Graphed DFlash2 Block-Diffusion Drafter**: `mtp`, `mtp-greedy`, `dflash`, `dflash2` (native 5-layer block-diffusion drafter with full `Q4_0_ROCMI4` compression including `fc.weight`, **zero-sync HIP Graph capture** for both drafting and `dflash2_inject_context` across dynamic `(pos, ctx_len, ring_valid_from)` metadata, overlapped CPU PLE prefetch, grouped dynamic causal convolutions, non-causal sliding-window attention, GPU exact Top-K, and low-rank bilinear `CandidateSelector`), `dspark` (tree), `ngram`, and `hybrid` (cascading **`K=12–15`** bucket-snapped code-edit N-gram bursts into DFlash2/MTP), including lossless Leviathan rejection sampling for `T > 0` and zero-replay GDN/PLE state snapshots.
- **Universal Architecture & Tencent HY4 Support (Portable Across RDNA2/3/3.5/4, CPU-FP64 Parity Verified via `[TEST 15]`)**:
  - **Standard Dense & MoE Transformers (`Llama 2/3`, `Mistral`/`Mixtral`, `Qwen2/2.5/3`)**: GQA/MHA, optional QKV/O projection biases (`F32`/`BF16`/`F16`), and Scaled RoPE (Default, Linear, Meta Llama-3 smoothstep, YaRN NTK-by-parts + `mscale`, Neox & Interleaved pairing).
  - **Gemma 2 / Gemma 3 / Gemma 4 (`gemma4_text`, including VLM `text_config` & `language_model.` unwrapping)**: `embed_scale = sqrt(d_model)`, `RMSNorm(1 + w)` & plain `RMSNorm` + unweighted `v_norm`, GeGLU (`gelu_pytorch_tanh`), 4-norm & 6-norm layers, **Gemma 4 Dual-Path Parallel Dense MLP + 128E/Top-8 GeGLU MoE** with `router.scale / sqrt(d_model)`, `per_expert_scale`, `layer_scalar`, and **100% zero-sync GPU `Q4_0_ROCMI4` & `Q6_0_ROCMFPX` GeGLU MoE kernels** (HIP-Graph decode + RDNA4 INT8-WMMA prefill), ring-buffered per-layer Sliding-Window Attention (`D=256`, `Hkv=8`, `window=1024`) + Global Attention (`D=512`, `Hkv=2`, `K=V`, Proportional RoPE) accelerated by vectorized cooperative-LDS `k_general_splitkv_fast_f16` (541 GB/s KV bandwidth), `query_pre_attn_scalar`, `attn_logit_softcap`, and `final_logit_softcap`.
  - **DeepSeek-V2 / V3 / R1, Kimi K2 & GLM-4.7-Flash (`glm4_moe_lite`)**: Multi-Head Latent Attention (**MLA**) with 57× smaller compressed `[c_kv | k_pe]` FP16 KV cache, zero-dequant HIP-Graph-capturable Matrix-Absorption (`k_mla_absorb_q_t16` / `k_mla_unabsorb_o_t16`), FlashMLA-style 10-head cooperative Split-KV decode (`k_mla_splitkv_part_mqa`), WMMA Tensor-Core Tiled FlashMLA prefill (`rocBLAS` BF16 StridedBatchedGEMM), built-in `blk.{n_layer}` MLA MTP neural speculative decoding, Interleaved YaRN/Standard RoPE, and Group-Limited / `noaux_tc` Sigmoid MoE Routing (`n_group`, `topk_group`, `e_score_correction_bias`, `routed_scaling_factor`, `first_k_dense_replace`).
  - **Tencent HY4 (`hy_v4` / `hy_v4_vl`) & HY4-flash (`hy_v4_flash`) Text Backbones**: Independent Hyper-Connections (**iHC**: `hc_attn_layer`/`hc_mlp_layer`/`hc_head`, `hc_mult=4`, `hc_magnitude=2.0`), **Gated MLA** (`linear_gate.weight` sigmoid gate) + **Learnable Attention Sink** (`learnable_sink_param`) + `post_proj_norm`, **Clamped SwiGLU** (`swiglu_limit=10.0`), automatic load-time splitting of fused 3D `mlp.experts.gate_up_proj` (1-GPU & TP), and `Hy4-flash` per-layer SWA + **Latent-Routed MoE** (`routed_expert_down_proj`/`up_proj`). *(Note: `Hy4-flash` 127 GB Engram N-gram tables, DSA sparse indexers — where dense MLA is an exact superset — and multimodal Vision encoders are not yet implemented.)*
  - **Mistral 5 / `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk`, `2× R9700 TP=2` Hardware-Verified)**: 40-block hybrid **Gated Delta Product (`H=3`)** + **Wide Residual Gates** + **DSA Sparse MQA** (8-warp zero-barrier Split-K Flash-MQA + 4-pass MSB Radix Top-`2048` indexer) + **4L Dense ClampedReLU²** + **28L Latent Shortcut `512E/10A` OCP `MXFP4` MoE** (lossless 0-ULP nibble repack into `AMD_TILE16_SWIZ` decoded via 6-cycle RDNA4 `v_perm_b32` pure-register ALU with zero LUT stalls), native **Tekken v15** (`262,144` vocab) tokenizer & `[MODEL_SETTINGS]`/`[THINK]`/`[TOOL_CALLS]`/`[ARGS]` chat template, built-in **3-step MTP**, and optional external **DFlash2 (`B=8`)** lossless block-diffusion speculative decoding — `0 B` spills across all 32 NemoChonk HIP kernels (`1,071 / 1,071` total `gfx1201` kernels).
- **Universal Continuous Batching, Paged KV & Concurrent Speculative Serving (`--parallel <N>`, Waves 4–9)**: Unified paged KV cache (`KV_PAGE_SIZE=16`, `F16` & `Q8_0`), lazy per-slot **exact FP32 GDN & PLE recurrent states** (`0 MiB` idle, allocated on demand), lock-free background scheduler with **0-ULP bit-exact packed multi-prompt prefill** + parallel multi-segment GDN prefill (`k_ssm_conv1d_silu_packed_d4` + `k_gdn_step_packed_hd128`), full-batch **`B=1..64` Paged HIP Graph capture** (`ROCMFPX_PAGED_GRAPH_MAX=64`), **0-ULP batch-invariant kernels across every architecture family** — including standard GQA/MHA, hybrid GDN+PLE (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`), **Paged MLA** (`GLM-4.7-Flash`, `DeepSeek`, `HY4`), **Paged Gemma-4** (`SWA` + Global `D=512` `K=V` + `v_norm` + softcap + GeGLU CompactMoE), and **`Q2_0_ROCME8` / Hybrid CompactMoE** (zero-LDS direct-K4 exact-FP32 MoE router `k_gemm_f32_tn_k4`, 128-row CompactMoE Down `k_moe_compact_down_128_q8_rocmi4`, and IEEE-strict non-reassociable VGPR reduction barriers) — plus **Concurrent `2× R9700 TP` Speculative Continuous Batching** (dual-GPU split `DFlash2` block-diffusion drafting, lossless Sun et al. **Block Verification** (`[TEST 19]`), overlapped async `commit_stream` + HIP-graphed state commit, fused vectorized P2P MoE reduction + HC combine + Q8 quantization, and unified `T <= 128` Q8 / `T >= 129` FP8 short-prefill dispatch). Verified bit-exact parity (`ROCMFPX_EXACT_PARITY=1`, `C=1..63` solo & `C=1,4,8` `2× TP` DFlash2 hybrid) with **0 B private register spills across all 739 compiled `gfx1201` kernels**.
- **Zero-Spill RDNA4 FP8-E4M3 WMMA FlashAttention-2 Prefill (Wave 6B)**: L3-hot per-64-key-tile FP8-E4M3 WMMA FA2 (`k_fa2_wmma_fp8_d256`, 16 KB unioned LDS, `0 B` spills) delivering **`+18.5%` faster long-context prefill** (`PP32768 = 9,450 tok/s` Q8_0 KV / `9,434 tok/s` F16 KV, `PP8192 = 11,563 tok/s`) with lower perplexity (`5.1330` vs `5.1498` FP16 FA2).
- **Built-In OpenAI-Compatible HTTP/SSE Server, Universal Jinja2 Templates & Clean-Room `ThinkLoopGuard`**: `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming), `/v1/responses`, **`/v1/completions` (`echo=true`, FP64-accumulated sharded GPU `logprobs`, `max_tokens=0` for `lm-evaluation-harness`)**, `/v1/tokenize`, UTF-8-safe JSON escaping for split BPE byte-tokens, standalone zero-dependency MIT **Jinja2 chat-template engine** (`include/rocmfpx/jinja.hpp` + `src/jinja.cpp`) that renders each model's own embedded `tokenizer.chat_template` / `chat_template.jinja` / `tokenizer_config.json` (or `--chat-template <file>` override, with automatic ChatML / Llama 3 / Mistral / Gemma / DeepSeek fallbacks), auto-detected thinking tags (`<think>`, `<thought>`, `<|thought|>`, `<|channel>thought`) with missing-`</think>` tool-call recovery, **clean-room MIT `ThinkLoopGuard`** (`include/rocmfpx/think_guard.hpp` + `src/think_guard.cpp`: span-aware `<think>` DRY suffix-match penalties conceptually inspired by Philipp Emanuel Weidmann's DRY sampling algorithm, speculative Recall loop brake, and answer-tail closing-tag protection — zero overhead when off and automatically bypassed under `ROCMFPX_EXACT_PARITY=1`), universal tool-call parser (Qwen XML, Hermes/OpenAI JSON, MiniCPM XML, GLM `<arg_key>`, Llama `<|python_tag|>`, Mistral `[TOOL_CALLS]`, DeepSeek `<｜tool▁call▁begin｜>`), incremental SSE tool-argument streaming, and **18-slot Host-RAM prefix checkpointing** (KV-backed `sys+tools` slot 0 surviving unrelated side queries + end-of-prompt slot 1 + periodic 4K-token recurrent checkpoint ring for instant compaction and rewind hits at 0 VRAM cost).

---

## Dual-USB4 Multi-Node Distributed TP (`TP=2`)

> [!IMPORTANT]
> **Hardware Testing Status:** Dual-USB4 distributed TP (`TP=2`) is **verified** on dual Radeon AI PRO R9700 via `[TEST 10]` (4-stream nonce pairing, F32/BF16 AllReduce, 10× HIP Graph replay, fused HC+Norm+Q8, 4 MiB host-direct CRC sync) and a live 2-process `TP=2` run on `MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.safetensors` (**100% bit-exact greedy text match**, exact WikiText-2 PPL **`12.0448`**, **`180–181 tok/s`** decode with HIP Graphs, **`5,552 tok/s`** PP512, and multi-turn OpenAI server parity). Physical USB4 cable runs between two separate Strix Point / Strix Halo / Gorgon Halo / desktop machines have **not yet been hardware-benchmarked**.

Run a single model sharded across **two separate Linux machines** (desktops, Strix Point, Strix Halo, or Gorgon Halo APUs) connected by **1 or 2 direct USB4 / Thunderbolt 4 cables** — no InfiniBand, RoCE, or RCCL network plugin required.

### How It Works
- **Mainline Linux 7.2+ (`thunderbolt_stream`, `--usb4 auto`)**: Auto-discovers `/dev/tbstream0..3` (2 stream channels per USB4 cable = 4 striped channels across dual cables) and automatically pairs cable order via a control-plane nonce handshake.
- **Linux 6.x Zero-Driver Fallback (`--usb4 tcp:4` or Dual IP-over-USB4)**: Uses the exact same multi-stream framing engine over 4 parallel TCP sockets on `thunderbolt0`/`thunderbolt1` (or standard LAN), requiring zero custom kernel modules.
- **HIP-Graph-Capturable Coherent-Ring Collectives**: GPU post/wait/reduce kernels (`k_usb4_post_copy`, `k_usb4_wait_and_sum`, `k_usb4_wait_hc_combine_norm_q8`) communicate through a pinned coherent host ring with a dedicated CPU progress thread and GPU-side monotonic sequence counters, allowing full-model **HIP Graph capture & replay** across nodes with fused AllReduce + residual/HC combine + RMSNorm + Q8 quantization.
- **Deterministic Wire Precision**: Default BF16 wire compression cuts USB4 traffic in half while rounding both local and peer terms identically (`bf16(r0) + bf16(r1) == bf16(r1) + bf16(r0)`) so both nodes stay bit-identical on every layer (including MoE routers and GDN recurrent states). Pass `--usb4-f32` for exact FP32 wire AllReduce.
- **Host-Direct Model Sync (`--usb4-sync`)**: If Node 1 does not have the model file yet, Node 0 streams it host-to-host directly across all USB4 channels before loading (using `POSIX_FADV_DONTNEED` so OS page cache is not polluted).
- **Full Engine Feature Support**: Works with `--server` (OpenAI API + Web Dashboard + multi-turn prefix caching), `--tp-split auto` (exchanges peer free VRAM automatically for mixed-RAM/VRAM pairs), `--spec` (MTP/DFlash2/N-gram on coordinator), `--ppl`, and `--bench`.

### Option A — Linux 7.2+ Native `/dev/tbstream*` (Fastest, Recommended for Dual-USB4)

1. Plug 1 or 2 USB4/TB4 cables directly between Node 0 and Node 1, then run on **both machines**:
   ```bash
   sudo ./scripts/usb4-setup.sh --tbstream --streams 2 --group render
   # Optional: persist across reboots with --install-service
   ```
2. Launch **Node 1 (Worker)** and **Node 0 (Coordinator + Server)** — or use `./scripts/usb4-pair.sh` to launch both in one command:
   ```bash
   # On Node 1 (Worker — headless):
   ./build/rocmfpx-engine \
     -m /path/to/model.safetensors \
     --devices 0 --worker \
     --dist-master <NODE0_LAN_IP>:29500 \
     --usb4 auto --usb4-sync

   # On Node 0 (Coordinator + OpenAI Server + Web Dashboard):
   ./build/rocmfpx-engine \
     -m /path/to/model.safetensors \
     --devices 0 --dist-rank 0 --dist-world 2 \
     --dist-master <NODE0_LAN_IP>:29500 \
     --usb4 auto --usb4-sync \
     --ctx 32768 --server --host 0.0.0.0 --port 8095
   ```
   Or launch both nodes from Node 0 over SSH with one command:
   ```bash
   ./scripts/usb4-pair.sh \
     --peer user@node1 --master <NODE0_LAN_IP>:29500 \
     -m /path/to/model.safetensors --usb4 auto --sync \
     -- --ctx 32768 --server --host 0.0.0.0 --port 8095
   ```

### Option B — Linux 6.x Dual IP-over-USB4 (`thunderbolt0`/`thunderbolt1`) or LAN TCP Fallback

1. On **Node 0** and **Node 1**, configure the `thunderbolt0`/`thunderbolt1` point-to-point links:
   ```bash
   # Node 0:
   sudo ./scripts/usb4-setup.sh --net node0
   # Node 1:
   sudo ./scripts/usb4-setup.sh --net node1
   ```
2. Launch across **2 USB4 cables** (`10.250.0.1` + `10.250.1.1`) or **1 cable / LAN** (`--usb4 tcp:4`):
   ```bash
   # Node 1 (Worker):
   ./build/rocmfpx-engine -m /path/to/model.safetensors --devices 0 --worker \
     --dist-master 10.250.0.1:29500 --usb4 10.250.0.1:29600,10.250.1.1:29600

   # Node 0 (Coordinator + Server):
   ./build/rocmfpx-engine -m /path/to/model.safetensors --devices 0 --dist-rank 0 \
     --dist-master 10.250.0.1:29500 --usb4 10.250.0.1:29600,10.250.1.1:29600 \
     --ctx 32768 --server --host 0.0.0.0 --port 8095
   ```

### Dual-USB4 CLI Flags Summary

| Flag | Description |
|---|---|
| `--usb4 <spec>` | `auto` (`/dev/tbstream*`), explicit `/dev/tbstream0,...`, `tcp[:N]`, or dual IP endpoints `ip0:p0,ip1:p1` |
| `--dist-master <host:port>` | Control-plane address of Rank 0 (e.g. `192.168.1.10:29500` or `10.250.0.1:29500`) |
| `--dist-rank <0\|1>` / `--dist-world <N>` | Global distributed rank (`0` = coordinator, `1` = worker) and world size (`2`) |
| `--worker` | Shorthand for `--dist-rank 1 --dist-world 2` (runs headless worker RPC loop) |
| `--usb4-sync` | Streams missing model file from Node 0 -> Node 1 host-direct across USB4 before loading |
| `--usb4-f32` | Sends full FP32 activations over USB4 instead of default BF16-wire compression |
| `--usb4-ring-mb <N>` | Per-slot coherent host ring buffer size in MiB (default `32`) |

---

## AMD Architecture Status (Only R9700 Tested So Far)

| Architecture Family | Target GFX IDs | Hardware Status | Decode GEMV ISA | Prefill / Attention | Memory Mode |
|---|---|---|---|---|---|
| **RDNA4 — Radeon AI PRO R9700** | `gfx1201` *(+ `gfx1200`)* | **Tested on hardware (R9700 only)** | Wave32 `sudot4` + INT8 WMMA | Native `gfx12` WMMA + `rocBLAS` | Discrete VRAM (+ PCIe P2P / RCCL) |
| **RDNA3.5** (Strix Point / Strix Halo / Gorgon) | `gfx1150`–`gfx1153` | *Experimental — untested on hardware* | Wave32 `sudot4` | `rocBLAS` WMMA/FP16 + Wave32 Split-KV | Auto **UMA** APU (`90%` unified pool) |
| **RDNA3** (RX 7000 / W7900) | `gfx1100`–`gfx1102` | *Experimental — untested on hardware* | Wave32 `sudot4` | `rocBLAS` WMMA/FP16 + Wave32 Split-KV | Discrete VRAM (+ RCCL) |
| **RDNA2** (RX 6000 / W6800) | `gfx1030`–`gfx1032` | *Experimental — untested on hardware* | Wave32 `sdot4` | `rocBLAS` FP16/BF16 + Wave32 Split-KV | Discrete VRAM |

---

## Detailed Usage Examples

### 1. Direct CLI Generation

```bash
# Single GPU (MiniCPM5-15B-A2.5B Q4_T_ROCMFPX)
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf \
  --devices 0 --ctx 8192 --spec none -n 256 \
  -p "Explain how radix sort works in three concise sentences."

# Dual GPU TP with built-in MTP speculative decoding (Qwen4-35B-A3B Q4_0_ROCMI4)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 32768 --spec mtp-greedy --draft-len 5 -n 256 \
  -p "Write a C++20 lock-free ring buffer."

# External draft / MTP GGUF (for Q4_T / Q3_T quants without embedded blk.40)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.gguf \
  -md /path/to/mtp-Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 32768 --spec mtp-greedy --draft-len 5 -n 256 \
  -p "Write a C++20 lock-free ring buffer."
```

### 2. Prefill & Decode Throughput Benchmark (`--bench`)

```bash
# 5 timed repetitions of PP2048 + TG128 on dual R9700 TP
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 8192 --batch 4096 --spec none \
  --bench 2048 128 --reps 5

# Full native 1M context benchmark with Q8_0 KV cache
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx native --kv-type q8_0 --batch 4096 --spec none \
  --bench 32768 128 --reps 3

# Built-in concurrency & bit-exact parity benchmark (C=1..63 on 1x R9700)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.safetensors \
  --devices 0 --parallel 64 --kv-type q8_0 --ctx 4096 \
  --bench-concurrency 1,8,16,32,48,63 128 256
```

### 3. WikiText-2 Perplexity Evaluation (`--ppl`)

```bash
# Evaluates exact FP32 cross-entropy over 32 chunks of 512 tokens (single GPU)
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf \
  --devices 0 --ctx 4096 --ppl /path/to/wiki.test.raw --chunks 32
```

For large BF16 checkpoints that exceed one GPU's VRAM, enable Tier-1 pinned Host RAM offload:

```bash
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-bf16.gguf \
  --devices 0 --ram-offload-mb 8192 --ctx 1024 --batch 512 \
  --ppl /path/to/wiki.test.raw --chunks 32
```

### 4. How to Quantize Properly for ROCmFPX-Engine (`rocmfpx-quantize`)

`build/rocmfpx-quantize` is a standalone, multithreaded quantizer and pre-swizzler that produces **single-file, self-contained `rocmfpx_v1` `.safetensors`** models (pre-swizzled `AMD_TILE16_SWIZ` weights, Hadamard-256 signs, scales, model config, and embedded tokenizer).

#### Standard ROCmFPX Quant Tiers (`-t`)

Instead of memorizing raw codec names, pick a single standard **`FPX-*`** tier based on your VRAM/RAM budget and quality goal. Every tier automatically protects norms, routers, biases, and embeddings (`Q8_0`), and all legacy/raw codec names remain supported as backward-compatible aliases:

| Standard Tier (`-t`) | Effective BPW | Underlying Native Codec Recipe | Best For | Recommended Flags |
|---|---:|---|---|---|
| **`FPX-1.8`** | `~1.85 bpw` | **ROCmTrellis** `Q1_5` gate/up + `Q2_T` down MoE + `Q6_0` trunk (`ROCmFPX-T172`) | **Frontier 400B–600B+ MoEs** (`DeepSeek-V4.1-Flash` on 2× R9700 + 128 GB RAM) | `-t FPX-1.8 --imatrix <fpxi>` *(GPU Viterbi auto-enabled)* |
| **`FPX-2`** | `~2.50 bpw` | **E8 Lattice** `Q2_0_ROCME8` MoE + `Q4_0_ROCMI4` trunk + `Q8_0` core | **Large 100B–300B MoEs** needing tight VRAM footprint | `-t FPX-2` |
| **`FPX-3`** | `~3.05 bpw` | **Hybrid** `Q2_0_ROCME8` gate/up + `Q4_0_ROCMI4` down/shared/attn (`HYBRID-I4-E8`) | **Balanced high-throughput MoE** (e.g. `Qwen3.8-Flash-Next`, `Qwen4` 2× TP speed runs) | `-t FPX-3` |
| **`FPX-4`** *(Default)* | `~4.25 bpw` | Native AMD INT4 **`Q4_0_ROCMI4`** + auto `.scale` + `Q8_0` core | **Everyday sweet spot:** maximum decode, prefill & concurrency speed | `-t FPX-4` *(optional `--hadamard 256`)* |
| **`FPX-4-HQ`** | `~4.30 bpw` | **ROCmTrellis 4-bit** (`Q4_T_ROCMFPX`) + `Q8_0` core | **Best 4-bit quality** / lowest PPL & KLD (near-lossless vs BF16) | `-t FPX-4-HQ --hadamard 256 --trellis-beam 8` |
| **`FPX-6`** | `~6.25 bpw` | Branchless SWAR 6-bit (**`Q6_0_ROCMFPX`**) + auto `.scale` + `Q8_0` core | **Near-lossless quality** at 22% smaller size than Q8_0 | `-t FPX-6` *(no Hadamard needed)* |
| **`FPX-8`** | `~8.50 bpw` | Pre-swizzled **`Q8_0`** | Reference baseline / speculative drafters (`DSpark`, `MTP`) | `-t FPX-8` |
| **`copy`** | *unchanged* | Lossless zero-dequant repack -> `AMD_TILE16_SWIZ` `.safetensors` | Repacking existing `.gguf` / imatrix builds (`1.8×–2.6×` faster startup) | `-t copy` |

*Legacy & raw codec aliases accepted by `-t`: `DS41_TRELLIS` / `T172` (`FPX-1.8`), `ROCME8_MOE` (`FPX-2`), `HYBRID-I4-E8` (`FPX-3`), `Q4_0_ROCMI4` (`FPX-4`), `Q4_T_ROCMFPX` (`FPX-4-HQ`), `Q6_0_ROCMFPX` (`FPX-6`), `Q8_0` (`FPX-8`), plus raw `Q3_T_ROCMFPX`, `Q2_T_ROCMFPX`, `Q1_5_ROCMFPX`, `Q2_0_ROCME8` for research.*

#### Automatic Sensitive-Tensor Protection & Best Practices
- **Sensitive tensors are protected automatically:** When quantizing from BF16/F16/F32, `rocmfpx-quantize` automatically keeps norms, biases, MoE routers, SSM/conv states, and 1D tensors at full precision, and keeps `token_embd.weight` & `output.weight` at high-precision `Q8_0` (pass optional `--lm-head-q4` to quantize `output.weight` to `Q4_0_ROCMI4` for ~250–380 MiB VRAM savings and faster `C=1` decode).
- **Always leave Tile-16 preswizzling ON** (default; do not pass `--no-preswizzle` unless debugging): on-disk `AMD_TILE16_SWIZ` cuts startup load time by `1.8×–2.6×` with 100% bit-exact greedy parity.
- **Avoid pure 2-bit on reasoning models:** On large MoE reasoning models (like `Qwen3.8-Flash-Next`), crushing attention, SSM, Hyper-Connections, and `ffn_down_exps` to 2-bit causes mid-`<think>` loops (`PPL = 11.15`). Use **`FPX-3`** (`HYBRID-I4-E8`, `PPL = 2.60`), **`FPX-4`**, or **`FPX-4-HQ`** instead.
- **Imatrix / Mixed-Precision Hybrid Quants:** Standalone `rocmfpx-quantize` supports direct GPU-accelerated Hessian-weighted Viterbi (`--imatrix <FPXI0001>`) for `FPX-1.8` / `FPX-4-HQ` as well as fast zero-imatrix quantization directly from Hugging Face BF16 `.safetensors` directories or `.gguf` files, plus lossless `-t copy` repacking of existing `.gguf` builds.

#### Copy-Paste Quantization Recipes

```bash
# Recipe A — Everyday Maximum Speed (FPX-4 = Q4_0_ROCMI4):
./build/rocmfpx-quantize \
  -i /path/to/hf_bf16_model_dir \
  -o /path/to/model-FPX-4.safetensors \
  -t FPX-4

# Recipe B — Best 4-Bit Quality (FPX-4-HQ = Q4_T_ROCMFPX + Hadamard-256):
./build/rocmfpx-quantize \
  -i /path/to/hf_bf16_model_dir \
  -o /path/to/model-FPX-4-HQ.safetensors \
  -t FPX-4-HQ --hadamard 256 --trellis-beam 8

# Recipe C — Frontier 500B+ MoE Compression (FPX-1.8 = ROCmFPX-T172 GPU Viterbi):
./build/rocmfpx-quantize \
  -i /path/to/hf_or_gguf_model \
  -o /path/to/model-FPX-1.8.safetensors \
  -t FPX-1.8 --imatrix /path/to/model.fpxi

# Recipe D — Lossless Zero-Dequant Repack of an existing ROCmFPX / Hybrid .gguf (~1.1–1.5 GB/s):
./build/rocmfpx-quantize \
  -i /path/to/Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.gguf \
  -o /path/to/Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.safetensors \
  -t copy
```

*You can also drop a `.safetensors` or `.gguf` file directly into the **Quantizer Studio** tab of the alpha Web Dashboard (`http://127.0.0.1:8095/`) to quantize with a live progress bar.*

### 5. OpenAI-Compatible HTTP/SSE Server (`--server`)

Start the server (serves the OpenAI `/v1` API plus the alpha Web Dashboard at `http://127.0.0.1:8095/`; add `--no-webui` to turn the dashboard off):

```bash
# MiniCPM5-15B-A2.5B pre-swizzled .safetensors on 2x R9700 TP, 512K native context
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.safetensors \
  --devices 0,1 --ctx 524288 --batch 2048 --spec none \
  --server --host 127.0.0.1 --port 8095 \
  --alias minicpm5-15b-a2.5b-rocmfpx \
  --model-dir /path/to/models

# Qwen4-35B-A3B on 2x R9700 TP, 1M native context, Q8_0 KV, MTP K=5 (headless API only, dashboard OFF)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx native --kv-type q8_0 --batch 4096 \
  --spec mtp-greedy --draft-len 5 \
  --server --no-webui --host 127.0.0.1 --port 8095 --alias qwen4-35b-a3b-rocmfpx
```

Or use the included launcher scripts (all accept `--no-webui` to disable the dashboard):

```bash
# Qwen3.8-Flash-Next launcher (defaults to HYBRID-I4-E8 + Hybrid DFlash2 B=8 + asymmetric TP auto; supports --q2, --dflash2, --mtp, --none, --tp-split, --lan, --no-webui)
ROCMFPX_QWEN38_DIR=/path/to/qwen3.8-flash-next ./start-qwen38.sh --lan

# Qwen4 launcher (supports --q4t, --q3t, --single, --dual, --dflash2, --f16-kv, --lan, --no-webui, --port)
ROCMFPX_MODEL_DIR=/path/to/qwen4/quants ./start-server.sh

# MiniCPM5 launcher (defaults to Q4_T_ROCMFPX; pass --fast for Q4_0_ROCMI4, --no-webui to disable dashboard)
ROCMFPX_MODEL_DIR=/path/to/minicpm5/quants ./start-minicpm5.sh
```

Test the live endpoint:

```bash
curl -s http://127.0.0.1:8095/health

curl -s http://127.0.0.1:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minicpm5-15b-a2.5b-rocmfpx",
    "temperature": 0.6,
    "max_tokens": 256,
    "messages": [
      {"role": "user", "content": "Summarize how speculative decoding preserves exact output distributions."}
    ]
  }'
```

### CLI Options Reference

| Flag | Description |
|---|---|
| `-m <path>` | Path to target `.safetensors` (pre-swizzled or HF) or `.gguf` model |
| `-md <path>` | Optional external draft / MTP / DFlash2 model path |
| `--devices <0\|1\|0,1>` | AMD GPU index or comma-separated list for Tensor Parallelism |
| `--parallel <tp\|pp\|N>` | Multi-GPU strategy (`tp`/`pp`) **or** integer `N` (`2..64`) for concurrent continuous-batching slots (alias: `--parallel-slots <N>`) |
| `--tp-split <r0,r1\|auto>` | Asymmetric TP MoE split ratio across GPUs (`auto` balances uneven free VRAM automatically) |
| `--ctx <N\|native>` | Max sequence length (`native` or `0` uses GGUF `context_length`) |
| `--kv-type <f16\|q8_0>` | KV cache precision (`q8_0` auto-enabled at `ctx >= 262144` when supported) |
| `--batch <N>` | Max prefill chunk size (default `2048`; use `4096` for 8K+ prompts) |
| `--spec <mode>` | `none`, `mtp`, `mtp-greedy`, `dflash`, `dflash2`, `dspark`, `ngram`, `hybrid` |
| `--draft-len <N>` | Draft tokens per round for `mtp`/`mtp-greedy` (default `4`; `5` optimal for Qwen4) |
| `--block-size <N>` | Parallel block width for `dflash`/`dflash2` (default `12`) |
| `--ram-offload-mb <N>` | Tier-1 pinned Host RAM offload budget (MiB) |
| `--ssd-cache-mb <N>` | Tier-2 NVMe SSD LRU cache size for PLE tables (MiB, default `2048`) |
| `--cold-ssd` | Drop SSD LRU cache & OS page cache before each rep |
| `--no-preswizzle` | Disable load-time AMD Tile-16 preswizzling |
| `--uma` | Force Unified-Memory APU mode (auto-detected on Strix/Halo/Gorgon) |
| `--bench <pp> <tg>` | Pure prefill (`pp`) + decode (`tg`) benchmark |
| `--reps <N>` | Repeat benchmark/generation `N` times and report median/mean/stdev |
| `--ppl <file>` | Evaluate FP32 WikiText-2 / text perplexity (`--chunks N`, default `32`) |
| `--server` | Start OpenAI HTTP/SSE server + alpha Web Dashboard (`--host`, `--port`, `--alias`, `--api-key`, `--model-dir`, `--quantizer`, `--no-webui`, `--allow-public`) |
| `--no-webui` | Disable the embedded alpha Web Dashboard (`/` and `/api/*` return `404`), leaving only the headless OpenAI `/v1` + `/health` API (alias: `--no-dashboard`) |
| `--think-loop-guard` | Enable clean-room **ThinkLoopGuard**: span-aware `<think>` DRY suffix-match penalty + Recall loop brake + answer-tail `</think>` protection (`--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--think-budget`, `--answer-tail`, or `ROCMFPX_THINK_LOOP_GUARD=1`; also per-request JSON fields) |

---

## Tested Models, Quants & Verified Results

> [!TIP]
> **Prefer an interactive view?** Open the **[ROCmFPX Benchmark Hub](https://charlie12345.github.io/ROCmFPX-Engine/)** to filter by GPU count (`1× R9700`, `2× R9700 TP`, `2× R9700 + RAM`), sort throughput charts, and copy launch commands across all 7 tested models.

> [!IMPORTANT]
> **Only the seven models below have been tested**, and **only on AMD Radeon AI PRO R9700 (`gfx1201`)** (1× and 2× R9700, 32 GiB GDDR6 / 640 GB/s each, PCIe Gen5 x16 P2P=ON, AMD Ryzen Threadripper 9980X, NVMe SSD). Other models and non-R9700 GPUs are currently untested. Full reproduction logs are in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

### A. `Qwen4-35B-A3B` (40L Hybrid GDN + Full-Attn + 256E/8A MoE + PLE + Built-In `blk.40` MTP, 1M Native Context)

- **Pre-Swizzled ROCmFPX `.safetensors` Downloads (Hugging Face):** [`clownz/Qwen4-35B-A3B-ROCmFPX`](https://huggingface.co/clownz/Qwen4-35B-A3B-ROCmFPX) (`Q4_T_ROCMFPX-ldlq-had256`, `Q4_0_ROCMI4`, `Q3_T_ROCMFPX-ldlq-had256`, and `mtp-Qwen4-35B-A3B-Q4_0_ROCMI4`)

#### 1. Tested Quants & Model Quality (Official EvalPlus `evalplus==0.3.1` + WikiText-2 PPL + BF16 KLD)

| Quant | Disk Size *(incl. 19.7 GiB SSD PLE)* | Engine VRAM (`1×` / `2× TP`) | HumanEval Pass@1 | HumanEval+ (80×) Pass@1 | WikiText-2 PPL *(32 chunks)* | Mean KLD vs BF16 | Top-1 BF16 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| *BF16 Reference* | 106 GiB | ~68 GiB | — | — | `6.0325 ± 0.1724` | `0.0000` | `100.00%` |
| **`Q4_T_ROCMFPX-ldlq-had256`** | 37.91 GiB | `19.20 GiB` / `10.43 + 10.41 GiB` | **`93.29%` (153/164)** | **`89.63%` (147/164)** | **`6.0040 ± 0.1741`** | **`0.0557`** | **`90.78%`** |
| **`Q4_0_ROCMI4`** *(built-in MTP)* | 37.67 GiB | `18.96 GiB` / `10.14 + 10.12 GiB` | **`93.90%` (154/164)** | **`88.41%` (145/164)** | `6.3951 ± 0.1873` | `0.1742` | `83.97%` |
| **`Q3_T_ROCMFPX-ldlq-had256`** | 33.84 GiB | `15.10 GiB` / `8.30 + 8.28 GiB` | `90.24%` (148/164)* | *not run* | **`6.0844 ± 0.1775`** | **`0.1133`** | **`87.27%`** |

*\*`Q3_T` HumanEval score is from the raw CLI evaluation pass (`max_tokens=512`); `Q4_T` and `Q4_0_ROCMI4` were evaluated through the full `--server` EvalPlus harness.*

#### 2. Throughput Summary (5-Rep Medians, `--batch 4096`)

| Quant | `1× R9700` PP2048 / PP8192 / PP20480 | `2× TP` PP2048 / PP4096 / PP8192 / PP20480 / PP65536 | `1×` Plain TG128 | `2× TP` Plain TG128 | Spec Decode (`MTP K=5`, C++ Code) |
|---|---:|---:|---:|---:|---:|
| **`Q4_0_ROCMI4`** | **7,897 / 7,310 / 6,266 tok/s** | **11,267 / 11,531 / 10,966 / 9,491 / 6,378 tok/s** | **140.88 tok/s** *(142.28 TG256)* | **139.87 tok/s** | **251.39** (`1×`) / **270.06 tok/s** (`2× TP`) |
| **`Q4_T_ROCMFPX-ldlq-had256`** | **7,019 / 6,624 / 5,743 tok/s** | **10,278 / 10,647 / 10,149 / 8,817 / — tok/s** | **109.80 tok/s** | **105.97 tok/s** | **210.20 tok/s** (`1×` w/ ext. `-md` MTP) |
| **`Q3_T_ROCMFPX-ldlq-had256`** | **7,089 / 6,650 / 5,764 tok/s** | **10,393 / 10,641 / 10,168 / 8,886 / — tok/s** | **112.66 tok/s** | **104.66 tok/s** | **204.82 tok/s** (`1×` w/ ext. `-md` MTP) |

- **Code Refactor Spec Decode (`Q4_0_ROCMI4`, `-n 256`, 5-rep median)**: **`336.75 tok/s`** (`dflash2`, `block=15`, `2.40×`) and **`327.16 tok/s`** (`mtp-greedy`, `K=5`, `95.5%` acceptance, `2.33×`).
- **Full Native 1,048,576 (1M) Context (`2× R9700 TP`, `Q8_0` KV)**: fits in `19.01 / 16.77 GiB` (`Q4_0_ROCMI4`) and `19.30 / 17.06 GiB` (`Q4_T_ROCMFPX-ldlq-had256`); **100% Needle-in-a-Haystack retrieval pass** verified at 41K, 82K, 165K, and **330,527 tokens**.

#### 3. Single-R9700 Waves 1–6 Optimization & Universal Continuous Batching (`1×` & `2× R9700`, Stock 300 W TDP)

All runs below are 100% original MIT ROCmFPX formats & HIP kernels on AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, 632 GB/s DRAM), audited at **`0 B` private register spills across 659 / 659 compiled `gfx1201` kernels**, **exact FP32 GDN state** (zero state quantization), **`18 / 18` self-tests passing** (including `[TEST 18]` 0-ULP batch-invariance across `PagedFA`, `PagedMLA`, `PagedGemma4`, `Q2_0_ROCME8`/`GeGLU` CompactMoE, and `BF16` routers), cross-arch verified on `gfx1030`/`gfx1100`/`gfx1151`, and **`0` amdgpu GPU faults**:

- **Waves 1 + 5C + 6C Plain Decode (`C=1`, `Q4_0_ROCMI4`)**: **`175.31 tok/s`** (`pp128/tg128`, peak `175.56 tok/s`, `+24.4%` over Sprint 6 `140.9 tok/s`), plus optional `--lm-head-q4` in `rocmfpx-quantize`.
- **Waves 2 + 6B Cold Prefill (`Q4_0_ROCMI4`, `--batch 4096`, native RDNA4 FP8-E4M3 WMMA GEMM + Zero-Spill L3-Hot FP8-E4M3 WMMA FA2)**: **`11,563–11,741 tok/s`** (`PP8192`) · **`10,809 tok/s`** (`PP16384`) · **`9,434 tok/s`** (`PP32768`, F16 KV, `+419 tok/s`) · **`9,450 tok/s`** (`PP32768`, Q8_0 KV, `+1,161 tok/s`), with 8K perplexity **`5.1330`** vs `5.1498` FP16 FA2 (`1.185×` faster).
- **Wave 3 Speculative Decode & Exact Parity (`C=1`, `Q4_0_ROCMI4`)**: **`593.7 tok/s`** (`EDIT | hybrid --ngram-m 31`) · **`246.9 tok/s`** (`CODE | mtp-greedy`) · **`213.6 tok/s`** (`LONG | mtp-greedy`), **12/12 bit-exact 64-hex SHA-256 parity** across `none == mtp-greedy == ngram == hybrid`.
- **Waves 4–6A Live HTTP/SSE Continuous Batching (`--parallel 64` / `48`, Full-Batch `B=1..64` Paged HIP Graphs + Paged `Q8_0` KV + Lazy Exact-FP32 GDN+PLE + Packed Multi-Prompt Prefill + Compact Trellis MoE + Zero-Shuffle `Q6_K` WMMA, audited via `concurrency_audit.py`)**:

| Quant & Config (`1× R9700`, `Q8_0` KV) | Concurrency | Steady Decode Rate *(latest-first)* | Earliest-First Agg *(incl. burst prefill)* | TTFT p50 / p99 | Peak VRAM | Bit-Exact 64-Hex SHA-256 Parity vs Solo `C=1` |
|---|---:|---:|---:|---:|---:|---|
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 6A Graphs, `tg=64`) | `C=1` | `120.32 tok/s` | `120.32 tok/s` | **`22 / 22 ms`** | `22.4 GiB` | **1 / 1 (100% EXACT)** |
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 6A Graphs, `tg=64`) | `C=16` | — | **`734.92 tok/s`** (`51.4`/stream) | **`169 / 174 ms`** | `23.3 GiB` | **16 / 16 (100% EXACT)** |
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 6A Graphs, `tg=64`) | `C=32` | — | **`925.89 tok/s`** (`32.3`/stream) | **`211 / 317 ms`** | `24.2 GiB` | **32 / 32 (100% EXACT)** |
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 6A Graphs, `tg=64`) | `C=48` | — | **`1,058.26 tok/s`** (`24.7`/stream) | **`383 / 463 ms`** | `25.2 GiB` | **48 / 48 (100% EXACT)** |
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 6A Graphs, `tg=64`) | **`C=63`** | — | **`1,142.84 tok/s`** (`20.5`/stream) | **`384 / 603 ms`** | `26.2 GiB` | **63 / 63 (100% EXACT)** |
| **`Q4_0_ROCMI4`** (`--parallel 64`, Wave 5, `tg=256`) | **`C=63`** | **`1,327.90 tok/s`** | **`1,196.95 tok/s`** | `843 / 1,471 ms` | **`26.15 GiB`** | **63 / 63 (100% EXACT)** |
| **`Q4_T_ROCMFPX-ldlq-had256`** (`--parallel 48`, `tg=256`) | **`C=48`** | **`1,034.78 tok/s`** | **`943.23 tok/s`** | `748 / 1,324 ms` | **`25.08 GiB`** | **48 / 48 (100% EXACT)** |
| **`Q3_T_ROCMFPX-ldlq-had256`** (`--parallel 48`, `--bench-concurrency`) | **`C=48`** | **`844.97 tok/s`** | `661.23 tok/s` *(pp64/tg128)* | `1,380 / 2,057 ms` | **`21.10 GiB`** | **48 / 48 (100% EXACT)** |

- **Wave 6D + 6E Universal Paged Batching, Hybrid Solo-Spec (`--parallel > 1 --spec ngram`) & `2× R9700 TP` Continuous Batching (`--bench-concurrency`, 100% `Parity(0=EXACT, last=EXACT)`)**:

| Model & Architecture | Hardware & Flags | `C=1` Solo-Spec *(vs Plain)* | Concurrent DecodeAgg *(WallAgg)* | Bit-Exact Parity |
|---|---|---:|---:|---|
| **`GLM-4.7-Flash-Q4_0_ROCMI4`** *(47L Paged MLA + MoE)* | `1× R9700`, `--parallel 16/32 --spec ngram` | **`207.35 tok/s`** *(**2.83×** vs 73.25)* | `C=16`: **`418.21`** (`389.22`) · `C=32`: **`531.42 tok/s`** | **EXACT (0 & last)** |
| **`Gemma-4-26B-A4B-it-Q4_0_ROCMI4`** *(SWA + Global `D=512` `K=V` + GeGLU)* | `1× R9700`, `--parallel 16 --spec ngram` | **`192.47 tok/s`** *(**2.78×** vs 69.23)* | `C=16`: **`564.43 tok/s`** (`509.33`) | **EXACT (0 & last)** |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4`** *(28L GQA + 160E/16A MoE)* | `1× R9700`, `--parallel 16 --spec ngram` | **`276.67 tok/s`** *(**2.61×** vs 106.09)* | `C=16`: **`831.24 tok/s`** | **EXACT (0 & last)** |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4`** *(Dual-GPU P2P + Paged Graphs)* | **`2× R9700 TP`**, `--devices 0,1 --parallel 16 --spec ngram` | — | `C=16`: **`946.12 tok/s`** (`864.06`) | **EXACT (0 & last)** |

*(Wave 6 Continuous Batching works across **all quants** — `Q4_0_ROCMI4`, `Q4_T`/`Q3_T`/`Q2_T_ROCMFPX`, `Q6_0_ROCMFPX`, `Q2_0_ROCME8`, `Q2_0_ROCMFPX`, `Q8_0`, `Q6_K`, `BF16`/`F16`/`F32` — and **all model families** including GQA/MHA, hybrid GDN+PLE, MLA, and Gemma-4 SWA/Global, on both `1×` and `2× TP`!)*

#### 4. Dual-R9700 TP Waves 7–10 Unified Serving (`2× R9700 TP` + `DFlash2` Hybrid Speculative Continuous Batching, BetterBench v1.0)

One unified OpenAI server configuration (`--devices 0,1 --parallel tp --spec hybrid --parallel-slots 16 --ctx 32768 --batch 4096`, zero environment overrides) running **`Qwen4-35B-A3B-HYBRID-I4-E8.safetensors`** (`33.41 GiB` total = `5.09 bpw` across `56.38B` total params: `13.11 GiB` / `3.14 bpw` on the `35.88B` core [`Q2_0_ROCME8` routed gate/up, `Q4_0_ROCMI4` routed down/shared/attn/GDN, `Q6_K` output] + `20.27 GiB` / `8.50 bpw` `Q8_0` NVMe PLE table) paired with the 5-layer `DFlash2` block-diffusion drafter (default hybrid `Q4_0_ROCMI4` MLP + `Q8_0` attention/conv/selector; opt-out via `ROCMFPX_DFLASH2_Q8=1`) on stock 300 W `2× AMD Radeon AI PRO R9700` (`temp = 0.7`, `top_p = 0.95`, `top_k = 20`, cold nonce prefix cache, 3 warmup + **15 measured passes/category** = 120 single-stream runs, 32 prefill runs, and 192 concurrency requests = **344 measured requests** in one continuous run):

| Benchmark Phase (`BetterBench v1.0`, Unified Server, Wave 10) | Measured Result | Key Breakdown / Latency *(vs Wave 9)* |
|---|---|---|
| **Single-Stream Combined Decode (`C = 1`, 15 passes/cat)** | **`387.3 tok/s`** *(15-pass med; 5-pass: `395.6`)* | `json 526.1` · `math 510.4` · `code 419.8` · `summarization 392.9` · `file_edit 385.9` · `chat 328.9` · `prose 309.5` · `reasoning 290.4` *(**+10.2% to +12.6%** vs Wave 9 `351.4`)* |
| **Single-Stream Cadence & TTFT (`C = 1`)** | **Update p99 `10.3 ms`** · **TTFT p50 `29 ms`** | **`update p50 = 8.4–8.5 ms`** across all 8 categories (**`-1.64 ms/round`**, `+19.4%` hardware round speedup vs Wave 9 `10.1 ms`; `2.53–4.37 tok/update`) |
| **Cold Prompt Prefill Sweep (`2K` / `8K` / `16K` / `32K`)** | **`18,027.5 tok/s` (`8K`)** · **`18,128.5 tok/s` (`16K`)** | `2K: 16,180.4` (`95.6 ms`) · `8K: 18,027.5` (`329.2 ms`) · `16K: 18,128.5` (`651.6 ms`; 5-pass run: `18,230.6`) · `32K: 16,845.9 tok/s` (`1,402.4 ms`) |
| **Concurrency Sweep (`C = 1, 2, 4, 8`, 48 reqs/level)** | **`C = 8: 999.0 tok/s`** *(48/48 ok)* | `C=1: 392.1` agg / **`432.7` per-req med** (`TTFT p50 28.5 ms`) · `C=2: 556.2` (`36.8 ms`) · `C=4: 792.7` (`39.9 ms`) · **`C=8: 999.0 tok/s`** (`45.1 ms`, p99 `84.4 ms`, **`152.9 tok/s`/stream**; 5-pass run: `983.0 tok/s`) |
| **Engineering Gates (Exact Binary Audited)** | **ALL PASS (`0` faults)** | `0` compiler warnings · **`19 / 19`** self-tests (`[TEST 18]` Qwen4-scale CompactMoE & Wave 7C/10I Spec GDN 0-ULP + `[TEST 19]` lossless Block Verification) · **`759 / 759`** `gfx1201` kernels at **`0 B` spills** · `gfx1030`/`gfx1100`/`gfx1151` clean build · `webui.hpp` JS clean · `ROCMFPX_EXACT_PARITY=1` `C=1,4,8` **`Parity(0=EXACT, last=EXACT)`** on `2× TP` DFlash2 hybrid |

---

### B. `MiniCPM5-15B-A2.5B` (28L Full-Attn w/ `attn_gate` + 1L Dense / 27L 160E/16A Sigmoid MoE + Shared Expert, 512K Native Context)

#### 1. Tested Quants, Exact Parity & Quality (WikiText-2 PPL, 32 chunks / 8,192 scored tokens)

| Quant | Disk Size | BPW | WikiText-2 PPL | ΔPPL vs BF16 | Greedy Parity vs Reference |
|---|---:|---:|---:|---:|---|
| **`MiniCPM5-15B-A2.5B-bf16.gguf`** *(GPU[1] + Tier-1 RAM)* | 28.0 GiB | 16.01 | **`10.9371 ± 0.3582`** | baseline | Reference |
| **`MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf`** *(Recommended)* | **7.62 GiB** | **4.37** | **`11.2248 ± 0.3711`** | **`+0.2877` (+2.6%)** | **100% token-exact** (1× & 2× TP) |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4.gguf`** *(Max-Speed)* | **7.52 GiB** | **4.31** | `13.1827 ± 0.4548` | `+2.2456` (+20.5%) | **100% token-exact** (1× & 2× TP) |

#### 2. Throughput Summary (3-Rep Medians, Warm Cache)

| Quant & Hardware | `PP512` Prefill / Decode | `PP2048` Prefill / Decode | `PP8192` Prefill / Decode | `PP32768` Prefill / Decode | VRAM / GPU |
|---|---:|---:|---:|---:|---:|
| **`Q4_T_ROCMFPX` — 2× R9700 TP** | **6,402 / 167.8 tok/s** | **7,555 / 162.6 tok/s** | **6,271 / 139.0 tok/s** | **3,554 / 88.3 tok/s** | 4.4–5.2 GiB |
| **`Q4_T_ROCMFPX` — 1× R9700** | 3,897 / 141.6 tok/s | 4,470 / 115.7 tok/s* | 3,618 / 115.8 tok/s | — | 8.3–8.8 GiB |
| **`Q4_0_ROCMI4` — 2× R9700 TP** | **6,992 / 202.7 tok/s** | **8,030 / 190.9 tok/s** | **6,578 / 161.3 tok/s** | **3,651 / 96.9 tok/s** (`117.6` @ 128 splits) | 4.3–5.1 GiB |
| **`Q4_0_ROCMI4` — 1× R9700** | 4,338 / 164.2 tok/s | 4,823 / 156.6 tok/s | 3,829 / 131.9 tok/s | — | 8.2–8.7 GiB |
| **`Q4_0_ROCMI4` — 2× TP (512K Native Ctx)** | — | **7,796 tok/s** (`ctx=524288`, FP16 KV) | — | — | **11.4 / 11.3 GiB** |

*\*Measured prior to the GQA-16 `D=128` Split-KV kernel; post-kernel 1× `Q4_T_ROCMFPX` holds `141.6 tok/s` at `PP512` and `115.8 tok/s` at `PP8192`.*

- **Live `--server` Verification (`Q4_T_ROCMFPX`, 512K context, 2× TP, `11.5 GiB`/GPU)**: Verified prose + `<think>` separation (`163.3 tok/s`), SSE XML tool calling with nested array schema (`todo_write`, `166.7 tok/s`), and multi-turn `<tool_response>` prefix cache hits (`272/413` cached tokens, `40.9 ms` TTFT, `167.2 tok/s`).
- **Pre-Swizzled `.safetensors` (`rocmfpx_v1`) vs `.gguf` A/B (`MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX`, PP512 / TG128)**:
  - **1× R9700**: Load **`2.67 s`** vs `4.93 s` (**1.84× faster** total startup), Prefill `3,892` vs `3,890 tok/s`, Decode `140.4–141.5 tok/s`, **100% bit-identical greedy tokens**.
  - **2× R9700 TP**: Load **`6.30 s`** vs `11.44 s` (**1.82× faster**, **5.14 s saved**), Prefill `5,921` vs `5,916 tok/s`, Decode `167.3` vs `167.0 tok/s`, **100% bit-identical greedy tokens**.
  - **Direct BF16 → `Q4_0_ROCMI4 + Hadamard-256` `.safetensors`**: Quantized 28 GiB BF16 → 7.72 GiB pre-swizzled `.safetensors` in **17.2 s (`459 MB/s`)** with `rocmfpx-quantize`.

---

### C. `Qwen3.8-Flash-Next` (125B-A6B + 51B N-Gram PLE + 4B MTP, 48L Hybrid GDN + QSA GQA-12 + 512E/10A MoE + Separate HC, 256K Native Context)

#### 1. Recommended Flagship Quality Quant: `Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors` (Asymmetric 2× R9700 TP)

100% pure ROCmFPX mixed-precision quant (`Q6_0_ROCMFPX` attn/ssm/hc_attn/embd/out + `Q4_0_ROCMI4` `ffn_down_exps`/shared experts/`hc_ffn` + `Q2_0_ROCME8` `ffn_gate/up_exps` + `Q8_0_ROCMFPX` NVMe PLE; `94.00 GiB` on disk = `44.82 GiB` active GPU weights + `49.17 GiB` NVMe PLE, repacked losslessly into pre-swizzled `rocmfpx_v1` `.safetensors` at **`1,178 MB/s`** in `81.7 s`). Uses automatic **Asymmetric TP MoE Sharding** (`--tp-split auto`, `60.2%/39.8%` with DFlash2 or `61.5%/38.5%` standalone) so **both R9700s stay 100% VRAM-resident** with zero host spill even when `~11 GiB` of `GPU[0]` is occupied by desktop workloads (where `llama.cpp` RCCL TP cannot fit):

| Mode / Benchmark (`Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors`) | `ROCmFPX-Engine` (Median / Peak) | `llama.cpp` ROCmFPX *(same 2× R9700 `-sm layer`; TP OOMs)* | Speedup vs `llama.cpp` | VRAM (`GPU[1]` / `GPU[0]`) |
|---|---:|---:|---:|---:|
| **WikiText-2 PPL (`32 chunks`, 8,192 scored tokens)** | **`2.5958 ± 0.0553`** *(4.3× better than Q2 `11.15`!)* | — | — | `28.88 / 19.15 GiB` |
| **Official Log-Likelihood PIQA (`N=1,838`, `lm-eval` exact spec)** | **`84.39% ± 0.85%`** `acc_norm` (`83.03% ± 0.88%` `acc`, `5.72 items/s`) | — | — | `29.51 / 19.82 GiB` |
| **Scientific NIAH + RULER (`4K–72K`, non-repeating Wikipedia prose, `Q8_0` KV)** | **2D Grid `35/35` (`100%`)** · **RULER MultiKey `3/3` (`100%`)** · **State-Update `3/3` (`100%`)** · **NoLiMa (`50%`, no-think) `1/3`** | — | — | `29.51 / 19.82 GiB` |
| **Prefill `PP512` (`--batch 2048`, `Q8_0` KV)** | **`3,071.3 tok/s`** (`166.7 ms` TTFT) | `1,232.3 tok/s` | **`2.49×`** | `29.40 / 19.59 GiB` |
| **Prefill `PP2048` (`--batch 2048`, `Q8_0` KV)** | **`3,021.0 tok/s`** (`677.9 ms` TTFT) | `2,017.2 tok/s` | **`1.50×`** | `29.40 / 19.59 GiB` |
| **Prefill `PP8192` (`--batch 2048`, `Q8_0` KV)** | **`1,515.6 tok/s`** (`5.41 s` TTFT) | — | — | `29.40 / 19.59 GiB` |
| **Prefill `PP17428` (`ctx=65536`, `--batch 1024`, `Q8_0` KV, `GQA=12` WMMA FA2 + DFlash2 skip)** | **`3,118–3,129 tok/s`** (`5.59 s` TTFT, *3.65× vs pre-GQA12*) | — | — | `29.46 / 19.72 GiB` |
| **Plain Autoregressive (`--spec none`, TG128)** | **`69.49 tok/s`** *(+26.9% w/ SWAR FP6 + hybrid `fuse_shexp`)* | `43.63 tok/s` (`44.53` Q8 KV) | **`1.56×–1.59×`** | `28.64 / 19.05 GiB` |
| **Pure Neural DFlash2 (`--spec dflash2`, `B=8`, cold cache, 0 N-gram hits)** | **`105.04 tok/s`** *(CLI; `99.4–145.3 tok/s` live `/v1/chat/completions`, `Q4_0_ROCMI4` DFlash2 + K4 WMMA)* | `68.43 tok/s` (`mtp-Q8`, `mean_len=3.02`) | **`1.53×–2.12×`** | `29.51 / 19.82 GiB` |
| **Real DFlash2 (`B=8`, HIP-Graphed) + N-gram at `22K` context (`ctx=81920`)** | **`75.2–97.1 tok/s`** *(21.8K cold prefill `2,938 tok/s`, exact needle retrieval; `+80 tok` Split-KV FA2 turn at `25.8K` = `96.5 ms`)* | — | — | `29.51 / 19.82 GiB` |
| **Hybrid Code-Edit Burst (`--spec hybrid`, `K=12` at `T=0.7` / `K=15` at `T=0`, `ctx=81920`)** | **`252.4 tok/s`** (`T=0.7`) / **`261.4–412.5 tok/s`** (`T=0`) | — | — | `29.51 / 19.82 GiB` |
| **Host-RAM Prefix Checkpoints (`ctx=81920`, 0 VRAM)**: `19K` rewind (`cached=16384`) / `slot 0` post-compaction restore (`cached=3196`) | **`1.02–1.41 s`** (*5–7× faster TTFT*) / **`58.8 ms`** (*18.8× faster TTFT*) | — | — | `29.51 / 19.82 GiB` |

- **Reasoning Reliability**: Eliminates the pure 2-bit mid-`<think>` loops completely (`WikiText-2 PPL = 2.5958` vs `11.1498`), cleanly closing `</think>` and emitting complete code/prose responses to EOS at `~74+ tok/s` (`18.5 s` Dual-TP load time from pre-swizzled `.safetensors`, `10.6 MiB` Host RAM).

#### 2. Ultra-Compact Pure 2.25-Bit Quant: `Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors` (Symmetric 2× R9700 TP)

Native pre-swizzled `rocmfpx_v1` `.safetensors` (`Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors`, `82.70 GiB` total = `33.5 GiB` active GPU weights + `50.35 GiB` NVMe SSD PLE, repacked from `.gguf` at **`1,102 MB/s`** in `76.9 s`) paired with the official **5-layer DFlash2** block-diffusion drafter (`1.2 GiB` BF16 + `254 MiB` mmap'd bilinear selector codebooks) or `blk.48` `Q4_0_ROCMI4` MTP (`1.30 GiB`, repacked at `1,034 MB/s`), tested on **2× R9700 TP** (`--devices 1,0 --ctx 8192 --batch 1024 --kv-type f16`, `100%` non-PLE VRAM-resident: `18.1–20.1 GiB` on Rank 0, `18.0–18.4 GiB` on Rank 1, `10.6 MiB` Host RAM):

| Mode / Benchmark (`Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors`) | `ROCmFPX-Engine` (Median / Peak) | `llama.cpp` ROCmFPX *(same 2× R9700)* | Mean Accepted Len | Draft / Verify Latency | VRAM (`GPU[1]` / `GPU[0]`) |
|---|---:|---:|---:|---:|---:|
| **Prefill `PP512` (`--batch 1024`, F16 KV)** | **`3,151.6 tok/s`** (`162.5 ms` TTFT) | `1,316.2` (`-sm layer`) / `1,500.0` (`RCCL`) | — | — | `18.07 / 17.96 GiB` |
| **Prefill `PP2048` (`--batch 1024`, F16 KV)** | **`3,846.9 tok/s`** (`532.4 ms` TTFT) | `2,134.5` (`-sm layer`) / `1,658.8` (`RCCL`) | — | — | `18.07 / 17.96 GiB` |
| **Plain Autoregressive (`--spec none`, TG128)** | **`72.19` / `72.81 tok/s`** | `45.13` (`-sm layer`) / `44.11` (`RCCL`) | `1.00` | `13.7 ms/tok` | `18.07 / 17.96 GiB` |
| **Real DFlash2 (`--spec dflash2 --block-size 4`, TG128)** | **`94.63` / `101.10 tok/s`** *(107.34 at 64 tok)* | — | `2.67–2.78` | `3.56–3.70 ms` / `21.3–25.6 ms` | `19.68 / 18.13 GiB` |
| **Real DFlash2 (`--spec dflash2 --block-size 8`, TG128)** | **`95.80` / `99.12 tok/s`** | — | `3.12` | `3.90 ms` / `26.6 ms` | `19.91 / 18.36 GiB` |
| **Hybrid (`--spec hybrid --block-size 8`, DFlash2 + N-gram)** | **`136.02` / `136.56 tok/s` (`1.88×`)** | `62.81` (`mtp-I4`) – `67.78` (`mtp-Q8`) | **`4.74`** | **`3.48 ms`** / `29.2 ms` | `19.91 / 18.36 GiB` |
| **`blk.48` MTP (`--spec mtp-greedy --draft-len 4`, TG128)** | `44.47` / `45.71 tok/s` | `62.81` (`d=3`) | `2.84` | `6.95 ms` / `54.2 ms` | `20.08 / 18.19 GiB` |

- **Speedup vs `llama.cpp` ROCmFPX on the exact same `Q2_0_ROCME8` quant & dual R9700 hardware**: **`2.10×–2.39×`** faster `PP512`, **`1.80×–2.32×`** faster `PP2048`, **`1.61×–1.65×`** faster plain decode, and **`2.01×–2.17×`** faster speculative decode (`136.56` vs `62.81–67.78 tok/s`).
- **Pre-Swizzled `.safetensors` (`rocmfpx_v1`) vs `.gguf` Load Time (82.70 GiB, 2× TP)**: **`18.01 s`** vs **`47.22 s`** (**`2.62×` faster startup**, **29.2 s saved** per launch; warm OS cache **`~10 s`**).
- **Quality (`WikiText-2` PPL, 32 chunks / 8,192 scored tokens, multi-GPU TP exact FP64 cross-entropy)**: **`11.1498 ± 0.3506`** (`28.9 s` total; pure 2.25-bit `Q2_0_ROCME8` — exact BF16 KLD requires streaming the 330 GiB BF16 reference from NVMe and is pending).
- **Live OpenAI Server (`ctx=32768`, `F16` KV, Hybrid DFlash2 `B=8`)**: Verified **`119.00 tok/s`** warm steady-state decode over `/v1/chat/completions` (`68.3 ms` prefill) alongside the live Web Dashboard (`/`).
- **Self-Test & Kernel Parity**: All 19 GPU/CPU self-tests pass (`test-rocmfpx-engine`, including `[TEST 15]` MLA absorption error `2.04e-04`, `LatMoE=1.61e-07`, `[TEST 16]` deduplicated multi-token `T=8`/`T=15` MoE+Shexp HIP Graph verify, fused HC, and fused BA, `[TEST 17]` Gemma 4 Proportional RoPE `D=512` `K=V` `v_norm` + Ring-SWA Split-KV + `Q4_0_ROCMI4` & `Q6_0_ROCMFPX` GeGLU MoE + Jinja `dictsort`, `[TEST 18]` Wave 3–9 0-ULP batch-invariance across `B=1..128` for Linear (`I4`/`Q6_K`/`F32`/`BF16`), HC, GDN-BA, CompactMoE (`I4`/`Q4_T`/`Q2_0_ROCME8`/`GeGLU` including `2048×512` non-power-of-2 per-expert scales & skewed `c_e > 16` routing), PagedFA, PagedMLA, PagedGemma4, Batched Exact-FP32 GDN, and Batched PLE, and `[TEST 19]` Sun et al. lossless Block Verification exactness over 200K Monte Carlo trials). Also multi-architecture compile-verified across `gfx1030`, `gfx1100`, `gfx1151`, and `gfx1201` with `0 B` private register spills across all 759 compiled `gfx1201` kernels.

---

### D. `GLM-4.7-Flash` (`zai-org/GLM-4.7-Flash` — 30B-A3B, 47L MLA + 64E/4A Sigmoid MoE + 1 Shared Expert + Built-In `blk.47` MLA MTP, 202,752 Native Context)

Directly quantized from the 48-shard Hugging Face BF16 checkpoint via `rocmfpx-quantize` (automatic virtual 3D per-expert stacking + automatic per-tensor/per-expert `UE4M3` `.scale` + embedded `tokenizer.json` & `chat_template.jinja` in a single self-contained `.safetensors` file). Verified against a clean-room NumPy FP64 Layer-0/Layer-1 oracle (`L1.router` top-4 expert match `4/4` identical `[41, 10, 4, 12]` within `0.0004` routing weight) and `6/6` token-for-token `/v1/tokenize` parity vs HF `tokenizers`:

#### 1. Tested Quants, VRAM Residency & WikiText-2 Quality (`16 chunks / 4,096 scored tokens`)

| Quant | Disk Size | Quantize Time | Cold Load (`1× R9700`) | WikiText-2 PPL | ΔPPL vs `Q8_0` | Single-R9700 Max Native Context (0 GTT Spill) |
|---|---:|---:|---:|---:|---:|---|
| **`Q8_0`** *(lossless ref, 2× TP)* | `30.91 GiB` | `53.7 s` (`589 MB/s`) | — | **`12.1566 ± 0.6340`** | baseline | `2× R9700` (`20.2 / 11.7 GiB`) |
| **`Q6_0_ROCMFPX`** *(w/ `.scale`)* | **`24.02 GiB`** | `53.5 s` (`460 MB/s`) | `2.41 s` | **`12.1287 ± 0.6227`** | **`-0.028` (lossless)** | Up to **~100K ctx** on `1× R9700` (**full 202K** on `2× TP`) |
| **`Q4_0_ROCMI4`** *(w/ `.scale` + `Q8_0` Attn/L0/MTP-eh)* | **`16.64 GiB`** | `44.7 s` (`381 MB/s`) | **`1.75 s`** | **`13.7560 ± 0.7408`** | `+1.599` *(was `+2.45` pre-`.scale`)* | **FULL 202,752 native ctx** (`27.14 GiB` incl. MTP!) |

#### 2. Single-R9700 Throughput & Speculative Decoding (`GLM-4.7-Flash-Q4_0_ROCMI4.safetensors`, Full `ctx=202752`)

| Benchmark / Mode (`1× R9700`, `26.0–27.1 GiB VRAM`, 0 GTT Spill) | Throughput | Notes |
|---|---:|---|
| **Prefill `PP512` / `PP2048` / `PP8192` / `PP32768`** *(WMMA Tiled FlashMLA)* | **`3,518` / `3,909` / `2,631` / `1,131 tok/s`** | `145 ms` (`PP512`) · `524 ms` (`PP2048`, **3.66×** vs scalar) |
| **Plain Autoregressive Decode (`--spec none`, short / `2K` / `8K` / `32K`)** | **`99.4` / `76.4` / `50.9` / `21.4 tok/s`** | 10-head cooperative Split-KV MLA (**8.5×** faster @ `32K`) |
| **Built-In `blk.47` MLA MTP (`--spec mtp-greedy --draft-len 1`)** | **`125.1–147.2 tok/s`** | **`75.9%–85.3%`** acceptance (`0.60 ms/round` draft, HIP-graphed) |
| **Hybrid MTP + N-gram Code Refactoring (`--spec hybrid --draft-len 1`)** | **`144.2 tok/s`** | OpenAI `/v1/chat/completions`, `89.2 ms` TTFT |
| **4-Session Multi-App Prefix Bounce (`2.4K–3.1K` system prompts, MLA+MTP KV)** | **`72.3–83.9 ms` TTFT (`10.8×–12.0×` faster)** | `4/4` **100% bit-exact SHA-256** cold vs warm parity |
| **OpenAI Server Verification (`./start-glm47.sh`)** | **ALL PASS** | Embedded Jinja2 template, `<think>` separation (0 leaked tags), native XML `<tool_call><arg_key>` + multi-turn `role=tool` |

---

### E. `Gemma-4-26B-A4B-it` (`google/gemma-4-26B-A4B-it` — 26B-A4B, 30L Dual-Path Dense + 128E/8A GeGLU MoE, 25 SWA `D=256` Ring + 5 Global `D=512` `K=V` PropRoPE, Full 262,144 Native Context)

Directly quantized from the sharded Hugging Face BF16 checkpoint via `rocmfpx-quantize` (automatic VLM `language_model.` unwrapping, fused `gate_up_proj` 3D expert splitting, per-expert `UE4M3` `.scale` dynamic-range normalization, and embedded `tokenizer.json` + `chat_template.jinja` in a single self-contained pre-swizzled `.safetensors` file). Verified layer-by-layer across all 30 layers against a clean-room NumPy FP64 oracle reading the raw BF16 shards (`L0 = 0.03%`, `L5 Global D=512 K=V PropRoPE = 0.09%`, `final_head_norm = 0.05%` RMS error) and `8/8` exact `/v1/tokenize` parity vs HF `tokenizers`:

#### 1. Tested Quants, Full 262K VRAM Fit & Chat-Wrapped WikiText-2 Quality (`32 chunks / 8,192 scored tokens`)

| Quant | Disk Size | Quantize Time | Cold Load (`1× R9700`) | WikiText-2 PPL *(Gemma 4 `<\|turn>` chat-framed)* | ΔPPL vs `Q8_0` | Single-R9700 VRAM @ **Full `262,144` Native Ctx** (`F16` KV, 0 GTT Spill) |
|---|---:|---:|---:|---:|---:|---:|
| **`Q8_0`** *(lossless ref, 2× TP)* | `24.99 GiB` | `32.7 s` (`783 MB/s`) | — | **`16.6747 ± 0.7621`** | baseline | `2× R9700 TP` |
| **`Q6_0_ROCMFPX`** *(w/ `.scale` + GPU-fused GeGLU MoE)* | **`19.55 GiB`** | `34.1 s` (`587 MB/s`) | **`2.07 s`** | **`16.4931 ± 0.7529`** | **`-0.182` (lossless)** | **`25.67 GiB` (`26,291 MiB`) — FULL 262K on 1× R9700!** |
| **`Q4_0_ROCMI4`** *(w/ `.scale` + `Q8_0` Attn/L0/Embd)* | **`13.43 GiB`** | `31.1 s` (`442 MB/s`) | **`1.76 s`** | **`15.8863 ± 0.7102`** | **`-0.788` (zero loss)** | **`19.56 GiB` (`20,026 MiB`) — FULL 262K on 1× R9700!** |

*Note: `google/gemma-4-26B-A4B-it` is instruction-tuned strictly for `<|turn>` chat framing (verified directly on the raw BF16 weights via the FP64 oracle); evaluating WikiText-2 inside its canonical `<bos><|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>` turn envelope keeps all three quants statistically indistinguishable.*

#### 2. Full 262,144 Native Context Throughput (Warm Cache, `F16` KV, Ring-SWA + Vectorized Cooperative-LDS Split-KV)

| Quant & Hardware | `PP512` Prefill / Decode | `PP2048` Prefill / Decode | `PP8192` Prefill / Decode | `PP32768` Prefill / Decode | VRAM (`ctx=262144`) |
|---|---:|---:|---:|---:|---:|
| **`Q4_0_ROCMI4` — 1× R9700** | **`3,676` / `99.2 tok/s`** | **`3,724` / `96.4 tok/s`** | **`3,321` / `94.0 tok/s`** | **`2,565` / `87.3 tok/s`** | **`19.56 GiB`** (`0` GTT) |
| **`Q6_0_ROCMFPX` — 1× R9700** | **`2,439` / `81.9 tok/s`** | **`2,839` / `79.9 tok/s`** | **`2,599` / `78.2 tok/s`** | **`2,102` / `73.3 tok/s`** | **`25.67 GiB`** (`0` GTT) |
| **`Q4_0_ROCMI4` — 2× R9700 TP** | **`4,428` / `87.0 tok/s`** | **`4,616` / `86.2 tok/s`** | **`4,170` / `85.6 tok/s`** | — | `10.42 + 10.23 GiB` |
| **`Q6_0_ROCMFPX` — 2× R9700 TP** | **`2,707` / `80.7 tok/s`** | **`3,315` / `79.7 tok/s`** | **`3,085` / `78.9 tok/s`** | — | `13.48 + 13.29 GiB` |

- **Live OpenAI Server Verification (`./start-gemma4.sh`, `ctx=262144`, `1× R9700`)**:
  - **`/v1/tokenize` Parity**: `8/8` (`100%` exact token-ID match vs HF `tokenizers` across English, Python, JSON, Unicode/emoji/CJK, Gemma 4 special turn/channel tags, and `<|tool_call>` markup).
  - **Thinking ON & OFF (`stream=false` & `stream=true`)**: Clean `<|channel>thought\n...<channel|>` separation into `reasoning_content` + `content` (**`102.0 tok/s`** live SSE decode, **`34.3 ms`** TTFT, zero leaked tags).
  - **Native Gemma 4 Tool Calling + Multi-Turn `role: tool`**: Clean `<|tool_call>call:fn{...}<tool_call|>` -> OpenAI `tool_calls` JSON (`finish_reason: "tool_calls"`, `101.3 tok/s`) and `<|tool_response>` multi-turn resolution (`finish_reason: "stop"`).
  - **4-Session `<turn|>\n` Host-RAM Prefix Bounce**: **`4/4` 100% bit-exact SHA-256 parity** between live VRAM and evicted/restored Host-RAM checkpoints across all 30 hybrid SWA-ring + Global layers (`3.2×–4.1×` faster TTFT: `188 ms -> 45–58 ms`).

---

### F. `DeepSeek-V4.1-Flash-1214` (552B-A16B 40L Sparse-SWA + Lightning Indexer + 384E/6A MoE + 125.9 GiB SSD Engram + DSpark Drafter, 262,144 Context)

Quantized with GPU-accelerated Hessian-weighted Viterbi into **`FPX-1.8`** (`ROCmFPX-T172 v2`, `1.85 bpw` non-Engram / `1.771 bpw` MoE: `Q1_5_ROCMFPX` gate/up + `Q2_T_ROCMFPX` down + `Q6_0_ROCMFPX` attention/shared trunk, `118.9 GiB` active weights + external `125.9 GiB` `Q5_K` NVMe Engram shard) and paired with the 3-layer **`DSpark-Q8_0`** neural drafter + O(1) Recall/Grafting (`scripts/run_ds41_2x_r9700.sh`). Also natively runs Unsloth GGUF quants (`UD-IQ1_S` `114.0 GiB` 100% resident; `UD-Q2_K_XL` `185.9 GiB` 3-tier VRAM+RAM+NVMe `O_DIRECT` LRU) on the exact same engine and `DSpark` pipeline.

**Wave 11L Architecture & Desktop-Safe 3-Tier Engine (`2× R9700 + 125 GiB DDR5 + NVMe`, `ctx=262144`):**
- **L3-Resident Dequant-Once Batched Trellis->FP8 Prefill MoE** (`launch_ds41_trellis_moe_prefill_l3_fp8`, `B_sub=4`, `45 MiB <= 64 MiB` L3 Infinity Cache, `0` atomics, `0`-conflict `sF[16][65]` LDS), **0-Conflict XOR-Permuted RDNA4 FP16-WMMA Sparse+SWA Prefill** (`k_ds41_sparse_swa_attn_wmma`, `2.08×` faster SWA, `0 B` spills), **2-in-1 Fused Prefill mHC + 4-Token Batched Register Sinkhorn**, **5-Slice Fast INT8 WMMA `engram_kv` + GPU `Q5_K` Engram Dequant**, and full `--batch 8192` prefill chunking (`periodic_stride = max(4096, max_batch_tokens)`).
- **Wave 11L Decode & Speculative Engine**: **16-Lane Register-Resident Sinkhorn-20** (`ds41_sinkhorn4_warp16`), **Vectorized 4-KV Split-KV Flash-Decoding**, **True TP-Sharded `d_logits`** (zero P2P logits copy, 2× parallel GPU top-k), **1-Launch Batched Grouped `w_o_a` Decode GEMM** (`Q6_0_ROCMFPX`/`Q8_0`/`Q4_0_ROCMI4`/`Q6_K`), **4-Token Deduplicated MoE Kernels + PCIe Gen5 Zero-Copy L2 (`ROCMFPX_DS41_ZC_L2=1` default)**, **Temperature-Matched Stochastic `DSpark` Drafting (`q_i`) + Sun et al. Lossless Block Verification (`verify_block_exact`)**, and **1-Launch Batched Verify KV Ring Commit**.
- **Exclusive Asymmetric EP=2 (`100.0%` VRAM+RAM Residency, `0` SSD misses on `FPX-1.8` & `UD-IQ1_S`)** with exact 50/50 L2 balance, CMA-aware freeze-proof L2 pinning (`~52–53 GiB` / `26–30` layers within Linux `ttm.pages_limit=62.54 GiB`), recency-decayed post-response hot-L1 promotion (`rebalance_ds41_hot_experts`), and PCI-bus DRM display-GPU VRAM headroom protection.

#### 1. Matched 3-Quant Quality, Coding & Tool-Calling Comparison (`2× R9700`, Exact Same Engine & `DSpark conf=0.25`)

Official EvalPlus (`evalplus==0.3.1`, 164 tasks, `max_tokens=2048`, `temp=0.0`, no-think, `empty=0`) + PulseBench `Hermes-20` (20 tool cases) + real `BFCL v4 multiple` ground truth (24 multi-tool cases):

| Quant (`DeepSeek-V4.1-Flash-1214`, `2× R9700`) | Active Size *(excl. Engram)* | Residency *(VRAM+RAM)* | HumanEval Base pass@1 | HumanEval+ (80×) pass@1 | Hermes-20 *(tool)* | BFCL v4 `multiple` | EvalPlus Decode *(agg / med)* |
|---|---:|---|---:|---:|---:|---:|---:|
| **`UD-Q2_K_XL`** *(~2.76 bpw higher-bit ref, Wave 11K)* | `185.9 GiB` | `57.3%` *(3-tier, 42.7% NVMe)* | **`97.0%` (`159/164`)** | **`89.6%` (`147/164`)** | — | — | `15.06 / 16.48 tok/s` |
| **`FPX-1.8`** *(1.85 bpw ROCmTrellis, Wave 11L)* | `118.9 GiB` | **`100.0%`** *(Exclusive, 0 NVMe)* | **`96.3%` (`158/164`)** | **`89.6%` (`147/164`)** | **`20/20 (100%)`** | **`22/24 (91.7%)`** | **`67.75 / 79.32 tok/s`** *(4.8×)* |
| **`UD-IQ1_S`** *(~1.77 bpw GGML IQ1/IQ2, Wave 11L)* | `114.0 GiB` | **`100.0%`** *(Exclusive, 0 NVMe)* | **`96.3%` (`158/164`)** | **`89.6%` (`147/164`)** | `14/20 (70%)` | **`22/24 (91.7%)`** | **`80.27 / 85.18 tok/s`** *(5.2×)* |
| **`FPX-1.8`** *(`--enable-thinking` + `ThinkLoopGuard`, Wave 11K)* | `118.9 GiB` | **`100.0%`** *(Exclusive, 0 NVMe)* | **`93.9%` (`154/164`)** | **`89.6%` (`147/164`)** | — | — | `37.0 / 37.7 tok/s` |

*Both `FPX-1.8` (`1.85 bpw`) and `UD-IQ1_S` (`1.77 bpw`) match the 62 GiB larger `UD-Q2_K_XL` reference on Official EvalPlus `HumanEval+` (`147/164 = 89.6%`) at ~5× higher coding decode speed, while `FPX-1.8` leads `UD-IQ1_S` by `+30%` on `Hermes-20` (`20/20` vs `14/20`) and `+31.2%` on `23.5K` cold prefill.*

#### 2. BetterBench `v26.12.2.2` Suite (`2× R9700`, `--batch 8192`, `DSpark conf=0.25`, Cold Nonce, 5 Passes/Cat)

| Benchmark Phase (`BetterBench v26.12.2.2`, Wave 11L) | **`FPX-1.8`** (`1.85 bpw`) | **`UD-IQ1_S`** (`~1.77 bpw`) | Key Breakdown & Latency Notes |
|---|---|---|---|
| **Single-Stream Decode — Thinking OFF** *(v1.0 corpus, `temp=0.6`, Wave 11L)* | **`54.4 tok/s`** *(+35.0% vs 11K)* · `update p99 91.2 ms` | **`51.5 tok/s`** · `update p99 92.6 ms` | `FPX-1.8` (`(8,64)` hot-L1): **`file_edit 67.1`**, **`math 61.9`**, **`json 60.2`**, **`code 60.0`**, **`summ 51.0`**, **`reasoning 48.4`**, **`chat 39.4–42.5`**, **`prose 38.9`** (`10/40` capped). `UD-IQ1_S`: `summ 59.5`, `file_edit 58.1`, `code 57.1`, `json 56.5`, `math 56.0`, `chat 49.5`, `prose 41.2`, `reasoning 39.5` (`TTFT p50 386 ms`, `12/40` capped) |
| **Cold Prompt Prefill Sweep** *(`2K` / `8K` / `16K` / `23.6K` / `32K` target = `23.5K` actual tok, `--batch 8192`)* | **`2,346.9` (`6K`) · `2,382.4` (`11.8K`) · `2,439.2 tok/s` (`23.5K`)** *(+68.6% vs 11K)* | `1,848.5` (`17.4K`) · `1,858.6 tok/s` (`23.6K`) *(+40.2% vs 11K)* | `FPX-1.8` **+31.2% faster** than `UD-IQ1_S` and **+10.1% faster than Radiance 2.4.1 (`2,215 tok/s`)** at `23.5K` (`TTFT p50 = 9.68 s`, `99% high = 2,449.6 tok/s`, `2.24×` Project Maya's `1,090`) |
| **Single-Stream Decode — Thinking ON + `ThinkLoopGuard`** *(v1.0 corpus, `temp=0.6`, Wave 11K ref)* | **`39.6 tok/s`** · `update p99 150.7 ms` *(max `199.0 ms`)* | **`42.5 tok/s`** · `update p99 138.3 ms` *(max `171.1 ms`)* | `40/40` answered (`0/40` stuck loops); `--think-loop-guard` adds `0` overhead when thinking is off |
| **Engineering Gates** | **ALL PASS (`0` faults, `0` freezes)** | **ALL PASS** | `0` compiler warnings · **`23 / 23`** GPU self-tests · **`0 B` private register spills across all `1,038` compiled `gfx1201` kernels** |

*Note on speculative streaming telemetry: BetterBench flags speculative servers as `chunk_token_mismatch` (delivering `~1.8–5.5 tok/update` together per verify round) and reports `update p50/p99` (ms between multi-token SSE updates) rather than per-token ITL.*

---

### G. `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 — 95.2B-A6.7B 40L Hybrid GDP `H=3` + DSA Sparse MQA + 28L Latent Shortcut `512E/10A` OCP `MXFP4` MoE + Built-In 3-Step MTP + DFlash2, 1M Native Context)

- **Pre-Swizzled ROCmFPX `.safetensors` Download (Hugging Face):** [`clownz/NemoChonk-Nano-95B-A7B-ROCmFPX`](https://huggingface.co/clownz/NemoChonk-Nano-95B-A7B-ROCmFPX) (2 native `< 28 GB` `rocmfpx_v1` shards in `FPX/`, **`51.40 GiB` total**, zero reassembly needed; base weights licensed under Mistral 5 Ecosystem Open-Weight License — `Attribution notice: 2026 - Mistral`)
- **Optional External DFlash2 Drafter (`1.84 GB`):** [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (`B=8` optimal on `2× R9700`, `100%` lossless target verification)

**Quantization & Architecture Notes (`2× R9700`, `64 GiB` Total VRAM, `TP=2`, 100% VRAM-Resident):**
- **Routed Experts (`512` experts × `28 + 1` MoE layers):** **100% lossless bit-exact repack** of Mistral's native OCP `MXFP4` (`E2M1` + `E8M0`, `0`-ULP exact nibble repack into `AMD_TILE16_SWIZ`, `45.3 GB`), decoded in-register via 6-cycle RDNA4 `v_perm_b32` with zero constant-memory LUT stalls.
- **Trunk & Shared Projections (`GDP`, `DSA`, `Dense ClampedReLU²`, `Shared Experts`, `token_embd`, `lm_head`):** High-precision **`Q8_0`** (`AMD_TILE16_SWIZ`, `8.2 GB`), with norms, Wide Residual gates, routers, Conv1D, and GDP decay/beta kept in exact **`F32`**.
- **Embedded Tekken v15 Tokenizer (`262,144` vocab):** Embedded inside Shard 1 with full `[MODEL_SETTINGS]` (`reasoning_effort: "none" | "low" | "high" | "max"`), `[THINK]`/`[/THINK]`, and `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]` support.
- **Hardware Requirement:** `2× 32 GiB` VRAM (`2× R9700`, `TP=2`) or a single `64 GiB+` GPU/UMA host (`51.40 GiB` weights exceed a single `32 GiB` R9700's VRAM).

#### 1. Core Throughput (`2× R9700 TP=2`, 100% VRAM, `0` Host RAM / `0` SSD Offload)

| Mode / Configuration | Throughput | Details |
|---|---:|---|
| **Plain Decode (`pp=64`, `--spec none`)** | **`98.5 tok/s`** | `10.15 ms/tok` · matches Apple M5 Ultra Metal 4.1 (`98.5 tok/s` mean) |
| **Plain Decode at 4K Context (sparse top-`2048`)** | **`83.0 tok/s`** | 8-warp zero-barrier Split-K Flash-MQA + 4-pass MSB Radix Top-K |
| **Cold Prompt Prefill (`pp=64` / `pp=4096`)** | **`1,175` / `1,638 tok/s`** | `TTFT = 54.5 ms` (`64` tok) · `2.50 s` (`4096` tok) |
| **Built-In 3-Step MTP (`--spec mtp` / `hybrid`)** | **`154.1` / `162.0 tok/s`** | `mean_len = 2.63–2.88 tok/rd` (no external drafter needed) |
| **External DFlash2 (`B=8`, Python+Thinking CLI)** | **`180.9 tok/s`** | `mean_len = 3.56 tok/rd` (`draft = 3.30 ms`, `verify = 15.95 ms`) |
| **Multi-Turn Prefix Cache (`386` cached tokens)** | **`10.3×` faster TTFT** | `23.5 ms` warm vs `241.7 ms` cold |

#### 2. Live OpenAI HTTP Server 5-Domain Speed (`2× R9700 TP=2`, `DFlash2 B=8`, `128K` ctx)

Measured over `/v1/chat/completions` (`max_tokens=256`, `cache_prompt=false`, 100% lossless target verification):

| Workload | Greedy (`T=0`) | Mistral 5 Live (`T=1.0, min_p=0.005`) | Notes |
|---|---:|---:|---|
| **Parallel Tool Calling (`2` tools)** | **`267.1 tok/s`** | **`261.2 tok/s`** | Structured `[TOOL_CALLS]name[ARGS]{...}` JSON |
| **SQL Window Functions (`no-think`)** | **`166.6 tok/s`** | **`154.0 tok/s`** | `TTFT = 31.0 ms` |
| **Math Reasoning (`reasoning_effort=low`)** | **`164.9 tok/s`** | **`161.3 tok/s`** | Clean `[THINK]`/`[/THINK]` → `reasoning_content` |
| **Python LRU Cache (`reasoning_effort=low`)** | **`140.3 tok/s`** | **`119.2 tok/s`** | Full thread-safe `OrderedDict` implementation |
| **Prose (`no-think`)** | **`83.8 tok/s`** | **`82.8 tok/s`** | `TTFT = 27.7 ms` |
| **5-Domain Mean** | **`164.6 tok/s`** | **`155.7 tok/s`** | Beats Apple M5 Ultra Tree-DFlash2 `150.2 tok/s` mean |

#### 3. VRAM Footprint, Load Time & Verification Receipts (`2× R9700 TP=2`)

| Configuration | GPU[0] VRAM | GPU[1] VRAM | Cold/Warm Load | Offload |
|---|---:|---:|---:|---|
| **`--ctx 8192` + Built-In MTP** | `28.48 GiB` | `28.56 GiB` | `~10.3 s` | `0` RAM / `0` SSD |
| **`--ctx 65536` + DFlash2 (`B=8`)** | `29.57 GiB` | `28.46 GiB` | `~11.0 s` | `0` RAM / `0` SSD |
| **`--ctx 131072` + DFlash2 (`B=8`)** | `30.18 GiB` | `29.10 GiB` | `~11.0 s` | `0` RAM / `0` SSD |

*(Attaching external DFlash2 via `-md` automatically skips loading the unused built-in MTP weights, saving `1.3 GiB` VRAM.)*

- **Layer-by-Layer FP64 Oracle Parity** (raw BF16 + OCP `MXFP4` reference): `H_B00 cos=0.999969` (`relL2=0.00793`), `H_B03` (first DSA Sparse MQA) `cos=0.999972`, `H_B04` (first `512E/10A` MXFP4 MoE) `cos=0.999969`, `H_B39` `cos=0.999792` (`relL2=0.02045`), `final_norm cos=0.999704`, `last_logits` (`262,144` vocab) `cos=0.999379` (top-8 exact rank order; `#1 '[THINK]' 26.718` vs oracle `26.699`).
- **Lossless Speculative Parity (`ROCMFPX_EXACT_PARITY=1`):** `none == mtp == dflash2 == hybrid` — **100% bit-identical SHA-256** (`3e98d1350991c0d1`).
- **Engineering Gates:** `0` compiler warnings · **`24 / 24`** GPU self-tests passing (including `[TEST 24] NemoChonk`) · **`0 B` private register spills across all `1,071` compiled `gfx1201` kernels** (`32 / 32` NemoChonk kernels at `0 B`).

```bash
# Built-in 3-step MTP (no extra downloads, 2x R9700, 64K ctx)
./build/rocmfpx-engine \
  -m /path/to/NemoChonk-Nano-95B-A7B-ROCmFPX/FPX \
  --devices 0,1 --parallel tp --spec hybrid \
  --ctx 65536 --think-loop-guard --answer-tail 4096 \
  --server --host 127.0.0.1 --port 8095 --alias nemochonk-nano-95b-a7b-rocmfpx

# Fastest: External DFlash2 B=8 (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)
./build/rocmfpx-engine \
  -m /path/to/NemoChonk-Nano-95B-A7B-ROCmFPX/FPX \
  -md /path/to/NemoChonk-Nano-95B-A7B-DFlash2 \
  --devices 0,1 --parallel tp --spec dflash2 --block-size 8 \
  --ctx 65536 --think-loop-guard --answer-tail 4096 \
  --server --host 127.0.0.1 --port 8095 --alias nemochonk-nano-95b-a7b-rocmfpx
```

---

## License

Released under the [MIT License](LICENSE) (`Copyright (c) 2025-2026 Carlo Pasquale (Charlie12345)`).

---

## Repository Layout

```text
LICENSE                      # MIT License
CMakeLists.txt               # CMake C++20 + HIP build (ROCMFPX_ALL_ARCHES for RDNA2..RDNA4, optional RCCL)
include/rocmfpx/
  types.hpp                  # GGUF/ROCmFPX/ROCmTrellis type traits & host helpers
  json.hpp                   # Zero-dependency RFC-8259 JSON parser & serializer
  jinja.hpp                  # Zero-dependency MIT Jinja2 chat-template renderer & family profile detector
  gguf.hpp                   # Unified GGUF v3 + Native ROCmFPX .safetensors + HF .safetensors loader
  memory.hpp                 # 3-tier VRAM / Pinned Host RAM / NVMe SSD LRU + UMA APU manager
  comm.hpp                   # RCCL + PCIe-P2P + Dual-USB4 multi-node communicator
  usb4.hpp                   # Dual-USB4 /dev/tbstream* & multi-stream TCP coherent-ring transport + control plane
  kernels.hpp                # Multi-arch HIP kernel workspace & launcher declarations
  kernels_nemochonk.hpp      # Mistral 5 / NemoChonk-Nano-95B-A7B HIP kernel declarations (GDP, DSA Flash-MQA, MXFP4 MoE, DFlash2)
  speculative.hpp            # 7-mode speculative decoding coordinator
  think_guard.hpp            # Clean-room ThinkLoopGuard (span-aware <think> DRY + Recall brake + answer-tail protection)
  engine.hpp                 # Core inference engine & rank state
  server.hpp                 # OpenAI HTTP/SSE server & Web UI options
  webui.hpp                  # Embedded single-page Web Dashboard + HF Downloader + Quantizer UI
src/
  gguf.cpp                   # GGUF v3 + rocmfpx_v1 .safetensors + HF safetensors/tokenizer/chat_template loader
  jinja.cpp                  # Standalone MIT Jinja2 chat-template engine (macros, namespaces, filters, fallbacks)
  memory.cpp                 # Zero-preswizzle direct DMA loader + Tile-16 preswizzler + TP sharding
  comm.cpp                   # RCCL AllReduce / AllGather / ReduceScatter + P2P + Dual-USB4 integration
  usb4.cpp                   # Dual-USB4 /dev/tbstream* + TCP striped transport, coherent ring, host-direct sync, control RPC
  kernels.hip                # Multi-arch AMD HIP kernels (RDNA2 sdot4, RDNA3/3.5 sudot4, RDNA4 WMMA, USB4 collectives)
  speculative.cpp            # Exact lossless speculative verification (greedy & T > 0)
  think_guard.cpp            # Clean-room ThinkLoopGuard implementation (conceptual credit: P. E. Weidmann DRY)
  engine.cpp                 # Forward execution, 2-GPU HIP Graph capture, MTP, PPL, benchmarks
  server.cpp                 # POSIX HTTP/1.1 + SSE server, GPU telemetry, HF downloader, upload & quantizer jobs
  quantize.cpp               # Standalone rocmfpx-quantize CLI (GGUF/BF16 -> pre-swizzled .safetensors)
  cli.cpp                    # CLI entrypoint
  kernels_ds41.hip           # DeepSeek-V4.1-Flash RDNA4 FP16-WMMA Single-Pass SWA, WMMA Indexer, Trellis MoE, mHC & DSpark kernels
  engine_ds41.cpp            # DeepSeek-V4.1-Flash 3-tier Exclusive EP=2 engine, CMA-safe L2, DRM monitor guard & DSpark
  kernels_nemochonk.hip      # Mistral 5 / NemoChonk-Nano-95B-A7B HIP kernels (GDP H=3, Split-K Flash-MQA, MSB Radix Top-K, v_perm_b32 MXFP4 MoE)
  engine_nemochonk.cpp       # Mistral 5 / NemoChonk-Nano-95B-A7B TP=2 engine, built-in 3-step MTP, external DFlash2 & prefix cache
  tests.cpp                  # 24-test verification suite (incl. [TEST 24] NemoChonk WideRes/ReLU2/GDP/RadixTopK/FlashMQA/MXFP4-MoE/TekkenV15, clean-room ThinkLoopGuard, DS41 FP8 Trellis/SWA/Indexer, Wave 3-10 0-ULP batch-invariance & Paged KV/GDN/PLE/Spec, lossless Block Verification, Gemma 4, Universal Arch/MLA/HY4 iHC, SWAR FP6, K4 WMMA, HC-320, dedup MoE+Shexp, DFlash2 Graph, Split-KV FA2, NVMe, USB4, Jinja2)
scripts/
  run_ds41_2x_r9700.sh       # DeepSeek-V4.1-Flash-1214 2x R9700 262K-ctx FPX-1.8 + DSpark launcher
  usb4-setup.sh              # Configure Linux 7.2+ thunderbolt_stream (/dev/tbstream*) or Linux 6.x USB4 IP links
  usb4-pair.sh               # 2-node SSH pair launcher for Dual-USB4 distributed TP=2
  run_humaneval_plus.py      # Official EvalPlus HumanEval / HumanEval+ runner
  run_scientific_niah.py     # Non-repeating prose 2D NIAH + RULER Multi-Key / State-Update + NoLiMa harness
  run_scientific_piqa.py     # Official log-likelihood PIQA evaluator (lm-evaluation-harness exact spec)
  test_long_context.py       # Quick long-context Needle-in-a-Haystack smoke verifier
start-gemma4.sh              # Gemma-4-26B-A4B-it 1x R9700 262K-ctx pre-swizzled .safetensors launcher
start-glm47.sh               # GLM-4.7-Flash 1x R9700 202K-ctx pre-swizzled .safetensors + MLA MTP launcher
start-qwen38.sh              # Qwen3.8-Flash-Next 2x R9700 pre-swizzled .safetensors + DFlash2 launcher
start-server.sh              # Qwen4-35B-A3B 2x R9700 1M-ctx server launcher
start-minicpm5.sh            # MiniCPM5-15B-A2.5B 2x R9700 512K-ctx server launcher
docs/
  index.html                 # GitHub Pages interactive Benchmark Hub (zero-dependency HTML/CSS/JS)
  models-data.js             # Structured catalog of all hardware-tested models & benchmark stats
BENCHMARK_REPORT.md          # Detailed reproducibility logs and sprint metrics
```
