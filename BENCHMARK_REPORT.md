# ROCmFPX Engine — Qwen4-35B-A3B Full Verification & Reproducibility Report

- **Engine**: Standalone, model-agnostic AMD ROCmFPX / ROCmTrellis inference engine (`ROCmFPX-Engine`)
- **Hardware**: 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6 / 640 GB/s each, PCIe Gen5 x16 P2P=ON, RCCL 34.83 GB/s), AMD Ryzen Threadripper 9980X (64C/128T), NVMe SSD
- **Methodology**: Strictly one GPU job at a time. **5 timed repetitions (`--reps 5`)** per configuration reporting **median throughput, median latency, mean, and sample stdev**. `1× R9700` ran on clean idle `HIP device 0` (`PCI 0000:c3:00.0`); Tier-1 System RAM offload ran on busy desktop `HIP device 1` (`PCI 0000:23:00.0`, preserving background services untouched).

---

## 1. Model Quality & Size Verification (Official EvalPlus HumanEval / HumanEval+ + WikiText-2 PPL + BF16 KLD)

Evaluated directly inside the post-Sprint-6 `rocmfpx-engine` (`--server` with exact GGUF Qwen4 chat template, greedy decoding, thinking OFF, MTP `K=5`, `max_tokens=1024`, `cache_prompt=false`):
- **Official EvalPlus (`evalplus==0.3.1`, `scripts/run_humaneval_plus.py`)**: all 164 problems formatted with `OpenAIChatDecoder`'s canonical prompt, tree-sitter `evalplus.sanitize`, and scored by official `evalplus.evaluate` on both **HumanEval (base)** and **HumanEval+ (80× expanded edge-case suite)**.
- **Built-in FP32 WikiText-2 PPL** (`--ppl wiki.test.raw --chunks 32`, 8,192 scored tokens, exact FP32 cross-entropy) alongside 32-chunk BF16 KLD vs full unquantized 68 GiB BF16 (`PPL = 6.0325 ± 0.1724`):

| Quant (`Qwen4-35B-A3B`) | Disk Size *(incl. 19.67 GiB SSD PLE)* | Engine VRAM (`1×` / `2× TP`) | **HumanEval (base) Pass@1** | **HumanEval+ (80×) Pass@1** | EvalPlus Agg / Med Speed *(1× MTP K=5)* | Built-In WikiText-2 PPL *(32 chunks)* | Mean KLD vs BF16 | Top-1 BF16 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Unquantized BF16 (ref)* | 106 GiB | ~68 GiB | — | — | — | `6.0325 ± 0.1724` | `0.0000` | `100.00%` |
| **`Q4_T_ROCMFPX-ldlq-had256`** | 37.91 GiB | `19.20 GiB` / `10.43 + 10.41 GiB` | **`153 / 164 (93.29%)`** | **`147 / 164 (89.63%)`** | `226.7 / 230.8 tok/s` *(281.2s)* | **`6.0040 ± 0.1741`** *(Sprint 6)* | **`0.0557`** | **`90.78%`** |
| **`Q4_0_ROCMI4`** | 37.67 GiB | `18.96 GiB` / `10.14 + 10.12 GiB` | **`154 / 164 (93.90%)`** | **`145 / 164 (88.41%)`** | **`281.7 / 297.4 tok/s`** *(198.9s)* | **`6.3951 ± 0.1873`** *(Sprint 6; llama.cpp: `6.3893`)* | `0.1742` | `83.97%` |
| **`Q3_T_ROCMFPX-ldlq-had256`** | 33.84 GiB | `15.10 GiB` / `8.30 + 8.28 GiB` | `148 / 164 (90.24%)`* | *not run* | `256.8 tok/s`* | **`6.0844 ± 0.1775`** *(Sprint 6)* | **`0.1133`** | **`87.27%`** |

*(\*`Q3_T` HumanEval base score is from the earlier raw CLI `--eval-prompts` run at `max_tokens=512`, before the official `evalplus` chat-template & tree-sitter harness.)*

*(Takeaway: Both flagship quants clear **`93%+`** on official HumanEval and **`88.4%–89.6%`** on the brutal 80× expanded HumanEval+ suite! `Q4_T_ROCMFPX-ldlq-had256` edges ahead by `+1.22 pp` (`2` problems out of `164`) on strict HumanEval+ edge cases, while **`Q4_0_ROCMI4`** actually passes `1` more base problem (`154/164`) and runs **+24.3% faster aggregate (+28.8% median)** end-to-end across all 164 problems.)*

---

## 2. Prefill & Decode Scaling (`1× R9700` vs `2× R9700 TP`, 5 Reps Each)

### 2A. `Qwen4-35B-A3B-Q4_0_ROCMI4` — Prefill Scaling (`PP2048` → `PP65536`, `--batch 4096`, Post-Sprint-6)
*(Sprint 6 Prefill Overhaul: 100% GPU zero-sync MoE prefix-sum + tile builder + fused direct-Q8 epilogue + `uint4` BF16 reduce; 4-warp block-recursive 16×16 WMMA GDN WY inversion + direct BF16 `W` + `NW=8` `uint4` persistent WMMA GDN scan; Layer-0-overlapped 8-thread parallel PLE_IO + async SDMA copy; native RDNA4 8-warp FP16-WMMA FlashAttention-2 with `BQ=128, BKV=64`, XOR-swizzled 32 KB LDS & reverse causal scheduling; fused 4-warp BF16-WMMA HC up-projection + sigmoid pre-mix; mega-fused prefill shared expert. `20.92 GiB` 1× VRAM, `11.51 + 11.47 GiB` 2× VRAM at 64K context.)*

| Context | `1× R9700` Median tok/s *(mean ± stdev)* | `1×` Median TTFT *(vs pre-S6)* | `2× R9700 TP` Median tok/s *(mean ± stdev)* | `2×` Median TTFT *(vs pre-S6)* | `2× / 1×` Scaling |
|---|---:|---:|---:|---:|---:|
| **PP2048** | **7,896.50** *(7,890.15 ± 13.14)* | 259.36 ± 0.43 ms *(**+17.0%** vs 6,748)* | **11,266.62** *(11,266.15 ± 5.19)* | **181.78 ± 0.08 ms** *(**+17.6%** vs 9,579)* | **1.43×** |
| **PP4096** | **7,718.17** *(7,717.39 ± 7.66)* | 530.70 ± 0.53 ms | **11,530.93** *(11,532.20 ± 9.13)* | **355.22 ± 0.28 ms** *(peak 11,544)* | **1.49×** |
| **PP8192** | **7,309.88** *(7,309.08 ± 2.63)* | 1,120.67 ± 0.40 ms *(**+17.2%** vs 6,238)* | **10,966.40** *(10,966.33 ± 2.76)* | **747.01 ± 0.19 ms** *(**+17.2%** vs 9,354)* | **1.50×** |
| **PP20480** | **6,266.44** *(6,267.83 ± 12.46)* | 3,268.20 ± 6.49 ms *(**+15.9%** vs 5,407)* | **9,490.94** *(9,490.76 ± 5.07)* | **2,157.85 ± 1.15 ms** *(**+13.6%** vs 8,356)* | **1.51×** |
| **PP32768** | **5,484.48** *(5,485.64 ± 3.70)* | 5,974.68 ± 4.03 ms *(**+15.3%** vs 4,759)* | **8,365.98** *(8,364.87 ± 11.10)* | **3,916.82 ± 5.20 ms** *(**+11.1%** vs 7,529)* | **1.53×** |
| **PP65536** | **4,148.42** *(4,151.84 ± 9.91)* | 15,797.81 ± 37.61 ms *(**+13.8%** vs 3,647)* | **6,378.24** *(6,375.30 ± 7.62)* | **10,274.94 ± 12.29 ms** *(**+6.9%** vs 5,966)* | **1.54×** |

### 2B. `Qwen4-35B-A3B-Q4_0_ROCMI4` — Generation Scaling (`TG128`, `TG256`, `TG512` at `PP2048`, 5 Reps)

| Gen Len | `1× R9700` Median tok/s *(mean ± stdev)* | `1×` Median Lat | `2× R9700 TP` Median tok/s *(mean ± stdev)* | `2×` Median Lat |
|---|---:|---:|---:|---:|
| **TG128** | **140.88** *(140.77 ± 0.37)* | 901.49 ± 2.40 ms | **139.87** *(139.61 ± 0.52)* | 907.98 ± 3.42 ms |
| **TG256** | **142.28** *(142.07 ± 0.44)* | 1,792.22 ± 5.56 ms | **139.74** *(139.73 ± 0.04)* | 1,824.83 ± 0.46 ms |
| **TG512** | **142.15** *(142.13 ± 0.05)* | 3,594.82 ± 1.23 ms | **139.45** *(139.45 ± 0.04)* | 3,664.36 ± 1.09 ms |

*(Single-GPU plain decode `142.28 tok/s` beats TensorFold's `140.0 tok/s` C1 baseline at `18.96 GiB` vs `31.1 GB` VRAM; 2× TP hits `9,605.80 tok/s` median at `pp2048/tg512`.)*

### 2C. All Three Qwen4 Quants — `1× R9700` vs `2× R9700 TP` Summary (5-Rep Medians, Post-Sprint-6)

*(Includes Sprint 5A/5B decode & interconnect wins plus Sprint 6 GPU-side MoE routing/epilogue, 4-warp WMMA GDN WY + `NW=8` scan, Layer-0-overlapped PLE_IO, native FP16-WMMA FlashAttention-2, fused HC up+pre-mix WMMA, and mega-fused prefill shared expert. All three quants exceed `7,000 tok/s` on 1× R9700 and `10,277–11,531 tok/s` on 2× R9700 TP!)*

| Quant | `1×` PP2048 / PP4096 / PP8192 / PP20480 | `2× TP` PP2048 / PP4096 / PP8192 / PP20480 / PP32768 | `1×` TG128 *(post-5A)* | `2× TP` TG128 *(post-5A)* | `1×` MTP (`K=5`, C++ Code) |
|---|---:|---:|---:|---:|---:|
| **`Q4_0_ROCMI4`** *(built-in MTP)* | **7,897 / 7,718 / 7,310 / 6,266** | **11,267 / 11,531 / 10,966 / 9,491 / 8,366** | **140.88** *(142.28 TG256)* | **139.87** | **251.39 tok/s** *(2× TP: **270.06**)* |
| **`Q4_T_ROCMFPX-ldlq-had256`** *(ext. `-md` MTP)* | **7,019 / 6,978 / 6,624 / 5,743** | **10,278 / 10,647 / 10,149 / 8,817 / 7,872** | **109.80** *(+10.3% vs 99.53)* | **105.97** *(+12.0% vs 94.66)* | **210.20 tok/s** *(verify `15.90 ms/rnd`, `-16.1%`)* |
| **`Q3_T_ROCMFPX-ldlq-had256`** *(ext. `-md` MTP)* | **7,089 / 7,003 / 6,650 / 5,764** | **10,393 / 10,641 / 10,168 / 8,886 / 7,890** | **112.66** *(+10.2% vs 102.26)* | **104.66** *(+11.8% vs 93.59)* | **204.82 tok/s** *(verify `15.75 ms/rnd`, `-13.0%`)* |

---

## 3. Speculative Decoding — All 7 Modes (5 Reps Each, `-n 256`, `Q4_0_ROCMI4`)

### 3A. Novel C++ Quicksort Generation (Zero-Repetition Prompt, Built-In `blk.40` MTP)

| Spec Mode | `1× R9700` Median tok/s *(± stdev)* | `1×` Speedup | `1×` Acc / Mean Len | `2× R9700 TP` Median tok/s *(± stdev)* | `2×` Speedup | `2×` Acc / Mean Len |
|---|---:|---:|---:|---:|---:|---:|
| `none` *(baseline)* | 141.23 ± 1.22 | 1.00× | — | 138.52 ± 0.78 | 1.00× | — |
| **`mtp`** (`K=5`) | **251.39 ± 0.03** | **1.78×** | 67.5% / 4.34 | **270.06 ± 0.08** | **1.95×** | **77.8% / 4.83** |
| **`mtp-greedy`** (`K=5`) | **251.33 ± 0.79** | **1.78×** | 67.5% / 4.34 | **268.35 ± 1.19** | **1.94×** | **77.8% / 4.83** |
| **`dspark`** | **208.92 ± 0.11** | **1.48×** | 46.9% / 4.64 | **227.40 ± 0.15** | **1.64×** | 54.7% / 5.33 |
| **`dflash2`** (`block=12`) | **206.58 ± 0.54** | **1.46×** | 46.7% / 4.57 | **229.97 ± 0.20** | **1.66×** | 55.6% / 5.33 |
| **`hybrid`** | **205.89 ± 0.12** | **1.46×** | 44.0% / 3.71 | **245.04 ± 0.24** | **1.77×** | 62.7% / 4.41 |
| **`dflash`** (`block=12`) | **202.66 ± 1.60** | **1.43×** | 45.3% / 4.49 | **226.83 ± 2.31** | **1.64×** | 54.3% / 5.33 |
| `ngram` *(negative ctrl)* | 127.92 ± 0.22 | 0.91× | 4.5% / 1.44 | 130.75 ± 0.38 | 0.94× | 7.9% / 1.95 |

*(Beats TensorFold's built-in MTP `217.8 tok/s` by **+15.4% on 1× R9700** and **+24.0% on 2× R9700 TP**. Note: TensorFold's `404.4 tok/s` requires a separate trained parallel block-diffusion DFlash2 drafter checkpoint, which is not present on disk.)*

### 3B. Realistic C++ Code Refactor / Copy-Edit Workload (`-n 256`, 5 Reps)

| Spec Mode | `1× R9700` Median tok/s *(± stdev)* | `1×` Speedup | Acc / Mean Len | `2× R9700 TP` Median tok/s *(± stdev)* | `2×` Speedup |
|---|---:|---:|---:|---:|---:|
| `none` *(baseline)* | 140.50 ± 1.08 | 1.00× | — | 138.60 ± 0.56 | 1.00× |
| **`dflash2` (`block=15`)** | **336.75 ± 4.46** | **2.40×** | **78.4% / 9.14** | — | — |
| **`mtp-greedy` (`K=5`)** | **327.16 ± 0.47** | **2.33×** | **95.5% / 5.69** | **315.39 ± 0.69** | **2.28×** |
| `mtp-greedy` (`K=12`) | **315.23 ± 2.68** | **2.24×** | 69.5% / 9.14 | — | — |
| `hybrid` | **228.20 ± 0.13** | **1.62×** | 36.1% / 4.57 | **230.46 ± 0.16** | **1.66×** |
| `ngram` | **222.37 ± 0.22** | **1.58×** | 31.5% / 5.37 | **225.76 ± 1.06** | **1.63×** |

---

## 4. Storage & Memory Offloading: Cold NVMe vs Warm LRU vs Tier-1 System RAM (5 Reps Each)

| Configuration (`Q4_0_ROCMI4`) | Active VRAM / Tier-1 RAM / Tier-2 SSD | Cache State | PP2048 Median *(TTFT)* | PP8192 Median *(TTFT)* | TG128 Median *(± stdev)* |
|---|---|---|---|---|---|
| `1× R9700` (`GPU[0]`) — NVMe PLE | `19.81 GiB` / `32 MiB` / `20.14 GiB` | **Cold NVMe** *(`DONTNEED`)* | 3,349.57 tok/s *(611.42 ± 9.14 ms)* | 4,317.12 tok/s *(1,897.56 ± 4.31 ms)* | **140.17 ± 0.04 tok/s** |
| `1× R9700` (`GPU[0]`) — NVMe PLE | `19.81 GiB` / `32 MiB` / `20.14 GiB` | **Warm LRU** *(Pinned RAM)* | **6,679.53 tok/s** *(306.61 ± 0.24 ms, **2.00×**)* | **6,163.24 tok/s** *(1,329.17 ± 0.55 ms, **1.43×**)* | **140.98 ± 0.41 tok/s** |
| Busy `GPU[1]` + **Tier-1 RAM Offload** | `16.18 GiB` / **`2.81 GiB`** / `20.14 GiB` | **Cold NVMe** + RAM DMA | 2,596.50 tok/s *(788.75 ± 3.42 ms)* | — | **70.54 ± 0.04 tok/s** |
| Busy `GPU[1]` + **Tier-1 RAM Offload** | `16.18 GiB` / **`2.81 GiB`** / `20.14 GiB` | **Warm LRU** + RAM DMA | **4,257.19 tok/s** *(481.07 ± 0.28 ms, **1.64×**)* | — | **70.70 ± 0.01 tok/s** |

---

## 5. OpenAI-Compatible `--server` Mode & Live `pi` Coding Agent Integration

Added a zero-dependency HTTP/1.1 + SSE OpenAI server directly inside `rocmfpx-engine` (`src/server.cpp`, `include/rocmfpx/server.hpp`) wired into `pi` (`~/.pi/agent/models.json`, provider `rocmfpx-local`):

- **Endpoints**: `/health`, `/v1/models`, `/v1/chat/completions` (both SSE `stream: true` and non-streaming).
- **Exact Qwen4 Chat & Tool Calling**: Implements the exact GGUF `tokenizer.chat_template` (`Reasoning effort is set to <effort>.`, `# Tools`, XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` plus JSON fallback, schema-aware JSON argument typing, UTF-8 safe streaming, `<think>...</think>` mapped to `reasoning_content`).
- **Full Sampling + MTP Speculative Decoding**: Greedy (`temperature: 0`) uses built-in/external MTP `K=5` spec decoding; sampled requests support `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, and stop strings.
- **Exact Multi-Turn KV + GDN + PLE Prefix Cache**: Live `pi` sessions preserve full KV, GDN recurrent `ssm_conv_state`/`ssm_state`, PLE conv state, and System+Tools checkpoints across turns:
  - **Live `pi` Test A (`qwen4-35b-a3b-rocmfpx:off`, `read` tool, greedy MTP)**: Turn 1 prefilled `14,056` tokens (`2,874 ms`, `4,891 tok/s` incl. checkpoint save) and emitted a valid `read` tool call at **`244.6 tok/s`**; Turn 2 hit **`14,013 / 14,156` cached tokens (99.0% cache hit!)** in **`77.3 ms`** and answered **`3.21`** at **`216.2 tok/s`**.
  - **Live `pi` Test B (`qwen4-35b-a3b-rocmfpx-sampled:low`, `bash` tool, `T=0.6` + `<think>`)**: Turn 1 (`13,865` tokens in `2,131 ms` = `6,506 tok/s` on 1× R9700) streamed `reasoning_content` + `bash` tool call; Turn 2 (`13,910 / 13,938` cached, **`56.8 ms`**) and Turn 3 (`13,993 / 14,021` cached, **`54.9 ms`**) returned the exact line count (`73 lines`).
- **Launch Helper**: `./start-server.sh` (defaults to `Q4_0_ROCMI4` on **`2× R9700 TP` (`--devices 0,1`)** at full **`1,048,576` (`--ctx native`)** with `--kv-type q8_0 --spec mtp-greedy --draft-len 5`, port `8095`; supports `--q4t`, `--q3t`, `--single`, `--dflash2`, `--f16-kv`).

---

## 6. Full Native 1,048,576 (1M) Context on `2× R9700 TP` (`Q8_0` KV + 128-Split Batched-`T` Split-KV)

`Qwen4-35B-A3B`'s native `context_length` in GGUF metadata is **`1,048,576` (1M tokens)** with `rope.freq_base = 10,000,000.0` and only **10 full-attention layers** (30 layers are constant-size GDN recurrent states). Implemented:
- **Per-32-element `Q8_0` KV Cache (`--kv-type q8_0`, auto-enabled at `ctx >= 262144`)**: `1.88×` smaller KV VRAM (`5.31 GiB` per GPU for 10 trunk layers at full 1M context + `1.06 GiB` Rank 0 MTP KV), exact FP64-phase RoPE up to 1M positions, zero-memset startup/reset, and on-the-fly `Q8_0 → FP16` LDS unpack inside our native RDNA4 FP16-WMMA FlashAttention-2 prefill kernel.
- **128-Split Batched-`T` Split-KV Decode & Spec-Verify Attention (`F16` & `Q8_0`)**: `NS=128` (`2` blocks/CU = `16` waves/CU on `2× TP`), `PT=16` cooperative KV tiles, tile-level block-wise softmax (`1` `O`-rescale per 16 keys), exact FP32 `Q × Q8_0 K` (zero `Q` quantization loss), and `TB=6` batched MTP `K=5` verification reading KV once across all 6 tokens (`TEST 7`: `F16 rel_L2=2.39e-04`, `Q8_0 rel_L2=5.85e-03`; WikiText-2 PPL parity `6.4182 ± 0.1883` vs `6.3951 ± 0.1873` F16).

### 6A. Full `1,048,576` Native Context VRAM Footprint (`2× R9700 TP`, `--batch 4096`, `MTP=ON`, `KV=Q8_0`)

| Quant | Context Loaded | `GPU[0]` VRAM *(incl. MTP)* | `GPU[1]` VRAM | Fits with Background `10.9 GiB` on `GPU[1]`? |
|---|---:|---:|---:|---|
| **`Q4_0_ROCMI4`** *(built-in MTP)* | **`1,048,576 / 1,048,576` (1M)** | **`19.01 GiB`** | **`16.77 GiB`** | **YES (`+4.2 GiB` headroom)** |
| **`Q4_T_ROCMFPX-ldlq-had256`** *(ext. `-md` MTP)* | **`1,048,576 / 1,048,576` (1M)** | **`19.30 GiB`** | **`17.06 GiB`** | **YES (`+3.9 GiB` headroom)** |

### 6B. `2× R9700 TP` Long-Context Prefill, Plain Decode, Spec Decode & Needle-In-A-Haystack (`ctx=1,048,576`, `KV=Q8_0`, `Q4_0_ROCMI4`)

| Context / Workload | Prefill Speed *(TTFT)* | Plain Decode (`TG128`) | Spec Decode (`MTP K=5` / `DFlash2`) | Exact Retrieval / Parity |
|---|---:|---:|---:|---|
| **PP2048 / TG128** *(3-rep median)* | **`10,384.7 tok/s`** *(197.2 ms)* | **`134.76 tok/s`** | — | Exact |
| **PP8192 / TG128** *(3-rep median)* | **`10,142.0 tok/s`** *(807.7 ms)* | **`131.59 tok/s`** | — | Exact |
| **PP32768 / TG128** *(3-rep median)* | **`7,886.4 tok/s`** *(4.16 s)* | **`119.09 tok/s`** | — | Exact |
| **PP65536 / TG128** *(3-rep median)* | **`6,111.4 tok/s`** *(10.72 s)* | **`105.54 tok/s`** | — | Exact |
| **PP131072 / TG128** *(3-rep median)* | **`4,176.1 tok/s`** *(31.39 s)* | **`87.31 tok/s`** *(±0.00)* | — | Exact |
| **PP262144 / TG128** *(1 rep)* | **`2,541.3 tok/s`** *(103.15 s)* | **`58.73 tok/s`** | — | Exact |
| **NIAH 41,338 tok** *(depth 25%)* | **`7,016.4 tok/s`** *(5.89 s)* | — | `129.1 tok/s` *(pre-`PT=16`)* | **PASS** (`ORION-7419-ZETA-32768`) |
| **NIAH 82,634 tok** *(depth 50%)* | **`5,340.1 tok/s`** *(15.47 s)* | — | `92.5 tok/s` *(pre-`PT=16`)* | **PASS** (`ORION-7550-ZETA-65536`) |
| **NIAH 165,285 tok** *(depth 25%)* | **`3,520.2 tok/s`** *(46.95 s)* | — | `45.8 tok/s` *(pre-`PT=16`)* | **PASS** (`ORION-7681-ZETA-131072`) |
| **NIAH 330,527 tok** *(depth 50%)* | **`2,095.7 tok/s`** *(157.72 s)* | — | `29.4 tok/s` *(pre-`PT=16`)* | **PASS** (`ORION-7812-ZETA-262144`) |
| **C++ Refactor (`-n 256`, 3-rep med)** | `4,311 tok/s` *(246 tok)* | — | **`302.05`** (`mtp-greedy` 93.3%) / **`327.53`** (`dflash2` peak **331.11**) | Exact |
| **Live `pi` (`14,056` tok, `read` tool)** | **`8,554 tok/s`** *(1.64 s; Turn 2 `75.3 ms` 99.0% cached)* | — | **`259.8 tok/s`** *(Turn 1)* / `206.0 tok/s` *(Turn 2)* | Exact (`3.21` & `73 lines`) |

---

## 7. Second Vendor Model Verification: OpenBMB `MiniCPM5-15B-A2.5B` (512K Native Context)

Added native `minicpm5_moe` support (separate full-attention `attn_gate.weight` sigmoid output gating, sigmoid + `exp_probs_b.bias` top-16 MoE routing with unbiased normalized `3.66×` scaling, mixed leading-dense + MoE TP sharding, Direct PCIe-P2P AllReduce + 2-GPU HIP Graphs for `hc=1`, GQA-16 `head_dim=128` Split-KV FlashAttention, and MiniCPM5 XML `<function name=...><param name=...>` tool-calling parser).

### 7A. Quality & Parity (`WikiText-2`, 32 chunks / 8,192 scored tokens)

| Quant | Disk Size | BPW | WikiText-2 PPL | ΔPPL vs BF16 | Greedy Parity vs Reference |
|---|---:|---:|---:|---:|---|
| **`MiniCPM5-15B-A2.5B-bf16.gguf`** *(GPU[1] + Tier-1 RAM)* | 28.0 GiB | 16.01 | **`10.9371 ± 0.3582`** | baseline | Reference |
| **`MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf`** *(ROCmTrellis + imatrix)* | **7.62 GiB** | **4.37** | **`11.2248 ± 0.3711`** | **`+0.2877` (+2.6%)** | **100% token-exact** (1× & 2× TP) |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4.gguf`** *(ROCmI4 + imatrix)* | **7.52 GiB** | **4.31** | `13.1827 ± 0.4548` | `+2.2456` (+20.5%) | **100% token-exact** (1× & 2× TP) |

### 7B. Throughput Scaling (`1× R9700` vs `2× R9700 TP`, 3-Rep Medians, Warm Cache)

| Variant & Devices | `PP512` Prefill / Decode | `PP2048` Prefill / Decode | `PP8192` Prefill / Decode | `PP32768` Prefill / Decode | VRAM / GPU |
|---|---:|---:|---:|---:|---:|
| **`Q4_T_ROCMFPX` (`2× TP`)** | **6,402.0 / 167.76 tok/s** | **7,554.9 / 162.58 tok/s** | **6,271.4 / 138.97 tok/s** | **3,553.5 / 88.28 tok/s** | 4.4–5.2 GiB |
| **`Q4_T_ROCMFPX` (`1×`)** | 3,897.3 / 141.56 tok/s | 4,469.5 / 115.66 tok/s | 3,617.5 / 115.84 tok/s | — | 8.3–8.8 GiB |
| **`Q4_0_ROCMI4` (`2× TP`)** | **6,991.5 / 202.71 tok/s** | **8,029.8 / 190.89 tok/s** | **6,578.3 / 161.33 tok/s** | **3,650.7 / 96.86 tok/s** (`117.58` @ 128 splits) | 4.3–5.1 GiB |
| **`Q4_0_ROCMI4` (`1×`)** | 4,337.7 / 164.24 tok/s | 4,823.0 / 156.64 tok/s | 3,828.7 / 131.87 tok/s | — | 8.2–8.7 GiB |
| **`Q4_0_ROCMI4` (`2× TP`, 512K Ctx)** | — | **7,796.4 tok/s** (`ctx=524288`, FP16 KV) | — | — | **11.4 / 11.3 GiB** |

---

## 8. `Qwen3.8-Flash-Next` (`125B-A6B + 51B N-Gram PLE + 4B MTP`, 256K Native Context)

Added native `qwen4exp` support for **Qwen3.8-Flash-Next** (48 layers: 12 × [3× GDN + 1× QSA GQA-12], 512 experts / 10 active + 1 shared with `d_ff_exp = 640`, 4-stream separate Gated Residual / HC with `lr = 320`, `50.35 GiB` NVMe SSD PLE table, `blk.48` MTP, and official **5-layer DFlash2** block-diffusion drafter with grouped dynamic causal convolutions, non-causal sliding-window attention, exact GPU `Top-16` over `248,320` vocab, and mmap'd low-rank bilinear `CandidateSelector`), native `Q2_0_ROCME8` / `Q2_0_ROCMFPX` / `Q6_0_ROCMFPX` Tile-16 preswizzled decode + WMMA prefill + fused Split-K HC + mega-fused shared-expert kernels, and multi-GPU TP sharded-LM-head `--ppl` evaluation.

### 8A. `Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors` (`82.70 GiB` Disk / `33.5 GiB` Active GPU Weights, 2× R9700 TP)

All `ROCmFPX-Engine` runs used `--devices 1,0 --ctx 8192 --batch 1024 --kv-type f16` (2-rep warm-cache medians; `100%` non-PLE VRAM-resident, `10.6 MiB` Host RAM, `50,354.2 MiB` Tier-2 NVMe SSD PLE) compared directly against `llama.cpp` (`ROCmFPX` branch `sync/upstream-20261208`) on the same dual-R9700 workstation and exact same `Q2_0_ROCME8` quant:

| Workload / Mode | `ROCmFPX-Engine` (Median / Peak) | `llama.cpp` ROCmFPX (`-sm layer` / `RCCL`) | Speedup vs `llama.cpp` | Mean Len / Draft / Verify | VRAM (`GPU[1]` / `GPU[0]`) |
|---|---:|---:|---:|---:|---:|
| **Prefill `PP512`** | **`3,151.6 tok/s`** *(162.5 ms TTFT)* | `1,316.2` / `1,500.0 tok/s` | **`2.10×–2.39×`** | — | `18.07 / 17.96 GiB` |
| **Prefill `PP2048`** | **`3,846.9 tok/s`** *(532.4 ms TTFT)* | `2,134.5` / `1,658.8 tok/s` | **`1.80×–2.32×`** | — | `18.07 / 17.96 GiB` |
| **Plain Decode (`--spec none`, TG128)** | **`72.19` / `72.81 tok/s`** | `45.13` / `44.11 tok/s` | **`1.61×–1.65×`** | `1.00` / — / `13.7 ms` | `18.07 / 17.96 GiB` |
| **Real DFlash2 (`B=4`, TG128)** | **`94.63` / `101.10 tok/s`** *(107.34 at 64 tok)* | — | — | `2.67–2.78` / `3.56 ms` / `21.3–25.6 ms` | `19.68 / 18.13 GiB` |
| **Real DFlash2 (`B=8`, TG128)** | **`95.80` / `99.12 tok/s`** | — | — | `3.12` / `3.90 ms` / `26.6 ms` | `19.91 / 18.36 GiB` |
| **Hybrid (`B=8`, DFlash2 + N-gram)** | **`136.02` / `136.56 tok/s` (`1.88×`)** | `62.81` (`mtp-I4`) – `67.78` (`mtp-Q8`) | **`2.01×–2.17×`** | **`4.74`** / **`3.48 ms`** / `29.2 ms` | `19.91 / 18.36 GiB` |
| **`blk.48` MTP (`K=4`, TG128)** | `44.47` / `45.71 tok/s` | `62.81 tok/s` (`d=3`) | — | `2.84` / `6.95 ms` / `54.2 ms` | `20.08 / 18.19 GiB` |
| **Live `--server` (`ctx=32768`, Hybrid `B=8`)** | **`119.00 tok/s`** *(warm HTTP `/v1/chat/completions`)* | — | — | `68.3 ms` prefill | `20.34 / 18.65 GiB` |

### 8B. Load-Time A/B (`rocmfpx_v1` Pre-Swizzled `.safetensors` vs `.gguf`, `82.70 GiB`, 2× TP)

| Container Format | Repack Throughput | 2× TP Load Time | Speedup |
|---|---:|---:|---:|
| **Pre-Swizzled `.safetensors` (`rocmfpx_v1`)** | `1,102 MB/s` (`76.9 s` one-time repack) | **`18.01 s`** *(warm OS cache: **10 s**)* | **`2.62×` faster** (**29.2 s saved**) |
| **Raw `.gguf`** *(CPU preswizzle on load)* | — | `47.22 s` | baseline |

### 8C. Quality & Self-Test Verification
- **WikiText-2 Perplexity (`--ppl wiki.test.raw --chunks 32`, 8,192 scored tokens, multi-GPU TP exact FP64 cross-entropy)**:
  - **`Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors`** (100% ROCmFPX mixed precision: `Q6_0_ROCMFPX` attn/ssm/hc_attn/embd/out + `Q4_0_ROCMI4` `ffn_down_exps`/shared experts/`hc_ffn` + `Q2_0_ROCME8` `ffn_gate/up_exps`): **`2.5958 ± 0.0553`** in `28.1 s` (**4.3× lower PPL** than pure 2.25-bit `Q2_0_ROCME8`, completely eliminating mid-`<think>` looping!).
  - **`Qwen3.8-Flash-Next-Q2_0_ROCME8.safetensors`** (pure 2.25-bit `Q2_0_ROCME8`): `11.1498 ± 0.3506` in `28.9 s`.
- **BF16 KLD Note**: Exact BF16 KL-divergence vs the `330 GiB` 8-shard BF16 reference (`235 GiB` non-PLE weights > `125 GiB` host RAM) has not been measured yet.
- **9-Test GPU Suite (`test-rocmfpx-engine`)**: `ALL PASS` (`[TEST 1]` `Q2_0_ROCME8` / `Q2_0_ROCMFPX` / `Q6_0_ROCMFPX` swiz+GEMV+WMMA, `[TEST 4]` Dual-GPU RCCL `33.61 GB/s`, `[TEST 8]` DFlash2 `HC_mean=0.00e+00`, `DynConv=9.54e-07`, `NonCausalAttn=1.50e-07`, `Top16(7x248320)=EXACT`, `[TEST 9]` Asymmetric TP MoE split + bit-exact `AMD_TILE16_SWIZ` dim-0 & dim-1 slicing).

### 8D. `Qwen3.8-Flash-Next-HYBRID-I4-E8.safetensors` (`94.00 GiB` Disk / `44.82 GiB` Active GPU, Asymmetric 2× R9700 TP)

With automatic **Asymmetric TP MoE Sharding** (`--tp-split auto`, 64-aligned per-layer Bresenham splits placing `~60.2%–61.5%` of MoE experts on `GPU[1]` and `~38.5%–39.8%` on `GPU[0]`), the full `44.82 GiB` `HYBRID-I4-E8` active weight footprint stays **100% VRAM-resident on dual R9700** (`10.6–20.6 MiB` Host RAM, zero GTT spill) alongside `~11 GiB` of host desktop VRAM on `GPU[0]` (where `llama.cpp` RCCL TP OOMs and falls back to layer-parallel):

| Workload / Mode (`HYBRID-I4-E8`, `Q8_0` KV) | `ROCmFPX-Engine` (2-Rep Median / Peak) | `llama.cpp` ROCmFPX (`-sm layer`; TP OOMs) | Speedup vs `llama.cpp` | TP-MoE Split / VRAM (`GPU[1]` / `GPU[0]`) |
|---|---:|---:|---:|---:|
| **Pre-Swizzled `.safetensors` Repack** (`94.00 GiB`) | **`1,178 MB/s`** (`81.72 s`), **`18.5 s`** Dual-TP load | — | — | `1,282` pre-swizzled tensors |
| **Prefill `PP512`** (`--batch 2048`) | **`3,071.34 tok/s`** *(166.70 ms TTFT)* | `1,232.3 tok/s` | **`2.49×`** | `61.5/38.5` (`29.40 / 19.59 GiB`) |
| **Prefill `PP2048`** (`--batch 2048`) | **`3,021.01 tok/s`** *(677.92 ms TTFT)* | `2,017.2 tok/s` | **`1.50×`** | `61.5/38.5` (`29.40 / 19.59 GiB`) |
| **Prefill `PP8192`** (`--batch 2048`) | **`1,515.56 tok/s`** *(5,405.3 ms TTFT)* | — | — | `61.5/38.5` (`29.40 / 19.59 GiB`) |
| **Plain Decode (`--spec none`, `TG128`)** | **`54.76` / `55.12 tok/s`** | `43.63 tok/s` (`44.53` Q8 KV) | **`1.25×`** | `61.5/38.5` (`29.40 / 19.59 GiB`) |
| **Real DFlash2 (`B=8`) + N-gram (`--spec hybrid`, full `<think>` + code, `ctx=32768`)** | **`74.28` / `74.58 tok/s`** (`mean_len=4.22`, 921 tok clean EOS) | `68.43 tok/s` (`mtp-Q8`, `mean_len=3.02`) | **`1.09×`** | `60.2/39.8` (`30.52 / 20.25 GiB`) |
| **WikiText-2 PPL (`32 chunks`, 8,192 tok)** | **`2.5958 ± 0.0553`** (`28.1 s`) | — | — | `61.5/38.5` (`28.88 / 19.15 GiB`) |

---

## 9. Single-R9700 Waves 1–4 Optimization & Continuous Batching Audit (`Qwen4-35B-A3B`, Stock 300 W TDP)

100% original MIT ROCmFPX formats & HIP kernels (`Q4_0_ROCMI4`, `Q4_T_ROCMFPX`, `AMD_TILE16_SWIZ`) verified on a single AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, 632 GB/s DRAM):

### 9A. Verification Gates
- **Register Spill Audit (`llvm-readelf --notes` on unbundled `gfx1201` fatbin)**: **`TOTAL_KERNELS=610 SPILLED=0`** (`0 B` private scratch across 100% of compiled `gfx1201` kernels).
- **Exact FP32 GDN State**: `ssm_state` and `ssm_conv_state` remain strictly FP32 (`63.1 MiB/slot`, lazily allocated on first slot use, `0 MiB` idle).
- **GPU Faults (`dmesg`)**: **`0`** amdgpu page faults / GPU resets across all Wave 1–4 sweeps.
- **Self-Test & Cross-Arch Build**: **`18 / 18 ALL PASS`** (`test-rocmfpx-engine`, incl. `[TEST 18]` 0-ULP batch-invariance across `B=1,5,16,24,32,63` for Linear, HC, GDN-BA, CompactMoE, FA F16/Q8, PagedFA, Batched Exact-FP32 GDN, and Batched PLE) + clean multi-target `hipcc` compile for `gfx1030` (RDNA2), `gfx1100` (RDNA3), and `gfx1151` (Strix Halo).

### 9B. Single-Stream Waves 1–3 (`1× R9700`, `Qwen4-35B-A3B-Q4_0_ROCMI4.safetensors`, `Q8_0` KV)

| Wave / Workload | Result | Notes |
|---|---:|---|
| **Wave 1 — Plain Decode (`C=1`, `pp128/tg128`)** | **`170.1–172.2 tok/s`** | `+22%` vs Sprint 6 (`140.9 tok/s`); fused `k_gdn_conv1d_step_t1_hd128` + `k_moe_shexp_down_q8_hc_combine_t1` |
| **Wave 2 — Cold Prefill (`PP4096`)** | **`12,302.9 tok/s`** | Native RDNA4 FP8-E4M3 WMMA prefill (`+59%` vs Sprint 6 `7,718 tok/s`) |
| **Wave 2 — Cold Prefill (`PP8192`)** | **`11,740.6 tok/s`** | `+60.6%` vs Sprint 6 (`7,310 tok/s`) |
| **Wave 2 — Cold Prefill (`PP16384`)** | **`10,688.6 tok/s`** | Exact FP32 GDN state preserved |
| **Wave 2 — Cold Prefill (`PP32768`)** | **`9,019.1 tok/s`** | `+64.4%` vs Sprint 6 (`5,484 tok/s`) |
| **Wave 3 — Spec Decode (`EDIT \| hybrid --ngram-m 31`)** | **`593.74 tok/s`** | 100% bit-exact 64-hex SHA-256 parity vs `none` |
| **Wave 3 — Spec Decode (`CODE \| mtp-greedy`)** | **`246.85 tok/s`** | 100% bit-exact 64-hex SHA-256 parity vs `none` |
| **Wave 3 — Spec Decode (`LONG \| mtp-greedy`)** | **`213.64 tok/s`** | **12/12 exact SHA-256** (`none == mtp-greedy == ngram == hybrid`, `--ngram-m 31`) |

### 9C. Wave 4 — Live HTTP/SSE Continuous Batching (`concurrency_audit.py` Audited)

- **`Qwen4-35B-A3B-Q4_0_ROCMI4.safetensors`** (`--parallel 64 --kv-type q8_0 --ctx 4096`, 63 distinct real prompts, `max_tokens=256`, `temperature=0`, `seed=42` -> **`CONCURRENCY: VALID`**):

| Concurrency | Streams Exact SHA-256 | Steady Decode Rate *(latest-first)* | Audited Agg Rate *(earliest-first)* | Per-Stream Mean | TTFT p50 / p99 | Peak VRAM (`1× R9700`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | **1 / 1** | `119.93 tok/s` | `119.93 tok/s` | `119.93 tok/s` | `40.3 / 40.3 ms` | `22.35 GiB` |
| **`C=8`** | **8 / 8** | `494.24 tok/s` | `461.38 tok/s` | `59.77 tok/s` | `191 / 329 ms` | `22.76 GiB` |
| **`C=16`** | **16 / 16** | `726.62 tok/s` | `654.30 tok/s` | `43.14 tok/s` | `356 / 649 ms` | `23.23 GiB` |
| **`C=32`** | **32 / 32** | `981.61 tok/s` | `850.90 tok/s` | `28.57 tok/s` | `683 / 1,296 ms` | `24.21 GiB` |
| **`C=48`** | **48 / 48** | `1,165.12 tok/s` | `982.54 tok/s` | `22.31 tok/s` | `1,013 / 1,962 ms` | `25.20 GiB` |
| **`C=63`** | **63 / 63** | **`1,292.99 tok/s`** *(GPU kernel sum: `1,414 tok/s`)* | **`1,072.59 tok/s`** | `18.71 tok/s` | `1,315 / 2,553 ms` | **`26.15 GiB`** *(5.71 GiB free)* |

- **`Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.safetensors`** (`--parallel 48 --kv-type q8_0 --ctx 4096`, 48 distinct real prompts, `max_tokens=128`, `temperature=0`, `seed=42` -> **`CONCURRENCY: VALID`**):

| Concurrency | Streams Exact SHA-256 | Steady Decode Rate *(latest-first)* | Audited Agg Rate *(earliest-first)* | Per-Stream Mean | TTFT p50 / p99 | Peak VRAM (`1× R9700`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | **1 / 1** | `100.88 tok/s` | `100.88 tok/s` | `100.88 tok/s` | `55.0 / 55.0 ms` | `22.16 GiB` |
| **`C=32`** | **32 / 32** | `598.31 tok/s` | `475.45 tok/s` | `16.67 tok/s` | `940 / 1,780 ms` | `24.07 GiB` |
| **`C=48`** | **48 / 48** | **`649.05 tok/s`** | **`503.96 tok/s`** | `11.91 tok/s` | `1,387 / 2,720 ms` | **`25.08 GiB`** *(6.78 GiB free)* |

- **Hardware Profiling (`rocprofv3` at `C=63`, `Q4_0_ROCMI4`)**:
  - `k_gdn_step_batched_hd128` (`30×`): `12.58–12.82 ms/step` = **`631 GB/s` (99.9% of R9700's 632 GB/s DRAM ceiling)** with exact FP32 recurrent state.
  - `k_moe_compact_gu_q8_rocmi4` + `k_moe_compact_down_q8_rocmi4` (`40×`): `17.24–17.83 ms/step` (**~95–100% DRAM+L3 ceiling**).
  - `k_wmma_i8_gemm_q6k_swiz_t64` (`407 MB lm_head`, 4-warp token-split × 4 M-tiles): `1.80 ms/step`.
  - `k_gemm_f32_lds_t16` (8-warp LDS-shared F32 router, `40×`): `0.85 ms/step` (down from `1.93 ms`).
  - `k_flash_attention_gqa_splitkv_paged<8, true>` + reduce + `k_rope_kv_store_paged` (`10×`): `0.84 ms/step` total.

---

### 9D. Wave 5 — Compact Trellis MoE, Zero-Shuffle `Q6_K` WMMA, 0-ULP Packed Multi-Prompt Prefill & Fused `C=1` GDN+Norm (`1× R9700`, Stock 300 W TDP)

100% original MIT ROCmFPX kernels & scheduler upgrades verified with:
- **Register Spill Audit (`llvm-readelf --notes` on unbundled `gfx1201` fatbin)**: **`TOTAL_KERNELS=618 SPILLED=0`** (`0 B` private scratch across all 618 compiled `gfx1201` kernels).
- **Self-Test Suite (`test-rocmfpx-engine`)**: **`18 / 18 ALL PASS`**, extended in `[TEST 18]` with `Q6K_M512`/`Q6K_M2048` and `Q4_T_ROCMFPX` CompactMoE 0-ULP batch-invariance checks (`B=1, 5, 16, 24, 32, 63`).
- **Cross-Arch Build**: clean `hipcc` compilation across `gfx1030` (RDNA2), `gfx1100` (RDNA3), and `gfx1151` (Strix Halo / RDNA3.5).
- **GPU Faults (`journalctl -k`)**: **`0`** amdgpu page faults / GPU resets.
- **Wave 5C `C=1` Plain Decode (`pp128/tg128`, 3-rep median)**: **`175.13 tok/s`** (peak `175.56 tok/s`, `+2.9 tok/s` over Wave 1 `172.2 tok/s`) via last-block fused Gated RMSNorm+Q8 inside `k_gdn_conv1d_step_t1_hd128` (`-30` launches/token), zero-LDS `k_moe_router_topk_f32_shexp_t1`, and `#pragma unroll 4` in `k_moe_shexp_down_q8_hc_combine_t1`.
- **Wave 5C Cold Prefill (`--batch 4096`, F16 KV)**: `PP4096 = 11,728.9 tok/s` · `PP8192 = 11,440.5 tok/s` · `PP16384 = 10,594.3 tok/s` · `PP32768 = 9,015.1 tok/s`.

#### Live HTTP/SSE Continuous Batching (`concurrency_audit.py` Audited, `max_tokens=256`, `temperature=0`, `seed=42`)

- **`Qwen4-35B-A3B-Q4_0_ROCMI4.safetensors`** (`--parallel 64 --kv-type q8_0 --ctx 4096`, 63 distinct real prompts -> **`CONCURRENCY: VALID`**, `168 / 168` exact 64-hex SHA-256):

| Concurrency | Streams Exact SHA-256 | Steady Decode Rate *(latest-first)* | Audited Agg Rate *(earliest-first)* | Per-Stream Mean | TTFT p50 / p99 | Peak VRAM (`1× R9700`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | **1 / 1** | `118.76 tok/s` | `118.76 tok/s` | `118.76 tok/s` | `46.6 / 46.6 ms` | `22.37 GiB` |
| **`C=8`** | **8 / 8** | `509.05 tok/s` | `501.84 tok/s` | `62.96 tok/s` | `146 / 204 ms` | `22.78 GiB` |
| **`C=16`** | **16 / 16** | `765.43 tok/s` | `734.05 tok/s` | `46.87 tok/s` | `313 / 382 ms` | `23.25 GiB` |
| **`C=32`** | **32 / 32** | `1,017.71 tok/s` | `945.30 tok/s` | `31.19 tok/s` | `426 / 755 ms` | `24.23 GiB` |
| **`C=48`** | **48 / 48** | `1,193.48 tok/s` | `1,088.87 tok/s` | `24.02 tok/s` | `669 / 1,130 ms` | `25.22 GiB` |
| **`C=63`** | **63 / 63** | **`1,327.90 tok/s`** *(+34.9 vs W4)* | **`1,196.95 tok/s`** *(+124.4 vs W4)* | `20.16 tok/s` | **`843 / 1,471 ms`** *(1.74× faster p99)* | **`26.15 GiB`** *(5.71 GiB free)* |

- **`Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.safetensors`** (`--parallel 48 --kv-type q8_0 --ctx 4096`, 48 distinct real prompts -> **`CONCURRENCY: VALID`**, `81 / 81` exact 64-hex SHA-256):

| Concurrency | Streams Exact SHA-256 | Steady Decode Rate *(latest-first)* | Audited Agg Rate *(earliest-first)* | Per-Stream Mean | TTFT p50 / p99 | Peak VRAM (`1× R9700`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | **1 / 1** | `87.94 tok/s` | `87.94 tok/s` | `87.94 tok/s` | `52.2 / 52.2 ms` | `22.18 GiB` |
| **`C=32`** | **32 / 32** | **`856.71 tok/s`** *(+43.2% vs W4)* | **`795.10 tok/s`** *(+67.2% vs W4)* | `25.82 tok/s` | **`528 / 908 ms`** *(1.96× faster p99)* | `24.09 GiB` |
| **`C=48`** | **48 / 48** | **`1,034.78 tok/s`** *(+59.4% vs W4)* | **`943.23 tok/s`** *(+87.2% vs W4)* | **`20.64 tok/s`** | **`748 / 1,324 ms`** *(2.05× faster p99)* | **`25.08 GiB`** *(6.78 GiB free)* |

- **Additional Multi-Quant & Multi-Architecture Batching Checks (`--bench-concurrency`, `pp=64, tg=128`, `1× R9700`)**:
  - **`Qwen4-35B-A3B-Q3_T_ROCMFPX-ldlq-had256`** (`--parallel 48`, `Q8_0` KV): `C=48` steady decode **`844.97 tok/s`** (`WallAgg 661.23 tok/s`, `21.10 GiB` VRAM, **`Parity(0=EXACT, last=EXACT)`**).
  - **`MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX`** (standard GQA + 160E/16A MoE, `--parallel 16`, F16 KV): `C=16` steady decode **`772.91 tok/s`** (`WallAgg 687.53 tok/s`, `11.32 GiB` VRAM, **`Parity(0=EXACT, last=EXACT)`**).

---

### 9E. Wave 6 — Full-Batch Paged HIP Graphs, Zero-Spill FP8-E4M3 FA2 Prefill, Universal Paged MLA/Gemma-4, Hybrid Solo-Spec, `2× TP` Continuous Batching & `ROCmFPX Studio v2`

100% original MIT ROCmFPX kernels & runtime verified with:
- **Register Spill Audit (`llvm-readelf --notes` on unbundled `gfx1201` fatbin)**: **`TOTAL_KERNELS=659 SPILLED=0`** (`MAX_VGPR=237`, `MAX_SGPR=107`, `0 B` private scratch across 100% of compiled `gfx1201` kernels).
- **Cross-Arch Compilation**: Clean `hipcc` compilation across `gfx1030` (RDNA2), `gfx1100` (RDNA3), `gfx1151` (Strix Halo / RDNA3.5), and `gfx1201` (RDNA4).
- **Self-Test Suite (`test-rocmfpx-engine`)**: **`18 / 18 ALL PASS`**, with `[TEST 18]` extended to cover 0-ULP batch-invariance across `PagedMLA` (+ preswizzled `Q8_0` `W_kv_b`), `PagedGemma4` (`D=512`, `K=V`, `v_norm`, `SWA=64`, `softcap=50`), `Q2_0_ROCME8` / `GeGLU` CompactMoE, and `BF16` MoE routers (`M=128`, explicit `fmaf` preventing FP-contraction drift).
- **GPU Faults (`journalctl -k`)**: **`0`** amdgpu page faults / ring timeouts / GPU resets.

#### Wave 6A — Full-Batch Paged HIP Graphs (`B=1..64`) Live HTTP/SSE Audit (`Qwen4-35B-A3B-Q4_0_ROCMI4`, `1× R9700`, `ctx=16384`, `Q8_0` KV, 63 Distinct Prompts, `max_tokens=64`, `concurrency_audit.py`)
- **`CONCURRENCY: VALID`** (`knee: C=63`, `160 / 160` exact 64-hex SHA-256 match vs solo `C=1`):
  - `C=1`: **`120.32 tok/s`** | TTFT `p50=22 ms / p99=22 ms`
  - `C=16`: **`734.92 tok/s`** (`51.43 tok/s`/stream) | TTFT `p50=169 ms / p99=174 ms`
  - `C=32`: **`925.89 tok/s`** (`32.34 tok/s`/stream) | TTFT `p50=211 ms / p99=317 ms`
  - `C=48`: **`1,058.26 tok/s`** (`24.68 tok/s`/stream) | TTFT `p50=383 ms / p99=463 ms`
  - `C=63`: **`1,142.84 tok/s`** (`20.46 tok/s`/stream) | TTFT `p50=384 ms / p99=603 ms`
- Built-in `--bench-concurrency 16,32,48,63`: `C=16: 752.95`, `C=32: 975.82`, `C=48: 1,150.61`, `C=63: 1,255.95 tok/s` (`Parity(0=EXACT, last=EXACT)`).

#### Wave 6B — Zero-Spill L3-Hot RDNA4 FP8-E4M3 WMMA FA2 Prefill (`k_fa2_wmma_fp8_d256`, `Qwen4-35B-A3B-Q4_0_ROCMI4`, `1× R9700`, `--batch 4096`)
- **Quality Gate (8,192 tokens)**: FP16 FA2 `PPL = 5.1498` (`9,441.5 ms`) vs FP8-E4M3 FA2 **`PPL = 5.1330`** (`7,967.7 ms`, **`1.185×` faster** & lower perplexity, `0 B` spills).
- **Long-Context Prefill**: `PP8192 = 11,562.83 tok/s` · `PP16384 = 10,808.65 tok/s` · **`PP32768 (F16 KV) = 9,433.64 tok/s`** (`+419 tok/s`) · **`PP32768 (Q8_0 KV) = 9,450.28 tok/s`** (`+1,161 tok/s`).

#### Wave 6D + 6E — Universal Paged MLA / Gemma-4 + Hybrid Solo-Spec (`--parallel > 1 --spec ngram`) + `2× R9700 TP` Continuous Batching
| Model & Config | `C=1` Solo-Spec *(vs Plain)* | Concurrent DecodeAgg *(WallAgg)* | Bit-Exact Parity |
|---|---:|---:|---|
| **`GLM-4.7-Flash-Q4_0_ROCMI4`** (`1× R9700`, Paged MLA, `--parallel 16/32 --spec ngram`) | **`207.35 tok/s`** *(**2.83×** vs 73.25)* | `C=16`: **`418.21`** (`389.22`) · `C=32`: **`531.42 tok/s`** | **Parity(0=EXACT, last=EXACT)** |
| **`Gemma-4-26B-A4B-it-Q4_0_ROCMI4`** (`1× R9700`, Paged SWA+Global `D=512`, `--parallel 16 --spec ngram`) | **`192.47 tok/s`** *(**2.78×** vs 69.23)* | `C=16`: **`564.43 tok/s`** (`509.33`) | **Parity(0=EXACT, last=EXACT)** |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4`** (`1× R9700`, `--parallel 16 --spec ngram`) | **`276.67 tok/s`** *(**2.61×** vs 106.09)* | `C=16`: **`831.24 tok/s`** | **Parity(0=EXACT, last=EXACT)** |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4`** (`2× R9700 TP`, `--devices 0,1 --parallel 16 --spec ngram`) | — | `C=16`: **`946.12 tok/s`** (`864.06`) | **Parity(0=EXACT, last=EXACT)** |

#### `ROCmFPX Studio v2` End-to-End Verification (`1× R9700`, Live HTTP)
- Verified `GET /` (zero-dependency HTML + `node --check` validated JS), `GET /api/status` (batch slots, Paged KV pages/tokens, lazy FP32 state, dual throughput sparkline fields), `GET /api/gpus`, `GET /api/jobs`, `POST /api/bench/quick` (in-process `PP64 = 2,858.9 tok/s | TG32 = 228.13 tok/s`), and **`POST /api/model/load` live VRAM hot-swap** (`MiniCPM5-15B` -> `GLM-4.7-Flash` in **`1.0 s`** with clean request drain, refreshed Jinja2 template profile, and verified post-swap `/v1/chat/completions`).

---

### 9F. Waves 7–9 — `2× R9700 TP` Concurrent Speculative Serving (`DFlash2` + Lossless Block Verification + Zero-Spill Kernel Overhaul, BetterBench v1.0)

100% original MIT ROCmFPX kernels & serving architecture on **`2× AMD Radeon AI PRO R9700`** (`gfx1201`, stock 300 W TDP, PCIe Gen5 P2P=ON):
- **Core Waves 7–9 Upgrades**:
  - **Concurrent Multi-Stream Speculative Decoding (`C = 1..16`)**: Dual-GPU split `DFlash2` block-diffusion drafting (`dual_body_graph` / `dual_lm_graph` / `dual_inj_graph` with fused `L.w_qkv` + zero-copy `L.w_kv` stride), overlapped async `commit_stream` + HIP-graphed `commit_graph_exec[C][S]` state commit (`ev_verify_done`/`ev_commit_done`), and lossless Sun et al. **Block Verification** (`rocmfpx::verify_block_exact` in `src/speculative.cpp`, verified in `[TEST 19]`).
  - **Zero-LDS Direct-K4 Exact-FP32 MoE Router GEMM (`k_gemm_f32_tn_k4<8/16/32>`)**: `#pragma unroll 4` -> `24 / 32 / 48` VGPRs (`0 B` spills), eliminating 4-way LDS bank conflicts & 2× weight reads while preserving 0-ULP batch-invariance across `T = 1..128`.
  - **CompactMoE & P2P Fusion**: 128-row zero-LDS-reduction `k_moe_compact_down_128_q8_rocmi4`, zero-LDS direct L1 `k_moe_compact_gu_q8_rocmi4` + IEEE-strict non-reassociable VGPR reduction/activation barriers (`dev_fadd_strict` / `dev_fmul_strict`) guaranteeing 0-ULP bit-exact `cnt == 1` vs `cnt > 1` invariance under `-ffast-math`, and vectorized `float4` register-direct MoE reduction + immediate PCIe posted-write push (`k_p2p_moe_reduce_push_hc_combine_norm_q8`).
  - **Parallel Multi-Segment Packed GDN Prefill & Unified Short-Prefill Dispatch**: `launch_gdn_packed_prefill` (`k_ssm_conv1d_silu_packed_d4` + `k_gdn_step_packed_hd128`) packing all `len <= 256` burst segments into 2 kernel launches, plus unified `T <= 128` Q8 / `T >= 129` FP8 dispatch eliminating the `+1.41 ms` cliff at `T = 65..128`.
- **Engineering Audit Gates (All Verified on Final Committed Binary)**:
  - **Register Spill Audit (`gfx1201`)**: **`TOTAL=739 SPILLED=0`** (`0 B` private scratch across 100% of compiled kernels).
  - **Cross-Arch Build**: Clean `hipcc` compilation across `gfx1030` (RDNA2), `gfx1100` (RDNA3), `gfx1151` (Strix Halo / RDNA3.5), and `gfx1201` (RDNA4).
  - **Self-Test Suite (`test-rocmfpx-engine`)**: **`19 / 19 ALL PASS`** — `[TEST 18]` extended with Qwen4-scale (`2048×512`, `E=256`, `B=17, 64, 128`) non-power-of-2 per-expert scale & skewed `c_e > 16` repeated-run 0-ULP invariance for both `Q4_0_ROCMI4` and `HYBRID-I4-E8`, plus `[TEST 19]` lossless Block Verification (`Joint3_TV = 0.00640 < 0.010` over 200K Monte Carlo trials, `MeanAcc = 2.0294 vs 1.8539`, `Edge = 1`).
  - **Exact Parity & Clean Teardown (`ROCMFPX_EXACT_PARITY=1`, `2× R9700 TP`, HIP Graphs ON)**:
    - `DFlash2` (`--spec hybrid`, `--bench-concurrency 1,4,8 128 128`): `C=1`, `C=4`, `C=8` all **`Parity(0=EXACT, last=EXACT)`**, exit code **`0`**.
    - `--spec ngram` (`S <= 16` HIP graphs, `--bench-concurrency 1,4,8 128 64`): `C=1`, `C=4`, `C=8` all **`Parity(0=EXACT, last=EXACT)`**, exit code **`0`**.
  - **WebUI JS Syntax & GPU Faults**: `node --check` clean on `include/rocmfpx/webui.hpp`; **`0`** `amdgpu` GPU faults / resets (`journalctl -k`); clean `SIGTERM` server teardown exit code **`0`** after 376 live HTTP/SSE requests.

#### Unified `BetterBench v1.0` Results (`Qwen4-35B-A3B-HYBRID-I4-E8.safetensors` + `DFlash2`, `2× R9700 TP`)
- **Single Server Config**: `--devices 0,1 --parallel tp --spec hybrid --parallel-slots 16 --ctx 32768 --batch 4096 --server --no-webui`
- **Checkpoint Composition**: `33.41 GiB` total (`5.09 bpw` across `56.38B` total params: `13.11 GiB` / `3.14 bpw` on the `35.88B` core + `20.27 GiB` / `8.50 bpw` `Q8_0` NVMe PLE table)
- **Sampling & Protocol**: `temp = 0.7`, `top_p = 0.95`, `top_k = 20`, cold nonce prefix cache, 3 warmup + 5 measured passes per category, 48 requests per concurrency level

| Single-Stream Category (`C = 1`, 5 passes) | TTFT p50 (ms) | Update p50 (ms) | Update p99 (ms) | Tok/Update | Decode Median (tok/s) |
|---|---:|---:|---:|---:|---:|
| `json` | 28.0 | 10.0 | 11.3 | 4.37 | **442.4** |
| `math` | 27.8 | 10.1 | 11.2 | 4.19 | **415.7** |
| `code` | 27.3 | 10.1 | 11.2 | 3.34 | **381.1** |
| `file_edit` | 32.8 | 10.1 | 11.3 | 3.93 | **361.5** |
| `summarization` | 34.5 | 10.1 | 11.2 | 3.23 | **330.4** |
| `reasoning` | 28.2 | 10.1 | 11.0 | 2.74 | **324.2** |
| `prose` | 25.5 | 10.1 | 11.0 | 2.43 | **244.9** |
| `chat` | 32.3 | 10.0 | 13.3 | 2.55 | **239.8** |
| **Weighted Combined (BetterBench formula)** | **29.0** | **10.1** | **11.1** | — | **351.4** |

| Prefill Target Depth (2 warmup + 8 runs, cold nonce) | Prompt Tokens (med) | TTFT p50 (ms) | PP 1% Low (tok/s) | PP Median (tok/s) | PP 99% High (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **2,000** | 1,534 | 93.7 | 16,175.9 | **16,374.7** | 16,447.2 |
| **8,000** | 5,936 | 327.2 | 18,076.1 | **18,133.0** | 18,192.2 |
| **16,000** | 11,794 | 648.7 | 18,161.6 | **18,188.7** | 18,216.8 |
| **32,000** | 23,494 | 1,381.7 | 16,851.2 | **16,997.3** | 17,021.6 |

| Concurrency Level (48 reqs/level, cold nonce) | Completed | Aggregate (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | Per-Req Decode Median (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **C = 1** | 48 / 48 | **316.9** | 28.4 | 41.7 | 353.4 |
| **C = 2** | 48 / 48 | **508.7** | 37.6 | 50.5 | 272.3 |
| **C = 4** | 48 / 48 | **730.8** | 40.6 | 91.2 | 208.1 |
| **C = 8** | 48 / 48 | **965.3** | 46.6 | 127.3 | 147.4 |

*(Note: 3 immediate back-to-back follow-up standalone `C = 8` sweeps on the same warm server at `temp = 0.7` measured `937.5`, `935.0`, and `949.8 tok/s` with `TTFT p50 = 45.6–46.3 ms`, reflecting stochastic speculative acceptance and sustained-load variance around ~935–975 tok/s.)*

---

### 9G. Wave 10 — Dual-R9700 Round-Latency & Speculative Serving Overhaul (Unified 15-Pass `BetterBench v1.0`)

100% original MIT ROCmFPX kernels & serving runtime optimizations on **`2× AMD Radeon AI PRO R9700`** (`gfx1201`, stock 300 W TDP, PCIe Gen5 P2P=ON), cutting unified `C=1` speculative round latency from **`10.08 ms` -> `8.44–8.50 ms` (`-1.64 ms/round`, `+19.4%` hardware cadence speedup)** while pushing `C=8` concurrent throughput to **`999.0 tok/s`**:

- **Core Wave 10 Kernel & Runtime Upgrades**:
  - **Shared-Expert Q8 Fusion & Parallel 65-Block Router**: Fused `k_moe_shexp_gate_up_to_q8` (`38.4 -> 24.6 µs`), `k_moe_shexp_down_q8` (`21.3 -> 17.4 µs`), and coalesced `scope:SCOPE_DEV` GL2-coherent 65-block parallel F32 router `k_moe_router_topk_f32_shexp_tn<8/16>` (`17.5 -> 11.1 µs`, Block 64 computes shared-expert gate in parallel, interleaved 4-row warp reduction).
  - **Zero-LDS Swizzled INT8-WMMA & Self-Reducing HC Mix**: Zero-LDS `k_wmma_i8_gemm_swiz_t16<WTYPE, NW>` (`lm_head` `281.9 -> 238.4 µs`), 2-tile-per-block `k_wmma_i8_gemm_swiz_k4_m2_t16<WTYPE>` eliminating the 32-CU tail wave at `M = 4096..8192`, 1-kernel self-reducing `k_wmma_i8_hc_down_silu_q8_t16` eliminating 80 `k_hc_splitk_reduce_silu_q8` launches/round (`-0.24 ms/round`), and fused `k_gdn_ba_gates_fused_wmma_t16` (`3.2 µs`).
  - **Fused Attention QKV Concat, Direct Q8 & Symmetric P2P**: Concatenated full-attention `[w_q; w_k; w_v]` into `lw.w_qkv` (`30 -> 10` GEMMs/round) with strided `k_rope_kv_store_paged` / `k_flash_attention_split_reduce_n` and `want_attn_q8` on `2× TP` (`-10` quantize launches/round), plus `k_p2p_push_q8`, symmetric `p2p_direct_q8` in `dflash2_draft_paged`, and `k_p2p_push_hc_combine_norm_q8_par4` / `par4_b256`.
  - **DFlash2 Draft Acceleration & Zero-LDS Top-K**: Batched Q4 word loads in `k_wmma_i8_gate_up_silu_q8_t16<0>` (`45.5 -> 35.3 µs`, `-22.4%`), hybrid `MLP-Q4` default (`Q4_0_ROCMI4` MLP + `Q8_0` attention/conv/selector, zero acceptance loss vs full `Q8_0`; opt-out via `ROCMFPX_DFLASH2_Q8=1`), and zero-barrier single-Wave32 `k_topk_f32_final_w32<16/20>`.
  - **2-Barrier Batched Spec Conv1D & 4-Way Interleaved Exact-FP32 GDN**: Batched `S <= 8` `k_ssm_conv1d_silu_l2norm_batched_spec` (2 barriers instead of 16) with unified IEEE-strict `dev_fmul_strict` + `dev_l2_inv4_strict` across all five Conv1D+L2-norm kernels (0-ULP immune to `-ffast-math` reassociation & FMA contraction), plus 4-way interleaved warp reductions in `k_gdn_step_batched_spec_hd128` and `k_gdn_commit_spec_hd128`.
- **All Six Engineering Audit Gates (Exact Final Binary Verified, Zero Waivers)**:
  - **Gate 1 (Clean Build)**: `BUILD_WARNINGS=0` across `rocmfpx-engine`, `rocmfpx-quantize`, `test-rocmfpx-engine`.
  - **Gate 2 (Self-Tests)**: **`19 / 19 ALL PASS`** (`[TEST 18]` `W7Spec=1` 0-ULP exact, `[TEST 19]` lossless Block Verification exact).
  - **Gate 3 (Register Spill Audit, `gfx1201`)**: **`TOTAL_KERNELS=759 PRIVATE_SPILLED=0`** (`0 B` private scratch across 100% of compiled kernels).
  - **Gate 4 (Cross-Arch Compilation)**: `CROSS_ARCH_OK WARNINGS=0` across `gfx1030` (RDNA2), `gfx1100` (RDNA3), and `gfx1151` (Strix Halo / RDNA3.5).
  - **Gate 5 (WebUI JS Syntax)**: `node --check` clean on `include/rocmfpx/webui.hpp`.
  - **Gate 6 (Live `ROCMFPX_EXACT_PARITY=1` + GPU Faults)**: `2× R9700 TP`, HIP Graphs ON, `--spec hybrid` (`DFlash2`), `--bench-concurrency 1,4,8 128 64` -> `C=1`, `C=4`, `C=8` all **`Parity(0=EXACT, last=EXACT)`**, exit code **`0`**, `AMDGPU_FAULTS=0`.

#### Unified 15-Pass `BetterBench v1.0` Results (`Qwen4-35B-A3B-HYBRID-I4-E8.safetensors` + `DFlash2`, `2× R9700 TP`)
- **Single Server Config (Zero Env Vars)**: `--devices 0,1 --parallel tp --spec hybrid --parallel-slots 16 --ctx 32768 --batch 4096 --alias Qwen4-35B-A3B --server --no-webui`
- **Sampling & Protocol**: `temp = 0.7`, `top_p = 0.95`, `top_k = 20`, cold nonce prefix cache, 3 warmup + **15 measured passes/category** (120 single-stream runs), 2 warmup + 8 prefill runs/depth, 48 requests/concurrency level (**344 total measured requests** in one continuous server run)

| Single-Stream Category (`C = 1`, 15 passes/cat) | TTFT p50 (ms) | Update p50 (ms) | Update p99 (ms) | Tok/Update | Decode Median (tok/s) | ±IQR |
|---|---:|---:|---:|---:|---:|---:|
| `json` | 28.2 | 8.4 | 10.4 | 4.21 | **526.1** | 46.2 |
| `math` | 22.8 | 8.5 | 10.4 | 4.37 | **510.4** | 44.3 |
| `code` | 27.6 | 8.5 | 10.3 | 3.21 | **419.8** | 66.9 |
| `summarization` | 33.9 | 8.5 | 10.5 | 3.02 | **392.9** | 112.8 |
| `file_edit` | 32.9 | 8.5 | 10.5 | 3.42 | **385.9** | 46.9 |
| `chat` | 31.3 | 8.4 | 10.2 | 2.78 | **328.9** | 93.5 |
| `prose` | 28.3 | 8.5 | 10.2 | 2.53 | **309.5** | 48.6 |
| `reasoning` | 28.0 | 8.5 | 10.2 | 2.59 | **290.4** | 137.4 |
| **Weighted Combined (BetterBench formula)** | **29.0** | **8.5** | **10.3** | — | **387.3** | — |

| Prefill Target Depth (2 warmup + 8 runs, cold nonce) | Prompt Tokens (med) | TTFT p50 (ms) | PP 1% Low (tok/s) | PP Median (tok/s) | PP 99% High (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **2,000** | 1,539 | 95.6 | 16,074.3 | **16,180.4** | 16,231.8 |
| **8,000** | 5,930 | 329.2 | 17,989.5 | **18,027.5** | 18,131.9 |
| **16,000** | 11,822 | 651.6 | 18,108.4 | **18,128.5** | 18,156.7 |
| **32,000** | 23,608 | 1,402.4 | 16,803.9 | **16,845.9** | 16,994.2 |

| Concurrency Level (48 reqs/level, cold nonce) | Completed | Aggregate (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | Per-Req Decode Median (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **C = 1** | 48 / 48 | **392.1** | 28.5 | 41.4 | **432.7** |
| **C = 2** | 48 / 48 | **556.2** | 36.8 | 67.4 | **324.5** |
| **C = 4** | 48 / 48 | **792.7** | 39.9 | 57.1 | **223.6** |
| **C = 8** | 48 / 48 | **999.0** | 45.1 | 84.4 | **152.9** |

*(Companion 5-pass unified run on the identical server config measured: Combined decode **`395.6 tok/s`** [`math 575.3`, `json 464.4`, `summarization 452.3`, `code 422.9`], Update p50/p99 **`8.4 / 10.3 ms`**, Cold Prefill `8K: 18,157.8` / `16K: 18,230.6` / `32K: 17,016.3 tok/s`, and Concurrency `C=1: 372.2` [`420.0` per-req med] · `C=2: 553.6` · `C=4: 792.8` · `C=8: 983.0 tok/s`.)*








---

### 10. `NemoChonk-Nano-95B-A7B-Preview` Bringup & Benchmarks (`2× R9700 TP=2`, 100% VRAM)

Native **`rocmfpx_v1`** pre-swizzled (`AMD_TILE16_SWIZ`) implementation of **[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active hybrid MoE: `40` blocks — `32×` Gated Delta Product `H=3` + `8×` DSA Sparse MQA top-`2048` + `4×` Dense ClampedReLU² + `28×` Latent Shortcut `512E/10A` lossless OCP `MXFP4` MoE + built-in 3-step MTP + Tekken v15 `262,144` vocab), published as a 2-shard (`< 28 GB`/shard, `51.40 GiB` total) package at [`clownz/NemoChonk-Nano-95B-A7B-ROCmFPX`](https://huggingface.co/clownz/NemoChonk-Nano-95B-A7B-ROCmFPX).

- **Engineering Audit Gates:**
  - **Clean Build:** `0` compiler warnings across `rocmfpx-engine`, `rocmfpx-quantize`, `test-rocmfpx-engine`.
  - **Register Spill Audit (`gfx1201`):** `1,071 / 1,071` compiled kernels at **`0 B` private scratch** (`32 / 32` NemoChonk kernels in `src/kernels_nemochonk.hip` at `0 B`).
  - **Self-Test Suite (`test-rocmfpx-engine`):** **`24 / 24 ALL PASS`** (including `[TEST 24]` WideRes, ClampedReLU², GDP `H=3` + rollback, 4-pass MSB Radix Top-K exact set, 8-warp Split-K Flash-MQA, `v_perm_b32` MXFP4 MoE std & Phase-5 parity, and Tekken v15 tokenizer round-trip).
  - **Layer-by-Layer FP64 Oracle Parity** (raw BF16 + OCP `MXFP4` weights on `[INST]What is the capital of France?[/INST]`):
    - `H_B00`: `cos = 0.999969`, `relL2 = 0.00793`
    - `H_B03` (first DSA Sparse MQA): `cos = 0.999972`, `relL2 = 0.00747`
    - `H_B04` (first `512E/10A` MXFP4 MoE): `cos = 0.999969`, `relL2 = 0.00794`
    - `H_B39`: `cos = 0.999792`, `relL2 = 0.02045`
    - `final_norm`: `cos = 0.999704` · `last_logits` (`262,144` vocab): `cos = 0.999379` (top-8 tokens in exact rank order; `#1 '[THINK]' 26.718` vs oracle `26.699`)
  - **Lossless Speculative Parity (`ROCMFPX_EXACT_PARITY=1`):** `spec=none == spec=mtp == spec=dflash2 == spec=hybrid` — **100% bit-identical SHA-256** (`3e98d1350991c0d1`).

#### Core Throughput & Live OpenAI Server Benchmarks (`2× R9700 TP=2`, 100% VRAM)

| Benchmark / Mode (`2× R9700 TP=2`, `0` RAM / `0` SSD Offload) | Greedy (`T=0`) | Mistral 5 Live (`T=1.0, min_p=0.005`) | Notes |
|---|---:|---:|---|
| Plain Decode (`pp=64`, `--spec none`) | **`98.5 tok/s`** | — | `10.15 ms/tok` |
| Plain Decode @ 4K Context (sparse top-`2048`) | **`83.0 tok/s`** | — | 8-warp zero-barrier Split-K Flash-MQA + MSB Radix Top-K |
| Cold Prefill (`pp=64` / `pp=4096`) | **`1,175` / `1,638 tok/s`** | — | `54.5 ms` / `2.50 s` TTFT |
| Built-In 3-Step MTP (`--spec mtp` / `hybrid`) | **`154.1` / `162.0 tok/s`** | — | `mean_len = 2.63–2.88 tok/rd` |
| External DFlash2 (`B=8`, Python+Thinking CLI) | **`180.9 tok/s`** | — | `mean_len = 3.56 tok/rd` (`draft 3.30 ms`, `verify 15.95 ms`) |
| Live Server (`128K` ctx, `DFlash2 B=8`): Parallel Tool Calling | **`267.1 tok/s`** | **`261.2 tok/s`** | Structured `[TOOL_CALLS]name[ARGS]{...}` JSON |
| Live Server (`128K` ctx, `DFlash2 B=8`): SQL Window Functions | **`166.6 tok/s`** | **`154.0 tok/s`** | `TTFT = 31.0 ms` |
| Live Server (`128K` ctx, `DFlash2 B=8`): Math Reasoning (`low`) | **`164.9 tok/s`** | **`161.3 tok/s`** | `[THINK]`/`[/THINK]` → `reasoning_content` |
| Live Server (`128K` ctx, `DFlash2 B=8`): Python LRU (`low`) | **`140.3 tok/s`** | **`119.2 tok/s`** | Full thread-safe `OrderedDict` |
| Live Server (`128K` ctx, `DFlash2 B=8`): Prose (`no-think`) | **`83.8 tok/s`** | **`82.8 tok/s`** | `TTFT = 27.7 ms` |
| **Live Server 5-Domain Mean (`DFlash2 B=8`, `128K` ctx)** | **`164.6 tok/s`** | **`155.7 tok/s`** | Multi-turn prefix cache (`386` tok): `10.3×` faster TTFT (`23.5 ms` vs `241.7 ms`) |

- **VRAM Residency (`2× R9700`):** `--ctx 8192` + MTP = `28.48 / 28.56 GiB` (`~10.3 s` load); `--ctx 65536` + DFlash2 = `29.57 / 28.46 GiB` (`~11.0 s`); `--ctx 131072` + DFlash2 = `30.18 / 29.10 GiB` (`~11.0 s`).
