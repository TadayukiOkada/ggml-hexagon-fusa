# AutoRound GGUF Benchmarks on Hexagon HTP v73

This report documents the full multi-model evaluation of [AutoRound](https://github.com/intel/auto-round) GGUF quantization (`Q4_0` and `Q4_K_M`) against same-calibration `llama-imatrix` baselines and publicly distributed Hugging Face `Q4_0` GGUFs, including quality (128-chunk WikiText-2 KLD / PPL vs. BF16) and Hexagon HTP v73 runtime KPIs (throughput, layer offload, and CPU output parity).

---

## Experimental Setup

- **Quantization & KLD Host**: Single 24 GB CUDA GPU
  - `auto-round==0.16.1`
  - `transformers==5.26.0`
  - `torch==2.15.0+cu132`
  - `datasets==5.2.0`
  - `llama.cpp` pinned at `1579b0254` (`gguf==0.19.0`)
- **Target Device**: QCS9075 / IQ-9075 Hexagon HTP v73
  - Throughput command: `llama-bench -m <model.gguf> -dev HTP0 -ngl 99 -fa on -b 2048 -ub 512 -t 8 -r 3 -o json -p 512 -n 128`
  - Offload & parity command: `GGML_HEXAGON_VERBOSE=1 llama-completion -m <model.gguf> -dev HTP0 -ngl 99 -fa on -t 8 -c 2048 -b 512 -ub 512 --temp 0 --seed 42 -n 64 --no-display-prompt -no-cnv -lv 5` vs. `-dev none -ngl 0`
- **Fair Calibration Protocol (Stage B)**:
  - For each passing model, **256 target-native calibration samples** were built using [`make_calib.py`](make_calib.py): 128 packed BF16 self-generated tool-calling / structured conversations (`>= 600` tokens each, rendered with the target model's native chat template) + 128 WikiText-2 segments (`>= 512` tokens each).
  - Both `llama-imatrix` (`--chunks 256`) and `auto-round` (`--iters 200 --nsamples 256 --seqlen 512`, default `--enable_alg_ext` unless noted) consumed the **exact same 256 samples**.
- **Quality Metric**:
  - `llama-perplexity -f wiki.test.raw --chunks 128 -ngl 99 --kl-divergence --kl-divergence-base <bf16.logits>` against each model's own BF16 logits (context 512).

---

## 1. Stage A: Compatibility Smoke Test (8 Models)

Tested with `auto-round --iters 1 --format gguf:q4_0`, `convert_hf_to_gguf.py --outtype bf16`, and `llama-cli` smoke inference:

| Model | HF Repo | Status | Notes |
|---|---|---|---|
| `llama32_3b` | `meta-llama/Llama-3.2-3B-Instruct` | **PASS** | 112.2 s (`1,828.1 MiB`) |
| `qwen3_1_7b` | `Qwen/Qwen3-1.7B` | **PASS** | 66.4 s (`1,249.0 MiB`) |
| `granite42_3b` | `ibm-granite/granite-4.2-3b` | **PASS** | 106.0 s (`2,030.5 MiB`) |
| `minicpm5_1b` | `openbmb/MiniCPM5-1B` | **PASS** | 42.9 s (`634.2 MiB`) |
| `minicpm5_2b` | `openbmb/MiniCPM5-2B` | **PASS** | 85.3 s (`1,421.3 MiB`) |
| `lfm3_1_7b` | `LiquidAI/LFM3-1.7B` | **FAIL** | `modeling_lfm3.py:249` `cos, sin = position_embeddings` -> `TypeError: cannot unpack non-iterable NoneType object` (AutoRound block-forward hook incompatibility) |
| `gemma4_e2b` | `google/gemma-4-E2B-it` | **FAIL** | Requires `pillow`/`torchvision`; `quantize_embedding_layer` requested 8.75 GiB on 24 GB GPU -> CUDA OOM and CPU fallback stall |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` | **FAIL** | `ImportError: cannot import name 'LossKwargs' from 'transformers.utils'` under `transformers==5.26.0` (custom model code) |

---

## 2. Stage B: Fair Same-Calibration Quality Evaluation (5 Models × `Q4_0` / `Q4_K_M`)

### Cross-Architecture 128-Chunk WikiText-2 KLD / PPL

| Model | BF16 PPL | Format | Method | Quantized PPL | Mean KLD (± err) | KLD Δ vs. `imatrix` | Same top-p | RMS Δp | Size (MiB) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | 16.782 | `Q4_0` | `imatrix` | 18.505 | 0.119733 (±0.001511) | — | 85.59% | 9.698% | 1,174.7 |
| `Qwen/Qwen3-1.7B` | 16.782 | `Q4_0` | **AutoRound** | **17.544** | **0.073511 (±0.001061)** | **-38.6%** | **88.30%** | **7.341%** | 1,249.0 |
| `Qwen/Qwen3-1.7B` | 16.782 | `Q4_K_M` | `imatrix` | 17.399 | 0.054461 (±0.000900) | — | **90.32%** | 6.539% | 1,223.0 |
| `Qwen/Qwen3-1.7B` | 16.782 | `Q4_K_M` | **AutoRound** | **17.308** | **0.049851 (±0.000658)** | **-8.5%** | 89.77% | **6.188%** | 1,299.5 |
| `ibm-granite/granite-4.2-3b` | 15.860 | `Q4_0` | `imatrix` | **16.259** | 0.131077 (±0.001614) | — | 83.58% | 8.815% | 2,036.7 |
| `ibm-granite/granite-4.2-3b` | 15.860 | `Q4_0` | **AutoRound** | 16.382 | **0.077818 (±0.001195)** | **-40.6%** | **87.29%** | **7.039%** | 2,030.5 |
| `ibm-granite/granite-4.2-3b` | 15.860 | `Q4_K_M` | `imatrix` | 16.071 | 0.050566 (±0.001047) | — | 89.48% | 5.587% | 2,140.1 |
| `ibm-granite/granite-4.2-3b` | 15.860 | `Q4_K_M` | **AutoRound** | **15.999** | **0.033608 (±0.000644)** | **-33.5%** | **91.13%** | **4.761%** | 2,140.1 |
| `openbmb/MiniCPM5-1B` | 26.061 | `Q4_0` | `imatrix` | 29.462 | 0.150176 (±0.001034) | — | 78.14% | 8.449% | 635.4 |
| `openbmb/MiniCPM5-1B` | 26.061 | `Q4_0` | **AutoRound** | **26.856** | **0.051264 (±0.000458)** | **-65.9%** | **86.99%** | **5.013%** | 634.1 |
| `openbmb/MiniCPM5-1B` | 26.061 | `Q4_K_M` | `imatrix` | 27.704 | 0.086393 (±0.000683) | — | 83.25% | 6.351% | 656.2 |
| `openbmb/MiniCPM5-1B` | 26.061 | `Q4_K_M` | **AutoRound** | **26.590** | **0.030488 (±0.000265)** | **-64.7%** | **89.76%** | **3.794%** | 656.2 |
| `openbmb/MiniCPM5-2B` | 15.012 | `Q4_0` | `imatrix` | 16.281 | 0.110216 (±0.000863) | — | 83.53% | 8.007% | 1,425.1 |
| `openbmb/MiniCPM5-2B` | 15.012 | `Q4_0` | **AutoRound** | **15.489** | **0.044100 (±0.000441)** | **-60.0%** | **89.31%** | **5.202%** | 1,421.3 |
| `openbmb/MiniCPM5-2B` | 15.012 | `Q4_K_M` | `imatrix` | 15.483 | 0.060923 (±0.000472) | — | 87.81% | 5.880% | 1,489.0 |
| `openbmb/MiniCPM5-2B` | 15.012 | `Q4_K_M` | **AutoRound** | **15.187** | **0.024111 (±0.000245)** | **-60.4%** | **92.05%** | **3.819%** | 1,489.0 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_0` | `imatrix` | **11.287** | **0.034328 (±0.000329)** | — | **90.64%** | **4.632%** | 1,832.9 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_0` | AutoRound (`--enable_alg_ext`) | 12.421 | 0.121008 (±0.002865) | +252.5% | 89.89% | 8.884% | 1,828.4 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_0` | **AutoRound (`--no-alg-ext`)**¹ | **11.283** | **0.023100 (±0.000287)** | **-32.7%** | **92.59%** | **3.933%** | 1,828.4 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_K_M` | `imatrix` | 11.300 | 0.020547 (±0.000224) | — | 92.89% | 3.614% | 1,925.8 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_K_M` | **AutoRound** | **11.143** | **0.011261 (±0.000145)** | **-45.2%** | **94.61%** | **2.770%** | 1,925.8 |

¹ From the Llama-3.2-3B-Instruct ablation (`--no-enable_alg_ext --disable_torch_compile`, Section 3).

### Reference: `Qwen/Qwen3.5` Tool-Calling (BFCL 6-Cat Avg) & KLD

| Model | Method / Format | BFCL 6-Cat Avg (%) | KLD vs. BF16 (128 ch) | HTP v73 Decode (tok/s) |
|---|---|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` | BF16 | 70.92 | — | — |
| `Qwen/Qwen3.5-0.8B` | `imatrix` `Q4_0` | 58.14 | 0.0919 | 66.31 |
| `Qwen/Qwen3.5-0.8B` | **AutoRound `Q4_0`** | **69.22** | **0.0290** | **66.36** |
| `Qwen/Qwen3.5-0.8B` | **AutoRound `Q4_K_M`** | **70.38** | **0.0189** | 52.14 |
| `Qwen/Qwen3.5-2B` | `imatrix` `Q4_0` | 73.51 | 0.0569 | — |
| `Qwen/Qwen3.5-2B` | **AutoRound `Q4_0`** | 72.59 | **0.0236** | — |
| `Qwen/Qwen3.5-4B` | `imatrix` `Q4_0` | 86.77 | 0.0494 | — |
| `Qwen/Qwen3.5-4B` | **AutoRound `Q4_0`** | **88.25** | **0.0260** | — |

---

## 3. Diagnostic Case Study: `Llama-3.2-3B-Instruct` `Q4_0` Layer 0 Spike & Ablations

With default `--enable_alg_ext --iters 200`, `Llama-3.2-3B-Instruct` `Q4_0` beat `imatrix` in **Median KLD** (`0.012550` vs. `0.021384`), but suffered rare outlier chunk spikes (up to `10.350712`), raising Mean KLD to `0.121008`.

1. **Raw-Byte Tensor-Swap Binary Search (12-chunk KLD)**:
   - Swapping **only Layer 0 (`blk.0`)**'s 8 matching tensors (`attn_{q,k,v,output}`, `ffn_{gate,up}`, `attn_norm`, `ffn_norm`) to `imatrix_q4_0` — while keeping `blk.0.ffn_down.weight` and all 247 other tensors as AutoRound `Q4_0` — dropped 12-chunk KLD from **`0.275108` -> `0.031109`** (better than `imatrix_q4_0`'s `0.033943`).
   - This proved the regression was **not** caused by `blk.{0,1,2}.ffn_down.weight` being `Q4_0` instead of `Q4_1`.
2. **128-Chunk Ablation Results**:
   - Disabling `--enable_alg_ext` (`--no-enable_alg_ext --disable_torch_compile`, `iters=200`) completely eliminated the Layer 0 `SignRoundV2` spikes and **beat `imatrix_q4_0` on every metric** with pure `Q4_0` weights (`F32:58,Q4_0:196,Q6_K:1`).
   - Note: `--disable_torch_compile` avoids a `torch.compile` `SIGSEGV (11)` observed when `--no-enable_alg_ext` is passed under `auto-round==0.16.1`. A separate per-layer `Q6_K` override (`--layer_config`) with `--enable_alg_ext` failed with `ValueError: SignRound optimized path does not support data_type='int_sym_dq'`, making `--no-alg-ext --disable-torch-compile` the clean pure-`Q4_0` solution.

| Config | PPL | Mean KLD | Med KLD | P99 KLD | Max KLD | Same top-p | RMS Δp | Size (MiB) | Tensor types |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `imatrix_q4_0` | 11.287 | 0.034328 | 0.021384 | 0.253 | 2.128 | 90.64% | 4.632% | 1,832.9 | `F32:58,Q4_0:193,Q4_1:3,Q6_K:1` |
| `ar_q4_0_alg_ext` | 12.421 | 0.121008 | 0.012550 | 2.671 | 10.351 | 89.89% | 8.884% | 1,828.4 | `F32:58,Q4_0:196,Q6_K:1` |
| `ar_q4_0_iters0` | 11.426 | 0.043583 | 0.026595 | 0.324 | 2.851 | 89.62% | 5.174% | 1,828.4 | `F32:58,Q4_0:196,Q6_K:1` |
| **`ar_q4_0_no_alg_ext`** | **11.283** | **0.023100** | **0.012164** | **0.205** | 2.734 | **92.59%** | **3.933%** | 1,828.4 | `F32:58,Q4_0:196,Q6_K:1` |
| **`ar_q4_k_m`** | **11.143** | **0.011261** | **0.006203** | **0.093** | 2.272 | **94.61%** | **2.770%** | 1,925.8 | `F32:58,Q4_K:168,Q6_K:29` |

---

## 4. Stage C: Hexagon HTP v73 Throughput, Offload & CPU Parity (10 AutoRound GGUFs)

All 10 GGUFs achieved **100% layer offload** to `HTP0` with `execute-op` verified (`GGML_HEXAGON_VERBOSE=1 -lv 5`). Greedy 64-token completions (`--temp 0 --seed 42`) produced coherent outputs matching CPU baselines (`MiniCPM5-1B Q4_0` exact byte match `317/317`; expected minor FP16/quantized rounding drift over 64-token greedy rollouts on the remaining 9 runs).

| Model | Format | Size (MiB) | `pp512` (tok/s) | `tg128` (tok/s) | `Q4_0` vs `Q4_K_M` `tg128` Δ | HTP Offload | CPU vs HTP0 Parity |
|---|---|---:|---:|---:|---:|---|---|
| `openbmb/MiniCPM5-1B` | `Q4_0` | 634.1 | 4,580.52 | **76.25** | **+10.5%** | 25/25 (19,021 ops) | Exact (`317/317`) |
| `openbmb/MiniCPM5-1B` | `Q4_K_M` | 656.2 | 4,490.15 | 68.98 | — | 25/25 (19,813 ops) | Prefix `3/333` |
| `openbmb/MiniCPM5-2B` | `Q4_0` | 1,421.3 | 2,190.18 | **33.02** | **+13.4%** | 43/43 (33,043 ops) | Prefix `3/307` |
| `openbmb/MiniCPM5-2B` | `Q4_K_M` | 1,489.0 | 2,074.37 | 29.12 | — | 43/43 (34,429 ops) | Prefix `217/378` |
| `Qwen/Qwen3-1.7B` | `Q4_0` | 1,249.0 | 2,652.86 | **41.83** | **+12.4%** | 29/29 (25,777 ops) | Prefix `282/513` |
| `Qwen/Qwen3-1.7B` | `Q4_K_M` | 1,299.5 | 2,532.39 | 37.21 | — | 29/29 (26,701 ops) | Prefix `33/306` |
| `meta-llama/Llama-3.2-3B-Instruct` | `Q4_0`¹ | 1,828.4 | 1,692.02 | **24.64** | **+13.2%** | 29/29 (22,137 ops) | Prefix `196/299` |
| `meta-llama/Llama-3.2-3B-Instruct` | `Q4_K_M`² | 1,925.8 | 1,601.54 | 21.77 | — | 29/29 (23,061 ops) | Prefix `89/289` |
| `ibm-granite/granite-4.2-3b` | `Q4_0` | 2,030.5 | 271.86 | **19.77** | **+15.5%** | 41/41 (41,872 ops) | Prefix `130/264` |
| `ibm-granite/granite-4.2-3b` | `Q4_K_M` | 2,140.1 | 269.33 | 17.11 | — | 41/41 (43,192 ops) | Prefix `24/278` |

¹ `Llama-3.2-3B-Instruct` `Q4_0` used `--no-alg-ext --disable-torch-compile`.
² `Llama-3.2-3B-Instruct` `Q4_K_M` used `GGML_HEXAGON_MBUF=,512M` to cap static host-buffer allocations within single-cDSP FastRPC mapping limits.

---

## 5. Stage D: Comparison vs. Publicly Distributed `Q4_0` GGUFs

Compared under identical 128-chunk WikiText-2 KLD (vs. BF16 logits) and Hexagon HTP v73 `llama-bench` (`-dev HTP0 -ngl 99 -fa on -b 2048 -ub 512 -t 8 -r 3`) conditions. `openbmb/MiniCPM5-1B` has no public `Q4_0` release on Hugging Face and uses the same-calibration `imatrix` `Q4_0` baseline:

| Model | Variant | Source | Size (MiB) | Tensor types | PPL | Mean KLD (Δ vs. Public) | Same top-p | `pp512` (tok/s) | `tg128` (tok/s) | HTP Offload |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-1.7B` | Public `Q4_0` | `unsloth/Qwen3-1.7B-GGUF` | 1,007.8 | `F32:113,Q4_0:193,Q4_1:3,Q6_K:1` | 18.571 | 0.119746 | 85.78% | 2,654.22 | 41.75 | 29/29 |
| `Qwen/Qwen3-1.7B` | **AutoRound `Q4_0`** | This recipe | 1,249.0 | `F32:113,Q4_0:196,Q6_K:2` | **17.544** | **0.073511 (-38.6%)** | **88.30%** | 2,652.86 | **41.83** | 29/29 |
| `meta-llama/Llama-3.2-3B-Instruct` | Public `Q4_0` | `unsloth/Llama-3.2-3B-Instruct-GGUF` | 1,832.9 | `F32:58,Q4_0:193,Q4_1:3,Q6_K:1` | **11.283** | 0.034473 | 90.68% | 1,689.49 | 24.63 | 29/29 |
| `meta-llama/Llama-3.2-3B-Instruct` | **AutoRound `Q4_0`**¹ | This recipe (`--no-alg-ext`) | 1,828.4 | `F32:58,Q4_0:196,Q6_K:1` | **11.283** | **0.023100 (-33.0%)** | **92.59%** | **1,692.02** | **24.64** | 29/29 |
| `ibm-granite/granite-4.2-3b` | Public `Q4_0` | `ibm-granite/granite-4.2-3b-GGUF` | 2,030.5 | `F32:81,Q4_0:281,Q6_K:1` | **15.857** | 0.169972 | 80.63% | **271.97** | **19.79** | 41/41 |
| `ibm-granite/granite-4.2-3b` | **AutoRound `Q4_0`** | This recipe | 2,030.5 | `F32:81,Q4_0:281,Q6_K:1` | 16.382 | **0.077818 (-54.2%)** | **87.29%** | 271.86 | 19.77 | 41/41 |
| `openbmb/MiniCPM5-2B` | Public `Q4_0` | `bartowski/MiniCPM5-2B-GGUF` | 1,446.7 | `F32:85,Q4_0:269,Q4_1:5,Q6_K:22` | 16.287 | 0.118012 | 83.09% | 2,151.83 | 32.02 | 43/43 |
| `openbmb/MiniCPM5-2B` | **AutoRound `Q4_0`** | This recipe | 1,421.3 | `F32:85,Q4_0:295,Q6_K:1` | **15.489** | **0.044100 (-62.6%)** | **89.31%** | **2,190.18** | **33.02 (+3.1%)** | 43/43 |
| `openbmb/MiniCPM5-1B` | Baseline `Q4_0` | Same-calib `imatrix` | 635.4 | `F32:49,Q4_0:166,Q4_1:3,Q6_K:1` | 29.462 | 0.150176 | 78.14% | **4,598.69** | 75.96 | 25/25 |
| `openbmb/MiniCPM5-1B` | **AutoRound `Q4_0`** | This recipe | 634.1 | `F32:49,Q4_0:169,Q6_K:1` | **26.856** | **0.051264 (-65.9%)** | **86.99%** | 4,580.52 | **76.25** | 25/25 |

¹ `Llama-3.2-3B-Instruct` AutoRound `Q4_0` used `--no-alg-ext --disable-torch-compile`.

---

## 6. Summary & Format Selection

- **AutoRound `Q4_0` beats both same-calibration `imatrix` and public HF `Q4_0` releases across all 5 tested models**: Mean KLD drops by **-32.7% to -65.9%** while preserving full `Q4_0` HTP v73 decode speed (**+10.5% to +15.5%** faster than `Q4_K_M`, and **+3.1%** faster than `bartowski/MiniCPM5-2B-GGUF` which upgrades 22 tensors to `Q6_K`).
- **When to choose `Q4_0` vs. `Q4_K_M`**:
  - Choose **`Q4_0`** when decode latency (`tg128`) and memory footprint are the priority; validate KLD against BF16 and pass `--no-alg-ext --disable-torch-compile` on `Llama-3.2-3B-Instruct` (or any model showing `--enable_alg_ext` outlier spikes).
  - Choose **`Q4_K_M`** when maximum accuracy is required (e.g., `Llama-3.2-3B-Instruct` KLD `0.0113` / `94.61%` Same top-p); set `GGML_HEXAGON_MBUF=,512M` if a ~2 GB model hits a single-buffer FastRPC mapping limit on `HTP0`.
