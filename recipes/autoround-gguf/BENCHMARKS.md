# AutoRound GGUF Benchmarks on Hexagon HTP v73

This report compares [AutoRound](https://github.com/intel/auto-round) GGUF quantization (`Q4_0` and `Q4_K_M`) with `llama-imatrix` quantization from the same calibration text and with publicly distributed Hugging Face `Q4_0` GGUFs. Quality is the KL divergence (KLD) of the logits against each model's own BF16 logits on WikiText-2; speed is `llama-bench` on Hexagon HTP v73.

---

## Setup

- **Quantization and KLD host**: one 24 GB CUDA GPU, Python 3.12 with the versions in [`requirements.txt`](requirements.txt) (`auto-round==0.16.1`, `transformers==5.26.0`, `torch==2.15.0+cu132`, `datasets==5.2.0`, `accelerate==1.16.0`), and a CUDA build of the `llama.cpp` submodule at `1579b0254` (`convert_hf_to_gguf.py`, `llama-imatrix`, `llama-quantize`, `llama-perplexity`).
- **Calibration** (one set per model, built with this recipe):
  1. [`gen_self_calib.py`](gen_self_calib.py): the model's own BF16 weights answer 400 fixed prompts (tool calls and short explanations, [`self_calib_prompts.py`](self_calib_prompts.py)) greedily, up to 192 new tokens each, rendered with the model's chat template.
  2. [`make_calib.py`](make_calib.py) `--n-conv 128 --n-wiki 128 --min-conv-tokens 600 --min-wiki-tokens 512 --seed 7`: 128 samples of packed conversations (at least 600 tokens each) and 128 pieces of WikiText-2 `wiki.train.raw` (4096 characters, at least 512 tokens each), shuffled; the same text is written as JSONL for AutoRound and as plain text for `llama-imatrix`.
- **`imatrix` baseline**: `llama-imatrix -f calib.txt --chunks 256 -c 512 --parse-special`, then `llama-quantize --imatrix`. It sees the **same calibration text** as AutoRound, but not the same token windows: `llama-imatrix` cuts the concatenated text into 512-token chunks, while AutoRound takes the first 512 tokens of each sample. Without `--parse-special` (chat-template special tokens read as plain text) the `imatrix` KLD differs by at most 3.2%; the tables use `--parse-special`.
- **AutoRound**: `--iters 200 --nsamples 256 --seqlen 512`. `Q4_0` was made with and without `--enable_alg_ext` with seeds 42, 7 and 123; `Q4_K_M` with and without `--enable_alg_ext` with seed 42. Without `--enable_alg_ext`, `--disable_torch_compile` was also passed (see section 2). **AutoRound is not deterministic**: the same seed and calibration produced a different file in a repeated run, which is why `Q4_0` is reported as the mean and range of three seeds.
- **Quality metric**: `llama-perplexity -f wiki.test.raw -c 512 --chunks 128 --kl-divergence --kl-divergence-base <bf16.logits>` on the CUDA host.
- **Devices**: a QCS9075 (v73) development kit and an HTP v73 FuSa board, both running the `HTP0` session of this backend (`-dev HTP0 -ngl 99`):
  - ggml-hexagon-fusa `64423fc` for all development-kit speeds and for Granite on the FuSa board;
  - `3c4d49e` for the other FuSa-board speeds and for the device KLD (section 4.1). The two builds differ only in the F16 `SCALE` kernel ([#56](https://github.com/TadayukiOkada/ggml-hexagon-fusa/pull/56)), whose output is bit-identical; Granite, the only model here with large F16 `SCALE` ops, gave the same KLD on both.
  - `llama-bench -dev HTP0 -ngl 99 -fa on -b 2048 -ub 512 -t 8 -r 3 -p 512 -n 128`. Each comparison runs the two files as A, B, B, A and reports the mean of each.
  - With `GGML_HEXAGON_VERBOSE=1`, the AutoRound files reported `offloaded N/N layers` and ran their graphs with `execute-op` on `HTP0` (checked on `3c4d49e`). For every file in section 4.1, the `HTP0` result differs from the CPU result, which a silent CPU fallback would not give.

---

## 1. Compatibility Smoke Test (8 Models)

Tested with `auto-round --iters 1 --format gguf:q4_0`, `convert_hf_to_gguf.py --outtype bf16`, and `llama-cli` smoke inference:

| Model | HF Repo | Status | Notes |
|---|---|---|---|
| `llama32_3b` | `meta-llama/Llama-3.2-3B-Instruct` | **PASS** | 112.2 s (`1,828.1 MiB`) |
| `qwen3_1_7b` | `Qwen/Qwen3-1.7B` | **PASS** | 66.4 s (`1,249.0 MiB`) |
| `granite42_3b` | `ibm-granite/granite-4.2-3b` | **PASS** | 106.0 s (`2,030.5 MiB`) |
| `minicpm5_1b` | `openbmb/MiniCPM5-1B` | **PASS** | 42.9 s (`634.2 MiB`) |
| `minicpm5_2b` | `openbmb/MiniCPM5-2B` | **PASS** | 85.3 s (`1,421.3 MiB`) |
| `lfm3_1_7b` | `LiquidAI/LFM3-1.7B` | **FAIL** | `modeling_lfm3.py:249` `cos, sin = position_embeddings` -> `TypeError: cannot unpack non-iterable NoneType object` (AutoRound block-forward hook incompatibility) |
| `gemma4_e2b` | `google/gemma-4-E2B-it` | **FAIL** | Requires `pillow`/`torchvision`; `quantize_embedding_layer` requested 8.75 GiB on the 24 GB GPU -> CUDA OOM and CPU fallback stall |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` | **FAIL** | `ImportError: cannot import name 'LossKwargs' from 'transformers.utils'` under `transformers==5.26.0` (custom model code) |

---

## 2. Quality: 128-Chunk WikiText-2 KLD vs. BF16 (5 Models)

`Q4_0` AutoRound rows are the mean of seeds 42, 7 and 123 with the range in brackets; every other row is one file. The recipe default is in bold: `Q4_0` without `--enable_alg_ext`, `Q4_K_M` with it.

| Model | BF16 PPL | Format | Method | PPL | Mean KLD | Same top-p | Size (MiB) |
|---|---:|---|---|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | 26.061 | `Q4_0` | `imatrix` | 29.416 | 0.1482 | 78.39% | 635.4 |
| | | `Q4_0` | **AutoRound** | 27.07 (26.97–27.20) | **0.0552** (0.0542–0.0563) | 86.51% | 634.1 |
| | | `Q4_0` | AutoRound `--enable_alg_ext` | 26.97 (26.92–27.01) | 0.0525 (0.0524–0.0526) | 86.84% | 634.1 |
| | | `Q4_K_M` | `imatrix` | 27.658 | 0.0851 | 83.42% | 656.2 |
| | | `Q4_K_M` | **AutoRound** | 26.554 | **0.0304** | 89.70% | 656.2 |
| | | `Q4_K_M` | AutoRound, no `--enable_alg_ext` | 26.644 | 0.0421 | 88.16% | 656.2 |
| `Qwen/Qwen3-1.7B` | 16.782 | `Q4_0` | `imatrix` | 18.537 | 0.1209 | 85.63% | 1,174.7 |
| | | `Q4_0` | **AutoRound** | 17.47 (17.41–17.50) | **0.0776** (0.0765–0.0787) | 87.92% | 1,249.0 |
| | | `Q4_0` | AutoRound `--enable_alg_ext` | 17.49 (17.46–17.54) | 0.0734 (0.0731–0.0737) | 88.39% | 1,249.0 |
| | | `Q4_K_M` | `imatrix` | 17.466 | 0.0542 | 90.11% | 1,223.0 |
| | | `Q4_K_M` | **AutoRound** | 17.342 | **0.0500** | 89.50% | 1,299.5 |
| | | `Q4_K_M` | AutoRound, no `--enable_alg_ext` | 17.473 | 0.0659 | 88.10% | 1,299.5 |
| `openbmb/MiniCPM5-2B` | 15.012 | `Q4_0` | `imatrix` | 16.235 | 0.1097 | 83.45% | 1,425.1 |
| | | `Q4_0` | **AutoRound** | 15.46 (15.42–15.49) | **0.0498** (0.0487–0.0510) | 88.81% | 1,421.3 |
| | | `Q4_0` | AutoRound `--enable_alg_ext` | 15.47 (15.44–15.51) | 0.0442 (0.0428–0.0458) | 89.49% | 1,421.3 |
| | | `Q4_K_M` | `imatrix` | 15.430 | 0.0598 | 88.05% | 1,489.0 |
| | | `Q4_K_M` | **AutoRound** | 15.165 | **0.0245** | 92.02% | 1,489.0 |
| | | `Q4_K_M` | AutoRound, no `--enable_alg_ext` | 15.320 | 0.0343 | 90.87% | 1,489.0 |
| `meta-llama/Llama-3.2-3B-Instruct` | 11.020 | `Q4_0` | `imatrix` | 11.266 | 0.0338 | 90.73% | 1,832.9 |
| | | `Q4_0` | **AutoRound** | 11.25 (11.24–11.27) | **0.0216** (0.0214–0.0219) | 92.86% | 1,828.4 |
| | | `Q4_0` | AutoRound `--enable_alg_ext` | 12.05 (11.67–12.28) | 0.0903 (0.0566–0.1116) | 90.63% | 1,828.4 |
| | | `Q4_K_M` | `imatrix` | 11.196 | 0.0200 | 92.92% | 1,925.8 |
| | | `Q4_K_M` | **AutoRound** | 11.141 | **0.0115** | 94.62% | 1,925.8 |
| | | `Q4_K_M` | AutoRound, no `--enable_alg_ext` | 11.174 | 0.0149 | 93.97% | 1,925.8 |
| `ibm-granite/granite-4.2-3b` | 15.860 | `Q4_0` | `imatrix` | 16.210 | 0.1280 | 83.70% | 2,036.7 |
| | | `Q4_0` | **AutoRound** | 16.35 (16.30–16.40) | **0.0755** (0.0750–0.0760) | 87.31% | 2,030.5 |
| | | `Q4_0` | AutoRound `--enable_alg_ext` | 16.81 (16.38–17.24) | 0.1157 (0.0786–0.1472) | 86.50% | 2,030.5 |
| | | `Q4_K_M` | `imatrix` | 16.249 | 0.0519 | 89.45% | 2,140.1 |
| | | `Q4_K_M` | **AutoRound** | 16.051 | **0.0335** | 91.30% | 2,140.1 |
| | | `Q4_K_M` | AutoRound, no `--enable_alg_ext` | 16.294 | 0.0768 | 87.37% | 2,140.1 |

What the table shows:

- **AutoRound `Q4_0` against `imatrix` `Q4_0`**: mean KLD is 35.8–62.7% lower on all five models (MiniCPM5-1B −62.7%, Qwen3 −35.8%, MiniCPM5-2B −54.6%, Llama −36.0%, Granite −41.0%). The median and 99th-percentile KLD and the same-top-p rate improve as well. **Not every metric improves**: the maximum KLD (one token) is worse than `imatrix` on some seeds (Llama 2.26–5.07 vs. 2.42, Granite 13.4–21.5 vs. 17.1), and the PPL is not lower on Granite (16.30–16.40 vs. 16.21) or clearly lower on Llama (11.24–11.27 vs. 11.27).
- **`imatrix` `Q4_K_M` is more accurate than AutoRound `Q4_0` on three of the five models** (Qwen3 0.0542 vs. 0.0776, Granite 0.0519 vs. 0.0755, Llama 0.0200 vs. 0.0216). AutoRound `Q4_0` is ahead only on the two MiniCPM5 models. AutoRound `Q4_K_M` has the lowest KLD on every model.
- **`--enable_alg_ext` (SignRoundV2)**: for `Q4_K_M` it helps on every model (Granite 0.0768 → 0.0335). For `Q4_0` it is 4.9–11.2% better on MiniCPM5 and Qwen3, but on Llama and Granite it is worse and changes a lot with the seed (Llama 0.057–0.112, Granite 0.079–0.147; without it 0.021–0.022 and 0.075–0.076). The recipe therefore leaves it off for `Q4_0`.
- **Size**: AutoRound `Q4_0` of Qwen3-1.7B is 1,249.0 MiB, larger than both `imatrix` `Q4_0` (1,174.7 MiB) and `imatrix` `Q4_K_M` (1,223.0 MiB). Its export keeps `token_embd.weight` in `Q6_K` (the `imatrix` file has `Q4_0`), and both GGUFs converted here carry a separate `output.weight` (`Q6_K`), which the public file below leaves out.

---

## 3. Case Study: `Llama-3.2-3B-Instruct` `Q4_0` with `--enable_alg_ext`

In the first evaluation (one file, seed 42), `Q4_0` with `--enable_alg_ext` had a lower median KLD than `imatrix` (`0.012550` vs. `0.021384`) but rare chunks with very large KLD (maximum `10.35`), so its mean KLD was `0.121008`. The three re-made seeds show the same pattern (mean 0.0566–0.1116, maximum 10.8–11.1, median 0.0118–0.0123).

1. **Tensor swaps (12-chunk KLD; that file: 0.275108, `imatrix` `Q4_0`: 0.033943)**: the raw bytes of single tensor groups were replaced by those of the `imatrix` `Q4_0` file (the three `ffn_down` tensors that are `Q4_1` there were excluded):
   - swapping the 8 tensors of `blk.0` (`attn_{q,k,v,output}`, `ffn_{gate,up}`, `attn_norm`, `ffn_norm`), with the other 247 tensors (including `blk.0.ffn_down.weight`) left as AutoRound, gave **0.031109**;
   - swapping `blk.1` alone gave 0.170133, `blk.2` alone 0.176419, `token_embd.weight` alone 0.187427; the other groups tried (`blk.18`–`blk.26`, `output_norm.weight`, `rope_freqs.weight`) changed little (0.2747–0.2757).
   - In the binary search, at 7 tensors both halves were needed (0.162 and 0.160).

   So the error sits mostly in the first layers and the token embedding, with `blk.0` the largest part; it is not in `blk.0` alone. It is also not caused by `blk.{0,1,2}.ffn_down.weight` being `Q4_0` instead of `Q4_1`.
2. **Without `--enable_alg_ext`** (`--no-enable_alg_ext --disable_torch_compile`), all three seeds are good (mean 0.0214–0.0219), with pure `Q4_0` weights (`F32:58,Q4_0:196,Q6_K:1`). `--disable_torch_compile` avoids a `torch.compile` `SIGSEGV (11)` that we saw with `--no-enable_alg_ext` under `auto-round==0.16.1`. A per-layer `Q6_K` override (`--layer_config`) together with `--enable_alg_ext` failed with `ValueError: SignRound optimized path does not support data_type='int_sym_dq'`.

| Config (128 chunks) | PPL | Mean KLD | Median KLD | P99 KLD | Max KLD | Same top-p | Tensor types |
|---|---:|---:|---:|---:|---:|---:|---|
| `imatrix` `Q4_0` | 11.266 | 0.033780 | 0.021174 | 0.247 | 2.415 | 90.73% | `F32:58,Q4_0:193,Q4_1:3,Q6_K:1` |
| AutoRound `Q4_0` `--enable_alg_ext`, seed 42 / 7 / 123 | 12.278 / 12.204 / 11.674 | 0.111551 / 0.102842 / 0.056582 | 0.0122 / 0.0123 / 0.0118 | 2.64 / 2.34 / 1.56 | 10.81 / 10.81 / 11.12 | 90.04 / 90.14 / 91.70% | `F32:58,Q4_0:196,Q6_K:1` |
| **AutoRound `Q4_0`**, seed 42 / 7 / 123 | 11.271 / 11.257 / 11.235 | 0.021873 / 0.021558 / 0.021389 | 0.0119 / 0.0118 / 0.0117 | 0.189 / 0.180 / 0.181 | 2.26 / 5.07 / 2.93 | 92.83 / 92.84 / 92.91% | `F32:58,Q4_0:196,Q6_K:1` |
| **AutoRound `Q4_K_M`** | 11.141 | 0.011527 | 0.006372 | 0.096 | 2.172 | 94.62% | `F32:58,Q4_K:168,Q6_K:29` |

---

## 4. Hexagon HTP v73

### 4.1 KLD on the device

The quantized files of section 2 were run with `llama-perplexity --chunks 16 -c 512 -fa on --kl-divergence` against the same BF16 logits (16 chunks, from the CUDA host) on the CUDA host, on the development kit's CPU (`-dev none -ngl 0`) and on `HTP0`. The FuSa board gave the same `HTP0` values as the development kit for every file it ran.

| Model | File (seed 42) | CUDA | Dev-kit CPU | `HTP0` | `HTP0` − CUDA |
|---|---|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | AutoRound `Q4_0` | 0.0576 | 0.0591 | 0.0767 | +0.019 |
|  | AutoRound `Q4_0` `--enable_alg_ext` | 0.0521 | 0.0536 | 0.0694 | +0.017 |
|  | AutoRound `Q4_K_M` | 0.0311 | 0.0344 | 0.0475 | +0.016 |
|  | `imatrix` `Q4_0` | 0.1435 | 0.1450 | 0.1636 | +0.020 |
| `Qwen/Qwen3-1.7B` | AutoRound `Q4_0` | 0.0812 | 0.0823 | 0.1143 | +0.033 |
|  | AutoRound `Q4_0` `--enable_alg_ext` | 0.0758 | 0.0774 | 0.1075 | +0.032 |
|  | AutoRound `Q4_K_M` | 0.0528 | 0.0580 | 0.0865 | +0.034 |
|  | `imatrix` `Q4_0` | 0.1177 | 0.1191 | 0.1461 | +0.028 |
|  | Public `Q4_0` | 0.1154 | 0.1164 | 0.1466 | +0.031 |
| `openbmb/MiniCPM5-2B` | AutoRound `Q4_0` | 0.0490 | 0.0504 | 0.0676 | +0.019 |
|  | AutoRound `Q4_0` `--enable_alg_ext` | 0.0418 | 0.0433 | 0.0579 | +0.016 |
|  | AutoRound `Q4_K_M` | 0.0240 | 0.0266 | 0.0423 | +0.018 |
|  | `imatrix` `Q4_0` | 0.1131 | 0.1146 | 0.1343 | +0.021 |
|  | Public `Q4_0` | 0.1191 | 0.1205 | 0.1371 | +0.018 |
| `meta-llama/Llama-3.2-3B-Instruct` | AutoRound `Q4_0` | 0.0223 | 0.0225 | 0.0308 | +0.008 |
|  | AutoRound `Q4_0` `--enable_alg_ext` | 0.2616 | 0.2858 | 0.3572 | +0.096 |
|  | AutoRound `Q4_K_M` | 0.0117 | 0.0125 | 0.0186 | +0.007 |
|  | `imatrix` `Q4_0` | 0.0335 | 0.0335 | 0.0407 | +0.007 |
|  | Public `Q4_0` | 0.0332 | 0.0336 | 0.0413 | +0.008 |
| `ibm-granite/granite-4.2-3b` | AutoRound `Q4_0` | 0.0800 | 0.0803 | 0.1154 | +0.035 |
|  | AutoRound `Q4_0` `--enable_alg_ext` | 0.0861 | 0.0869 | 0.1132 | +0.027 |
|  | AutoRound `Q4_K_M` | 0.0353 | 0.0462 | 0.0727 | +0.037 |
|  | `imatrix` `Q4_0` | 0.1395 | 0.1402 | 0.1780 | +0.038 |
|  | Public `Q4_0` | 0.1827 | 0.1827 | 0.2151 | +0.032 |

- **`HTP0` has a consistently higher KLD than CUDA and the CPU**: +0.007 to +0.038 over CUDA, the least on Llama and the most on Qwen3 and Granite (Granite `Q4_K_M` 0.035 → 0.073); the CPU stays within +0.011 of CUDA. (Llama's `--enable_alg_ext` file, already far off, gains +0.096 on `HTP0` and +0.024 on the CPU.) We have not traced where on `HTP0` the extra divergence comes from.
- **The ranking mostly holds on `HTP0`**: the recipe's AutoRound `Q4_0` stays ahead of `imatrix` and public `Q4_0`, and `Q4_K_M` ahead of `Q4_0`, on every model. The only pairs that swap are within 2% of each other on `HTP0`: `imatrix` and public `Q4_0` on Qwen3 (0.1461 vs. 0.1466) and Llama (0.0407 vs. 0.0413), and Granite's AutoRound `Q4_0` with and without `--enable_alg_ext` (0.1132 vs. 0.1154).
- The earlier version of this report compared greedy 64-token outputs of `HTP0` and the CPU by their common prefix; that measures where the first token differs, not accuracy, and has been replaced by this table.

### 4.2 Speed on the development kit (`64423fc`)

AutoRound `Q4_0` is the recipe default (seed 42); for Granite it is the seed-42 `--enable_alg_ext` file, which has the same tensor types and size.

| Model | AutoRound `Q4_0` pp512 / tg128 | AutoRound `Q4_K_M` pp512 / tg128 | `Q4_0` vs. `Q4_K_M` tg128 | Public `Q4_0` pp512 / tg128 (AutoRound `Q4_0` in the same run) |
|---|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | 4,577.0 / 76.81 | 4,429.3 / 69.70 | +10.2% | — |
| `Qwen/Qwen3-1.7B` | 2,645.5 / 41.94 | 2,544.2 / 38.56 | +8.8% | 2,648.0 / 41.77 (2,656.6 / 41.96) |
| `openbmb/MiniCPM5-2B` | 2,189.5 / 34.21 | 2,083.0 / 30.22 | +13.2% | 2,166.9 / 33.23 (2,192.9 / 34.08) |
| `meta-llama/Llama-3.2-3B-Instruct` | 1,692.6 / 25.04¹ | 1,604.7 / 21.95¹ | +14.0% | 1,689.6 / 25.03 (1,693.3 / 24.90) |
| `ibm-granite/granite-4.2-3b` | 1,134.0 / 22.47 | 1,087.1 / 19.78 | +13.6% | 1,133.1 / 22.21 (1,133.6 / 22.47) |

¹ Both files run with `GGML_HEXAGON_MBUF=,512M`: without it, `Q4_K_M` (1,925.8 MiB) failed to map its weights on the development kit (`mmap_buffers`, twice). `Q4_0` without the setting: see the public `Q4_0` column.

### 4.3 Speed on the FuSa board

The FuSa board's cDSP runs at a lower clock than the development kit's. AutoRound `Q4_0` here is the seed-42 `--enable_alg_ext` file, which has the same tensor types and size as the recipe default (speed depends only on those).

| Model | Build | AutoRound `Q4_0` pp512 / tg128 | AutoRound `Q4_K_M` pp512 / tg128 | `Q4_0` vs. `Q4_K_M` tg128 | Public `Q4_0` pp512 / tg128 |
|---|---|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | `3c4d49e` | 2,477.9 / 48.98 | 2,378.6 / 46.45 | +5.4% | — |
| `Qwen/Qwen3-1.7B` | `3c4d49e` | 1,413.3 / 27.80 | 1,349.9 / 25.92 | +7.3% | 1,412.5 / 27.75 |
| `openbmb/MiniCPM5-2B` | `3c4d49e` | 1,155.2 / 22.00 | 1,096.9 / 20.38 | +7.9% | 1,142.4 / 21.40 |
| `meta-llama/Llama-3.2-3B-Instruct` | `3c4d49e` | 888.9 / 16.71 | 843.1 / 15.35 | +8.9% | 886.6 / 16.73 |
| `ibm-granite/granite-4.2-3b` | `64423fc` | 596.4 / 14.67 | 571.2 / 13.61 | +7.8% | 597.3 / 14.69 |

`Q4_0` decodes 5.4–8.9% faster than `Q4_K_M` on the FuSa board. AutoRound `Q4_0` and public `Q4_0` with the same tensor types run at the same speed; MiniCPM5-2B's public file, which has 22 `Q6_K` tensors, is 2.7% slower in decode.

---

## 5. Comparison with Public `Q4_0` GGUFs

128-chunk KLD as in section 2; AutoRound `Q4_0` is the recipe default (mean of three seeds). `openbmb/MiniCPM5-1B` has no public `Q4_0` on Hugging Face.

| Model | Variant | Source | Size (MiB) | Tensor types | PPL | Mean KLD | Same top-p |
|---|---|---|---:|---|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | Public `Q4_0` | `unsloth/Qwen3-1.7B-GGUF` | 1,007.8 | `F32:113,Q4_0:193,Q4_1:3,Q6_K:1` | 18.571 | 0.1197 | 85.78% |
| | AutoRound `Q4_0` | This recipe | 1,249.0 | `F32:113,Q4_0:196,Q6_K:2` | 17.47 | **0.0776 (−35.2%)** | 87.92% |
| `meta-llama/Llama-3.2-3B-Instruct` | Public `Q4_0` | `unsloth/Llama-3.2-3B-Instruct-GGUF` | 1,832.9 | `F32:58,Q4_0:193,Q4_1:3,Q6_K:1` | 11.283 | 0.0345 | 90.68% |
| | AutoRound `Q4_0` | This recipe | 1,828.4 | `F32:58,Q4_0:196,Q6_K:1` | 11.25 | **0.0216 (−37.3%)** | 92.86% |
| `ibm-granite/granite-4.2-3b` | Public `Q4_0` | `ibm-granite/granite-4.2-3b-GGUF` | 2,030.5 | `F32:81,Q4_0:281,Q6_K:1` | 15.857 | 0.1700 | 80.63% |
| | AutoRound `Q4_0` | This recipe | 2,030.5 | `F32:81,Q4_0:281,Q6_K:1` | 16.35 | **0.0755 (−55.6%)** | 87.31% |
| `openbmb/MiniCPM5-2B` | Public `Q4_0` | `bartowski/MiniCPM5-2B-GGUF` | 1,446.7 | `F32:85,Q4_0:269,Q4_1:5,Q6_K:22` | 16.287 | 0.1180 | 83.09% |
| | AutoRound `Q4_0` | This recipe | 1,421.3 | `F32:85,Q4_0:295,Q6_K:1` | 15.46 | **0.0498 (−57.8%)** | 88.81% |

- Mean KLD is 35.2–57.8% lower than the public `Q4_0` files. Granite's public file has a PPL below BF16 (15.857 vs. 15.860) while its KLD is the highest in this table, so PPL alone does not rank these files.
- The Qwen3-1.7B public file is 19% smaller (1,007.8 vs. 1,249.0 MiB): it has no separate `output.weight` (the model ties it to `token_embd.weight`), while this recipe's export carries one.
- Speeds are in sections 4.2 and 4.3: public and AutoRound `Q4_0` files with the same tensor types run at the same speed.

---

## 6. Summary and Format Selection

- **AutoRound `Q4_0` (without `--enable_alg_ext`)** lowers the mean KLD by 35.8–62.7% against `imatrix` `Q4_0` from the same calibration text, and by 35.2–57.8% against the four public `Q4_0` files, at `Q4_0` speed. The maximum KLD and the PPL do not improve on every model (section 2).
- **`Q4_0` vs. `Q4_K_M`**: `Q4_0` decodes 8.8–14.0% faster on the development kit and 5.4–8.9% faster on the FuSa board. In accuracy, `Q4_K_M` is ahead: AutoRound `Q4_K_M` is the most accurate file on every model, and even `imatrix` `Q4_K_M` beats AutoRound `Q4_0` on three of five models.
- **Choose `Q4_0`** when decode speed matters most, and validate the KLD of every exported file: AutoRound runs are not reproducible, and `--enable_alg_ext` made `Q4_0` much worse on two of five models.
- **Choose `Q4_K_M`** (with `--enable_alg_ext`, the recipe default) when accuracy matters most. If a ~2 GB model fails to map its weights on the development kit (`fastrpc_mmap failed`, or an abort in `ggml_hexagon_session::mmap_buffers`), set `GGML_HEXAGON_MBUF=,512M`.
- **Not covered**: these results are for five 1B–3B models, one calibration set per model, and WikiText-2 KLD; task accuracy (for example tool calling) was not measured here.
