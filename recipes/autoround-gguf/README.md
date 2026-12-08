# AutoRound GGUF Quantization Recipe for Hexagon HTP v73

This recipe builds **`Q4_0`** and **`Q4_K_M`** GGUF models tuned with [Intel AutoRound](https://github.com/intel/auto-round) (`--enable_alg_ext`, `--iters 200`) and target-matched calibration data.

For full multi-model tables (Stage A–D, `Llama-3.2-3B-Instruct` Layer 0 ablations, HTP v73 throughput/offload, and public Hugging Face `Q4_0` comparisons), see **[`BENCHMARKS.md`](BENCHMARKS.md)**.

## Why Use AutoRound for Hexagon HTP v73?

On Hexagon HTP v73, `Q4_0` decodes significantly faster than `Q4_K_M` (**+27%** on `Qwen/Qwen3.5-0.8B`, and **+10.5% to +15.5%** across 1B–3B models on IQ-9075 `HTP0`) with 100% layer offload. However, standard RTN, plain `imatrix`, and publicly distributed `Q4_0` GGUFs often degrade tool-calling and small-model accuracy.

By calibrating AutoRound with a 50/50 mix of **the target model's own BF16 tool-call/structured conversations** and **general-domain text (Wikitext)**, `Q4_0` cuts 128-chunk WikiText-2 KLD by **-32.7% to -65.9%** vs. same-calibration `imatrix` and public `Q4_0` releases while keeping full `Q4_0` decode speed.

### Headline Results Summary

| Model | `Q4_0` KLD Δ vs. `imatrix` | `Q4_0` KLD Δ vs. Public `Q4_0` | `Q4_0` `tg128` (HTP0) | `Q4_0` vs. `Q4_K_M` `tg128` |
|---|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | **-65.9%** (`0.0513`) | — (no public `Q4_0`) | **76.25 tok/s** | **+10.5%** |
| `openbmb/MiniCPM5-2B` | **-60.0%** (`0.0441`) | **-62.6%** (`bartowski`) | **33.02 tok/s** | **+13.4%** |
| `Qwen/Qwen3-1.7B` | **-38.6%** (`0.0735`) | **-38.6%** (`unsloth`) | **41.83 tok/s** | **+12.4%** |
| `ibm-granite/granite-4.2-3b` | **-40.6%** (`0.0778`) | **-54.2%** (`ibm-granite`) | **19.77 tok/s** | **+15.5%** |
| `meta-llama/Llama-3.2-3B-Instruct` | **-32.7%** (`0.0231`)¹ | **-33.0%** (`unsloth`) | **24.64 tok/s** | **+13.2%** |

¹ `Llama-3.2-3B-Instruct` `Q4_0` used `--no-alg-ext --disable-torch-compile` (see [Troubleshooting](#format-decision--troubleshooting)).

---

## Prerequisites

1. **CUDA GPU host**: 12–24 GB VRAM is sufficient for 0.8B–4B models (`auto-round==0.16.1`, `transformers==5.26.0`, `torch==2.15.0+cu132`, `datasets==5.2.0`).
2. **Python environment**:

```sh
python3 -m venv .venv-autoround
.venv-autoround/bin/pip install -r recipes/autoround-gguf/requirements.txt
```

3. **Initialized `llama.cpp` checkout & host tools**:
   The `llama.cpp/` submodule at the root of this repository works out of the box (`quantize.sh` automatically sets `LLAMA_CPP_ROOT` and `PYTHONPATH` to `llama.cpp/gguf-py`). For KLD validation and optional `imatrix` A/B baselines, build the host `llama.cpp` binaries (`llama-perplexity`, `llama-imatrix`, `llama-quantize`):

```sh
cmake -S llama.cpp -B build-llama-host -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-llama-host -j --target llama-perplexity llama-imatrix llama-quantize
```

*(Omit `-DGGML_CUDA=ON` if running validation on CPU.)*

---

## Step 1: Prepare Target-Native Calibration Data (`make_calib.py`)

AutoRound drops calibration samples shorter than `--seqlen` (default `512`). `make_calib.py` packs short conversations until each sample reaches `--min-conv-tokens` (default `600`), filters general text to `--min-wiki-tokens` (default `512`), shuffles deterministically, and writes `calib.jsonl` (`{"text": ...}`) plus an optional plain-text mirror (`--out-txt`) for `llama-imatrix`.

> **Important**: Always pass `--model <target_model>` so `make_calib.py` applies the **target model's native chat template** and tokenizer, and generate `--conversations` from the target model's own BF16 weights.

### Input Formats

- **`--conversations`** (JSONL, one object per line): either chat messages with optional tool schemas, or pre-rendered text:

```json
{"messages": [{"role": "user", "content": "Check weather in Tokyo."}], "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}
{"text": "<pre-formatted conversation text>"}
```

- **`--bfcl-dir`**: alternatively, point to a directory of BFCL `*_result.json` logs.
- **`--wikitext`**: general-domain text as JSONL (`{"text": "..."}`) or blank-line-separated `.txt` (`--wikitext-format auto|jsonl|txt`).

### Command

```sh
.venv-autoround/bin/python recipes/autoround-gguf/make_calib.py \
    --model Qwen/Qwen3.5-0.8B \
    --conversations path/to/bf16_conversations.jsonl \
    --wikitext path/to/wikitext.jsonl \
    --n-conv 128 --n-wiki 128 \
    --out calib.jsonl \
    --out-txt calib.txt
```

### `make_calib.py` Options

| Option | Default | Description |
|---|---|---|
| `--model` | (required) | Hugging Face model ID or local snapshot path for `AutoTokenizer` |
| `--conversations` | — | Input JSONL (`{"messages": ..., "tools": ...}` or `{"text": ...}`) |
| `--bfcl-dir` | — | Directory of BFCL `*_result.json` logs |
| `--wikitext` | — | General-domain text file (`.jsonl` or `.txt`) |
| `--wikitext-format` | `auto` | `auto`, `jsonl`, or `txt` |
| `--n-conv` | `128` | Number of packed conversation samples |
| `--n-wiki` | `128` | Number of general-text samples |
| `--min-conv-tokens` | `600` | Minimum tokens per packed conversation sample |
| `--min-wiki-tokens` | `512` | Minimum tokens per general-text sample |
| `--seed` | `7` | Deterministic shuffle seed |
| `--out` | (required) | Output calibration JSONL path |
| `--out-txt` | — | Optional plain-text mirror for `llama-imatrix` |

Run the offline unit tests for `make_calib.py`:

```sh
python3 -m unittest discover -s recipes/autoround-gguf -p 'test_*.py'
```

---

## Step 2: Quantize to GGUF (`quantize.sh`)

For `Q4_0` (fastest HTP v73 decode):

```sh
PATH="$PWD/.venv-autoround/bin:$PATH" \
recipes/autoround-gguf/quantize.sh \
    --model Qwen/Qwen3.5-0.8B \
    --dataset calib.jsonl \
    --format q4_0 \
    --disable-mtp-export \
    --out outputs/qwen35_08b_q4_0
```

For `Q4_K_M` (maximum accuracy):

```sh
PATH="$PWD/.venv-autoround/bin:$PATH" \
recipes/autoround-gguf/quantize.sh \
    --model Qwen/Qwen3.5-0.8B \
    --dataset calib.jsonl \
    --format q4_k_m \
    --disable-mtp-export \
    --out outputs/qwen35_08b_q4_k_m
```

For `meta-llama/Llama-3.2-3B-Instruct` in `Q4_0` (disables `SignRoundV2` to avoid Layer 0 outlier spikes):

```sh
PATH="$PWD/.venv-autoround/bin:$PATH" \
recipes/autoround-gguf/quantize.sh \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --dataset calib.jsonl \
    --format q4_0 \
    --no-alg-ext \
    --disable-torch-compile \
    --out outputs/llama32_3b_q4_0
```

> **Note**: Omit `--disable-mtp-export` for models without MTP layers (e.g., Llama 3.2, Gemma 3, Qwen3). Use `--dry-run` to inspect the resolved environment and `auto-round` command before running.

### `quantize.sh` Options

| Option | Default | Description |
|---|---|---|
| `--model` | (required) | Hugging Face model ID or local snapshot path |
| `--dataset` | (required) | Calibration JSONL produced by `make_calib.py` |
| `--out` | (required) | Output directory for exported GGUF files |
| `--format` | `q4_0` | GGUF quantization format (`q4_0`, `q4_k_m`, `q3_k_s`, `q2_k_s`, etc.) |
| `--iters` | `200` | AutoRound tuning iterations |
| `--nsamples` | `256` | Calibration sample count |
| `--seqlen` | `512` | Calibration sequence length |
| `--disable-mtp-export` | off | Export `AR_DISABLE_GGUF_MTP_EXPORT=1` (recommended for Qwen3.5) |
| `--llama-cpp-root` | `<repo>/llama.cpp` | Path to `llama.cpp` checkout (`gguf-py` added to `PYTHONPATH`) |
| `--auto-round` | `auto-round` | Path to `auto-round` executable |
| `--no-alg-ext` | off | Pass `--no-enable_alg_ext` instead of `--enable_alg_ext` |
| `--disable-torch-compile` | off | Pass `--disable_torch_compile` to `auto-round` |
| `--dry-run` | off | Print resolved environment and command without executing |

---

## Step 3: Validate Quality & Hexagon HTP v73 Performance

AutoRound optimization is slightly non-deterministic across runs, so always validate newly exported GGUFs before deployment.

### 3a. Generate BF16 Reference Logits (Once per Model)

```sh
.venv-autoround/bin/python llama.cpp/convert_hf_to_gguf.py \
    path/to/hf_model_snapshot --outtype bf16 --outfile bf16.gguf

./build-llama-host/bin/llama-perplexity \
    -m bf16.gguf -f wikitext-2-raw/wiki.test.raw \
    --chunks 128 -ngl 99 --save-all-logits bf16.logits
```

### 3b. Measure 128-Chunk KLD & PPL vs. BF16

```sh
./build-llama-host/bin/llama-perplexity \
    -m outputs/qwen35_08b_q4_0/*.gguf -f wikitext-2-raw/wiki.test.raw \
    --chunks 128 -ngl 99 --kl-divergence --kl-divergence-base bf16.logits
```

Inspect **Mean KLD**, **Median KLD**, **99.0% KLD**, and **Maximum KLD**:
- If Mean KLD spikes while Median KLD improves over `imatrix` (as seen on `Llama-3.2-3B-Instruct` `Q4_0`), re-quantize with `--no-alg-ext --disable-torch-compile`.
- To run a fair A/B baseline against `llama-imatrix` using `--out-txt calib.txt`:

```sh
./build-llama-host/bin/llama-imatrix -m bf16.gguf -f calib.txt --chunks 256 -ngl 99 -o imatrix.gguf
./build-llama-host/bin/llama-quantize --imatrix imatrix.gguf bf16.gguf imatrix_q4_0.gguf Q4_0
```

### 3c. Target Hexagon HTP v73 Throughput, Offload & Parity

1. **Throughput (`llama-bench`)**:

```sh
./run.sh llama-bench -m model.gguf -dev HTP0 -ngl 99 -fa on -b 2048 -ub 512 -t 8 -r 3 -p 512 -n 128
```

2. **Verify Real HTP Offload & Compare Greedy Output vs. CPU**:

```sh
GGML_HEXAGON_VERBOSE=1 ./run.sh llama-completion \
    -m model.gguf -dev HTP0 -ngl 99 -fa on -t 8 -c 2048 -b 512 -ub 512 \
    --temp 0 --seed 42 -n 64 --no-display-prompt -no-cnv -lv 5 \
    -p "Explain the difference between symmetric and asymmetric quantization in three concise bullet points:" \
    > htp0.txt 2> htp0.err

./run.sh llama-completion \
    -m model.gguf -dev none -ngl 0 -fa on -t 8 -c 2048 -b 512 -ub 512 \
    --temp 0 --seed 42 -n 64 --no-display-prompt -no-cnv \
    -p "Explain the difference between symmetric and asymmetric quantization in three concise bullet points:" \
    > cpu.txt 2> cpu.err
```

Confirm `htp0.err` logs `offloaded N/N layers` and `execute-op` lines (ensuring no silent CPU fallback).

---

## Format Decision & Troubleshooting

- **`Q4_0` vs. `Q4_K_M`**: Use `Q4_0` for lowest decode latency (`+10.5%` to `+27%` faster `tg128` than `Q4_K_M`) and smallest footprint; use `Q4_K_M` when maximum accuracy is needed.
- **`Llama-3.2-3B-Instruct` `Q4_0` outlier spikes**: `--enable_alg_ext` (`SignRoundV2`) causes Layer 0 outlier chunks (`0.1210` mean KLD). Pass `--no-alg-ext --disable-torch-compile` to get `0.0231` mean KLD (`-32.7%` vs. `imatrix`). `--disable-torch-compile` avoids a `torch.compile` `SIGSEGV (11)` observed with `--no-enable_alg_ext` under `auto-round==0.16.1`.
- **Single-buffer FastRPC mmap limit on `HTP0`**: If a ~2 GB `Q4_K_M` model fails with `ggml-hex: fastrpc_mmap failed`, set `GGML_HEXAGON_MBUF=,512M` to cap static host-buffer allocations.
- **Known incompatibilities in `auto-round==0.16.1` + `transformers==5.26.0` (24 GB VRAM)**:
  - `LiquidAI/LFM3-1.7B`: fails in AutoRound block-forward hook (`modeling_lfm3.py` `cos, sin = position_embeddings` receives `None`).
  - `google/gemma-4-E2B-it`: requires `pillow`/`torchvision`, and `quantize_embedding_layer` OOMs on 24 GB VRAM (8.75 GiB allocation) and stalls on CPU fallback.
  - `microsoft/Phi-4-mini-instruct`: custom model code fails under `transformers==5.26.0` (`ImportError: cannot import name 'LossKwargs' from 'transformers.utils'`).
