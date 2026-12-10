# AutoRound GGUF Quantization Recipe for Hexagon HTP v73

This recipe builds **`Q4_0`** and **`Q4_K_M`** GGUF models with [Intel AutoRound](https://github.com/intel/auto-round) (`--iters 200`) from calibration data that the target model generates itself. `Q4_0` is made without `--enable_alg_ext` and `Q4_K_M` with it (see [Format Decision](#format-decision--troubleshooting)).

The measurements behind this recipe (five 1B–3B models, three AutoRound seeds for `Q4_0`, `imatrix` and public `Q4_0` baselines, KLD on the device, speed on HTP v73) are in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

## Why AutoRound `Q4_0` for Hexagon HTP v73?

On HTP v73, `Q4_0` decodes faster than `Q4_K_M`: 8.8–14.0% on a QCS9075 development kit and 5.4–8.9% on an HTP v73 FuSa board (`tg128`, `HTP0`). Plain `imatrix` and public `Q4_0` GGUFs lose much more accuracy than `Q4_K_M`, though.

Calibrated on a 50/50 mix of **the target model's own BF16 conversations** (tool calls and short explanations) and **WikiText-2 text**, AutoRound `Q4_0` lowers the 128-chunk WikiText-2 KLD against BF16 by **35.8–62.7%** compared with `imatrix` `Q4_0` built from the same calibration text, and by **35.2–57.8%** compared with four public `Q4_0` releases, at the same speed as those `Q4_0` files.

It does not reach `Q4_K_M`: AutoRound `Q4_K_M` is the most accurate file on every tested model, and even `imatrix` `Q4_K_M` beats AutoRound `Q4_0` on three of the five.

### Results Summary

Mean KLD vs. BF16 (128 chunks, CUDA). AutoRound `Q4_0` is the mean of three seeds; speeds are from the development kit with ggml-hexagon-fusa `64423fc`.

| Model | AutoRound `Q4_0` | vs. `imatrix` `Q4_0` | vs. public `Q4_0` | `imatrix` `Q4_K_M` | AutoRound `Q4_K_M` | `Q4_0` `tg128` | `Q4_0` vs. `Q4_K_M` `tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openbmb/MiniCPM5-1B` | 0.0552 | −62.7% | — (no public `Q4_0`) | 0.0851 | 0.0304 | 76.81 tok/s | +10.2% |
| `Qwen/Qwen3-1.7B` | 0.0776 | −35.8% | −35.2% | 0.0542 | 0.0500 | 41.94 tok/s | +8.8% |
| `openbmb/MiniCPM5-2B` | 0.0498 | −54.6% | −57.8% | 0.0598 | 0.0245 | 34.21 tok/s | +13.2% |
| `meta-llama/Llama-3.2-3B-Instruct` | 0.0216 | −36.0% | −37.3% | 0.0200 | 0.0115 | 25.04 tok/s | +14.0% |
| `ibm-granite/granite-4.2-3b` | 0.0755 | −41.0% | −55.6% | 0.0519 | 0.0335 | 22.47 tok/s | +13.6% |

---

## Prerequisites

1. **CUDA GPU host**: tested on one 24 GB GPU with 1B–3B models (AutoRound's peak GPU memory was 8.5 GB, on `Llama-3.2-3B-Instruct`). `google/gemma-4-E2B-it` ran out of memory on 24 GB (see [Troubleshooting](#format-decision--troubleshooting)).
2. **Python environment** (Python 3.11 or newer; tested with 3.12 and the pinned versions in `requirements.txt`):

```sh
python3 -m venv .venv-autoround
.venv-autoround/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
    -r recipes/autoround-gguf/requirements.txt
```

   Pick the PyTorch index that matches your CUDA driver.

3. **`llama.cpp` checkout and host tools**:
   The `llama.cpp/` submodule at the root of this repository works as is (`quantize.sh` sets `LLAMA_CPP_ROOT` and `PYTHONPATH` to `llama.cpp/gguf-py`). For KLD checks and `imatrix` baselines, build the host tools:

```sh
cmake -S llama.cpp -B build-llama-host -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-llama-host -j --target llama-perplexity llama-imatrix llama-quantize
```

   *(Omit `-DGGML_CUDA=ON` to run the checks on the CPU.)*

4. **WikiText-2** (`wiki.train.raw` for calibration, `wiki.test.raw` for validation):

```sh
sh llama.cpp/scripts/get-wikitext-2.sh   # unpacks wikitext-2-raw/ in the current directory
```

---

## Step 1: Prepare Target-Native Calibration Data

### 1a. Generate conversations with the BF16 model (`gen_self_calib.py`)

```sh
.venv-autoround/bin/python recipes/autoround-gguf/gen_self_calib.py \
    --model Qwen/Qwen3-1.7B --out self_calib.jsonl
```

The model answers 400 fixed prompts ([`self_calib_prompts.py`](self_calib_prompts.py): weather, documentation search, arithmetic and calendar tool calls, and short explanations) greedily on the GPU, up to 192 new tokens each, in its own chat template with the tool schemas. Each line of `self_calib.jsonl` is `{"text": prompt + answer + eos}`.

### 1b. Build the calibration set (`make_calib.py`)

AutoRound drops calibration samples shorter than `--seqlen` (default `512`). `make_calib.py` packs short conversations until each sample reaches `--min-conv-tokens` (default `600`), cuts plain general text into `--wiki-chunk-chars` (default `4096`) character pieces and keeps those with at least `--min-wiki-tokens` (default `512`) tokens, shuffles deterministically, and writes `calib.jsonl` (`{"text": ...}`) plus the same text as plain text (`--out-txt`) for `llama-imatrix`.

```sh
.venv-autoround/bin/python recipes/autoround-gguf/make_calib.py \
    --model Qwen/Qwen3-1.7B \
    --conversations self_calib.jsonl \
    --wikitext wikitext-2-raw/wiki.train.raw \
    --n-conv 128 --n-wiki 128 \
    --out calib.jsonl \
    --out-txt calib.txt
```

> **Important**: pass the target model as `--model` so the tokenizer (and, for `messages` input, the chat template) is the target's, and generate `--conversations` with the target model's own BF16 weights.

### Input Formats

- **`--conversations`** (JSONL, one object per line): either chat messages with optional tool schemas, or pre-rendered text:

```json
{"messages": [{"role": "user", "content": "Check weather in Tokyo."}], "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}
{"text": "<pre-formatted conversation text>"}
```

- **`--bfcl-dir`**: alternatively, a directory of BFCL `*_result.json` logs.
- **`--wikitext`**: general-domain text, either JSONL (`{"text": "..."}`, one sample per line) or plain text (`.txt`/`.raw`), which is cut into consecutive `--wiki-chunk-chars` (default `4096`) character pieces (`--wikitext-format auto|jsonl|txt`).

### `make_calib.py` Options

| Option | Default | Description |
|---|---|---|
| `--model` | (required) | Hugging Face model ID or local snapshot path for `AutoTokenizer` |
| `--conversations` | — | Input JSONL (`{"messages": ..., "tools": ...}` or `{"text": ...}`) |
| `--bfcl-dir` | — | Directory of BFCL `*_result.json` logs |
| `--wikitext` | — | General-domain text file (`.jsonl`, or plain text) |
| `--wikitext-format` | `auto` | `auto` (`.jsonl` is JSONL, anything else plain text), `jsonl`, or `txt` |
| `--wiki-chunk-chars` | `4096` | Characters per sample when `--wikitext` is plain text |
| `--n-conv` | `128` | Number of packed conversation samples |
| `--n-wiki` | `128` | Number of general-text samples |
| `--min-conv-tokens` | `600` | Minimum tokens per packed conversation sample |
| `--min-wiki-tokens` | `512` | Minimum tokens per general-text sample |
| `--seed` | `7` | Deterministic shuffle seed |
| `--out` | (required) | Output calibration JSONL path |
| `--out-txt` | — | Optional plain-text copy for `llama-imatrix` |

Run the offline unit tests for `make_calib.py` and `quantize.sh`:

```sh
python3 -m unittest discover -s recipes/autoround-gguf -p 'test_*.py'
```

---

## Step 2: Quantize to GGUF (`quantize.sh`)

`Q4_0` (fastest decode on HTP v73; without `--enable_alg_ext` by default):

```sh
PATH="$PWD/.venv-autoround/bin:$PATH" \
recipes/autoround-gguf/quantize.sh \
    --model Qwen/Qwen3-1.7B \
    --dataset calib.jsonl \
    --format q4_0 \
    --out outputs/qwen3_1_7b_q4_0
```

`Q4_K_M` (most accurate; with `--enable_alg_ext` by default):

```sh
PATH="$PWD/.venv-autoround/bin:$PATH" \
recipes/autoround-gguf/quantize.sh \
    --model Qwen/Qwen3-1.7B \
    --dataset calib.jsonl \
    --format q4_k_m \
    --out outputs/qwen3_1_7b_q4_k_m
```

> **Note**: for models with MTP layers (Qwen3.5), add `--disable-mtp-export`; the models in `BENCHMARKS.md` have none. Use `--dry-run` to print the resolved environment and `auto-round` command without running it.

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
| `--seed` | `42` | AutoRound random seed (AutoRound's own default) |
| `--alg-ext` | on except `q4_0` | Pass `--enable_alg_ext` |
| `--no-alg-ext` | on for `q4_0` | Pass `--no-enable_alg_ext --disable_torch_compile` |
| `--disable-torch-compile` | off | Also pass `--disable_torch_compile` with `--alg-ext` |
| `--disable-mtp-export` | off | Export `AR_DISABLE_GGUF_MTP_EXPORT=1` (for Qwen3.5) |
| `--llama-cpp-root` | `<repo>/llama.cpp` | Path to `llama.cpp` checkout (`gguf-py` added to `PYTHONPATH`) |
| `--auto-round` | `auto-round` | Path to `auto-round` executable |
| `--dry-run` | off | Print resolved environment and command without executing |

---

## Step 3: Validate Quality and Hexagon HTP v73 Performance

AutoRound is not deterministic: the same seed and calibration can give a different file, and with `--enable_alg_ext` the `Q4_0` result of two models varied widely between seeds. **Check every exported GGUF before using it.**

### 3a. BF16 Reference Logits (once per model)

```sh
.venv-autoround/bin/python llama.cpp/convert_hf_to_gguf.py \
    path/to/hf_model_snapshot --outtype bf16 --outfile bf16.gguf

./build-llama-host/bin/llama-perplexity \
    -m bf16.gguf -f wikitext-2-raw/wiki.test.raw -c 512 \
    --chunks 128 -ngl 99 --save-all-logits bf16.logits
```

### 3b. 128-Chunk KLD and PPL vs. BF16

```sh
./build-llama-host/bin/llama-perplexity \
    -m outputs/qwen3_1_7b_q4_0/*.gguf -f wikitext-2-raw/wiki.test.raw -c 512 \
    --chunks 128 -ngl 99 --kl-divergence --kl-divergence-base bf16.logits
```

Look at **Mean KLD**, **Median KLD**, **99.0% KLD** and **Maximum KLD**:
- If the mean KLD is much higher than the median suggests (rare chunks with very large KLD, as with `Llama-3.2-3B-Instruct` `Q4_0` and `--enable_alg_ext`), re-quantize without `--enable_alg_ext` or with another `--seed`.
- For an `imatrix` baseline from the same calibration text (`--out-txt calib.txt`):

```sh
./build-llama-host/bin/llama-imatrix -m bf16.gguf -f calib.txt --chunks 256 -c 512 --parse-special -ngl 99 -o imatrix.gguf
./build-llama-host/bin/llama-quantize --imatrix imatrix.gguf bf16.gguf imatrix_q4_0.gguf Q4_0
```

### 3c. On HTP v73

`./run.sh` below stands for however you start the tools on the device (environment and library paths).

1. **Throughput (`llama-bench`)**:

```sh
./run.sh llama-bench -m model.gguf -dev HTP0 -ngl 99 -fa on -b 2048 -ub 512 -t 8 -r 3 -p 512 -n 128
```

2. **Offload**: check that `GGML_HEXAGON_VERBOSE=1` logs `offloaded N/N layers` and `execute-op` lines (the backend falls back to the CPU silently otherwise):

```sh
GGML_HEXAGON_VERBOSE=1 ./run.sh llama-completion -m model.gguf -dev HTP0 -ngl 99 -fa on \
    -p "Hello" -n 8 -no-cnv -lv 5 2>&1 | grep -E "offloaded|execute-op" | head
```

3. **KLD on the device**: save 16-chunk BF16 logits on the host (`--chunks 16 --save-all-logits bf16_c16.logits`), copy them and `wiki.test.raw` to the device, and run the same file on `HTP0` and on the CPU:

```sh
./run.sh llama-perplexity -m model.gguf -f wiki.test.raw --chunks 16 -c 512 -fa on -t 8 \
    -dev HTP0 -ngl 99 --kl-divergence --kl-divergence-base bf16_c16.logits
./run.sh llama-perplexity -m model.gguf -f wiki.test.raw --chunks 16 -c 512 -fa on -t 8 \
    -dev none -ngl 0 --kl-divergence --kl-divergence-base bf16_c16.logits
```

   `HTP0` gives a higher KLD than the CPU (+0.007 to +0.038 over the CUDA host in `BENCHMARKS.md`, apart from one file that was already far off), but the order between files stays the same except for files within about 2% of each other.

---

## Format Decision & Troubleshooting

- **`Q4_0` vs. `Q4_K_M`**: use `Q4_0` for the fastest decode (8.8–14.0% faster `tg128` than `Q4_K_M` on the development kit, 5.4–8.9% on the FuSa board); use `Q4_K_M` when accuracy matters more.
- **`--enable_alg_ext` (SignRoundV2)**: it helped `Q4_K_M` on every tested model, but for `Q4_0` it made `Llama-3.2-3B-Instruct` (mean KLD 0.057–0.112 over three seeds, vs. 0.021–0.022 without) and `granite-4.2-3b` (0.079–0.147 vs. 0.075–0.076) much worse, while helping the other three by 4.9–11.2%. `quantize.sh` therefore leaves it off for `q4_0`; pass `--alg-ext` to try it, and check the KLD.
- **`--disable_torch_compile`**: with `--no-enable_alg_ext`, `auto-round==0.16.1` crashed in `torch.compile` (`SIGSEGV (11)`); `quantize.sh` passes `--disable_torch_compile` whenever `--enable_alg_ext` is off.
- **File size**: for `Qwen3-1.7B`, the GGUF conversion in this setup (AutoRound's export and the `imatrix` files alike) writes a separate `output.weight` that the public file leaves out, and AutoRound also keeps `token_embd.weight` in `Q6_K`. Its `Q4_0` file (1,249 MiB) is therefore larger than the public one (1,008 MiB) and than `imatrix` `Q4_K_M` (1,223 MiB).
- **FastRPC mapping limit on `HTP0`**: if a ~2 GB model fails to map its weights on the development kit (`fastrpc_mmap failed`, or an abort in `ggml_hexagon_session::mmap_buffers`; it happened with `Llama-3.2-3B-Instruct` `Q4_K_M`), set `GGML_HEXAGON_MBUF=,512M` to cap the size of each host buffer.
- **Known incompatibilities with `auto-round==0.16.1` and `transformers==5.26.0` (24 GB GPU)**:
  - `LiquidAI/LFM3-1.7B`: fails in the AutoRound block-forward hook (`modeling_lfm3.py` `cos, sin = position_embeddings` receives `None`).
  - `google/gemma-4-E2B-it`: requires `pillow`/`torchvision`, and `quantize_embedding_layer` runs out of memory on the 24 GB GPU (8.75 GiB allocation) and stalls on the CPU fallback.
  - `microsoft/Phi-4-mini-instruct`: custom model code fails under `transformers==5.26.0` (`ImportError: cannot import name 'LossKwargs' from 'transformers.utils'`).
