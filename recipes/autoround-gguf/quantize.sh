#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: quantize.sh --model <model> --dataset <calib.jsonl> --out <output_dir> [options]

Options:
  --format <fmt>           GGUF quantization format (default: q4_0; e.g. q4_0, q4_k_m, q3_k_s, q2_k_s)
  --iters <N>              AutoRound tuning iterations (default: 200)
  --nsamples <N>           Calibration sample count (default: 256)
  --seqlen <N>             Calibration sequence length (default: 512)
  --disable-mtp-export     Export AR_DISABLE_GGUF_MTP_EXPORT=1 (recommended for Qwen3.5)
  --llama-cpp-root <dir>   Path to llama.cpp checkout (defaults to repo's llama.cpp/ if present)
  --auto-round <bin>       Path to auto-round executable (default: auto-round)
  --no-alg-ext             Disable --enable_alg_ext
  --disable-torch-compile  Pass --disable_torch_compile to auto-round
  --dry-run                Print resolved environment and command without running
  -h, --help               Show this help
EOF
}

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)

model=""
dataset=""
out_dir=""
fmt="q4_0"
iters=200
nsamples=256
seqlen=512
disable_mtp=0
llama_cpp_root=""
auto_round_bin="auto-round"
alg_ext=1
disable_torch_compile=0
dry_run=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) model=$2; shift 2 ;;
        --dataset) dataset=$2; shift 2 ;;
        --out) out_dir=$2; shift 2 ;;
        --format) fmt=$2; shift 2 ;;
        --iters) iters=$2; shift 2 ;;
        --nsamples) nsamples=$2; shift 2 ;;
        --seqlen) seqlen=$2; shift 2 ;;
        --disable-mtp-export) disable_mtp=1; shift ;;
        --llama-cpp-root) llama_cpp_root=$2; shift 2 ;;
        --auto-round) auto_round_bin=$2; shift 2 ;;
        --no-alg-ext) alg_ext=0; shift ;;
        --disable-torch-compile) disable_torch_compile=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "$model" ] || [ -z "$dataset" ] || [ -z "$out_dir" ]; then
    echo "error: --model, --dataset, and --out are required" >&2
    usage >&2
    exit 2
fi

if [ -z "$llama_cpp_root" ] && [ -d "$repo_root/llama.cpp/gguf-py" ]; then
    llama_cpp_root="$repo_root/llama.cpp"
fi

if [ -n "$llama_cpp_root" ]; then
    export LLAMA_CPP_ROOT="$llama_cpp_root"
    export PYTHONPATH="$llama_cpp_root/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
fi

if [ "$disable_mtp" -eq 1 ]; then
    export AR_DISABLE_GGUF_MTP_EXPORT=1
fi

cmd=(
    "$auto_round_bin"
    --model "$model"
    --format "gguf:$fmt"
    --iters "$iters"
    --dataset "$dataset"
    --nsamples "$nsamples"
    --seqlen "$seqlen"
    --output_dir "$out_dir"
)
if [ "$alg_ext" -eq 1 ]; then
    cmd+=(--enable_alg_ext)
else
    cmd+=(--no-enable_alg_ext)
fi
if [ "$disable_torch_compile" -eq 1 ]; then
    cmd+=(--disable_torch_compile)
fi

if [ "$dry_run" -eq 1 ]; then
    printf 'LLAMA_CPP_ROOT=%s\n' "${LLAMA_CPP_ROOT:-}"
    printf 'AR_DISABLE_GGUF_MTP_EXPORT=%s\n' "${AR_DISABLE_GGUF_MTP_EXPORT:-0}"
    printf 'CMD:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$out_dir"
"${cmd[@]}"

echo "Generated GGUF files:"
find "$out_dir" -maxdepth 3 -type f -name '*.gguf' ! -name '*mmproj*' -print0 | xargs -0 -r sha256sum
