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
  --seed <N>               AutoRound random seed (default: 42, auto-round's own default)
  --alg-ext                Pass --enable_alg_ext (default for every format except q4_0)
  --no-alg-ext             Pass --no-enable_alg_ext --disable_torch_compile (default for q4_0)
  --disable-torch-compile  Also pass --disable_torch_compile with --alg-ext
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
seed=42
alg_ext=auto
disable_torch_compile=0
dry_run=0

# value of an option that takes one; fails clearly instead of tripping `set -u`
need_value() {
    if [ "$#" -lt 2 ] || [ -z "$2" ] || [ "${2#--}" != "$2" ]; then
        echo "error: $1 needs a value" >&2
        usage >&2
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) need_value "$@"; model=$2; shift 2 ;;
        --dataset) need_value "$@"; dataset=$2; shift 2 ;;
        --out) need_value "$@"; out_dir=$2; shift 2 ;;
        --format) need_value "$@"; fmt=$2; shift 2 ;;
        --iters) need_value "$@"; iters=$2; shift 2 ;;
        --nsamples) need_value "$@"; nsamples=$2; shift 2 ;;
        --seqlen) need_value "$@"; seqlen=$2; shift 2 ;;
        --seed) need_value "$@"; seed=$2; shift 2 ;;
        --disable-mtp-export) disable_mtp=1; shift ;;
        --llama-cpp-root) need_value "$@"; llama_cpp_root=$2; shift 2 ;;
        --auto-round) need_value "$@"; auto_round_bin=$2; shift 2 ;;
        --alg-ext) alg_ext=1; shift ;;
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

# --enable_alg_ext (SignRoundV2): better for Q4_K_M on every tested model, but for Q4_0 it varied
# with the seed and was much worse on two of five models (BENCHMARKS.md), so q4_0 defaults to off.
# Without it, auto-round 0.16.1 crashed in torch.compile (SIGSEGV); --disable_torch_compile avoids that.
fmt=$(printf '%s' "$fmt" | tr '[:upper:]' '[:lower:]')
if [ "$alg_ext" = auto ]; then
    if [ "$fmt" = q4_0 ]; then alg_ext=0; else alg_ext=1; fi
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
    --seed "$seed"
    --output_dir "$out_dir"
)
if [ "$alg_ext" -eq 1 ]; then
    cmd+=(--enable_alg_ext)
    if [ "$disable_torch_compile" -eq 1 ]; then
        cmd+=(--disable_torch_compile)
    fi
else
    cmd+=(--no-enable_alg_ext --disable_torch_compile)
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
