#!/bin/sh
# Verify bit-exact output parity between cooperative (GGML_HEXAGON_AUTOPREEMPT=0)
# and forced (GGML_HEXAGON_AUTOPREEMPT=1) modes on an AUTOPREEMPT=ON package (ap1).
# Optionally pass --ref <ap0 pkg> to also compare against an AUTOPREEMPT=OFF build.
#
# POSIX sh (busybox compatible); never uses SIGKILL.
#
# usage: scripts/ap-parity.sh [--ref <ap0 pkg>] <ap1 pkg> <kit dir> <out dir> [step]...
#
#   llm      llama-completion greedy (Qwen3-0.6B, Qwen3.5-0.8B): exact output MD5 parity
#   prefill  Qwen3-0.6B 12.7k-token prefill (-fa on, greedy 4 tokens): exact output MD5 parity
#   rows     test-hexagon-mm-rows HTP0 (requires flat-test package): 2-4 row HMX matmul bit-parity
#   split    test-hexagon-split-state / -split-norm / -index-split (requires flat-test package)
#   asr      run-asr.sh streaming on HTP0 (ja_second, input): exact transcription MD5 parity
#   sv       run-sensevoice.sh on HTP0 (input, input30, browser-captured, short100): exact JSON MD5 parity
#
# Environment:
#   PROBE=<dir>           optional directory containing vtcmlat + skel (non-FuSa device only);
#                         when set, runs VTCM/HMX contention concurrently during ap1_forced to
#                         exercise real hardware CRM preemption and HMX accumulator clearing.
#   PROBE_PERIOD_US       vtcmlat period in microseconds (default 25000).
#   TEST_PAUSE            seconds between runs (default 2).
#   ADSP_LIBRARY_PATH     as required by the target (run.sh prepends the package directory).
set -u

ref_pkg=""
if [ "${1:-}" = --ref ]; then
    ref_pkg=$(cd "${2:?--ref requires an ap0 package directory}" && pwd)
    shift 2
fi
ap1=$(cd "${1:?usage: $0 [--ref <ap0 pkg>] <ap1 pkg> <kit dir> <out dir> [step]...}" && pwd)
kit=$(cd "${2:?}" && pwd)
out=${3:?}; shift 3
mkdir -p "$out"; out=$(cd "$out" && pwd)
summary=$out/summary.txt
: > "$summary"

steps=${*:-llm prefill asr sv}
pause=${TEST_PAUSE:-2}

log() { echo "$*" | tee -a "$summary"; }
md5() { md5sum < "$1" | cut -c1-12; }
asr_text() {
    python3 -c "import json,sys,hashlib; t=json.load(open(sys.argv[1])).get('text',''); print(hashlib.md5(t.encode()).hexdigest()[:12])" "$1" 2>/dev/null || echo none
}

# Verify build identities before running anything so an ap0 package cannot pass as ap1.
if [ ! -f "$ap1/BUILD_INFO.txt" ]; then
    log "FAIL missing BUILD_INFO.txt in ap1 package"
    exit 2
fi
ap1_id=$(head -1 "$ap1/BUILD_INFO.txt")
log "ap1: $ap1_id"
if ! grep -Eq '^GGML_HEXAGON_AUTOPREEMPT[[:space:]]+ON$' "$ap1/BUILD_INFO.txt" &&
   ! printf '%s\n' "$ap1_id" | grep -q '\.ap1\.'; then
    log "FAIL ap1 package was not built with GGML_HEXAGON_AUTOPREEMPT=ON"
    exit 2
fi

modes="ap1_coop ap1_forced"
ref_mode="ap1_coop"
if [ -n "$ref_pkg" ]; then
    if [ ! -f "$ref_pkg/BUILD_INFO.txt" ]; then
        log "FAIL missing BUILD_INFO.txt in --ref ap0 package"
        exit 2
    fi
    ap0_id=$(head -1 "$ref_pkg/BUILD_INFO.txt")
    log "ap0: $ap0_id"
    if grep -Eq '^GGML_HEXAGON_AUTOPREEMPT[[:space:]]+ON$' "$ref_pkg/BUILD_INFO.txt"; then
        log "FAIL --ref package was built with GGML_HEXAGON_AUTOPREEMPT=ON"
        exit 2
    fi
    modes="ap0 ap1_coop ap1_forced"
    ref_mode="ap0"
fi

if [ -n "${PROBE:-}" ] && [ ! -x "$PROBE/vtcmlat" ]; then
    log "FAIL PROBE=$PROBE has no executable vtcmlat"
    exit 2
fi

failures=0
fail() {
    failures=$((failures + 1))
    log "FAIL $*"
}

pkg_for() {
    case $1 in
        ap0) echo "$ref_pkg" ;;
        ap1_coop|ap1_forced) echo "$ap1" ;;
    esac
}

# Run command under mode (ap0 | ap1_coop | ap1_forced) with optional PROBE contention on ap1_forced.
run_mode() { # mode timeout stdout stderr cmd...
    m=$1; t=$2; so=$3; se=$4; shift 4
    probe_pid=""
    if [ "$m" = ap1_forced ] && [ -n "${PROBE:-}" ]; then
        mkdir -p "$out/probe"
        (
            i=0
            while true; do
                LD_LIBRARY_PATH="$PROBE:${LD_LIBRARY_PATH:-}" \
                ADSP_LIBRARY_PATH="$PROBE;${ADSP_LIBRARY_PATH:-}" \
                    "$PROBE/vtcmlat" -d cdsp -p "${PROBE_PERIOD_US:-25000}" -H 800 -n 1200 -P -20 -t 2000000 \
                    -o "$out/probe/${m}_$i.csv" > "$out/probe/${m}_$i.log" 2>&1 || exit 0
                i=$((i + 1))
            done
        ) &
        probe_pid=$!
    fi
    case $m in
        ap0)
            (unset GGML_HEXAGON_AUTOPREEMPT; timeout -s TERM "$t" "$@" < /dev/null > "$so" 2> "$se")
            rc=$? ;;
        ap1_coop)
            (export GGML_HEXAGON_AUTOPREEMPT=0; timeout -s TERM "$t" "$@" < /dev/null > "$so" 2> "$se")
            rc=$? ;;
        ap1_forced)
            (export GGML_HEXAGON_AUTOPREEMPT=1; timeout -s TERM "$t" "$@" < /dev/null > "$so" 2> "$se")
            rc=$? ;;
    esac
    if [ -n "$probe_pid" ]; then
        kill -TERM "$probe_pid" 2>/dev/null || true
        wait "$probe_pid" 2>/dev/null || true
    fi
    return $rc
}

check_parity() { # label ref_hash mode hash rc
    lbl=$1; ref=$2; m=$3; h=$4; rc=$5
    if [ "$rc" -ne 0 ]; then
        fail "$lbl $m rc=$rc"
    elif [ "$h" = none ]; then
        fail "$lbl $m empty output"
    elif [ "$m" != "$ref_mode" ] && [ "$h" != "$ref" ]; then
        fail "$lbl $m hash=$h expected=$ref (DIFFERENT)"
    else
        log "ok $lbl $m rc=0 hash=$h"
    fi
}

M=$kit/models
A=$kit/audio
Q3=$M/Qwen3-0.6B-Q4_0.gguf
Q35=$M/Qwen3.5-0.8B-Q4_0.gguf
NM=$M/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
SM=$M/sensevoice-small-q8.gguf

for step in $steps; do
    log "## $step $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    case $step in
    llm)
        for mname in Q3 Q35; do
            eval mf=\$$mname
            ref=none
            for mode in $modes; do
                p=$(pkg_for "$mode")
                so=$out/llm_${mname}_${mode}.out
                se=$out/llm_${mname}_${mode}.err
                run_mode "$mode" 180 "$so" "$se" "$p/run.sh" llama-completion \
                    -m "$mf" -ngl 99 -dev HTP0 -no-cnv --temp 0 -s 1 -n 64 \
                    -p "The capital of France is" -lv 5
                rc=$?
                h=none; [ -s "$so" ] && h=$(md5 "$so")
                [ "$mode" = "$ref_mode" ] && ref=$h
                check_parity "llm_$mname" "$ref" "$mode" "$h" "$rc"
                [ "$pause" -gt 0 ] && sleep "$pause"
            done
        done ;;
    prefill)
        ref=none
        for mode in $modes; do
            p=$(pkg_for "$mode")
            so=$out/prefill_${mode}.out
            se=$out/prefill_${mode}.err
            run_mode "$mode" 600 "$so" "$se" "$p/run.sh" llama-completion \
                -m "$Q3" -ngl 99 -dev HTP0 -no-cnv --temp 0 -n 4 -c 13312 -fa on \
                -f "$kit/prompts/prompt12k.txt"
            rc=$?
            h=none; [ -s "$so" ] && h=$(md5 "$so")
            [ "$mode" = "$ref_mode" ] && ref=$h
            check_parity "prefill_12k" "$ref" "$mode" "$h" "$rc"
            [ "$pause" -gt 0 ] && sleep "$pause"
        done ;;
    rows)
        for mode in $modes; do
            p=$(pkg_for "$mode")
            if [ ! -x "$p/test-hexagon-mm-rows" ]; then
                fail "rows $mode missing test-hexagon-mm-rows (pass flat-test packages)"
                continue
            fi
            so=$out/rows_${mode}.out
            se=$out/rows_${mode}.err
            run_mode "$mode" 600 "$so" "$se" "$p/run.sh" test-hexagon-mm-rows HTP0
            rc=$?
            if [ "$rc" -ne 0 ]; then
                fail "rows $mode rc=$rc"
            else
                log "ok rows $mode rc=0 $(tail -1 "$so")"
            fi
        done ;;
    split)
        for bin in test-hexagon-split-state test-hexagon-split-norm test-hexagon-index-split; do
            for mode in $modes; do
                p=$(pkg_for "$mode")
                if [ ! -x "$p/$bin" ]; then
                    fail "split $bin $mode missing binary (pass flat-test packages)"
                    continue
                fi
                so=$out/${bin}_${mode}.out
                se=$out/${bin}_${mode}.err
                run_mode "$mode" 600 "$so" "$se" "$p/run.sh" "$bin"
                rc=$?
                if [ "$rc" -ne 0 ]; then
                    fail "split $bin $mode rc=$rc"
                else
                    log "ok split $bin $mode rc=0"
                fi
            done
        done ;;
    asr)
        for w in ja_second input; do
            ref=none
            for mode in $modes; do
                p=$(pkg_for "$mode")
                so=$out/asr_${w}_${mode}.json
                se=$out/asr_${w}_${mode}.err
                ASR_DEVICE=HTP0 run_mode "$mode" 300 "$so" "$se" "$p/run-asr.sh" \
                    "$NM" "$A/$w.wav" --language ja-JP --json
                rc=$?
                h=$(asr_text "$so")
                [ "$mode" = "$ref_mode" ] && ref=$h
                check_parity "asr_$w" "$ref" "$mode" "$h" "$rc"
                [ "$pause" -gt 0 ] && sleep "$pause"
            done
        done ;;
    sv)
        for w in input input30 browser-captured short100; do
            ref=none
            for mode in $modes; do
                p=$(pkg_for "$mode")
                so=$out/sv_${w}_${mode}.json
                se=$out/sv_${w}_${mode}.err
                SENSEVOICE_DEVICE=HTP0 run_mode "$mode" 180 "$so" "$se" "$p/run-sensevoice.sh" \
                    "$SM" "$A/$w.wav" --json --threads 4
                rc=$?
                h=none; [ -s "$so" ] && h=$(md5 "$so")
                [ "$mode" = "$ref_mode" ] && ref=$h
                check_parity "sv_$w" "$ref" "$mode" "$h" "$rc"
                [ "$pause" -gt 0 ] && sleep "$pause"
            done
        done ;;
    *)
        fail "unknown step: $step" ;;
    esac
done

if [ "$failures" -ne 0 ]; then
    log "RESULT FAIL ($failures failures)"
    exit 1
fi
log "RESULT PASS"
exit 0
