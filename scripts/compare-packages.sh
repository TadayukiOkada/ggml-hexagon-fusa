#!/bin/sh
# Compare a new package with an older one on the target, step by step, on a fixed set of models,
# audio and prompts (the test kit, see tests/test-kit.txt). POSIX sh; nothing is killed with SIGKILL.
#
# usage: scripts/compare-packages.sh <new pkg> <old pkg | -> <kit dir> <out dir> <step>...
#
#   leak     test-hexagon-metadata on HTP0 (new only)
#   llm      llama-completion, 64 tokens greedy, Qwen3-0.6B and Qwen3.5-0.8B: text and speed, old vs new
#   bench    llama-bench pp512 / tg128 on the same two models, old vs new
#   bench-abba  llama-bench pp512 / tg128 -r 5 in the order old, new, new, old per model, so that
#            drift over time cancels (scripts/verdict.py compares the means)
#   mtp      llama-server, Gemma 4 E2B without and with its MTP drafter (draft-mtp, 1 draft token): the
#            prompt of <kit>/prompts/prompt512.txt (the line logs its token count), 128 tokens greedy
#            (ignore_eos), one warm-up and 3 timed requests; the output of all three, decode speed and
#            accepted drafts, old vs new. Each timed request must generate 128 tokens and, with the drafter,
#            draft at least one. 2-4 row matmuls (the verify batch) dominate it. With an old package
#            each configuration runs in the order old, new, new, old (one server each), so that drift
#            between server processes cancels (scripts/verdict.py compares the means)
#   lora     llama-server, Gemma 4 E2B with a LoRA adapter applied at runtime ($LORA, default
#            <kit>/loras/gemma-4-E2B-lora.gguf), the same requests and checks; output and decode speed, old
#            vs new, in the order old, new, new, old as mtp. mtp and lora write "bench" lines, so
#            scripts/verdict.py checks their speed like bench;
#            another server on port 8099 before the start, or the server still running 30 s after SIGTERM,
#            fails the line
#   prefill  Qwen3-0.6B, a 12.7k-token prompt, flash attention on and off (new only)
#   asr      run-asr.sh (streaming) on HTP0 and HTP1, old vs new, and a 60 s clip (new only)
#   sv       run-sensevoice.sh --json on HTP0 and HTP1, 4 inputs, old vs new
#   servers  nemo-speech serve and sensevoice-server on the same HTP0, back-to-back requests
#            checked with scripts/rss-soak.py (new only)
#   vlm      llama-mtmd-cli, LFM2.5-VL-450M and one image, 32 tokens greedy: the language model on
#            HTP0 and the vision encoder (SigLIP2) on HTP1, then both on HTP0, with
#            GGML_HEXAGON_PROFILE=1 for scripts/verdict.py (op budget on vlm_new_*.err). New only:
#            before the separable UPSCALE kernels the encoder's position-embedding resize held
#            VTCM/HMX for 86 ms and stopped a functional-safety cDSP.
#
# Packages are made by scripts/package.sh (flat or --split; both have run.sh, run-asr.sh and
# run-sensevoice.sh). "-" as the old package skips the old runs. Set ADSP_LIBRARY_PATH as the
# target needs (run.sh puts the package first). Each line of <out>/summary.txt is one result;
# "DIFFERENT" marks an output that differs from the old package's.
set -u

new=$(cd "${1:?usage: $0 <new pkg> <old pkg|-> <kit> <out> <step>...}" && pwd)
old=${2:?}; [ "$old" = - ] || old=$(cd "$old" && pwd)
kit=$(cd "${3:?}" && pwd)
out=${4:?}; shift 4
mkdir -p "$out"; out=$(cd "$out" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
summary=$out/summary.txt
M=$kit/models A=$kit/audio
Q3=$M/Qwen3-0.6B-Q4_0.gguf Q35=$M/Qwen3.5-0.8B-Q4_0.gguf
NM=$M/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf SM=$M/sensevoice-small-q8.gguf
VL=$M/LFM2.5-VL-450M-Q4_0.gguf VLP=$M/mmproj-LFM2.5-VL-450m-Q8_0.gguf IMG=$kit/images/coco_000000002261.jpg
G4=$M/gemma-4-E2B_q4_0-it.gguf G4D=$M/mtp-gemma-4-E2B-it-qat-Q4_0.gguf LORA=${LORA:-$kit/loras/gemma-4-E2B-lora.gguf}

log() { echo "$*" | tee -a "$summary"; }
md5() { md5sum < "$1" | cut -c1-12; }
asr_text() { python3 -c "import json,sys,hashlib; t=json.load(open(sys.argv[1])).get('text',''); print(hashlib.md5(t.encode()).hexdigest()[:12])" "$1" 2>/dev/null || echo none; }
versions() { if [ "$old" = - ]; then echo new; else echo old new; fi; }
# old, new, new, old: the decode speed of one llama-server process on the EVK varied by 3% from process
# to process for the same package (Gemma 4 E2B, 2026-12-04), more than the speed-drop limit
abba() { if [ "$old" = - ]; then echo new; else echo old new new old; fi; }
pkg() { if [ "$1" = old ]; then echo "$old"; else echo "$new"; fi; }
same() { # name value: compare with the old package's value of the same name
    if [ "$old" = - ] || [ "${3:-}" = old ]; then echo "$2" > "$out/.$1"; echo ""; return; fi
    if [ "$(cat "$out/.$1" 2>/dev/null)" = "$2" ]; then echo same; else echo DIFFERENT; fi
}
ready() { python3 - "$@" <<'PY'
import sys, time, urllib.request
for _ in range(180):
    try:
        for u in sys.argv[1:]: urllib.request.urlopen(u, timeout=2).read()
        sys.exit(0)
    except Exception: time.sleep(1)
sys.exit(1)
PY
}

g4_requests() { python3 - "$@" <<'PY'
# prompt file, text out, plain|draft: one warm-up and 3 timed completions of 128 tokens; writes the three
# outputs, prints "tg128 <mean> prompt=<tokens> [accept=a/b]"; exit 1 when a timed request generated other
# than 128 tokens or (draft) drafted none
import json, sys, urllib.request
prompt = open(sys.argv[1]).read()
draft = sys.argv[3] == "draft"
def once():
    body = {"prompt": prompt, "n_predict": 128, "temperature": 0, "cache_prompt": False, "ignore_eos": True}
    req = urllib.request.Request("http://127.0.0.1:8099/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
once()
runs = [once() for _ in range(3)]
with open(sys.argv[2], "w") as f:
    for i, r in enumerate(runs):
        f.write("=== request %d\n%s\n" % (i + 1, r["content"]))
t = [r["timings"] for r in runs]
bad = ["request %d generated %s tokens" % (i + 1, x.get("predicted_n")) for i, x in enumerate(t) if x.get("predicted_n") != 128]
if draft:
    bad += ["request %d drafted no token" % (i + 1) for i, x in enumerate(t) if x.get("draft_n", 0) <= 0]
line = "tg128 %.2f prompt=%d" % (sum(x["predicted_per_second"] for x in t) / len(t), t[0].get("prompt_n", -1))
if draft:
    line += " accept=%d/%d" % (sum(x.get("draft_n_accepted", 0) for x in t), sum(x.get("draft_n", 0) for x in t))
print(line)
if bad:
    print("; ".join(bad), file=sys.stderr)
    sys.exit(1)
PY
}
port_busy() { python3 -c 'import socket, sys; s = socket.socket(); s.settimeout(2); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$1"; }
ready_pid() { python3 - "$@" <<'PY'
# pid url: 0 when url answers, 2 when pid is gone first, 1 after 180 s
import os, sys, time, urllib.request
pid, url = int(sys.argv[1]), sys.argv[2]
for _ in range(180):
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(2)
    try:
        urllib.request.urlopen(url, timeout=2).read()
        sys.exit(0)
    except Exception:
        time.sleep(1)
sys.exit(1)
PY
}
stop() { # pid: SIGTERM, then up to 30 s; sets alive=" alive=<pid>" when it is still running (no SIGKILL).
    # Not in $(...): only this shell reaps its child, a subshell sees the exited server as a zombie
    kill "$1" 2> /dev/null; i=0
    while [ $i -lt 30 ] && kill -0 "$1" 2> /dev/null; do sleep 1; i=$((i + 1)); done
    if kill -0 "$1" 2> /dev/null; then alive=" alive=$1"; else alive=""; wait "$1" 2> /dev/null; fi
}
g4_serve() { # version name plain|draft extra-args...: one llama-server on HTP0, the timed requests, a "bench" line
    v=$1 name=$2 mode=$3; shift 3
    rm -f "$out/${name}_$v.txt"
    if port_busy 8099; then
        same $name none $v > /dev/null   # the old package's value is recorded even when it fails
        log "bench $v $name rc=5 port 8099 in use before the start"
        return
    fi
    "$(pkg $v)/run.sh" llama-server -m "$G4" -ngl 99 -dev HTP0 -c 4096 -np 1 -t 8 -b 512 -ub 128 --no-cache-prompt \
        --cache-ram 0 --no-webui --no-warmup "$@" --host 127.0.0.1 --port 8099 > "$out/${name}_$v.log" 2>&1 &
    pid=$!
    trap 'stop $pid; exit 130' INT TERM   # an interrupted run does not leave the server on HTP0 and port 8099
    if ready_pid $pid http://127.0.0.1:8099/health; then
        r=$(g4_requests "$kit/prompts/prompt512.txt" "$out/${name}_$v.txt" $mode 2> "$out/${name}_$v.client.err"); rc=$?
    else
        r=""; rc=1
    fi
    stop $pid
    trap - INT TERM
    [ -z "$alive" ] || [ $rc -ne 0 ] || rc=4
    if [ -s "$out/${name}_$v.txt" ]; then
        h=$(md5 "$out/${name}_$v.txt"); c=$(same $name "$h" $v)
    else
        h=none c=""; same $name none $v > /dev/null   # no output: nothing to compare
    fi
    log "bench $v $name rc=$rc $r md5=$h $c$alive"
    sleep 5
}

log "new: $(head -1 "$new/BUILD_INFO.txt")"
[ "$old" = - ] || log "old: $(head -1 "$old/BUILD_INFO.txt")"
for step in "$@"; do
    log "## $step $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    case $step in
    leak)
        timeout 120 "$new/run.sh" test-hexagon-metadata HTP0 64 > "$out/leak.log" 2>&1
        log "leak rc=$? $(tail -1 "$out/leak.log")" ;;
    llm)
        for v in $(versions); do for m in Q3 Q35; do eval f=\$$m
            timeout 180 "$(pkg $v)/run.sh" llama-completion -m "$f" -ngl 99 -dev HTP0 -no-cnv --temp 0 -s 1 -n 64 \
                -p "The capital of France is" -lv 5 < /dev/null > "$out/llm_${v}_$m.out" 2> "$out/llm_${v}_$m.err"
            rc=$?; h=$(md5 "$out/llm_${v}_$m.out")
            log "llm $v $m rc=$rc md5=$h $(same llm_$m "$h" $v) $(grep -a ' eval time' "$out/llm_${v}_$m.err" | grep -v 'prompt eval' | tail -1 | sed 's/.*(//; s/)//')"
            sleep 5; done; done ;;
    bench)
        for v in $(versions); do for m in Q3 Q35; do eval f=\$$m
            timeout 900 "$(pkg $v)/run.sh" llama-bench -m "$f" -p 512 -n 128 -r 3 -dev HTP0 -ngl 99 -o md \
                > "$out/bench_${v}_$m.md" 2> "$out/bench_${v}_$m.err"
            log "bench $v $m rc=$? $(grep -E '\| *(pp|tg)[0-9]+ ' "$out/bench_${v}_$m.md" | awk -F'|' '{gsub(/ /,"",$8); gsub(/^ +| +$/,"",$9); printf "%s %s  ", $8, $9}')"
            sleep 10; done; done ;;
    bench-abba)
        [ "$old" != - ] || { log "bench-abba needs an old package rc=2"; continue; }
        for m in Q3 Q35; do eval f=\$$m; i=0
            for v in old new new old; do i=$((i + 1))
                timeout 900 "$(pkg $v)/run.sh" llama-bench -m "$f" -p 512 -n 128 -r 5 -dev HTP0 -ngl 99 -o md \
                    > "$out/abba_${m}_${i}_$v.md" 2> "$out/abba_${m}_${i}_$v.err"
                log "bench $v $m rc=$? $(grep -E '\| *(pp|tg)[0-9]+ ' "$out/abba_${m}_${i}_$v.md" | awk -F'|' '{gsub(/ /,"",$8); gsub(/^ +| +$/,"",$9); printf "%s %s  ", $8, $9}')"
                sleep 10; done; done ;;
    mtp)
        for v in $(abba); do
            g4_serve $v G4 plain
            g4_serve $v G4MTP1 draft -md "$G4D" --spec-type draft-mtp -devd HTP0 -ngld 99 --spec-draft-n-max 1
        done ;;
    lora)
        if [ ! -f "$LORA" ]; then
            for v in $(versions); do log "bench $v G4LORA rc=2 no adapter at $LORA (set LORA)"; done
            continue
        fi
        for v in $(abba); do g4_serve $v G4LORA plain --lora "$LORA"; done ;;
    prefill)
        for fa in on off; do
            timeout 900 "$new/run.sh" llama-completion -m "$Q3" -ngl 99 -dev HTP0 -no-cnv --temp 0 -n 4 -c 13312 -fa $fa \
                -f "$kit/prompts/prompt12k.txt" < /dev/null > "$out/prefill_$fa.out" 2> "$out/prefill_$fa.err"
            log "prefill fa=$fa rc=$? $(grep -a 'prompt eval time' "$out/prefill_$fa.err" | tail -1 | sed 's/.*= *//')"
            sleep 10; done ;;
    asr)
        for v in $(versions); do for d in HTP0 HTP1; do for w in ja_second input; do
            ASR_DEVICE=$d timeout 300 "$(pkg $v)/run-asr.sh" "$NM" "$A/$w.wav" --language ja-JP --json \
                > "$out/asr_${v}_${d}_$w.json" 2> "$out/asr_${v}_${d}_$w.err"
            rc=$?; h=$(asr_text "$out/asr_${v}_${d}_$w.json")
            log "asr $v $d $w rc=$rc text=$h $(same asr_${d}_$w "$h" $v)"; sleep 3; done; done; done
        ASR_DEVICE=HTP0 timeout 600 "$new/run-asr.sh" "$NM" "$A/l060.wav" --language ja-JP --json \
            > "$out/asr_new_HTP0_l060.json" 2> "$out/asr_new_HTP0_l060.err"
        log "asr new HTP0 l060 rc=$? text=$(asr_text "$out/asr_new_HTP0_l060.json")" ;;
    sv)
        for v in $(versions); do for d in HTP0 HTP1; do for n in input input30 browser-captured short100; do
            SENSEVOICE_DEVICE=$d timeout 120 "$(pkg $v)/run-sensevoice.sh" "$SM" "$A/$n.wav" --json --threads 4 \
                > "$out/sv_${v}_${d}_$n.json" 2> "$out/sv_${v}_${d}_$n.err"
            rc=$?; h=$(md5 "$out/sv_${v}_${d}_$n.json")
            log "sv $v $d $n rc=$rc md5=$h $(same sv_${d}_$n "$h" $v)"; sleep 2; done; done; done ;;
    vlm)
        for d in HTP1 HTP0; do
            GGML_HEXAGON_DEVICES=HTP0,HTP1 GGML_HEXAGON_PROFILE=1 timeout 300 "$new/run.sh" llama-mtmd-cli -m "$VL" \
                --mmproj "$VLP" --image "$IMG" -p "Describe this image in one sentence." -ngl 99 -dev HTP0 -mmdev $d \
                --temp 0 -n 32 -lv 5 < /dev/null > "$out/vlm_new_$d.out" 2> "$out/vlm_new_$d.err"
            log "vlm new $d rc=$? md5=$(md5 "$out/vlm_new_$d.out")"; sleep 3; done ;;
    servers)
        hex=$new/bin/libggml-hexagon.so; [ -f "$hex" ] || hex=$new/libggml-hexagon.so
        cat > "$out/nemo.yaml" <<YAML
http:
  enabled: true
  host: 127.0.0.1
  port: 18080
  threads: 4
  max-upload-mb: 16
  playground: false
asr:
  enabled: true
  backend:
    name: hexagon
    library_path: $hex
    device: HTP0
    frontend: cpu
    position_backend: cpu
    diagnostics: false
    threads: 4
  batching:
    enabled: false
    state_arena_slots: 1
  streaming:
    rnnt_right_context: 3
YAML
        GGML_HEXAGON_DEVICES=HTP0 "$new/run.sh" nemo-speech serve --config "$out/nemo.yaml" --asr-model "$NM" --no-warmup > "$out/nemo_server.log" 2>&1 < /dev/null &
        npid=$!
        GGML_HEXAGON_DEVICES=HTP0 "$new/run.sh" sensevoice-server -m "$SM" --backend hexagon --backend-lib "$hex" --device HTP0 \
            --threads 4 --port 18081 > "$out/sv_server.log" 2>&1 < /dev/null &
        spid=$!
        ready http://127.0.0.1:18080/v1/models http://127.0.0.1:18081/ready; log "servers ready rc=$?"
        timeout 1500 python3 "$here/rss-soak.py" --pid $npid --url http://127.0.0.1:18080/v1/audio/transcriptions --multipart \
            --field language=ja-JP --field response_format=json -n 24 --warmup 4 --max-kib 1000000 --csv "$out/soak_nemo.csv" \
            "$A/s60_0.wav" "$A/s60_1.wav" > "$out/soak_nemo.txt" 2>&1 &
        n1=$!
        timeout 1500 python3 "$here/rss-soak.py" --pid $spid --url http://127.0.0.1:18081/api/transcribe --pcm -n 600 --warmup 100 \
            --csv "$out/soak_sv.csv" "$A/s30_0.wav" "$A/s30_1.wav" "$A/s30_2.wav" "$A/s30_3.wav" > "$out/soak_sv.txt" 2>&1
        log "sv soak rc=$? $(head -1 "$out/soak_sv.txt")"
        wait $n1; log "nemo soak rc=$? $(head -1 "$out/soak_nemo.txt") (RSS of NeMo is recorded, not gated)"
        kill -TERM $npid $spid; i=0
        while [ $i -lt 30 ] && { kill -0 $npid 2> /dev/null || kill -0 $spid 2> /dev/null; }; do sleep 1; i=$((i + 1)); done
        log "servers stopped after ${i}s alive=$(kill -0 $npid 2> /dev/null && echo nemo)$(kill -0 $spid 2> /dev/null && echo sv)" ;;
    ap-parity)
        sh "$here/ap-parity.sh" "$new" "$kit" "$out/ap_parity" ${AP_PARITY_STEPS:-llm prefill asr sv} > "$out/ap_parity.out" 2>&1
        rc=$?
        log "ap-parity rc=$rc $(tail -1 "$out/ap_parity/summary.txt" 2>/dev/null || echo failed)" ;;
    *) log "unknown step $step"; exit 2 ;;
    esac
done
rm -f "$out"/.llm_* "$out"/.asr_* "$out"/.sv_* "$out"/.G4*
