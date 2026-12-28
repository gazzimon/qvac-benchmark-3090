#!/usr/bin/env bash
# Runs the speech measurements of the report. Skips what already has a result, so it can be resumed.
#   speech/run.sh [regular expression over the configurations]    DRY=1 prints the plan only
# Needs: npm install (in speech/), speech/prepare_clips.py, tools/gpu-sampler.sh running. Environment: see serve.sh.
set -euo pipefail
cd "$(dirname "$0")/.."; ONLY=${1:-.}; OUT=${BENCH_OUT:-runs/speech}; mkdir -p "$OUT"; GW=
stop() { [ -z "$GW" ] || kill "$GW" 2>/dev/null || true; GW=; [ -n "${DRY:-}" ] || speech/serve.sh stop; }
trap stop EXIT
measure() { # configuration, condition, options of bench_live.py...
  local f=$OUT/$1-$2.jsonl t0; [ -s "$f" ] && return 0
  if [ -n "${DRY:-}" ]; then echo "   bench_live.py --out $f ${*:3}"; return 0; fi
  t0=$(date +%s.%N); python3 speech/bench_live.py --out "$f.part" "${@:3}"
  echo "{\"tag\": \"$1\", \"phase\": \"$2\", \"t0\": $t0, \"t1\": $(date +%s.%N)}" >> "$OUT/phases.jsonl"; mv "$f.part" "$f"
}
engine() { # configuration, "serve.sh arguments", "gateway.mjs arguments", conditions...
  [[ $1 =~ $ONLY ]] || return 0
  echo "== $1: serve.sh $2 | gateway.mjs $3"
  if [ -z "${DRY:-}" ]; then
    stop
    # shellcheck disable=SC2086
    { speech/serve.sh $2; node speech/gateway.mjs $3 & }
    GW=$!; sleep 2
  fi
  local c
  for c in "${@:4}"; do case $c in
    clean) measure "$1" clean ;;
    road5) measure "$1" road5 --noise road --snr 5 ;;
    silence) measure "$1" silence --special silence ;;
    conc2) measure "$1" conc2 --conc 2 ;;
    long) measure "$1" long --special long ;;
    repeat*) measure "$1" repeat-clean --only f057 --repeat "${c#repeat}" --conc 2
      measure "$1" repeat-road5 --only f057 --repeat "${c#repeat}" --conc 2 --noise road --snr 5 ;;
  esac; done
}
ALL="clean silence road5 conc2 long"
F="fabric ws://127.0.0.1:8052/v1/realtime" V="voxtral ws://127.0.0.1:8042/v1/realtime" Q="qwen http://127.0.0.1:8032" W="whisper http://127.0.0.1:8022"
# shellcheck disable=SC2086
{
engine qwen-1000 qwen "$Q" $ALL
engine qwen-500 qwen "$Q 500" clean silence
engine voxtral voxtral "$V" $ALL
engine voxtral-cpu4 "voxtral 4" "$V" conc2
engine voxtral-cpu6 "voxtral 6" "$V" conc2
engine fabvox-q8 "fabric voxtral-rt-4b-q8_0.gguf" "$F" $ALL
engine fabvox-f16 "fabric voxtral-rt-4b-f16.gguf" "$F" $ALL
engine fabvox-q8-t0 "fabric voxtral-rt-4b-q8_0.gguf 4 0" "$F" $ALL
engine fabvox-f16-t0 "fabric voxtral-rt-4b-f16.gguf 4 0" "$F" clean road5
engine fabprod "fabric-src voxtral-rt-4b-q8_0.gguf 2" "$F" $ALL repeat30
engine fabprod-t0 "fabric-src voxtral-rt-4b-q8_0.gguf 2 0" "$F" repeat6
engine whisper-f16-500 "whisper ggml-large-v3-turbo.bin" "$W 500" $ALL
engine whisper-f16-300 "whisper ggml-large-v3-turbo.bin" "$W 300" clean silence
engine whisper-f16-es-500 "whisper ggml-large-v3-turbo.bin" "$W 500 es" clean silence
engine whisper-q8-500 "whisper ggml-large-v3-turbo-q8_0.bin" "$W 500" clean silence
}
