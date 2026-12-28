#!/usr/bin/env bash
# Runs the search measurements of the report. Skips what already has a result, so it can be resumed.
#   scripts/search/run.sh [regular expression over the labels]      e.g. scripts/search/run.sh '^rerank-fabric-4b'
#   DRY=1 scripts/search/run.sh                                     prints the plan only
# Start scripts/gpu-sampler.sh first, or VRAM and power will be missing. Environment: see serve.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."; ONLY=${1:-.}; OUT=${BENCH_OUT:-runs/search}; export BENCH_OUT=$OUT
E=http://127.0.0.1:18003 R=http://127.0.0.1:18004
trap '[ -n "${DRY:-}" ] || scripts/search/serve.sh stop' EXIT
do_() { if [ -n "${DRY:-}" ]; then echo "   $*"; else "$@"; fi; }
todo() { [[ $1 =~ $ONLY ]] && [ ! -s "$OUT/$1.json" ] && echo "== $1"; }
kind() { case $1 in fabric*) echo llama ;; vllm*) echo vllm ;; sglang*) echo sglang ;; esac; }
embed() { # label, serve arguments
  todo "embed-$1" || return 0; do_ scripts/search/serve.sh stop; do_ scripts/search/serve.sh "${@:2}"
  do_ python3 scripts/search/bench_embed.py --label "$1" --kind "$(kind "$1")" --url $E --info "{\"server\":\"${*:2}\"}"
}
rerank() { # label, instruction, serve arguments
  todo "rerank-$1" || return 0; do_ scripts/search/serve.sh stop; do_ scripts/search/serve.sh "${@:3}"
  do_ python3 scripts/search/bench_rerank.py --label "$1" --kind "$(kind "$1")" --instr "$2" --url $R --info "{\"server\":\"${*:3}\"}"
}
conc() { # label, "serve embed", "serve rerank"
  todo "conc-$1" || return 0; do_ scripts/search/serve.sh stop
  # shellcheck disable=SC2086
  { do_ scripts/search/serve.sh $2; do_ scripts/search/serve.sh $3; }
  do_ python3 scripts/search/bench_conc.py --label "$1" --kind "$(kind "$1")" --levels 1,2,4,8 --embed-url $E --rerank-url $R --info "{\"server\":\"$2 + $3\"}"
  do_ python3 scripts/search/bench_power.py --label "$1" --kind "$(kind "$1")"
}
pipeline() { # reranker label, its gguf, embedding labels
  todo "pipeline-$1" || return 0; do_ scripts/search/serve.sh stop; do_ scripts/search/serve.sh fabric-rerank "$2" 4 8192
  do_ python3 scripts/search/bench_pipeline.py --reranker "$1" --seed-from "$1" --embeds "$3"
}
e06=Qwen3-Embedding-0.6B e4=Qwen3-Embedding-4B r=qwen3-reranker
# Embeddings
embed vllm vllm-embed $e06 0.12
embed sglang sglang-embed $e06 0.12
embed fabric-f16 fabric-embed $e06-f16.gguf
embed fabric-q8 fabric-embed $e06-Q8_0.gguf
embed fabric-emb4b-f16 fabric-embed $e4-f16.gguf
embed fabric-emb8b-f16 fabric-embed Qwen3-Embedding-8B-f16.gguf
embed vllm-emb4b vllm-embed $e4 0.45
embed sglang-emb4b sglang-embed $e4 0.45
embed fabric-emb4b-f16-c8k fabric-embed $e4-f16.gguf 4 8192
embed fabric-emb4b-q8 fabric-embed $e4-Q8_0.gguf 4 8192
# Rerankers
rerank vllm-es es vllm-rerank Qwen3-Reranker-0.6B 0.10
rerank sglang-es es sglang-rerank Qwen3-Reranker-0.6B 0.12
rerank fabric-f16-es es fabric-rerank $r-0.6b-f16-instr-es.gguf
rerank fabric-q8-es es fabric-rerank $r-0.6b-q8_0-instr-es.gguf
rerank fabric-q8-en en fabric-rerank $r-0.6b-q8_0.gguf
rerank fabric-bge-m3 es fabric-rerank bge-reranker-v2-m3-f16.gguf
rerank vllm-4b-es es vllm-rerank Qwen3-Reranker-4B 0.45
rerank sglang-4b-es es sglang-rerank Qwen3-Reranker-4B 0.45
rerank fabric-4b-es es fabric-rerank $r-4b-f16-instr-es.gguf 4 8192
rerank fabric-4b-f16-en en fabric-rerank $r-4b-f16.gguf 4 8192
rerank fabric-8b-es es fabric-rerank $r-8b-f16-instr-es.gguf 4 8192
for m in 4b 8b; do for q in q8_0 q4_k_m; do rerank fabric-$m-$q-es es fabric-rerank $r-$m-$q-instr-es.gguf 4 8192; done; done
# Several clients: embeddings and reranker loaded together
F="fabric-embed $e06-f16.gguf"
conc vllm-06b-r2 "vllm-embed $e06 0.12" "vllm-rerank Qwen3-Reranker-0.6B 0.10"
conc sglang-06b-r2 "sglang-embed $e06 0.12" "sglang-rerank Qwen3-Reranker-0.6B 0.12"
conc fabric-06b-f16-r2 "$F" "fabric-rerank $r-0.6b-f16-instr-es.gguf"
conc fabric-bge-r2 "$F" "fabric-rerank bge-reranker-v2-m3-f16.gguf"
conc vllm-4b "vllm-embed $e06 0.12" "vllm-rerank Qwen3-Reranker-4B 0.45"
conc sglang-4b "sglang-embed $e06 0.12" "sglang-rerank Qwen3-Reranker-4B 0.45"
conc fabric-4b-np4 "$F" "fabric-rerank $r-4b-f16-instr-es.gguf"
conc fabric-8b-f16-np4 "$F" "fabric-rerank $r-8b-f16-instr-es.gguf"
for m in 4b 8b; do for q in q8_0 q4_k_m; do conc fabric-$m-$q-np4 "$F" "fabric-rerank $r-$m-$q-instr-es.gguf"; done; done
# Whole search
pipeline fabric-4b-es $r-4b-f16-instr-es.gguf fabric-f16,fabric-emb4b-f16,fabric-emb8b-f16
pipeline fabric-4b-q8_0-es $r-4b-q8_0-instr-es.gguf fabric-f16,fabric-emb4b-f16,fabric-emb4b-q8
