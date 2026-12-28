#!/usr/bin/env bash
# Starts one server on 127.0.0.1: embeddings on :18003, reranker on :18004.
#   serve.sh fabric-embed  <file.gguf> [np=4] [ctx=16384]
#   serve.sh fabric-rerank <file.gguf> [np=4] [ctx=16384]
#   serve.sh vllm-embed    <model folder> [GPU memory fraction]
#   serve.sh vllm-rerank   <model folder> [GPU memory fraction]
#   serve.sh sglang-embed  <model folder> [GPU memory fraction]
#   serve.sh sglang-rerank <model folder> [GPU memory fraction]
#   serve.sh stop
# Environment: GPU (index or UUID, required), GGUF_DIR, HF_DIR, FABRIC_BIN (folder with llama-server built by
# build-fabric.sh), CPUS (2 in the report, the same for every engine).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CPUS=${CPUS:-2}
VLLM=vllm/vllm-openai@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3  # v0.31.0
up() { # port container
  for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && { echo "ready :$1"; return 0; }
    docker ps -q --filter "name=^$2$" | grep -q . || break
    sleep 2
  done
  echo "$2 did not start"; docker logs --tail 30 "$2" 2>&1; return 1
}
mode=${1:-}; [ "$mode" = stop ] && { docker ps -aq --filter "name=^bench-search-" | xargs -r docker rm -f >/dev/null; exit 0; }
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 2; }
: "${GPU:?set GPU to the index or UUID of the card}"
case "$mode" in *-embed) port=18003 ;; *-rerank) port=18004 ;; *) sed -n '2,12p' "$0"; exit 2 ;; esac
name=bench-search-${mode#*-}; docker rm -f "$name" >/dev/null 2>&1 || true
run=(docker run -d --name "$name" --gpus "device=$GPU" --network host)
OVERRIDES='{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'
case "$mode" in
fabric-*)
  kind=(--reranking); [ $port = 18003 ] && kind=(--embedding --pooling last)
  "${run[@]}" --cpus="$CPUS" -v "${FABRIC_BIN:?}":/fabric:ro -v "${GGUF_DIR:?}":/gguf:ro -e LD_LIBRARY_PATH=/fabric \
    --entrypoint /fabric/llama-server bench-fabric-runtime -m "/gguf/$2" --alias "${mode#*-}" "${kind[@]}" \
    -ngl 99 -np "${3:-4}" -kvu -c "${4:-16384}" -b 4096 -ub 2048 -t 2 --host 127.0.0.1 --port $port >/dev/null
  up $port "$name" ;;
vllm-embed)
  "${run[@]}" --ipc=host --cpus="$CPUS" -v "${HF_DIR:?}":/hf:ro $VLLM "/hf/$2" --served-model-name=embed --host=127.0.0.1 --port=$port \
    --runner=pooling --convert=embed --enforce-eager --max-model-len=8192 --gpu-memory-utilization="${3:-0.12}" --max-num-seqs=16 >/dev/null
  up $port "$name" ;;
vllm-rerank)
  "${run[@]}" --ipc=host --cpus="$CPUS" -v "${HF_DIR:?}":/hf:ro $VLLM "/hf/$2" --served-model-name=rerank --host=127.0.0.1 --port=$port \
    --runner=pooling --enforce-eager --max-model-len=4096 --gpu-memory-utilization="${3:-0.10}" --max-num-seqs=16 "--hf-overrides=$OVERRIDES" >/dev/null
  up $port "$name" ;;
sglang-*)
  kind=(--is-embedding --context-length 8192)
  [ $port = 18004 ] && kind=(--chat-template /conf/sglang-qwen3-reranker.jinja --context-length 4096)
  # Starts with 1 core because its start-up compilation overheated our CPU; it gets the full limit once ready.
  "${run[@]}" --ipc=host --cpus=1 -v "${HF_DIR:?}":/hf:ro -v "$HERE":/conf:ro -v bench-sglang-cache:/root/.cache -e TRITON_CACHE_DIR=/root/.cache/triton \
    --entrypoint python3 bench-sglang -m sglang.launch_server --model-path "/hf/$2" --served-model-name "${mode#*-}" "${kind[@]}" \
    --host 127.0.0.1 --port $port --mem-fraction-static "${3:-0.12}" --max-running-requests 16 --sleep-on-idle >/dev/null
  up $port "$name"; docker update --cpus="$CPUS" "$name" >/dev/null ;;
esac
