#!/usr/bin/env bash
# Starts one speech server on 127.0.0.1.
#   serve.sh fabric  <file.gguf> [np=4] [temperature]   :8052  official release b9257
#   serve.sh fabric-src <file.gguf> [np=2] [temperature] :8052 Fabric 6193b2e built by scripts/search/build-fabric.sh
#   serve.sh voxtral [cpus=4]                            :8042  vLLM, Voxtral Mini 4B Realtime
#   serve.sh qwen                                        :8032  vLLM, Qwen3-ASR 1.7B
#   serve.sh whisper <file.bin> [pool=2]                 :8022  @qvac/asr-ggml, with VAD
#   serve.sh stop
# Environment: GPU (required), GGUF_DIR, HF_DIR, FABRIC_B9257, FABRIC_BIN.
# Without a temperature, Fabric uses its default (0.8).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); NAME=bench-speech
docker rm -f $NAME >/dev/null 2>&1 || true
[ "${1:-}" = stop ] && exit 0
[ $# -ge 1 ] || { sed -n '2,11p' "$0"; exit 2; }
: "${GPU:?set GPU to the index or UUID of the card}"
run=(docker run -d --name $NAME --gpus "device=$GPU" --network host)
up() {
  for _ in $(seq 1 450); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && { echo "ready :$1"; return 0; }
    docker ps -q --filter "name=^$NAME$" | grep -q . || break
    sleep 2
  done
  echo "$1 did not start"; docker logs --tail 30 $NAME 2>&1; return 1
}
temp=(); [ -n "${4:-}" ] && temp=(--temp "$4")
case "$1" in
fabric)
  np=${3:-4}; B=llama-b9257
  "${run[@]}" --cpus=4 -v "${FABRIC_B9257:?}":/fabric:ro -v "${GGUF_DIR:?}":/m:ro \
    -e LD_LIBRARY_PATH=/fabric/$B:/fabric/cudart-$B-bin-ubuntu-cuda-13.0-x64 --entrypoint /fabric/$B/llama-server bench-fabric-runtime \
    -m "/m/$2" --mmproj /m/mmproj-voxtral-rt-4b-f16.gguf -ngl 99 -np "$np" -c $((np * 8192)) -t 4 "${temp[@]}" --host 127.0.0.1 --port 8052 >/dev/null
  up 8052 ;;
fabric-src)
  np=${3:-2}
  "${run[@]}" --cpus=4 -v "${FABRIC_BIN:?}":/fabric:ro -v "${GGUF_DIR:?}":/m:ro -e LD_LIBRARY_PATH=/fabric --entrypoint /fabric/llama-server bench-fabric-runtime \
    -m "/m/$2" --mmproj /m/mmproj-voxtral-rt-4b-f16.gguf -ngl 99 -np "$np" -c $((np * 8192)) -t 4 "${temp[@]}" --host 127.0.0.1 --port 8052 >/dev/null
  up 8052 ;;
voxtral)
  # Starts with 1.5 cores because loading with all of them overheated our CPU; it gets the full limit once ready.
  "${run[@]}" --ipc host --cpus=1.5 -e VLLM_DISABLE_COMPILE_CACHE=1 -v "${HF_DIR:?}/voxtral-realtime":/m/voxtral:ro bench-vllm-audio /m/voxtral \
    --served-model-name=voxtral-realtime --host=127.0.0.1 --port=8042 --enforce-eager --max-model-len=8192 --gpu-memory-utilization=0.70 --max-num-seqs=4 >/dev/null
  up 8042; docker update --cpus="${2:-4}" $NAME >/dev/null ;;
qwen)
  "${run[@]}" --ipc host -e VLLM_DISABLE_COMPILE_CACHE=1 -v "${HF_DIR:?}/qwen3-asr-1.7b":/m/qwen:ro -v "$HERE/qwen3_asr_continue.jinja":/t/c.jinja:ro \
    bench-vllm-audio /m/qwen --served-model-name=qwen3-asr --host=127.0.0.1 --port=8032 --chat-template=/t/c.jinja \
    --max-model-len=8192 --gpu-memory-utilization=0.30 --max-num-seqs=4 >/dev/null
  up 8032 ;;
whisper)
  "${run[@]}" -v "${GGUF_DIR:?}":/models:ro -e WHISPER_MODEL="/models/$2" -e VAD_MODEL=/models/ggml-silero-v5.1.2.bin -e POOL="${3:-2}" -e PORT=8022 -e HOST=127.0.0.1 bench-whisper >/dev/null
  up 8022 ;;
*) sed -n '2,11p' "$0"; exit 2 ;;
esac
