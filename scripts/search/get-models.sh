#!/usr/bin/env bash
# Downloads, converts and quantizes every search model of the report. All are Apache-2.0. Roughly 140 GB
# with the intermediate files (our estimate), so check your disk first.
#   FABRIC_SRC=~/qvac-fabric GGUF_DIR=~/gguf HF_DIR=~/hf scripts/search/get-models.sh
# Needs: pip install "huggingface_hub[cli]" and the requirements of the Fabric converter
#   (requirements/requirements-convert_hf_to_gguf.txt; protobuf<6 conflicts with transformers 5.10.0 for bge).
set -euo pipefail
: "${FABRIC_SRC:?}" "${GGUF_DIR:?}" "${HF_DIR:?}"; HERE=$(cd "$(dirname "$0")" && pwd); export FABRIC_SRC
gguf() { [ -s "$GGUF_DIR/$3" ] || hf download "$1" "$3" --revision "$2" --local-dir "$GGUF_DIR"; }
repo() { hf download "$1" --revision "$2" --local-dir "$HF_DIR/${1#*/}" --exclude "*.onnx" "onnx/*" "*.bin" "*.pt" "*.msgpack" "*.h5"; }
conv() { [ -s "$GGUF_DIR/$2" ] || python3 "$FABRIC_SRC/convert_hf_to_gguf.py" "$HF_DIR/$1" --outtype f16 --no-lazy --outfile "$GGUF_DIR/$2"; }
gguf Qwen/Qwen3-Embedding-0.6B-GGUF 370f27d Qwen3-Embedding-0.6B-f16.gguf
gguf Qwen/Qwen3-Embedding-0.6B-GGUF 370f27d Qwen3-Embedding-0.6B-Q8_0.gguf
gguf Qwen/Qwen3-Embedding-4B-GGUF f460253 Qwen3-Embedding-4B-f16.gguf
gguf Qwen/Qwen3-Embedding-4B-GGUF f460253 Qwen3-Embedding-4B-Q8_0.gguf
gguf Qwen/Qwen3-Embedding-8B-GGUF 69d0e58 Qwen3-Embedding-8B-f16.gguf
gguf ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF a02f48b qwen3-reranker-0.6b-q8_0.gguf
repo Qwen/Qwen3-Embedding-0.6B 97b0c61
repo Qwen/Qwen3-Embedding-4B 5cf2132
repo Qwen/Qwen3-Reranker-0.6B e61197e; conv Qwen3-Reranker-0.6B qwen3-reranker-0.6b-f16.gguf   # vLLM and SGLang used a copy whose revision we did not record
repo Qwen/Qwen3-Reranker-4B 22e6836;   conv Qwen3-Reranker-4B qwen3-reranker-4b-f16.gguf
repo Qwen/Qwen3-Reranker-8B 77d193c;   conv Qwen3-Reranker-8B qwen3-reranker-8b-f16.gguf
repo BAAI/bge-reranker-v2-m3 953dc6f;  conv bge-reranker-v2-m3 bge-reranker-v2-m3-f16.gguf
for g in 0.6b-q8_0 0.6b-f16 4b-f16 8b-f16; do
  [ -s "$GGUF_DIR/qwen3-reranker-$g-instr-es.gguf" ] || python3 "$HERE/make_gguf_instruction.py" --write "$GGUF_DIR/qwen3-reranker-$g.gguf" >/dev/null
done
for m in 4b 8b; do for q in Q8_0 Q4_K_M; do   # from the F16 with the instruction; no importance matrix
  out=$GGUF_DIR/qwen3-reranker-$m-${q,,}-instr-es.gguf
  [ -s "$out" ] || docker run --rm --gpus "device=${GPU:?}" --user "$(id -u):$(id -g)" -v "$FABRIC_SRC/build-cuda/bin":/fabric:ro -v "$GGUF_DIR":/gguf \
    -e LD_LIBRARY_PATH=/fabric --entrypoint /fabric/llama-quantize bench-fabric-runtime "/gguf/qwen3-reranker-$m-f16-instr-es.gguf" "/gguf/$(basename "$out")" "$q" 2
done; done
