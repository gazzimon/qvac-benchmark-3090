#!/usr/bin/env bash
# Copies the two files out of the vLLM image, patches them and leaves them in patched/, where compose.yml mounts them.
set -euo pipefail
cd "$(dirname "$0")"
IMG=vllm/vllm-openai@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3
S=/usr/local/lib/python3.12/dist-packages
mkdir -p patched
for f in nvidia/model.py common/ngram_embedding.py; do
  docker run --rm --entrypoint cat "$IMG" "$S/vllm/models/qwen4_exp/$f" > "patched/$(basename "$f")"
done
patch patched/model.py patches/embed-tokens-offload.patch
patch patched/ngram_embedding.py patches/fp8-table-on-ampere.patch
