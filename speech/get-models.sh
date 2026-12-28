#!/usr/bin/env bash
# Downloads and converts the speech models of the report, and the official Fabric b9257 release.
#   FABRIC_SRC=~/qvac-fabric GGUF_DIR=~/gguf HF_DIR=~/hf FABRIC_B9257=~/fabric-b9257 speech/get-models.sh
# The converter is the one of Fabric 6193b2e (search/build-fabric.sh); it also needs: pip install mistral-common
set -euo pipefail
: "${FABRIC_SRC:?}" "${GGUF_DIR:?}" "${HF_DIR:?}" "${FABRIC_B9257:?}"
hf download mistralai/Voxtral-Mini-4B-Realtime-2602 --revision 2769294da9567371363522aac9bbcfdd19447add --local-dir "$HF_DIR/voxtral-realtime"
hf download Qwen/Qwen3-ASR-1.7B --revision 7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir "$HF_DIR/qwen3-asr-1.7b"
hf download ggerganov/whisper.cpp ggml-large-v3-turbo.bin ggml-large-v3-turbo-q8_0.bin --revision 5359861 --local-dir "$GGUF_DIR"
hf download ggml-org/whisper-vad ggml-silero-v5.1.2.bin --local-dir "$GGUF_DIR"
conv() { [ -s "$GGUF_DIR/$1" ] || python3 "$FABRIC_SRC/convert_hf_to_gguf.py" "$HF_DIR/voxtral-realtime" --no-lazy "${@:2}" --outfile "$GGUF_DIR/$1"; }
conv voxtral-rt-4b-q8_0.gguf --outtype q8_0
conv voxtral-rt-4b-f16.gguf --outtype f16
conv mmproj-voxtral-rt-4b-f16.gguf --mmproj --outtype f16
(cd "$GGUF_DIR" && sha256sum -c <<'S'
1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69  ggml-large-v3-turbo.bin
317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1  ggml-large-v3-turbo-q8_0.bin
29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf  ggml-silero-v5.1.2.bin
41bbdbf1f16beca4f27cec9f4a70c110c4b9f3e5dbdb7133f5f3b7049e151708  voxtral-rt-4b-q8_0.gguf
7b5561f395969b579b769361fcb525804ee643a10dc1d586a987c4f9b42e0480  mmproj-voxtral-rt-4b-f16.gguf
28952e7a5ae037071fd83530d8a0d222636e78e87e7a4469db386d72170d527b  voxtral-rt-4b-f16.gguf
S
) || echo "a converted file differs from ours (another converter or library version?)"
mkdir -p "$FABRIC_B9257"; cd "$FABRIC_B9257"
while read -r sha f; do
  [ -s "$f" ] || curl -fL --retry 3 -sS -o "$f" "https://github.com/tetherto/qvac-fabric/releases/download/b9257/$f"
  echo "$sha  $f" | sha256sum -c -; tar -xzf "$f"
done <<'S'
1ce062ef244863706b37168046ee8916087d44bd39f8263267274e50e7891a6d llama-b9257-bin-ubuntu-cuda-13.0-x64.tar.gz
0bd6e7f2be3b9857322c9ba2f151ff31c413ac63cdfd5556e30467a1fe38df06 cudart-llama-b9257-bin-ubuntu-cuda-13.0-x64.tar.gz
S
