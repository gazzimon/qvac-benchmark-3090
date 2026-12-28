#!/usr/bin/env bash
# Samples of one card every ~0.25 s: time (epoch), VRAM used (MiB), W, utilization %, °C.
#   GPU=<index or UUID> scripts/gpu-sampler.sh runs/gpu-samples.csv &
: "${GPU:?}" "${1:?output file}"
mkdir -p "$(dirname "$1")"
while true; do
  r=$(timeout 5 nvidia-smi --id="$GPU" --query-gpu=memory.used,power.draw,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr -d ' ')
  [ -n "$r" ] && echo "$(date +%s.%N),$r" >> "$1"
  sleep 0.2
done
