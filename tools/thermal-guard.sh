#!/usr/bin/env bash
# Optional. Logs the CPU and card temperatures every 5 s and kills the benchmark containers (bench-*) when the
# CPU reaches 90 °C or the card 83 °C. It never touches other containers. Intel CPUs (coretemp).
#   GPU=<index or UUID> tools/thermal-guard.sh runs/temperatures.csv &     then: export BENCH_TEMP_CSV=runs/temperatures.csv
: "${GPU:?}" "${1:?output file}"; CPU_MAX=${CPU_MAX:-90} GPU_MAX=${GPU_MAX:-83}
h=$(dirname "$(grep -l coretemp /sys/class/hwmon/hwmon*/name | head -1)")
mkdir -p "$(dirname "$1")"
while true; do
  c=$(( $(cat "$h/temp1_input") / 1000 ))
  g=$(timeout 10 nvidia-smi --id="$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  echo "$(date '+%F %T'),$c,${g:-}" >> "$1"
  if [ "$c" -ge "$CPU_MAX" ] || [ "${g:-0}" -ge "$GPU_MAX" ]; then
    echo "$(date '+%F %T') stopped: CPU $c °C, card ${g:-?} °C" >&2
    docker ps -q --filter "name=^bench-" | xargs -r docker kill >/dev/null
  fi
  sleep 5
done
