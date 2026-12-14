#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo "BLCA 234 already running" >&2; exit 1; }
[[ ! -e trajectory234 ]] || { echo "Use a fresh archive" >&2; exit 1; }
PY=/data1/venv_cu128/bin/python
deadline=$(date -d '2026-12-14 23:40:00 +0800' +%s)

run_stage() {
  local stage=$1 gpu uuid name util pids left
  shift
  echo "Four only / $stage / $(date -Is)"
  gpu=$(nvidia-smi -i 0 --query-gpu=uuid,name,utilization.gpu --format=csv,noheader,nounits) || return 1
  IFS=, read -r uuid name util <<< "$gpu"
  pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
  if [[ $uuid != GPU-* || $name != *5090* || ${util//[[:space:]]/} != 0 || -n $pids ]]; then
    echo "GPU 0 must be an idle 5090. $gpu / compute PIDs: $pids" >&2
    return 1
  fi
  export CUDA_VISIBLE_DEVICES="$uuid"
  left=$((deadline - $(date +%s) - 11))
  if ((left <= 0)); then
    echo "No time left before 23:40 Beijing time" >&2
    return 1
  fi
  timeout -k 10s "${left}s" "$PY" -B -u -m scripts.trajectory234 "$@"
}

run_stage preflight 2>&1 | tee -a trajectory_log234.txt
run_stage run --run 2>&1 | tee -a trajectory_log234.txt
