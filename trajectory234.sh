#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
exec 9>/data1/decur_runs/.blca234.lock
flock -n 9
test ! -e trajectory234
PY=/data1/venv_cu128/bin/python
for stage in check run; do
  args=()
  if [[ $stage == run ]]; then
    test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
    args=(--run)
  fi
  left=$(( $(date -d '2026-12-14 23:40:00 +0800' +%s) - $(date +%s) - 10 ))
  test "$left" -gt 0
  timeout -k 10s "${left}s" "$PY" -B -u -m scripts.trajectory234 "${args[@]}" | tee -a trajectory_log234.txt
done
