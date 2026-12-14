#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo "BLCA 234 already running" >&2; exit 1; }
[[ ! -e offdiag234 ]] || { echo "Use a fresh archive" >&2; exit 1; }
: "${RANK234_DIR:?Set RANK234_DIR to the completed third-round rank234 directory}"
[[ $RANK234_DIR == /* && -d $RANK234_DIR ]] || { echo "Expected absolute rank234 directory" >&2; exit 1; }
for item in "$RANK234_DIR"/{summary.json,fold{2,3,4}/{report.json,four.npz}}; do
  [[ -f $item && -s $item && -r $item ]] || { echo "Incomplete rank234 results: $item" >&2; exit 1; }
done
PY=/data1/venv_cu128/bin/python
recommended_start=$(date -d '2026-12-14 22:58:00 +0800' +%s)
deadline=$(date -d '2026-12-14 23:40:00 +0800' +%s)

run_stage() {
  local stage=$1 gpu uuid name util pids now left
  shift
  echo "Four offdiag / $stage / $(date -Is)"
  gpu=$(nvidia-smi -i 0 --query-gpu=uuid,name,utilization.gpu --format=csv,noheader,nounits) || return 1
  IFS=, read -r uuid name util <<< "$gpu"
  pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
  if [[ $uuid != GPU-* || $name != *5090* || ${util//[[:space:]]/} != 0 || -n $pids ]]; then
    echo "GPU 0 must be an idle 5090. $gpu / compute PIDs: $pids" >&2
    return 1
  fi
  export CUDA_VISIBLE_DEVICES="$uuid"
  now=$(date +%s) || return 1
  if [[ $stage == run ]] && ((now >= recommended_start)); then
    echo "Warning: less than 42 minutes remain after 22:58 Beijing time. Run may stop before all folds finish." >&2
  fi
  left=$((deadline - now - 11))
  if ((left <= 0)); then
    echo "No time left before 23:40 Beijing time" >&2
    return 1
  fi
  timeout -k 10s "${left}s" "$PY" -B -u -m scripts.offdiag234 "$@"
}

run_stage preflight 2>&1 | tee -a offdiag234.log
run_stage run --run 2>&1 | tee -a offdiag234.log
