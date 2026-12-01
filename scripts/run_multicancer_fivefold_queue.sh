#!/usr/bin/env bash
# Queue driver for the multi-cancer five-fold routed comparison.
#
# The queue runs every (cancer, fold) pair through
# scripts/run_multicancer_fivefold_fold.sh, with a fixed number of concurrent
# workers that all share the same CUDA device.  The GPU is not the
# bottleneck: the routed arms spend their time reading patch features and
# assembling patient batches, so two workers on one device raise throughput
# without changing any protocol constant.
#
# The queue is resumable.  A fold whose summary.json already exists is
# skipped, so an interrupted queue can be restarted with the same command.
#
# Usage:
#   bash scripts/run_multicancer_fivefold_queue.sh [--workers N] [--dry-run]
#
# Environment overrides:
#   CANCERS  space separated cancer list  (default "blca kirc luad hnsc skcm")
#   FOLDS    space separated fold list    (default "0 1 2 3 4")
#   ROOT     run output root               (default /data1/decur_runs/MULTICANCER_5FOLD_RUNS)
#   DEVICE   CUDA device                   (default cuda:0)
#   PY       interpreter                   (default /data1/venv_cu128/bin/python)
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CANCERS=${CANCERS:-"blca kirc luad hnsc skcm"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ROOT=${ROOT:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS}
DEVICE=${DEVICE:-cuda:0}
PY=${PY:-/data1/venv_cu128/bin/python}
WORKERS=2
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --workers) WORKERS=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
(( WORKERS >= 1 )) || { echo 'workers must be at least 1' >&2; exit 2; }

mkdir -p "$ROOT/logs"
QUEUE="$ROOT/logs/queue.log"
printf '=== queue start %s workers=%s device=%s ===\n' "$(date -Is)" "$WORKERS" "$DEVICE" >> "$QUEUE"

# Build the task list: cancer order is the outer loop so the first cancers
# finish first and a partial queue still yields complete cancers.
tasks=()
for cancer in $CANCERS; do
  for fold in $FOLDS; do
    tasks+=("$cancer $fold")
  done
done

printf 'queue has %d fold tasks (%s)\n' "${#tasks[@]}" "${CANCERS// /, }"

run_fold() {
  local cancer=$1 fold=$2
  local out="$ROOT/${cancer}_fold${fold}"
  if [[ -f "$out/summary.json" ]]; then
    printf '[skip] %s fold%s already complete\n' "$cancer" "$fold" >> "$QUEUE"
    return 0
  fi
  printf '[start] %s fold%s %s\n' "$cancer" "$fold" "$(date -Is)" >> "$QUEUE"
  bash scripts/run_multicancer_fivefold_miib.sh "$cancer" "$fold" "$ROOT" \
    > "$ROOT/logs/${cancer}_fold${fold}.log" 2>&1
  local status=$?
  if (( status == 0 )); then
    printf '[done]  %s fold%s %s\n' "$cancer" "$fold" "$(date -Is)" >> "$QUEUE"
  else
    printf '[FAIL]  %s fold%s status=%s %s\n' "$cancer" "$fold" "$status" "$(date -Is)" >> "$QUEUE"
  fi
  return $status
}

if (( DRY_RUN )); then
  for task in "${tasks[@]}"; do
    echo "would run: ${task}"
  done
  exit 0
fi

running=0
failed=()
for task in "${tasks[@]}"; do
  read -r cancer fold <<< "$task"
  run_fold "$cancer" "$fold" &
  running=$((running+1))
  if (( running >= WORKERS )); then
    wait -n 2>/dev/null || wait
    running=$((running-1))
  fi
done
wait

for cancer in $CANCERS; do
  for fold in $FOLDS; do
    [[ -f "$ROOT/${cancer}_fold${fold}/summary.json" ]] || failed+=("$cancer fold$fold")
  done
done
if (( ${#failed[@]} )); then
  printf '[queue] incomplete folds: %s\n' "${failed[*]}" >> "$QUEUE"
  printf 'queue finished with %d incomplete fold(s): %s\n' "${#failed[@]}" "${failed[*]}"
  exit 1
fi
printf '=== queue finished %s ===\n' "$(date -Is)" >> "$QUEUE"
printf 'queue finished: all %d folds complete under %s\n' "${#tasks[@]}" "$ROOT"
