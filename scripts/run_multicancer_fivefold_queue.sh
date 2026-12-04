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
#   DEVICES  space separated CUDA devices   (default "cuda:0"; one per worker)
#   PY       interpreter                   (default /data1/venv_cu128/bin/python)
#
# With several devices the workers are pinned one device each, so two folds
# train on two cards at the same time.  The GPU is not the bottleneck: the
# arms spend their time reading patch features and assembling patient
# batches, so the limit is the CPU side.  Measured on this machine, one
# training process uses about 1.3 of the 16 cores and 6.5 GB of RAM, so two
# workers leave the CPU and the memory far from their limits.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CANCERS=${CANCERS:-"blca kirc luad hnsc skcm"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ROOT=${ROOT:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS}
DEVICES=${DEVICES:-"cuda:0"}
PY=${PY:-/data1/venv_cu128/bin/python}
WORKERS=2
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --workers) WORKERS=$2; shift 2 ;;
    --devices) DEVICES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
(( WORKERS >= 1 )) || { echo 'workers must be at least 1' >&2; exit 2; }
read -r -a DEVICE_LIST <<< "$DEVICES"
(( ${#DEVICE_LIST[@]} >= 1 )) || { echo 'at least one device is required' >&2; exit 2; }

mkdir -p "$ROOT/logs"
QUEUE="$ROOT/logs/queue.log"
printf '=== queue start %s workers=%s devices=%s ===\n' "$(date -Is)" "$WORKERS" "$DEVICES" >> "$QUEUE"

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
  local cancer=$1 fold=$2 device=$3
  local out="$ROOT/${cancer}_fold${fold}"
  if [[ -f "$out/summary.json" ]]; then
    printf '[skip] %s fold%s already complete\n' "$cancer" "$fold" >> "$QUEUE"
    return 0
  fi
  printf '[start] %s fold%s %s device=%s\n' "$cancer" "$fold" "$(date -Is)" "$device" >> "$QUEUE"
  DEVICE="$device" bash scripts/run_multicancer_fivefold_miib.sh "$cancer" "$fold" "$ROOT" \
    > "$ROOT/logs/${cancer}_fold${fold}.log" 2>&1
  local status=$?
  if (( status == 0 )); then
    printf '[done]  %s fold%s %s device=%s\n' "$cancer" "$fold" "$(date -Is)" "$device" >> "$QUEUE"
  else
    printf '[FAIL]  %s fold%s status=%s %s device=%s\n' "$cancer" "$fold" "$status" "$(date -Is)" "$device" >> "$QUEUE"
  fi
  return $status
}

# A fold that is already complete must not consume a worker slot.  The skip
# happens inside run_fold, so the slot accounting below is done before the
# background job starts: only a fold that really has to run is counted.
needs_run() {
  local cancer=$1 fold=$2
  [[ -f "$ROOT/${cancer}_fold${fold}/summary.json" ]] && return 1
  return 0
}

if (( DRY_RUN )); then
  for task in "${tasks[@]}"; do
    echo "would run: ${task}"
  done
  exit 0
fi

running=0
next=0
failed=()
for task in "${tasks[@]}"; do
  read -r cancer fold <<< "$task"
  if ! needs_run "$cancer" "$fold"; then
    printf '[skip] %s fold%s already complete\n' "$cancer" "$fold" >> "$QUEUE"
    continue
  fi
  device=${DEVICE_LIST[$((next % ${#DEVICE_LIST[@]}))]}
  run_fold "$cancer" "$fold" "$device" &
  running=$((running+1))
  next=$((next+1))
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
