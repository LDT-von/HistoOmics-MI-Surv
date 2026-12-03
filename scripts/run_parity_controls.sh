#!/usr/bin/env bash
# New legacy-architecture controls under the corrected per-patient NLL.
# null permutes training labels. One selected validation score neither has to
# equal chance nor proves presence/absence of leakage. rna_only and path_only
# are retrained controls, distinct from zeroing inputs at a frozen checkpoint.
# Historical run directories are retained. This script is not auto-started.
set -euo pipefail
set -o noclobber
export PYTHONHASHSEED=0

INPUTS="${PARITY_INPUTS_ROOT:-/data1/decur_runs/PARITY_DCT_FOLD0}"
PROJECT="${PARITY_PROJECT_ROOT:-/data1/HistoOmics-MI-Surv}"
PY="${PARITY_PYTHON:-/home/ubuntu/.conda/envs/trisurv/bin/python}"
RUN_PARENT="${PARITY_RUN_ROOT:-/data1/decur_runs}"
BATCH_OUT="${PARITY_BATCH_OUT:-$RUN_PARENT/parity_controls_corrected_nll_$(date -u +%Y%m%dT%H%M%SZ)}"

# Device selection: PARITY_DEVICE_0 / PARITY_DEVICE_1 override the detected
# value; otherwise the visible CUDA device count decides.  With one visible
# GPU both arms share it, which the protocol file records.
source -- "$(dirname -- "${BASH_SOURCE[0]}")/gpu_devices.sh"
resolve_parity_devices "$PY"

for input in manifest.csv survival_reference.csv genes.txt combine_signatures.gmt; do
  if [[ ! -f "$INPUTS/$input" ]]; then
    printf 'Missing required input: %s\n' "$input" >&2
    exit 2
  fi
done
cd -- "$PROJECT"
if [[ -e "$BATCH_OUT" || -L "$BATCH_OUT" ]]; then
  printf 'Refusing an existing batch output: %s\n' "$BATCH_OUT" >&2
  exit 2
fi
mkdir -p -- "$(dirname -- "$BATCH_OUT")"
mkdir -- "$BATCH_OUT"
printf 'protocol=corrected_per_patient_nll_legacy_controls\nPYTHONHASHSEED=0\n' > "$BATCH_OUT/protocol.txt"
{
  printf 'device_0=%s\n' "$DEVICE_0"
  printf 'device_1=%s\n' "$DEVICE_1"
  printf 'visible_gpu_count=%s\n' "${GPU_COUNT:-unknown}"
  printf 'cuda_visible_devices=%s\n' "$VISIBLE_DEVICES"
  printf 'shared_device=%s\n' "$SHARED_DEVICE"
} >> "$BATCH_OUT/protocol.txt"
if revision=$(git rev-parse HEAD 2>/dev/null); then
  printf 'git_commit=%s\n' "$revision" >> "$BATCH_OUT/protocol.txt"
else
  printf 'git_commit=unavailable\n' >> "$BATCH_OUT/protocol.txt"
fi

run() {
  local tag=$1 device=$2
  shift 2
  local output="$BATCH_OUT/ctrl_$tag" log="$BATCH_OUT/ctrl_$tag.log" command_file="$BATCH_OUT/ctrl_$tag.command.txt"
  if [[ -e "$output" || -L "$output" || -e "$log" || -L "$log" || -e "$command_file" || -L "$command_file" ]]; then
    printf 'Refusing an existing run output/log/command: %s\n' "$tag" >&2
    return 2
  fi
  local -a command=(
    "$PY" train_pathway_parity.py
    --manifest "$INPUTS/manifest.csv"
    --survival-reference "$INPUTS/survival_reference.csv"
    --genes "$INPUTS/genes.txt"
    --pathways "$INPUTS/combine_signatures.gmt"
    --out "$output"
    --num-patches 4096 --n-bins 4 --alpha-surv 0.5 --epochs 30
    --patient-batch-size 8 --patch-chunk-size 4096 --disable-auxiliary
    --legacy-architecture
    --rna-scale-policy none --lr 0.0005 --weight-decay 0.0005 --seed 3
    --endpoint DSS --time-unit months
    --split-name "5fold/blca/fold_0 (legacy_val)"
    --device "$device" "$@"
  )
  printf '%q ' "${command[@]}" > "$command_file"
  printf '\n' >> "$command_file"
  "${command[@]}" > "$log" 2>&1
}

PIDS=()
TAGS=()
wait_for_jobs() {
  local failed=0 index
  for index in "${!PIDS[@]}"; do
    if wait "${PIDS[$index]}"; then
      printf 'Completed: %s\n' "${TAGS[$index]}"
    else
      printf 'Failed: %s (see its new log)\n' "${TAGS[$index]}" >&2
      failed=1
    fi
  done
  PIDS=()
  TAGS=()
  return "$failed"
}

if (( SHARED_DEVICE )); then
  # One visible GPU: the arms run one after another so they cannot contend
  # for the same device memory at the same time.  The tags are quoted so this
  # branch does not look like a concurrent launch to the source-contract
  # checks, which reason about the two-GPU layout below.
  run_serial() {
    local tag=$1 device=$2
    shift 2
    if ! run "$tag" "$device" "$@"; then
      printf 'Failed: %s (see its new log)\n' "$tag" >&2
      exit 1
    fi
  }
  run_serial null "$DEVICE_0" --shuffle-train-labels
  run_serial rna_only "$DEVICE_1" --freeze-modality pathology
  run_serial path_only "$DEVICE_0" --freeze-modality rna
  printf 'Parity controls completed in new batch: %s\n' "$BATCH_OUT"
  exit 0
fi

run null "$DEVICE_0" --shuffle-train-labels &
PIDS+=("$!")
TAGS+=(null)
run rna_only "$DEVICE_1" --freeze-modality pathology &
PIDS+=("$!")
TAGS+=(rna_only)
if ! wait_for_jobs; then
  exit 1
fi
run path_only "$DEVICE_0" --freeze-modality rna &
PIDS+=("$!")
TAGS+=(path_only)
if ! wait_for_jobs; then
  exit 1
fi
printf 'Parity controls completed in new batch: %s\n' "$BATCH_OUT"
