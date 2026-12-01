#!/usr/bin/env bash
# Build the multi-cancer five-fold parity inputs for the selected cohorts.
#
# For every (cancer, fold) pair this writes one manifest, one survival
# reference, one ordered RNA directory and one metadata file.  Nothing is
# trained here: the step only proves that the manifest builder produces
# complete, hash-recorded inputs for every fold before any GPU time is spent.
#
# Usage: bash scripts/build_multicancer_fivefold_inputs.sh [output_root]
set -euo pipefail

PY=${PY:-/data1/venv_cu128/bin/python}
ROOT=${1:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS}
mkdir -p "$ROOT"
ROOT=$(realpath -e "$ROOT")
SPLITS=${SPLITS:-/data1/dataset_csv/splits/5fold}
CLINICAL=${CLINICAL:-/data1/dataset_csv/clinical/all}
RNA=${RNA:-/data1/dataset_csv/raw_rna_data_inter}
FEATURES=${FEATURES:-/data/CPathPatchFeature}
CANCERS=${CANCERS:-"blca kirc luad hnsc skcm"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ENDPOINT=${ENDPOINT:-dss}
# Patients excluded on purpose, as a cancer to space separated case identifier
# mapping.  A patient lands here when a cached patch feature file exists but
# cannot be read, for example because the archive is truncated.  Such a
# patient has no usable pathology input, so they are removed from every fold
# of that cancer and the exclusion is recorded in each fold's metadata.  The
# mapping is per cancer because a case identifier only exists in its own
# cohort table.
EXCLUDE_PATIENTS=${EXCLUDE_PATIENTS:-"hnsc:TCGA-CV-6962"}

exclude_args() {
  local cancer=$1
  local ids=""
  for entry in $EXCLUDE_PATIENTS; do
    if [[ "$entry" == "$cancer:"* ]]; then
      ids="${ids} ${entry#*:}"
    fi
  done
  ids="${ids# }"
  if [[ -n "$ids" ]]; then
    printf '%s\n' --exclude-patients $ids
  fi
}

for cancer in $CANCERS; do
  for fold in $FOLDS; do
    out="$ROOT/${cancer}_fold${fold}"
    if [[ -f "$out/metadata.json" ]]; then
      echo "[skip] $cancer fold$fold already built"
      continue
    fi
    echo "[build] $cancer fold$fold"
    mapfile -t drop_args < <(exclude_args "$cancer")
    "$PY" scripts/build_parity_manifest.py \
      --clinical "$CLINICAL/${cancer}.csv" \
      --split "$SPLITS/${cancer}/fold_${fold}.csv" \
      --rna "$RNA/${cancer}_rna_inter.csv" \
      --feature-dir "$FEATURES/${cancer}/uni/pt_files" \
      --endpoint "$ENDPOINT" --out "$out" \
      --drop-patients-without-features "${drop_args[@]}"
  done
done
echo "[done] inputs under $ROOT"
