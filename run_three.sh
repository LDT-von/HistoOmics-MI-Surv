#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
py=/data1/venv_cu128/bin/python
pkg=AddOnly_3C_F1_B16B32_P4096_E60.pyz
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$py" -B build_shared4096.py --server
"$py" -B "$pkg" --smoke
for batch in 32 16; do
  for cancer in blca skcm hnsc; do
    echo "$cancer B$batch"
    DSS_BATCH="$batch" DSS_CANCER="$cancer" "$py" -u -B "$pkg" --run
  done
done
echo COMPLETE
