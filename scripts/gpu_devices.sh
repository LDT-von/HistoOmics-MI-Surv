#!/usr/bin/env bash
# Shared CUDA device resolution for the parity control scripts.
#
# This file is SOURCED, never executed.  It defines resolve_parity_devices,
# which sets the following globals:
#
#   DEVICE_0        device used by the first arm
#   DEVICE_1        device used by the second arm
#   GPU_COUNT       number of visible CUDA devices (0 when detection failed)
#   VISIBLE_DEVICES the value of CUDA_VISIBLE_DEVICES, or the literal unset
#   SHARED_DEVICE   1 when both arms end up on the same device, else 0
#
# Resolution order:
#   1. PARITY_DEVICE_0 / PARITY_DEVICE_1 override the detected value outright.
#   2. Otherwise the visible device count is queried with the interpreter the
#      scripts will actually train with, so the count honours
#      CUDA_VISIBLE_DEVICES and matches the runtime exactly.
#   3. Two or more visible GPUs give the two arms distinct devices; a single
#      visible GPU makes both arms share it, and the sharing is recorded in
#      protocol.txt instead of being silently assumed.
#
# Zero visible devices is an error rather than a silent CPU fallback: these
# scripts are GPU runs, and running them on the CPU would change the
# protocol the results are compared under.

# Print the number of visible CUDA devices on stdout.  Returns non-zero when
# the count cannot be obtained, so the caller can fail loudly.
detect_visible_gpu_count() {
    local py="$1"
    "$py" - <<'PY'
import sys

try:
    import torch
except Exception as exc:  # pragma: no cover - depends on the environment
    print(f"could not import torch: {exc}", file=sys.stderr)
    raise SystemExit(3)

try:
    count = int(torch.cuda.device_count())
except Exception as exc:  # pragma: no cover - depends on the environment
    print(f"could not query the CUDA device count: {exc}", file=sys.stderr)
    raise SystemExit(3)

print(count)
PY
}

# Resolve DEVICE_0 / DEVICE_1 / GPU_COUNT / VISIBLE_DEVICES.
# The optional first argument is the interpreter used for training; it
# defaults to PARITY_PYTHON so the count matches the runtime exactly.
resolve_parity_devices() {
    local py="${1:-${PARITY_PYTHON:-/home/ubuntu/.conda/envs/trisurv/bin/python}}"
    local override_0="${PARITY_DEVICE_0:-}"
    local override_1="${PARITY_DEVICE_1:-}"
    local count=''

    if ! count="$(detect_visible_gpu_count "$py")"; then
        count=''
        if [[ -z "$override_0" && -z "$override_1" ]]; then
            printf 'Could not detect the visible CUDA device count with %s.\n' "$py" >&2
            printf 'Set PARITY_DEVICE_0 and PARITY_DEVICE_1 explicitly to run anyway.\n' >&2
            return 2
        fi
    fi

    GPU_COUNT="$count"
    VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-unset}"

    if [[ -n "$override_0" ]]; then
        DEVICE_0="$override_0"
    else
        DEVICE_0='cuda:0'
    fi

    if [[ -n "$override_1" ]]; then
        DEVICE_1="$override_1"
    else
        if [[ -n "$count" ]] && (( count >= 2 )); then
            DEVICE_1='cuda:1'
        else
            DEVICE_1='cuda:0'
        fi
    fi

    if [[ -n "$count" ]] && (( count == 0 )) && [[ -z "$override_0" && -z "$override_1" ]]; then
        printf 'No visible CUDA device was found.\n' >&2
        return 2
    fi

    if [[ -z "$override_0" && -z "$override_1" ]]; then
        if (( count >= 2 )); then
            printf 'Detected %s visible CUDA device(s); using %s and %s.\n' \
                "$count" "$DEVICE_0" "$DEVICE_1" >&2
        else
            printf 'Only %s visible CUDA device(s); both arms share %s.\n' \
                "$count" "$DEVICE_0" >&2
            printf 'The arms run one after another instead of concurrently.\n' >&2
        fi
    else
        printf 'Using the explicit device override(s): %s and %s.\n' \
            "$DEVICE_0" "$DEVICE_1" >&2
    fi

    if [[ "$DEVICE_0" == "$DEVICE_1" ]]; then
        SHARED_DEVICE=1
    else
        SHARED_DEVICE=0
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
            --format=csv,noheader >&2 || true
    fi

    return 0
}
