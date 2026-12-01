#!/usr/bin/env bash
# Functional check of resolve_parity_devices. It never launches a training
# run: it only exercises the device resolver with a stubbed torch module.
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
STUB_DIR="$(mktemp -d)"
trap 'rm -rf -- "$STUB_DIR"' EXIT

mkdir -p "$STUB_DIR/stub"
cat > "$STUB_DIR/stub/torch.py" <<'PY'
import os

_count = int(os.environ["STUB_GPU_COUNT"])


class _Cuda:
    @staticmethod
    def device_count():
        return _count


cuda = _Cuda()
PY

make_python() {
  local count="$1"
  cat > "$STUB_DIR/py_$count" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="$STUB_DIR/stub:\${PYTHONPATH:-}"
export STUB_GPU_COUNT=$count
exec python3 -c 'import torch; print(torch.cuda.device_count())'
EOF
  chmod +x "$STUB_DIR/py_$count"
}

check() {
  local label="$1" expect="$2"
  shift 2
  local actual="$("$@" 2>/dev/null)"
  if [[ "$actual" == "$expect" ]]; then
    printf 'PASS  %s\n' "$label"
  else
    printf 'FAIL  %s (expected %s, got %s)\n' "$label" "$expect" "$actual"
    return 1
  fi
}

run_resolver() {
  # The resolver prints the resolved devices on stdout, one per line.
  bash -c '
    set -u
    source "$1/scripts/gpu_devices.sh"
    resolve_parity_devices "$2"
    printf "%s\n%s\n%s\n%s\n" "$DEVICE_0" "$DEVICE_1" "$GPU_COUNT" "$SHARED_DEVICE"
  ' _ "$ROOT" "$1"
}

failures=0

# --- two visible GPUs -------------------------------------------------------
make_python 2
out="$(run_resolver "$STUB_DIR/py_2")"
check 'two GPUs pick cuda:0 / cuda:1' "$(printf 'cuda:0\ncuda:1')" \
  bash -c "printf '%s\n%s\n' \"\$(printf '%s' \"$out\" | sed -n 1p)\" \"\$(printf '%s' \"$out\" | sed -n 2p)\"" || failures=1
check 'two GPUs report shared_device=0' '0' \
  bash -c "printf '%s' \"$out\" | sed -n 4p" || failures=1

# --- one visible GPU --------------------------------------------------------
make_python 1
out="$(run_resolver "$STUB_DIR/py_1")"
check 'one GPU falls back to cuda:0 for both arms' "$(printf 'cuda:0\ncuda:0')" \
  bash -c "printf '%s\n%s\n' \"\$(printf '%s' \"$out\" | sed -n 1p)\" \"\$(printf '%s' \"$out\" | sed -n 2p)\"" || failures=1
check 'one GPU reports shared_device=1' '1' \
  bash -c "printf '%s' \"$out\" | sed -n 4p" || failures=1

# --- zero visible GPUs ------------------------------------------------------
make_python 0
if run_resolver "$STUB_DIR/py_0" >/dev/null 2>&1; then
  printf 'FAIL  zero GPUs must be rejected\n'
  failures=1
else
  printf 'PASS  zero GPUs are rejected\n'
fi

# --- explicit override wins -------------------------------------------------
make_python 2
out="$(PARITY_DEVICE_0=cuda:1 PARITY_DEVICE_1=cuda:0 run_resolver "$STUB_DIR/py_2")"
check 'explicit overrides win' "$(printf 'cuda:1\ncuda:0')" \
  bash -c "printf '%s\n%s\n' \"\$(printf '%s' \"$out\" | sed -n 1p)\" \"\$(printf '%s' \"$out\" | sed -n 2p)\"" || failures=1

printf '\n%s\n' "$([ "$failures" -eq 0 ] && echo 'All resolver checks passed.' || echo 'Resolver checks FAILED.')"
exit "$failures"
