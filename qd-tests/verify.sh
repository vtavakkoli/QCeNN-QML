#!/usr/bin/env bash
# Report simulator status separately, even on timeout or memory exhaustion.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${PY:-.venv-qcenn/bin/python}
dest=${1:?Pass the parent of linked-890 and independent-890}
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/examples:$here:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in independent linked; do
  d="$dest/$arm-890"
  test -s "$d/training.json"
  printf '{"status":"PENDING"}\n' >"$d/circuit-status.json"
  if timeout --kill-after=60 "${AER_SECONDS:-7200}" "$py" -u "$here/whole.py" verify --run "$d" --threads 2 --seed 12345 --full-marginal --shots 512 --reference-shots 8192 > "$d/verify.log" 2>&1; then
    printf '{"status":"PASSED","report":"circuit-report.json"}\n' >"$d/circuit-status.json"
    tail -n 2 "$d/verify.log"
  else
    rc=$?
    printf '{"status":"INCOMPLETE_OR_FAILED","exit":%s}\n' "$rc" >"$d/circuit-status.json"
    tail -n 12 "$d/verify.log" >&2
    exit "$rc"
  fi
done
