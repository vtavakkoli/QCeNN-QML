#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
if ! (( $# )); then
  echo 'Usage: bash scripts/v870.sh {setup|train|study|select|generate|evaluate|benchmark|verify}' >&2
  exit 2
fi
action=$1
shift
exec "${PY:-.venv-qcenn/bin/python}" -u scripts/run_qcenn_v870.py "$action" --run "${V870_RUN:-results/v870-32q}" "$@"
