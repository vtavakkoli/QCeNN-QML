#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
if ! (( $# )); then
  echo 'Usage: bash scripts/v880.sh {setup|generate|fast50|verify|audit|check|publish}' >&2
  exit 2
fi
action=$1
shift
if [[ "$action" == check || "$action" == publish ]]; then
  exec "${PY:-.venv-qcenn/bin/python}" -u scripts/publish_v880.py "$action" "$@"
fi
exec "${PY:-.venv-qcenn/bin/python}" -u scripts/run_qcenn_v880.py "$action" --run "${V880_RUN:-results/v880-qwen}" "$@"
