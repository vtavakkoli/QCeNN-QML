#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
cache=${V890_CACHE:-results/v840-dolly-cache}
run=${V890_RUN:-results/v890-quality}
action=${1:-}; if (( $# )); then shift; fi
case "$action" in
 compare) exec "$python_bin" -u experiments/launch_qcenn_v890.py --cache "$cache" --root "$run" "$@" ;;
 train|base-generate) exec "$python_bin" -u scripts/run_qcenn_v890.py "$action" --cache "$cache" --run "$run" "$@" ;;
 generate|heldout|sentences|fast50|verify)
   if [[ ! -f "$run/training.json" ]]; then
     echo "V890_RUN must name a selected model child containing training.json" >&2
     if [[ -f "$run/selection.json" ]]; then
       "$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/selection.json"
     fi
     exit 2
   fi
   exec "$python_bin" -u scripts/run_qcenn_v890.py "$action" --cache "$cache" --run "$run" "$@" ;;
 *) echo "Usage: bash scripts/v890.sh {compare|train|base-generate|generate|heldout|sentences|fast50|verify}" >&2; exit 2 ;;
esac
