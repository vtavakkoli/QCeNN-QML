#!/usr/bin/env bash
# V8.1 cache, training, and frozen evaluation helpers.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
cache=${V810_CACHE:-results/v810-dolly-cache}
run=${V810_RUN:-results/v810-dolly}
action=${1:-}; if (( $# )); then shift; fi
case "$action" in
  prepare) exec "$python_bin" -u scripts/run_qcenn_v810.py prepare --cache "$cache" "$@" ;;
  prepare-pairs)
    data=$(mktemp); trap 'rm -f -- "$data"' EXIT
    "$python_bin" examples/v800_pairs.py --animals > "$data"
    "$python_bin" -u scripts/run_qcenn_v810.py prepare --cache "$cache" --examples 48 --validation 8 --test-examples 8 --seed 800 --context 48 --block 4 --max-answer 16 --chat-file "$data" "$@" ;;
  compare) exec "$python_bin" -u experiments/launch_qcenn_v810.py --cache "$cache" --root "$run" "$@" ;;
  scale8) exec "$python_bin" -u experiments/launch_qcenn_v810.py --cache "$cache" --root "$run" --scale --memory 8 --seeds 810 --gpus 8 "$@" ;;
  train|heldout) exec "$python_bin" -u scripts/run_qcenn_v810.py "$action" --cache "$cache" --run "$run" "$@" ;;
  generate|probe|fast50|verify) exec "$python_bin" -u scripts/run_qcenn_v810.py "$action" --run "$run" "$@" ;;
  *) echo "Usage: bash scripts/v810.sh {prepare|prepare-pairs|compare|scale8|train|heldout|generate|probe|fast50|verify}" >&2; exit 2 ;;
esac
