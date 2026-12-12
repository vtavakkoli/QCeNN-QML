#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
cache=${V820_CACHE:-results/v820-composition-cache}
run=${V820_RUN:-results/v820-composition}
action=${1:-}; if (( $# )); then shift; fi
case "$action" in
 prepare) exec "$python_bin" -u scripts/run_qcenn_v820.py prepare --cache "$cache" "$@" ;;
 prepare-composition)
   data=$(mktemp); trap 'rm -f -- "$data"' EXIT
   "$python_bin" examples/v820_composition.py > "$data"
   "$python_bin" -u scripts/run_qcenn_v820.py prepare --cache "$cache" --examples 192 --validation 32 --test-examples 32 --seed 820 --context 48 --block 4 --max-answer 16 --grouped-composition --chat-file "$data" "$@" ;;
 compare) exec "$python_bin" -u experiments/launch_qcenn_v820.py --cache "$cache" --root "$run" "$@" ;;
 scale8) exec "$python_bin" -u experiments/launch_qcenn_v820.py --cache "$cache" --root "$run" --scale --memory 4 --pointer-bits 4 --seeds 820 --gpus 8 "$@" ;;
 train|heldout) exec "$python_bin" -u scripts/run_qcenn_v820.py "$action" --cache "$cache" --run "$run" "$@" ;;
 generate|probe|fast50|verify) exec "$python_bin" -u scripts/run_qcenn_v820.py "$action" --run "$run" "$@" ;;
 *) echo "Usage: bash scripts/v820.sh {prepare|prepare-composition|compare|scale8|train|heldout|generate|probe|fast50|verify}" >&2; exit 2 ;;
esac
