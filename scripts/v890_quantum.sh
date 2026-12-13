#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
cache=${V890Q_CACHE:-results/v840-dolly-cache}
run=${V890Q_RUN:-results/v890-quantum-first}
action=${1:-}; if (( $# )); then shift; fi
case "$action" in
 prepare) exec "$python_bin" -u scripts/run_qcenn_v890_quantum.py prepare --cache "$cache" "$@" ;;
 distill) exec "$python_bin" -u scripts/run_qcenn_v890_quantum.py distill --cache "$cache" --teacher-cache "${V890Q_TEACHER:-results/v890_quantum-teacher}" "$@" ;;
 prepare-composition)
   data=$(mktemp); trap 'rm -f -- "$data"' EXIT
   "$python_bin" examples/v820_composition.py > "$data"
   "$python_bin" -u scripts/run_qcenn_v890_quantum.py prepare --cache "$cache" --examples 192 --validation 32 --test-examples 32 --seed 820 --context 48 --block 4 --max-answer 16 --answer-space --grouped-composition --chat-file "$data" "$@" ;;
 compare) exec "$python_bin" -u experiments/launch_qcenn_v890_quantum.py --cache "$cache" --root "$run" "$@" ;;
 scale8) exec "$python_bin" -u experiments/launch_qcenn_v890_quantum.py --cache "$cache" --root "$run" --scale --readouts linked --seeds 890 --gpus 8 "$@" ;;
 train|heldout) exec "$python_bin" -u scripts/run_qcenn_v890_quantum.py "$action" --cache "$cache" --run "$run" "$@" ;;
 generate|probe|fast50|verify|sentences)
   if [[ ! -f "$run/training.json" ]]; then
     echo "V890Q_RUN must name a model directory containing training.json, not the experiment parent." >&2
     if [[ -f "$run/selection.json" ]]; then
       "$python_bin" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["selected"]))' "$run/selection.json"
     fi
     exit 2
   fi
   exec "$python_bin" -u scripts/run_qcenn_v890_quantum.py "$action" --run "$run" "$@" ;;
 *) echo "Usage: bash scripts/v890_quantum.sh {prepare|prepare-composition|distill|compare|scale8|train|heldout|generate|probe|fast50|verify|sentences}" >&2; exit 2 ;;
esac
