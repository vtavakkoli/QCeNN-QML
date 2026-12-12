#!/usr/bin/env bash
# V8.5 defaults for the grouped composition study. Reuse V8.3 input data by default.
set -euo pipefail
cd "$(dirname "$0")/.."
export V810_CACHE=${V850_CACHE:-results/v830-composition-cache}
export V810_RUN=${V850_RUN:-results/v850-composition}
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
py=${PY:-.venv-qcenn/bin/python}
action=${1:-}
if (( $# )); then shift; fi
case "$action" in
  study)
    bash scripts/v850.sh compare --memory 4 8 --seeds 820 821 --min-heldout-exact .75 \
      --skip-fast --skip-verify "$@"
    exec bash scripts/v850.sh audit ;;
  prepare-composition|prepare-pairs|prepare)
    export V830_CACHE="$V810_CACHE"
    if [[ $action == prepare-composition ]]; then
      exec bash scripts/v830.sh "$action" --answer-space "$@"
    fi
    exec bash scripts/v830.sh "$action" "$@" ;;
  compare|scale8|train)
    exec bash scripts/v810.sh "$action" --controls 1 --layers 1 --steps 256 --batch 32 \
      --lr 0.01 --eval-interval 64 --new-tokens 12 --test-generations 32 \
      "$@" --architecture qcenn-v8.5.0 ;;
  repeat)
    if [[ ! -f "$V810_RUN/training.json" ]]; then
      echo "Set V850_RUN to one checkpoint for repeat, or use audit with the comparison root." >&2
      exit 2
    fi
    exec "$py" -u scripts/repeat_qcenn_v830.py --cache "$V810_CACHE" --run "$V810_RUN" "$@" ;;
  audit)
    exec "$py" -u scripts/audit_qcenn_v850.py --cache "$V810_CACHE" --root "$V810_RUN" "$@" ;;
  generate|heldout|verify|fast50|probe)
    if [[ -f "$V810_RUN/selection.json" ]]; then
      echo "Set V850_RUN to one trial directory under $V810_RUN for $action." >&2
      exit 2
    fi
    exec bash scripts/v810.sh "$action" "$@" ;;
  *) echo "Usage: bash scripts/v850.sh {prepare-composition|prepare-pairs|prepare|study|compare|train|scale8|audit|repeat|generate|heldout|verify|fast50|probe}" >&2; exit 2 ;;
esac
