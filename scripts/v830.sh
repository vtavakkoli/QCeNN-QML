#!/usr/bin/env bash
# Keep V8.1 data, benchmark policy and resource leasing. Use fresh run paths.
set -euo pipefail
cd "$(dirname "$0")/.."
export V810_CACHE=${V830_CACHE:-results/v830-pairs-cache}
export V810_RUN=${V830_RUN:-results/v830-pairs}
action=${1:-}
if (( $# )); then shift; fi
case "$action" in
  repeat)
    export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
    exec "${PY:-.venv-qcenn/bin/python}" -u scripts/repeat_qcenn_v830.py \
        --cache "$V810_CACHE" --run "$V810_RUN" "$@" ;;
  prepare-composition)
    data=$(mktemp)
    trap 'rm -f -- "$data"' EXIT
    "${PY:-.venv-qcenn/bin/python}" examples/v820_composition.py > "$data"
    bash scripts/v810.sh prepare --examples 192 --validation 32 --test-examples 32 \
        --seed 820 --context 48 --block 4 --max-answer 16 --grouped-composition --chat-file "$data" "$@" ;;
  train|compare|scale8)
    exec bash scripts/v810.sh "$action" --layers 3 --lr 0.025 --steps 1024 \
        --eval-interval 128 "$@" --architecture qcenn-v8.3.0 ;;
  *) exec bash scripts/v810.sh "$action" "$@" ;;
esac
