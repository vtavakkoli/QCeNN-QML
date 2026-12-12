#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
root=${V860_SENTENCE_RUN:-results/v860-sentences}
worker=("$python_bin" -u scripts/run_sentence_v860.py)
action=${1:-}
if (( $# )); then shift; fi
case "$action" in
  study)
    if [[ -e "$root" ]]; then
      echo "Set V860_SENTENCE_RUN to a fresh directory for study." >&2
      exit 2
    fi
    for seed in 860 861 862; do
      "${worker[@]}" train "$@" --seed "$seed" --run "$root/sentence-$seed"
    done
    "${worker[@]}" select --run "$root"
    for phase in evaluate verify aer-evaluate; do
      "${worker[@]}" "$phase" --run "$root/model"
    done ;;
  train|select) exec "${worker[@]}" "$action" --run "$root" "$@" ;;
  evaluate|verify|aer-evaluate|generate)
    if [[ -f "$root/model/training.json" ]]; then root="$root/model"; fi
    exec "${worker[@]}" "$action" --run "$root" "$@" ;;
  *) echo "Usage: bash scripts/v860_sentence.sh {study|train|select|evaluate|verify|aer-evaluate|generate}" >&2
    exit 2 ;;
esac
