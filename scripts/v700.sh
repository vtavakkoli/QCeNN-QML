#!/usr/bin/env bash
# Run the V7.0 definitions experiment from a Git checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
run=${V700_RUN:-results/v700-definitions}
action=${1:-}
case "$action" in
    train|exact|aer|probe) shift ;;
    *) echo "Usage: bash scripts/v700.sh {train|exact|aer|probe} [extra Python CLI options]" >&2; exit 2 ;;
esac
if ! command -v "$python_bin" >/dev/null; then
    echo "Missing $python_bin. Set PY to a Python with QCeNN dependencies installed." >&2
    exit 2
fi
if [[ "$action" == train ]]; then
    if [[ -e "$run" ]]; then
        echo "$run already exists. Use exact, aer or probe, or set V700_RUN to a new directory." >&2
        exit 2
    fi
    data=$(mktemp)
    trap 'rm -f -- "$data"' EXIT
    "$python_bin" examples/v680_definitions.py > "$data"
    "$python_bin" -u scripts/run_qcenn_v700.py train \
        --chat-file "$data" --examples 116 --validation 12 --steps 512 --eval-interval 64 \
        --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac "$@" --run "$run"
    exit 0
fi
if [[ ! -f "$run/candidate.pt" || ! -f "$run/training.json" ]]; then
    echo "No V7.0 checkpoint in $run. Run bash scripts/v700.sh train or set V700_RUN." >&2
    exit 2
fi
if [[ "$action" == probe ]]; then
    exec "$python_bin" -u examples/v700_probe.py --run "$run" --engine exact \
        --output "$run/v700-probe.json" "$@"
fi
exec "$python_bin" -u scripts/run_qcenn_v700.py generate --run "$run" \
    --prompt 'Explain a qubit in one short sentence.' \
    --trace-output "$run/generation-$action.json" "$@" --engine "$action"
