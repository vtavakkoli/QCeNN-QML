#!/usr/bin/env bash
# Start from an existing exclusive allocation on one LRZ node.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON_BIN:-.venv-qcenn/bin/python}
stamp=$(date +%Y%m%d-%H%M%S)
run=${RUN:-"results/laya-v080-$stamp"}
cache=${LAYA_DATA:-results/qcenn-laya-v050-full/data}
args=()
if [[ -n ${LAYA_DATA:-} || -f "$cache/manifest.json" ]]; then
    args+=(--data "$cache")
    echo "Reusing teacher data from $cache"
else
    echo "Preparing a new pinned teacher cache under $run/data"
fi
mkdir -p logs
log="logs/$(basename "$run").log"
if [[ -e "$run" || -e "$log" ]]; then
    echo "Choose a fresh RUN directory and log name." >&2
    exit 1
fi
echo "Results in $run"
echo "Log in $log"
"$python_bin" -u experiments/launch_laya_v080.py all --root "$run" \
    --cpus 320 --gpus 8 --aer-workers 80 "${args[@]}" "$@" 2>&1 | tee "$log"
