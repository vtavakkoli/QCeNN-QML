#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=${1:-replay}
mkdir "$root"
run_width(){
    export LAYA_QUBITS=$1
    local name="$root/w$1"
    shift
    mkdir "$name"
    python -u study.py "$name/models" "$@" > "$name/train.log"
    python -u evaluate.py "$name/models" "$name/results" "$@" > "$name/test.log"
    python -u report.py "$name/results" "$@" > "$name/report.log"
    grep 'mode_accuracy\|teacher_agreement' "$name/report.log"
}
run_width 6 soft &
job6=$!
run_width 7 soft &
job7=$!
run_width 8 laya hard soft &
job8=$!
status=0
for job in "$job6" "$job7" "$job8"; do wait "$job" || status=1; done
exit "$status"
