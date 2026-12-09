#!/usr/bin/env bash
# Run only on an allocation that owns all requested GPUs/CPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY="${PY:-$PWD/.venv-qcenn/bin/python}"
export PYTHONPATH="$PWD/src:$PWD/scripts"
ROOT="${1:-results/qcenn32-v632-full}"
PARENT="${2:-results/qcenn32-v622-full}"
GPUS="${GPUS:-8}"
THREADS="${THREADS:-40}"
STEPS="${STEPS:-1024}"
TEACHER_EXAMPLES="${TEACHER_EXAMPLES:-512}"
AER_EXAMPLES="${AER_EXAMPLES:-64}"
SHOTS="${SHOTS:-2048}"
TEACHER_TEST_EXAMPLES="${TEACHER_TEST_EXAMPLES:-128}"
"$PY" - "$GPUS" "$THREADS" <<'PY'
import os,sys,torch
g,t=map(int,sys.argv[1:])
assert 1<=g<=8 and torch.cuda.device_count()>=g, "Insufficient visible allocated GPUs"
assert len(os.sched_getaffinity(0))>=g*t, "Insufficient allocated CPU threads"
print("ALLOCATED",g,"GPUs;",g*t,"CPU threads",flush=True)
PY
mkdir "$ROOT"
"$PY" -m pytest -q tests/test_qcenn32_v632.py > "$ROOT/unit-tests.log" 2>&1
"$PY" -u experiments/run_qcenn32_v632.py prepare \
  --parent "$PARENT" --teacher-examples "$TEACHER_EXAMPLES" \
  --teacher-device cuda:0 --threads "$THREADS" \
  --output-dir "$ROOT/data" > "$ROOT/prepare.log" 2>&1
lrs=(.001 .002 .003 .005 .001 .002 .003 .005)
weights=(.25 .25 .25 .25 .75 .75 .75 .75)
pids=(); trials=()
for ((i=0;i<GPUS;i++)); do
    trial="$ROOT/trial-$i"
    trials+=("$trial")
    "$PY" -u experiments/run_qcenn32_v632.py train \
      --data "$ROOT/data" --device "cuda:$i" --threads "$THREADS" \
      --steps "$STEPS" --seed "$((20261209+i))" \
      --lr "${lrs[i]}" --teacher-weight "${weights[i]}" \
      --known-weight .5 --output-dir "$trial" > "$ROOT/trial-$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
done
if ((failed)); then echo "STATUS TRAINING_FAILED"; exit 1; fi
"$PY" -u experiments/run_qcenn32_v632.py test \
  --data "$ROOT/data" --trials "${trials[@]}" \
  --device cuda:0 --teacher-device cuda:0 --threads "$THREADS" \
  --aer-examples "$AER_EXAMPLES" --shots "$SHOTS" \
  --teacher-test-examples "$TEACHER_TEST_EXAMPLES" \
  --output-dir "$ROOT/final" > "$ROOT/final.log" 2>&1
echo "STATUS COMPLETE $ROOT"
