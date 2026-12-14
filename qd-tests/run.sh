#!/usr/bin/env bash
# V8.9 paper campaign. All checkpoints and predictions stay on the host.
set -euo pipefail
plan=${1:-smoke}
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
py=${PY:-.venv-qcenn/bin/python}
native=scripts/run_qcenn_v890_quantum.py
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/examples:$here:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1
root=${OUT:-results/qdiffusion-$plan}
device=cpu
seeds=(890 891 892)
arms=(linked independent dephased flat flatind causal)
levels=(kd0)
examples=1024; val=128; test=128; cap=64; ctx=96; steps=512; batch=32; passes=1
interval=128; targets=512; warm=256; windows=128; prompts=128; tokens=32; refine=0
case "$plan" in
 smoke) examples=96; val=16; test=16; steps=4; interval=2; targets=32; windows=8; prompts=4; tokens=8
        seeds=(890); arms=(linked independent dephased);;
 setup|check|pilot) ;;
 final) examples=8192; val=512; test=512; cap=128; ctx=192; steps=8192; batch=64; passes=2
        interval=512; targets=1024; warm=512; windows=0; prompts=512; tokens=64; refine=1
        seeds=(890 891 892 893 894); arms=(linked independent dephased causal)
        levels=(kd0 kd35); device=${DEVICE:-cuda:0};;
 *) echo 'Usage: bash qd-tests/run.sh setup|check|smoke|pilot|final' >&2; exit 2;;
esac
# Verify the evaluated sources by content. Documentation or launcher commits
# may change HEAD without changing the model or the evaluation protocol.
sha256sum --quiet -c "$here/SHA256SUMS"
test "${WORLD_SIZE:-1}" = 1 || { echo "Start one controller per output directory"; exit 2; }
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
runtime=$("$py" - "$device" <<'PY'
import importlib.util
import sys
required = ("torch", "pytest", "qiskit", "qiskit_aer", "pyarrow", "transformers",
            "numpy", "huggingface_hub", "safetensors", "tokenizers")
missing = [m for m in required if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("Missing packages in " + sys.executable + " -- " + ", ".join(missing)
             + ". See qd-tests/README.md for installation.")
import torch, qiskit, qiskit_aer, pyarrow, transformers, numpy
if sys.argv[1].startswith("cuda") and not torch.cuda.is_available():
    sys.exit("CUDA unavailable. Check your allocation or explicitly set DEVICE=cpu.")
print(sys.version, torch.__version__, qiskit.__version__, qiskit_aer.__version__,
      pyarrow.__version__, transformers.__version__, numpy.__version__)
PY
)
echo "$runtime"
if [[ "$plan" == setup ]]; then echo "READY QCeNN-QDiffusion"; exit 0; fi
tests=(tests/test_qcenn_v890_quantum.py "$here/test_paper.py")
if [[ "$plan" == check ]]; then exec "$py" -m pytest -q "${tests[@]}"; fi
mkdir -p "$root"
exec 9>"$root/controller.lock"
flock -n 9 || { echo 'Output directory in use'; exit 2; }
stamp=$( { echo "$plan $device"; cat "$here/SHA256SUMS"; } | sha256sum | cut -d' ' -f1)
if test -f "$root/plan.sha"; then test "$(cat "$root/plan.sha")" = "$stamp" || { echo "Changed plan. Choose another OUT."; exit 2; }
else echo "$stamp" > "$root/plan.sha"; fi
echo "$runtime" > "$root/environment.txt"
cp "$here/SHA256SUMS" "$root/sources.sha256"
git rev-parse HEAD > "$root/revision.txt"
"$py" -m pytest -q "${tests[@]}" | tee "$root/tests.log"
wiki=${WIKI_FILE:-$root/wiki.parquet}
if ! test -s "$wiki"; then
  curl -fL --retry 3 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-2-raw-v1/test-00000-of-00001.parquet' -o "$wiki.part"
  mv "$wiki.part" "$wiki"
fi
echo "3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925  $wiki" | sha256sum -c -
cache="$root/cache"
extra=()
if test -n "${SMOL_DIR:-}"; then extra+=(--model "$SMOL_DIR"); fi
if test -n "${DOLLY_FILE:-}"; then extra+=(--chat-file "$DOLLY_FILE"); fi
if ! test -f "$cache/cache.json"; then
  if [[ -e "$cache" ]]; then mv "$cache" "$cache.incomplete.$(date +%s).$$"; fi
  "$py" "$native" prepare --cache "$cache" --examples "$examples" --validation "$val" --test-examples "$test" --context "$ctx" --block 8 --max-answer "$cap" --seed 890 "${extra[@]}"
fi
"$py" - "$cache/cache.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
if m['dataset_sha256']!='2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec' or m['source_file_sha256']!='5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c':
    raise ValueError('Unexpected Dolly or SmolLM2 file')
PY
if [[ "$plan" == final ]]; then "$py" "$here/fast.py" "$root" --prepare-only; fi
for lvl in "${levels[@]}"; do
  dest="$root"; kd=(--kd-weight 0)
  if [[ "$plan" == final ]]; then dest="$root/$lvl"; mkdir -p "$dest"; fi
  if [[ "$lvl" == kd35 ]]; then
    if ! test -s "$root/teacher/teacher.json"; then
      if [[ -e "$root/teacher" ]]; then mv "$root/teacher" "$root/teacher.incomplete.$(date +%s).$$"; fi
      "$py" -u "$native" distill --cache "$cache" --teacher-cache "$root/teacher" --device "$device" --batch 32 --kd-targets 131072 --kd-topk 64 --seed 890
    fi
    kd=(--kd-weight .35 --teacher-cache "$root/teacher" --kd-batch 16)
  fi
  for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
      d="$dest/$arm-$seed"
      tool="$native"; ro=linked; mode=diffusion; prior=.1
      case "$arm" in
        independent) ro=independent;; dephased) tool="$here/control.py";; flat) prior=0;;
        flatind) ro=independent; prior=0;; causal) mode=ar;;
      esac
      if ! test -f "$d/fit.done"; then
        if test -e "$d"; then mv "$d" "$d.incomplete.$(date +%s).$$"; fi
        "$py" -u "$tool" train --cache "$cache" --run "$d" --device "$device" --threads 1 --mode "$mode" --readout "$ro" --prior-alpha "$prior" --seed "$seed" --batch "$batch" --steps "$steps" --eval-interval "$interval" --validation-targets "$targets" --chunk 16 --passes "$passes" --lr .003 --rollin-warmup "$warm" "${kd[@]}" | tee "$d.log"
        touch "$d/fit.done"
      fi
    done
  done
done
# Only score after every model has a validation-selected checkpoint.
for lvl in "${levels[@]}"; do
  dest="$root"; if [[ "$plan" == final ]]; then dest="$root/$lvl"; fi
  for arm in "${arms[@]}"; do
    for seed in "${seeds[@]}"; do
      d="$dest/$arm-$seed"
      if ! test -s "$d/analysis.json"; then
        "$py" -u "$here/evaluate.py" "$cache" "$wiki" "$d" --windows "$windows" --prompts "$prompts" --tokens "$tokens" --refine "$refine" --device "$device"
      fi
      if ! test -s "$d/history.json"; then "$py" "$here/history_test.py" "$cache" "$d" --device "$device"; fi
    done
  done
done
dest="$root"
if [[ "$plan" == final ]]; then dest="$root/kd0"; fi
if [[ "$plan" != smoke ]]; then
  "$py" "$here/trace.py" "$cache" "$dest/linked-890" "$dest/independent-890"
  for seed in "${seeds[@]}"; do
    "$py" "$here/memory.py" "$cache" "$dest/linked-$seed" --device "$device"
    "$py" "$here/decoding.py" "$cache" "$dest/linked-$seed" --tokens "$tokens"
  done
fi
if [[ "$plan" == final ]]; then
  "$py" -u "$here/fast.py" "$root" --device "$device"
  for level in kd0 kd35; do
    "$py" "$here/panel_summary.py" "$root" "$root/$level"/linked-89{0,1,2,3,4} --out "$root/$level/fast-linked.json"
    "$py" "$here/fast_stats.py" "$root/$level"/linked-89{0,1,2,3,4} | tee "$root/$level/fast-stats.txt"
  done
elif [[ "$plan" == pilot ]]; then
  for name in linked-890 linked-891 linked-892 independent-890 dephased-890; do
    "$py" "$here/fast.py" "$root" --one "$root/$name"
  done
  "$py" "$here/panel_summary.py" "$root" "$root"/linked-89{0,1,2} --out "$root/fast-linked.json"
  "$py" "$here/fast_stats.py" "$root"/linked-89{0,1,2} | tee "$root/fast-stats.txt"
fi
"$py" "$here/stats.py" "$root" "$plan"
echo "COMPLETED $plan computation. Inspect quality and uncertainty in $root/summary.json."
if [[ "$plan" == final ]]; then
  echo "Starting separate full-circuit audit. Language scores are saved even if the simulator fails."
  bash "$here/verify.sh" "$dest"
fi
