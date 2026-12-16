#!/usr/bin/env bash
# Run from the repository root in an existing allocation or submit with sbatch.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=00:30:00
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} && -f ${SLURM_SUBMIT_DIR:-.}/laya-v090/lrz.sh ]]; then
    cd "$SLURM_SUBMIT_DIR/laya-v090"
else
    cd "$(dirname "$0")"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
out=${1:-"$PWD/runs/${SLURM_JOB_ID:-local}-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec > >(tee "$out/lrz.log") 2>&1
echo "Run directory $out"
python -V
sha256sum --quiet -c SHA256SUMS
for w in 6 7 8; do LAYA_QUBITS=$w python checks.py; done
python predict.py example.json --width 7 --qasm "$out/example.qasm"
bash run.sh "$out/replay"
python compare.py "$out/replay"
python verify_replay.py "$out/replay"
