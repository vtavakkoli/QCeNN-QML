#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
py="$PWD/.venv-qcenn/bin/python"
[[ -x "$py" && -f laya-bench/bench.py ]] || { echo "Run from the checkout root with .venv-qcenn installed" >&2; exit 1; }
export PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
out="${RUN:-$PWD/results/laya-bench-$(date +%Y%m%d-%H%M%S)-$$}"
echo "Outputs $out"
"$py" -u laya-bench/bench.py "$out" --workers "${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}" "$@"
