# Seven-qubit text experiments

The original runner and published v0.9 models remain unchanged. These are exploratory task-specific circuits simulated with Qiskit Aer on CPU. Every sampled decision uses 4,096 shots and terminal measurements. Ties count as errors.

| Task and representation | Validation, ideal | Previous 400, measured | Additional 400, measured |
|---|---:|---:|---:|
| AG News, original | 27.75% | 33.00% | — |
| AG News, revised hash | 53.25% | 55.00% | 58.75% |
| AG News, TF-IDF and SVD | 84.75% | 82.25% | 85.75% |
| Banking77, original | 47.25% | 48.00% | — |
| Banking77, revised hash | 65.00% | 62.75% | 64.25% |
| Banking77, TF-IDF and SVD | 62.25% | 62.75% | 63.25% |

## Reproduce locally

Python 3.12 is recommended. From the repository root, create a virtual environment and install the text-benchmark dependencies:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r laya-bench/requirements-text.txt

export LAYA_QUBITS=7
OUT="results/text7-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python -u laya-bench/semantic.py "$OUT" --task ag
python -u laya-bench/semantic.py "$OUT" --task bank
cat "$OUT"/*-summary.json
~~~

On Windows PowerShell, set the width with `$env:LAYA_QUBITS = "7"` before running the Python scripts. The first run downloads pinned public dataset files and verifies their SHA-256 checksums. Once cached, they can be used offline.

The default uses the selected encoder for each task. To test the other encoder arms, repeat with `--task ag --encoder hash` and `--task bank --encoder svd`. To rescore saved weights use `--evaluate-only` and the matching encoder. Use a fresh directory for new fits. The hash variant includes the fitted mean in its NPZ. The SVD variant requires both checkpoint and encoder NPZ files. No API calls to Jev or Laya are made.

## Interpretation

All 800 original labels matched the pinned source rows. Original exact-mode accuracy was 33.50% and 47.00%. Removing sampling noise alone cannot account for the difference. In the revised model a common amplitude supplies a reference so positive and negative evidence interact with it before measurement. Class-centered ridge directions are projected onto the subspace perpendicular to the shared direction. The final transformation uses fixed Householder gates. The hash arm centers the original features. The second arm replaces them with a classical TF-IDF vocabulary and 127-dimensional SVD projection fitted without labels on the fitting data. AG News requires about 68.4 MB for this classical encoder plus the 7.9 KB gate checkpoint. The gains include classical feature engineering.

The seed-411 split and sampled original test IDs match the benchmark runner. The first 400 shuffled training examples per task supply validation and temperature calibration. The remaining training examples fit the encoder and circuit. Selection uses ideal accuracy on validation. The extra 400 use seed 921 sampled from the remaining test IDs with no overlap in row indices. Temperature only adjusts reported confidence. The raw expected calibration error on the original samples rose to 0.522 and 0.577 for the selected models. Scaling reduced these to 0.031 and 0.054. Do not equate scaled confidence with raw circuit probabilities.

Paired percentile bootstrap intervals for accuracy gains on the original 400 are 43.25 to 55.25 percentage points for AG News and 10.50 to 19.00 for Banking77 (10,000 row resamples, NumPy seed 411). They exclude training variation and use previously examined data. Banking77 still has 29,232 logical CX gates per decision. No physical hardware run or quantum advantage is claimed.
