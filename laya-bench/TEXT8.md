# Eight-qubit AG News and Banking77 ablation

This branch adds an eight-qubit width ablation to the exploratory text runner. The existing seven-qubit implementation and its reported results are retained on `main`. No eight-qubit accuracy result is claimed until the LRZ run completes.

## What changes at eight qubits

| Setting | Seven-qubit baseline | Eight-qubit experiment |
|---|---:|---:|
| State dimension | 128 | 256 |
| Shared-reference amplitude | 1 | 1 |
| Text feature dimensions | 127 | 255 |
| AG News encoder | TF-IDF + unsupervised SVD | TF-IDF + unsupervised SVD |
| Banking77 encoder | signed hashing | signed hashing |
| Quantum decision head | fixed Householder circuit | fixed Householder circuit |

AG News uses 255 unsupervised SVD components instead of 127. Banking77 retains the compact signed hashing representation but expands it to 255 coordinates. The ridge fit and Householder construction are dimension-generic. There is still no learned classical prediction head.

This first comparison scales both circuit width and classical input dimension, so it is a system-level 7q-versus-8q test rather than a qubit-only causal ablation. If the eight-qubit result improves, the next control should embed the original 127 features into a 256-amplitude state with the remaining coordinates zero-padded. That would help separate the effect of added feature information from the effect of the wider decision circuit.

The runner takes its width from `LAYA_QUBITS`. `bench.py` defaults to seven for compatibility, but now preserves an explicit environment setting. Checkpoints and encoder files record their width, and the runner rejects a width mismatch.

## Matched comparison

The seven-qubit reference results from [TEXT.md](TEXT.md) are:

| Benchmark | Seven-qubit original 400 | Seven-qubit additional 400 |
|---|---:|---:|
| AG News | 82.25% | 85.75% |
| Banking77 | 62.75% | 64.25% |

The eight-qubit runner retains the same seed-411 training shuffle, 400-example calibration split, original sampled test indices, seed-921 additional sample, 4,096 shots per decision, and class decoder. This makes the width comparison paired on the same examples. Compare both the original and additional 400-case results; do not select whichever sample looks better.

Eight qubits may improve accuracy if the extra feature coordinates capture useful class information. It may also leave accuracy unchanged or reduce it through higher variance or overfitting. The circuit cost increases materially: the logical CX estimate is 3,302 per AG News decision and 58,928 per Banking77 decision, versus 1,638 and 29,232 at seven qubits. These are logical pre-transpilation counts, not hardware measurements.

## Run on LRZ

Fetch this branch in the existing checkout. For a new local branch:

```bash
git fetch origin
git switch --track -c experiment/text8 origin/experiment/text8
```

If the local branch already exists, use:

```bash
git switch experiment/text8
git pull --ff-only origin experiment/text8
```

Then run from the repository root:

```bash
.venv-qcenn/bin/python -m pip install scikit-learn==1.8.0
export HF_HUB_OFFLINE=1
export LAYA_QUBITS=8

OUT="results/text8-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

for TASK in ag bank; do
  .venv-qcenn/bin/python -u laya-bench/semantic.py "$OUT" --task "$TASK" \
    > "$OUT/$TASK.log" 2>&1 || {
      tail -n 100 "$OUT/$TASK.log"
      exit 1
    }
done

cat "$OUT"/*-summary.json
```

If the pinned dataset files are not already cached, run once on a node with network access and omit `HF_HUB_OFFLINE=1`. Keep the complete output directory, including both sampled JSON files, the model and encoder NPZ files, logs, and summaries. Confirm both task logs finish without errors.

## Interpretation limits

This is a classical TF-IDF/SVD or signed-hash encoder feeding a simulated seven- or eight-qubit decision circuit. The fit, validation selection, and feature extraction are classical; Aer performs the sampled circuit evaluation on CPU. The width ablation tests whether the larger decision-state representation helps these two tasks. It does not by itself establish quantum advantage or hardware performance.
