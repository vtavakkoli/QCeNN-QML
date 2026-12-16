# Eight-qubit AG News and Banking77 experiments

This report documents the measured eight-qubit run on LRZ CPU simulation. The seven-qubit implementation and its reported results are retained separately in [TEXT.md](TEXT.md).

## Architecture and width

| Setting | Seven-qubit baseline | Eight-qubit experiment |
|---|---:|---:|
| State dimension | 128 | 256 |
| Input feature dimensions | 127 | 255 |
| AG News encoder | TF-IDF + unsupervised SVD | TF-IDF + unsupervised SVD |
| Banking77 encoder | signed hashing | signed hashing |
| Decision transformation | fixed Householder circuit | fixed Householder circuit |

AG News uses 255 unsupervised SVD components instead of 127. Banking77 retains the compact signed-hashing representation and expands it to 255 coordinates. The ridge fit and Householder construction are dimension-generic. There is no learned classical prediction head.

This is a system-level comparison, not a qubit-only causal ablation: both circuit width and classical feature dimension increase. A follow-up control should zero-pad the original 127 features into a 256-amplitude state. That would separate the effect of added feature information from the effect of the wider decision circuit.

## Measured results

The eight-qubit runner retains the seed-411 training shuffle, 400-example calibration split, original sampled test indices, seed-921 additional sample, 4,096 shots per decision and class decoder. The original and fresh samples are non-overlapping. The same test examples are used by the seven- and eight-qubit protocols.

| Benchmark | 7q original | 8q original | Difference | 7q fresh | 8q fresh | Difference |
|---|---:|---:|---:|---:|---:|---:|
| AG News | 82.25% (329/400) | 82.25% (329/400) | 0.00 pp | 85.75% (343/400) | 84.25% (337/400) | −1.50 pp |
| Banking77 | 62.75% (251/400) | 69.25% (277/400) | **+6.50 pp** | 64.25% (257/400) | 70.25% (281/400) | **+6.00 pp** |

| Benchmark | 8q ideal remaining accuracy | Remaining examples | 8q ideal full-test accuracy |
|---|---:|---:|---:|
| AG News | 86.5972% | 7,200 | 86.4605% |
| Banking77 | 70.9701% | 2,680 | 70.8117% |

The ideal figures are computed from the model's full probability distributions. They are not finite-shot accuracy scores. The measured 400-example scores include shot sampling.

Across the two 400-example samples, AG News is 83.25% at 8q versus 84.00% at 7q. Banking77 is 69.75% at 8q versus 63.50% at 7q. These aggregates are descriptive; paired statistical tests and multiple training seeds are still required before making a generalization claim.

## Calibration and circuit resources

| Benchmark / sample | Raw ECE | Temperature-scaled ECE | Temperature |
|---|---:|---:|---:|
| AG News original | 0.5437 | 0.0808 | 0.0500 |
| AG News fresh | 0.5628 | 0.0754 | 0.0500 |
| Banking77 original | 0.6431 | 0.0563 | 0.1542 |
| Banking77 fresh | 0.6529 | 0.0567 | 0.1542 |

Temperature scaling changes confidence estimates, not the predicted class. AG News reaches the lower temperature-search boundary, so its calibration deserves further investigation.

| Benchmark | Checkpoint | Classical encoder | Circuit depth | CX | RY | RZ | Measurements |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG News | 14,574 B | 129,841,284 B | 6,363 | 3,302 | 2,295 | 1,020 | 8 |
| Banking77 | 161,294 B | none (hashing) | 113,308 | 58,928 | 39,525 | 19,635 | 8 |

Gate counts and depths are logical pre-transpilation simulator-circuit metrics, not physical hardware costs. Banking77 has a substantially deeper circuit than AG News.

## Reproduction on LRZ

Use the repository's project environment and a fresh output directory:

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

If the pinned dataset files are not cached, run once on a node with network access and omit `HF_HUB_OFFLINE=1`. Retain the full output directory: checkpoints, AG News encoder, original/fresh per-example JSON records, source metadata, summaries and logs.

## Interpretation

The text encoder, feature extraction, parameter fitting, circuit construction and decoding are classical. The eight-qubit decision circuit is simulated by Qiskit Aer on classical hardware. These results do not represent physical-QPU execution, fully quantum end-to-end text classification or quantum advantage.

The Banking77 gain is promising and justifies further study. AG News does not show a corresponding sampled-accuracy gain. Next steps are a zero-padded 7q-feature/8q-circuit control, paired bootstrap and McNemar analysis on saved per-example predictions, and multiple training seeds.
