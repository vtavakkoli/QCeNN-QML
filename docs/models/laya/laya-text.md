# AG News and Banking77 classifiers · laya-text

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Compare two feature widths for topic and banking intent classification. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can compare two feature widths for topic and banking intent classification under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — none recorded.

## 5. Mathematical Foundations

$$
\hat y=\arg\max_y n_y
$$

Read this relation within the scope of the [Original protocol](../../../laya-bench/TEXT8.md).

## 6. Architecture

**Shared reference amplitude and fixed Householder readout** · [semantic.py](../../../laya-bench/semantic.py), [bench.py](../../../laya-bench/bench.py), [predict_text.py](../../../qcenn_laya_hf_update/predict_text.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 7, 8. Execution options — Exact simulation and terminal CPU Aer sampling. See the [Original protocol](../../../laya-bench/TEXT8.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

AG News uses unsupervised TF-IDF/SVD. Banking77 uses signed hashing. Both include classical preparation and decoding.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Fit task-specific directions on the training split. Select on validation and sample 4,096 shots per input.

## 10. Inference and Generation

Fixed English labels. Encoding — TF-IDF/SVD or signed hashing.

## 11. Dataset and Experimental Configuration

AG News, Banking77. Use the split and selection policy in the [Original protocol](../../../laya-bench/TEXT8.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model laya-text
qcenn evaluate --model laya-text --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `laya-text`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

sampled accuracy · calibration · gate counts.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_release.py -k text` |
| train | `python laya-bench/semantic.py` |
| evaluate | `python laya-bench/semantic.py --evaluate-only` |

Use the [Original protocol](../../../laya-bench/TEXT8.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-222](../../results/ledger.md#exp-222) | AG News 7q, original panel, 4,096 shots per input | 82.25% (329/400) | archived-checksummed | Exploratory |
| [exp-223](../../results/ledger.md#exp-223) | AG News 7q, fresh panel, 4,096 shots per input | 85.75% (343/400) | archived-checksummed | Exploratory |
| [exp-224](../../results/ledger.md#exp-224) | AG News 8q, original panel, 4,096 shots per input | 82.25% (329/400) | historical | Exploratory |
| [exp-225](../../results/ledger.md#exp-225) | AG News 8q, fresh panel, 4,096 shots per input | 84.25% (337/400) | historical | Exploratory |
| [exp-226](../../results/ledger.md#exp-226) | Banking77 7q, original panel, 4,096 shots per input | 62.75% (251/400) | archived-checksummed | Exploratory |
| [exp-227](../../results/ledger.md#exp-227) | Banking77 7q, fresh panel, 4,096 shots per input | 64.25% (257/400) | archived-checksummed | Exploratory |
| [exp-228](../../results/ledger.md#exp-228) | Banking77 8q, original panel, 4,096 shots per input | 69.25% (277/400) | historical | Exploratory |
| [exp-229](../../results/ledger.md#exp-229) | Banking77 8q, fresh panel, 4,096 shots per input | 70.25% (281/400) | historical | Exploratory |

## 17. Classical Baseline Comparison

Control for feature dimension and encoder choice before attributing changes to qubits. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Control for feature dimension and encoder choice before attributing changes to qubits. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Width and feature dimension change together. The original test panel informed development.

## 21. Reproducibility

Regression coverage — [test_laya_release.py](../../../tests/test_laya_release.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Per-task NPZ with separate encoder for SVD. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../laya-bench/TEXT8.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
