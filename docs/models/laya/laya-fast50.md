# Laya FastEval · laya-fast50

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Bind decision rotations to multiple-choice features. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can bind decision rotations to multiple-choice features under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-laya-v0.6.0](../../../docs/models/laya/qcenn-laya-v0.6.0.md). Related successors — [qcenn-laya-v1.0.0](../../../docs/models/laya/qcenn-laya-v1.0.0.md).

## 5. Mathematical Foundations

$$
\theta=W\phi(x)
$$

Read this relation within the scope of the [Original protocol](../../../docs/LAYA_FAST50_LRZ.md).

## 6. Architecture

**Typed decisions** · [laya_fast50.py](../../../src/qcenn_qml/laya_fast50.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24 selected. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/LAYA_FAST50_LRZ.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

A learned angle map consumes lexical features at inference. Host counts decide labels.

Runtime — No pretrained runtime backbone specified. Teacher — Laya teacher where supplied.

## 9. Training Methodology

Fit exact Born probabilities to typed labels and teacher targets.

## 10. Inference and Generation

None. Encoding — Task-local labels.

## 11. Dataset and Experimental Configuration

ARC training, Six FastEval tasks. Use the split and selection policy in the [Original protocol](../../../docs/LAYA_FAST50_LRZ.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model laya-fast50
qcenn verify --model laya-fast50 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `laya-fast50`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

fast50 · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_fast50.py` |

Use the [Original protocol](../../../docs/LAYA_FAST50_LRZ.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-015](../../results/ledger.md#exp-015) | FastEval · per-task decisions | mmlu-pro 6/50 · piqa 27/50 · mmmlu-de 18/50 · mmlu-redux-ok 7/50 · ceval 8/50 · supergpqa 4/50 | archived-checksummed | COMPLETE_DIAGNOSTIC |

## 17. Classical Baseline Comparison

Compare with the task prior, matched classical model and teacher. Bootstrap by case. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare with the task prior, matched classical model and teacher. Bootstrap by case. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

ARC training and six evaluation tasks differ from the seven-task V8 protocol.

## 21. Reproducibility

Regression coverage — [test_laya_fast50.py](../../../tests/test_laya_fast50.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Decision angles plus schema. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/LAYA_FAST50_LRZ.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
