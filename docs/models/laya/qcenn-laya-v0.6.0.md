# Laya specialist · qcenn-laya-v0.6.0

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Estimate teacher agreement under small-register specialization. **Implemented** · Quality gate failed.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can estimate teacher agreement under small-register specialization under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-laya-v0.5.0](../../../docs/models/laya/qcenn-laya-v0.5.0.md). Related successors — [laya-fast50](../../../docs/models/laya/laya-fast50.md), [laya-quantum-core](../../../docs/models/laya/laya-quantum-core.md), [laya-visibility](../../../docs/models/laya/laya-visibility.md).

## 5. Mathematical Foundations

$$
TV=\frac12\sum_y\lvert p_y-t_y\rvert
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_LAYA_V060.md).

## 6. Architecture

**Typed decisions** · [laya_v060.py](../../../src/qcenn_qml/laya_v060.py), [laya_encoding.py](../../../src/qcenn_qml/laya_encoding.py), [laya_pilot_data.py](../../../src/qcenn_qml/laya_pilot_data.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24 in pilots. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_LAYA_V060.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Feature hashing, legal-label compilation, classical fitting and decoding of terminal counts.

Runtime — No pretrained runtime backbone specified. Teacher — Laya teacher where supplied.

## 9. Training Methodology

Fit exact Born probabilities to typed labels and teacher targets.

## 10. Inference and Generation

None. Encoding — Task-local labels.

## 11. Dataset and Experimental Configuration

Laya typed decisions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_LAYA_V060.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-laya-v0.6.0
qcenn verify --model qcenn-laya-v0.6.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-laya-v0.6.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

classification · teacher agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_v060.py` |

Use the [Original protocol](../../../docs/QCeNN_LAYA_V060.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-016](../../results/ledger.md#exp-016) | Pilot 16410877062 | decisions 160, cases 32, gold_accuracy 0.58125 | failed | PILOT_QUALITY_FAILED |
| [exp-017](../../results/ledger.md#exp-017) | Pilot 16408861946 | decisions 160, cases 32, gold_accuracy 0.63125 | failed | PILOT_QUALITY_FAILED |

## 17. Classical Baseline Comparison

Compare with the task prior, matched classical model and teacher. Bootstrap by case. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare with the task prior, matched classical model and teacher. Bootstrap by case. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Agreement alone cannot establish task correctness.

## 21. Reproducibility

Regression coverage — [test_laya_v060.py](../../../tests/test_laya_v060.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Decision angles plus schema. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_LAYA_V060.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
