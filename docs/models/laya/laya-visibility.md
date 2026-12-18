# Laya readout visibility · laya-visibility

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Measure the gap between the attainable KL floor and the fitted student. **Implemented** · Smoke-tested.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can measure the gap between the attainable KL floor and the fitted student under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-laya-v0.6.0](../../../docs/models/laya/qcenn-laya-v0.6.0.md). Related successors — [qcenn-laya-v0.8.0](../../../docs/models/laya/qcenn-laya-v0.8.0.md).

## 5. Mathematical Foundations

$$
\hat y=\arg\max_y n_y
$$

Read this relation within the scope of the [Original protocol](../../../docs/benchmarks/laya-visibility.md).

## 6. Architecture

**Visibility and parity ablations** · [laya_visibility.py](../../../src/qcenn_qml/laya_visibility.py), [laya_readout.py](../../../src/qcenn_qml/laya_readout.py), [launch_laya_visibility.py](../../../experiments/launch_laya_visibility.py), [audit_laya_fast50.py](../../../experiments/audit_laya_fast50.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 8–32. Execution options — Exact simulation and terminal CPU Aer sampling. See the [Original protocol](../../../docs/benchmarks/laya-visibility.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Lexical features, fitted angle map, orchestration and count pooling.

Runtime — No pretrained runtime backbone specified. Teacher — Laya probabilities for distillation.

## 9. Training Methodology

Fit input-dependent angles with classical optimization and exact simulation. Freeze before testing.

## 10. Inference and Generation

Fixed-schema predictions. Encoding — Workflow features.

## 11. Dataset and Experimental Configuration

Typed Decisions. Use the split and selection policy in the [Original protocol](../../../docs/benchmarks/laya-visibility.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model laya-visibility
qcenn verify --model laya-visibility --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `laya-visibility`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

accuracy · teacher agreement.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_visibility.py` |

Use the [Original protocol](../../../docs/benchmarks/laya-visibility.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare matched classical controls on identical cases. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare matched classical controls on identical cases. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Synthetic fixtures test wiring only. Full-scale teacher fidelity is unverified.

## 21. Reproducibility

Regression coverage — [test_laya_visibility.py](../../../tests/test_laya_visibility.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Frozen study directory. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/benchmarks/laya-visibility.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
