# Laya source distribution · qcenn-laya-v1.0.0

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Replay frozen decision bundles through the packaged CLI. **Archived** · Smoke-tested.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can replay frozen decision bundles through the packaged CLI under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [laya-quantum-core](../../../docs/models/laya/laya-quantum-core.md), [laya-fast50](../../../docs/models/laya/laya-fast50.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
\hat y=\arg\max_y n_y
$$

Read this relation within the scope of the [Original protocol](../../../packages/qcenn-laya/README.md).

## 6. Architecture

**Software release** · [cli.py](../../../packages/qcenn-laya/src/qcenn_laya/cli.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24–32. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../packages/qcenn-laya/README.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Fixed lexical encoding, simulator control and majority decoding.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Load verified frozen exports.

## 10. Inference and Generation

None. Encoding — Task-local labels.

## 11. Dataset and Experimental Configuration

Typed decisions, AG News, Emotion, Banking77. Use the split and selection policy in the [Original protocol](../../../packages/qcenn-laya/README.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-laya-v1.0.0
qcenn verify --model qcenn-laya-v1.0.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-laya-v1.0.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

classification · teacher agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_quantum_core.py` |

Use the [Original protocol](../../../packages/qcenn-laya/README.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare with the task prior, matched classical model and teacher. Bootstrap by case. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare with the task prior, matched classical model and teacher. Bootstrap by case. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Ties abstain. Installing the wheel supplies no model weights.

## 21. Reproducibility

Regression coverage — [test_laya_quantum_core.py](../../../tests/test_laya_quantum_core.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

model.pt and per-task report.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[Archived release](https://doi.org/10.5281/zenodo.25073044)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../packages/qcenn-laya/README.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
