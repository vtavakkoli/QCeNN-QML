# Structured Laya pilot · qcenn-laya-v0.8.0

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Measure how structured features and parity affect decisions. **Implemented** · Smoke-tested.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can measure how structured features and parity affect decisions under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [laya-visibility](../../../docs/models/laya/laya-visibility.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
\hat y=\arg\max_y n_y
$$

Read this relation within the scope of the [Original protocol](../../../docs/benchmarks/laya-v0.8.md).

## 6. Architecture

**Structured input and matched nonlinear controls** · [laya_structured.py](../../../src/qcenn_qml/laya_structured.py), [laya_v080.py](../../../src/qcenn_qml/laya_v080.py), [launch_laya_v080.py](../../../experiments/launch_laya_v080.py), [pilot_laya_v080.py](../../../experiments/pilot_laya_v080.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 8–32. Execution options — Exact simulation and terminal CPU Aer sampling. See the [Original protocol](../../../docs/benchmarks/laya-v0.8.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Structured features, fitted angle map and classical controls.

Runtime — No pretrained runtime backbone specified. Teacher — Optional Laya targets in the full study only.

## 9. Training Methodology

The development pilot fits benchmark targets on the training split. The full study separately supports teacher distillation.

## 10. Inference and Generation

Fixed-schema predictions. Encoding — Workflow features.

## 11. Dataset and Experimental Configuration

Typed Decisions. Use the split and selection policy in the [Original protocol](../../../docs/benchmarks/laya-v0.8.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-laya-v0.8.0
qcenn verify --model qcenn-laya-v0.8.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-laya-v0.8.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

accuracy · teacher agreement.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_v080.py` |

Use the [Original protocol](../../../docs/benchmarks/laya-v0.8.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-218](../../results/ledger.md#exp-218) | Training split, 60 held-out cases per workflow | Lexical ridge 819/1,200 · structured linear 907/1,200 · parity 899/1,200 · without parity 902/1,200 | diagnostic | Development pilot |

## 17. Classical Baseline Comparison

Compare matched classical controls on identical cases. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare matched classical controls on identical cases. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The pilot evaluated exact predictions on training-split holdouts. It cannot establish official test quality or teacher fidelity.

## 21. Reproducibility

Regression coverage — [test_laya_v080.py](../../../tests/test_laya_v080.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Frozen study directory. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/benchmarks/laya-v0.8.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
