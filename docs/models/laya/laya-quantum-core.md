# Fixed-gate quantum decision core · laya-quantum-core

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Fit gate offsets while holding the input map fixed. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can fit gate offsets while holding the input map fixed under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-laya-v0.6.0](../../../docs/models/laya/qcenn-laya-v0.6.0.md). Related successors — [qcenn-laya-v1.0.0](../../../docs/models/laya/qcenn-laya-v1.0.0.md).

## 5. Mathematical Foundations

$$
p_R=(1-v\cos\theta)/2
$$

Read this relation within the scope of the [Original protocol](../../../docs/LAYA_QUANTUM_CORE.md).

## 6. Architecture

**Typed decisions** · [laya_quantum_core.py](../../../src/qcenn_qml/laya_quantum_core.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24, 28 or 32. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/LAYA_QUANTUM_CORE.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Fixed lexical encoding, simulator control and majority decoding.

Runtime — No pretrained runtime backbone specified. Teacher — Laya teacher where supplied.

## 9. Training Methodology

Fit exact Born probabilities to typed labels and teacher targets.

## 10. Inference and Generation

None. Encoding — Task-local labels.

## 11. Dataset and Experimental Configuration

Typed decisions, AG News, Emotion, Banking77. Use the split and selection policy in the [Original protocol](../../../docs/LAYA_QUANTUM_CORE.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model laya-quantum-core
qcenn verify --model laya-quantum-core --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `laya-quantum-core`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

classification · teacher agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_quantum_core.py` |
| export | `python scripts/export_laya_quantum_core.py` |

Use the [Original protocol](../../../docs/LAYA_QUANTUM_CORE.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-009](../../results/ledger.md#exp-009) | typed-decisions | 40.4% on 250 decisions | archived-checksummed | COMPLETE_DIAGNOSTIC |
| [exp-010](../../results/ledger.md#exp-010) | ag-news | 38.0% on 50 decisions | archived-checksummed | COMPLETE_DIAGNOSTIC |
| [exp-011](../../results/ledger.md#exp-011) | emotion | 14.0% on 50 decisions | archived-checksummed | COMPLETE_DIAGNOSTIC |
| [exp-012](../../results/ledger.md#exp-012) | banking77 | 4.0% on 50 decisions | archived-checksummed | COMPLETE_DIAGNOSTIC |

## 17. Classical Baseline Comparison

Compare with the task prior, matched classical model and teacher. Bootstrap by case. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare with the task prior, matched classical model and teacher. Bootstrap by case. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Only admissible branches use this law. Classical evaluation remains tractable.

## 21. Reproducibility

Regression coverage — [test_laya_quantum_core.py](../../../tests/test_laya_quantum_core.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

model.pt and per-task report.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-Laya-Quantum-Core-50](https://huggingface.co/vtava/QCeNN-Laya-Quantum-Core-50/tree/6a005c8a2bd29be225f1a466b0c74d671d15877f)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/LAYA_QUANTUM_CORE.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
