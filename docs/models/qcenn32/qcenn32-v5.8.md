# QCeNN-32 5.8 · Shot allocation · qcenn32-v5.8

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Redistribute a fixed shot budget across overlap blocks. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can redistribute a fixed shot budget across overlap blocks under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.7](../../../docs/models/qcenn32/qcenn32-v5.7.md). Related successors — [qcenn32-v5.9](../../../docs/models/qcenn32/qcenn32-v5.9.md).

## 5. Mathematical Foundations

$$
\sum_b S_b=S
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V58.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v58.py](../../../src/qcenn_qml/qcenn32_v58.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V58.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V58.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.8
qcenn verify --model qcenn32-v5.8 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.8`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v58.py` |

Use the [Original protocol](../../../docs/QCENN32_V58.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-034](../../results/ledger.md#exp-034) | A58-F-control | ΔNLL +0.00518 on 1 predictions | failed | QUALITY_FAILED |
| [exp-035](../../results/ledger.md#exp-035) | B58-norm-bound | ΔNLL -0.01800 on 1 predictions | failed | QUALITY_FAILED |
| [exp-036](../../results/ledger.md#exp-036) | C58-norm-contiguous | ΔNLL -0.00470 on 1 predictions | failed | QUALITY_FAILED |
| [exp-037](../../results/ledger.md#exp-037) | D58-norm-targets | ΔNLL -0.03210 on 1 predictions | failed | QUALITY_FAILED |
| [exp-038](../../results/ledger.md#exp-038) | E58-front-precision | ΔNLL -0.03902 on 1 predictions | failed | QUALITY_FAILED |
| [exp-039](../../results/ledger.md#exp-039) | F58-state-precision | ΔNLL +0.01308 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-040](../../results/ledger.md#exp-040) | G58-combined | ΔNLL -0.07301 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

One target may require billions of samples.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v58.py](../../../tests/test_qcenn32_v58.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V58.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
