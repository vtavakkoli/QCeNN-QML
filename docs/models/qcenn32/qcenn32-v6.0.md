# QCeNN-32 6.0 · Integer hybrid · qcenn32-v6.0

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Trade shot variance for fixed-point quantization error. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can trade shot variance for fixed-point quantization error under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.7-integer](../../../docs/models/qcenn32/qcenn32-v5.7-integer.md). Related successors — [qcenn32-v6.1](../../../docs/models/qcenn32/qcenn32-v6.1.md), [qcenn32-v6.0-release](../../../docs/models/qcenn32/qcenn32-v6.0-release.md).

## 5. Mathematical Foundations

$$
\hat d=s_xs_y\sum_i q(x_i)q(y_i)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V60.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v60.py](../../../src/qcenn_qml/qcenn32_v60.py), [qcenn32_v60_integer.py](../../../src/qcenn_qml/qcenn32_v60_integer.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V60.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V60.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v6.0
qcenn verify --model qcenn32-v6.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v6.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v60.py` |

Use the [Original protocol](../../../docs/QCENN32_V60.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-041](../../results/ledger.md#exp-041) | B8-State-windows/H60-full-layer | ΔNLL -0.01941 on 12 predictions | failed | QUALITY_FAILED |
| [exp-042](../../results/ledger.md#exp-042) | H60-B8/H60-full-layer | ΔNLL -0.01774 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-043](../../results/ledger.md#exp-043) | H60-Replica/H60-full-layer | ΔNLL -0.00513 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-044](../../results/ledger.md#exp-044) | H60-State/H60-full-layer | ΔNLL -0.02564 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-045](../../results/ledger.md#exp-045) | efficient-final/prefix2/H60-full-layer | ΔNLL +0.03379 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-046](../../results/ledger.md#exp-046) | efficient-final/prefix4/H60-full-layer | ΔNLL +0.14645 on 1 predictions | failed | QUALITY_FAILED |
| [exp-047](../../results/ledger.md#exp-047) | efficient-final/replica/H60-full-layer | ΔNLL -0.00744 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-048](../../results/ledger.md#exp-048) | efficient-windows/H60-full-layer | ΔNLL +0.00628 on 12 predictions | failed | QUALITY_FAILED |
| [exp-049](../../results/ledger.md#exp-049) | model32/E60-projection | ΔNLL +0.10350 on 1 predictions | diagnostic | ISOLATION_COMPLETE |
| [exp-050](../../results/ledger.md#exp-050) | model32/F60-mlp | ΔNLL -0.02981 on 1 predictions | diagnostic | ISOLATION_COMPLETE |
| [exp-051](../../results/ledger.md#exp-051) | model32/G60-recurrence | ΔNLL +0.03934 on 1 predictions | diagnostic | ISOLATION_COMPLETE |
| [exp-052](../../results/ledger.md#exp-052) | model32/H60-full-layer | ΔNLL +0.07642 on 1 predictions | failed | QUALITY_FAILED |
| [exp-053](../../results/ledger.md#exp-053) | projection-b16/E60-projection | ΔNLL +0.00298 on 1 predictions | diagnostic | ISOLATION_COMPLETE |
| [exp-054](../../results/ledger.md#exp-054) | projection-b8/E60-projection | ΔNLL +0.00279 on 1 predictions | diagnostic | ISOLATION_COMPLETE |
| [exp-055](../../results/ledger.md#exp-055) | quality-final/replica/H60-full-layer | ΔNLL +0.06750 on 1 predictions | failed | QUALITY_FAILED |
| [exp-056](../../results/ledger.md#exp-056) | quality-windows/H60-full-layer | ΔNLL -0.00188 on 12 predictions | failed | QUALITY_FAILED |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A measured product table followed by host accumulation differs from direct quantum addition.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v60.py](../../../tests/test_qcenn32_v60.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V60.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
