# QCeNN-32 5.1 · Query-dual history · qcenn32-v5.1

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Query history directly and normalize the signal before measurement. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can query history directly and normalize the signal before measurement under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.0](../../../docs/models/qcenn32/qcenn32-v5.0.md). Related successors — [qcenn32-v5.2](../../../docs/models/qcenn32/qcenn32-v5.2.md).

## 5. Mathematical Foundations

$$
\widehat d=\Vert a\Vert \Vert b\Vert (2\hat p-1)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V51.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v51.py](../../../src/qcenn_qml/qcenn32_v51.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V51.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V51.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.1
qcenn verify --model qcenn32-v5.1 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.1`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v51.py` |

Use the [Original protocol](../../../docs/QCENN32_V51.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-104](../../results/ledger.md#exp-104) | qcenn32-v52-allheads | injected_sampled_coordinates 6144, top1_agreement 1, relative_logit_rmse 0.016516 | archived-checksummed | SIMULATION_PASS |
| [exp-105](../../results/ledger.md#exp-105) | qcenn32-v52-context32 | injected_sampled_coordinates 4096, top1_agreement 1, relative_logit_rmse 0.033947 | archived-checksummed | SIMULATION_PASS |
| [exp-106](../../results/ledger.md#exp-106) | qcenn32-v52-context8 | injected_sampled_coordinates 1024, top1_agreement 1, relative_logit_rmse 0.023948 | archived-checksummed | SIMULATION_PASS |
| [exp-107](../../results/ledger.md#exp-107) | qcenn32-v52-snapshot-lowshots | injected_sampled_coordinates 384, top1_agreement 1, relative_logit_rmse 0.015462 | archived-checksummed | SIMULATION_PASS |
| [exp-108](../../results/ledger.md#exp-108) | qcenn32-v52-snapshot-measured | injected_sampled_coordinates 384, top1_agreement 1, relative_logit_rmse 0.012938 | archived-checksummed | SIMULATION_PASS |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Rescaling can magnify shot error.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v51.py](../../../tests/test_qcenn32_v51.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V51.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
