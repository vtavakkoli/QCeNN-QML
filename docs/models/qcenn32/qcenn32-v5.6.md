# QCeNN-32 5.6 · Targeted precision · qcenn32-v5.6

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Require simultaneous hidden and logit fidelity. **Implemented** · Quality gate failed.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can require simultaneous hidden and logit fidelity under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.5](../../../docs/models/qcenn32/qcenn32-v5.5.md). Related successors — [qcenn32-v5.7](../../../docs/models/qcenn32/qcenn32-v5.7.md).

## 5. Mathematical Foundations

$$
G=G_h\land G_z
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V56.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v56.py](../../../src/qcenn_qml/qcenn32_v56.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V56.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V56.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.6
qcenn verify --model qcenn32-v5.6 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.6`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v56.py` |

Use the [Original protocol](../../../docs/QCENN32_V56.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-018](../../results/ledger.md#exp-018) | O-block128 | ΔNLL +0.10317 on 1 predictions | failed | QUALITY_FAILED |
| [exp-019](../../results/ledger.md#exp-019) | P-block64 | ΔNLL -0.00390 on 1 predictions | failed | QUALITY_FAILED |
| [exp-020](../../results/ledger.md#exp-020) | Q-block256-64k | ΔNLL +0.03439 on 1 predictions | failed | QUALITY_FAILED |
| [exp-021](../../results/ledger.md#exp-021) | R-rms-stratified | ΔNLL +0.01325 on 1 predictions | failed | QUALITY_FAILED |
| [exp-022](../../results/ledger.md#exp-022) | S-targeted | ΔNLL +0.08113 on 1 predictions | failed | QUALITY_FAILED |
| [exp-023](../../results/ledger.md#exp-023) | T-targeted-small | ΔNLL +0.00353 on 1 predictions | failed | QUALITY_FAILED |
| [exp-024](../../results/ledger.md#exp-024) | U-targeted-high | ΔNLL +0.04145 on 1 predictions | failed | QUALITY_FAILED |
| [exp-119](../../results/ledger.md#exp-119) | O-block128 | ΔNLL +0.10317 on 1 predictions | failed | QUALITY_FAILED |
| [exp-120](../../results/ledger.md#exp-120) | P-block64 | ΔNLL -0.00390 on 1 predictions | failed | QUALITY_FAILED |
| [exp-121](../../results/ledger.md#exp-121) | Q-block256-64k | ΔNLL +0.03439 on 1 predictions | failed | QUALITY_FAILED |
| [exp-122](../../results/ledger.md#exp-122) | R-rms-stratified | ΔNLL +0.01325 on 1 predictions | failed | QUALITY_FAILED |
| [exp-123](../../results/ledger.md#exp-123) | S-targeted | ΔNLL +0.08113 on 1 predictions | failed | QUALITY_FAILED |
| [exp-124](../../results/ledger.md#exp-124) | T-targeted-small | RUNNING | pending | RUNNING |
| [exp-125](../../results/ledger.md#exp-125) | U-targeted-high | RUNNING | pending | RUNNING |
| [exp-126](../../results/ledger.md#exp-126) | O-block128 | PLANNED | pending | PLANNED |
| [exp-127](../../results/ledger.md#exp-127) | P-block64 | PLANNED | pending | PLANNED |
| [exp-128](../../results/ledger.md#exp-128) | Q-block256-64k | PLANNED | pending | PLANNED |
| [exp-129](../../results/ledger.md#exp-129) | R-rms-stratified | PLANNED | pending | PLANNED |
| [exp-130](../../results/ledger.md#exp-130) | S-targeted | PLANNED | pending | PLANNED |
| [exp-131](../../results/ledger.md#exp-131) | T-targeted-small | PLANNED | pending | PLANNED |
| [exp-132](../../results/ledger.md#exp-132) | U-targeted-high | PLANNED | pending | PLANNED |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Single-prefix results cannot establish transfer.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v56.py](../../../tests/test_qcenn32_v56.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V56.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
