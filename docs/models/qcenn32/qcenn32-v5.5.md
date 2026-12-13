# QCeNN-32 5.5 · Precision isolation · qcenn32-v5.5

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Separate scaling, block and nonlinear errors. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can separate scaling, block and nonlinear errors under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.4](../../../docs/models/qcenn32/qcenn32-v5.4.md). Related successors — [qcenn32-v5.6](../../../docs/models/qcenn32/qcenn32-v5.6.md).

## 5. Mathematical Foundations

$$
e=\Vert \hat h-h\Vert _2/\Vert h\Vert _2
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V55.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v55.py](../../../src/qcenn_qml/qcenn32_v55.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V55.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V55.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.5
qcenn verify --model qcenn32-v5.5 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.5`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v55.py` |

Use the [Original protocol](../../../docs/QCENN32_V55.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-110](../../results/ledger.md#exp-110) | D-layer0-dyadic | ΔNLL +0.52076 on 1 predictions | failed | QUALITY_FAILED |
| [exp-111](../../results/ledger.md#exp-111) | D-layer0-local-only | ΔNLL +1.15201 on 1 predictions | failed | QUALITY_FAILED |
| [exp-112](../../results/ledger.md#exp-112) | E-prefix4-dyadic | ΔNLL +1.98154 on 1 predictions | failed | QUALITY_FAILED |
| [exp-113](../../results/ledger.md#exp-113) | H-joint | ΔNLL +0.00233 on 112 predictions | failed | QUALITY_FAILED |
| [exp-114](../../results/ledger.md#exp-114) | J-uniform16k | ΔNLL +0.34531 on 1 predictions | failed | QUALITY_FAILED |
| [exp-115](../../results/ledger.md#exp-115) | K-dense64k | ΔNLL +0.10744 on 1 predictions | failed | QUALITY_FAILED |
| [exp-116](../../results/ledger.md#exp-116) | L-block256 | ΔNLL +0.16610 on 1 predictions | failed | QUALITY_FAILED |
| [exp-117](../../results/ledger.md#exp-117) | M-block256-uniform16k | ΔNLL -0.00082 on 1 predictions | diagnostic | DIAGNOSTIC_PASS |
| [exp-118](../../results/ledger.md#exp-118) | N-uniform64k | ΔNLL -0.01930 on 1 predictions | failed | QUALITY_FAILED |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Matching one teacher token can hide failed hidden-state fidelity.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v55.py](../../../tests/test_qcenn32_v55.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V55.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
