# QCeNN-32 5.2 · Shot-aware fitting · qcenn32-v5.2

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Fit around query-dual finite-shot perturbations. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can fit around query-dual finite-shot perturbations under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.1](../../../docs/models/qcenn32/qcenn32-v5.1.md). Related successors — [qcenn32-v5.3](../../../docs/models/qcenn32/qcenn32-v5.3.md).

## 5. Mathematical Foundations

$$
\mathrm{Var}(2\hat p-1)=4p(1-p)/S
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V52.md).

## 6. Architecture

**Differentiable conversion** · [qcenn32_v52.py](../../../src/qcenn_qml/qcenn32_v52.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent, ≤32 target. Execution options — Classical emulation / Qiskit Aer. See the [Original protocol](../../../docs/QCENN32_V52.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Classical gradient optimization on emulated outputs with validation selection.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V52.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.2
qcenn verify --model qcenn32-v5.2 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.2`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v52.py` |

Use the [Original protocol](../../../docs/QCENN32_V52.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-133](../../results/ledger.md#exp-133) | qcenn32-v52-train | COMPLETE | archived-checksummed | COMPLETE |
| [exp-134](../../results/ledger.md#exp-134) | qcenn32-v52-train-long | COMPLETE | archived-checksummed | COMPLETE |

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Surrogate training does not measure a decoder.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v52.py](../../../tests/test_qcenn32_v52.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V52.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
