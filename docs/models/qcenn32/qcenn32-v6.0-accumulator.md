# Direct integer accumulation · qcenn32-v6.0-accumulator

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Accumulate signed terms before measurement. **Implemented** · Incomplete.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can accumulate signed terms before measurement under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.7-integer](../../../docs/models/qcenn32/qcenn32-v5.7-integer.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
A_{t+1}=A_t+x_ty_t
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V60.md).

## 6. Architecture

**Reversible arithmetic** · [qcenn32_v60_integer.py](../../../src/qcenn_qml/qcenn32_v60_integer.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 32 in D60. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V60.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Digit decomposition, basis loading, scheduling and rescaling.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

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
qcenn describe --model qcenn32-v6.0-accumulator
qcenn verify --model qcenn32-v6.0-accumulator --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v6.0-accumulator`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v60.py` |

Use the [Original protocol](../../../docs/QCENN32_V60.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The 11-bit four-bit path allows at most 20 symmetric products.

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
