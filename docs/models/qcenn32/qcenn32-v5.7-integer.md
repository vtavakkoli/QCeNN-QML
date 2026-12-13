# Reversible dot tile · qcenn32-v5.7-integer

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Test two-limb signed digit products on real operands. **Implemented** · Incomplete.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can test two-limb signed digit products on real operands under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v5.7](../../../docs/models/qcenn32/qcenn32-v5.7.md), [integer-mac](../../../docs/models/attention/integer-mac.md). Related successors — [qcenn32-v6.0](../../../docs/models/qcenn32/qcenn32-v6.0.md), [qcenn32-v6.0-accumulator](../../../docs/models/qcenn32/qcenn32-v6.0-accumulator.md).

## 5. Mathematical Foundations

$$
x=\sum_k d_k 2^{bk}
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V57.md).

## 6. Architecture

**Bounded arithmetic** · [qcenn32_v57_integer.py](../../../src/qcenn_qml/qcenn32_v57_integer.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Tile dependent. Execution options — Qiskit Aer / Classical numerical reference. See the [Original protocol](../../../docs/QCENN32_V57.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host orchestrates tiles, loads coefficients, rescales samples and assembles decoder tensors.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Operator diagnosis on frozen weights.

## 10. Inference and Generation

None. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Synthetic operands, WikiText-2 slices. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V57.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v5.7-integer
qcenn verify --model qcenn32-v5.7-integer --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v5.7-integer`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · language modeling · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v57.py` |

Use the [Original protocol](../../../docs/QCENN32_V57.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare identical operands against teacher and noiseless expectation. Report total shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare identical operands against teacher and noiseless expectation. Report total shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A tile omits the rest of the model.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v57.py](../../../tests/test_qcenn32_v57.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Parent Qwen weights, adapter and run configuration. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V57.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
