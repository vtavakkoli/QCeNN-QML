# Pebbled reversible compilation · qcenn32-v6.3.1

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Reduce peak live workspace by recomputing dependencies. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can reduce peak live workspace by recomputing dependencies under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v6.3-coherent](../../../docs/models/qcenn32/qcenn32-v6.3-coherent.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
W=\max_t W_{\rm live}(t)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V631.md).

## 6. Architecture

**Basis compiler** · [qcoherent_pebble.py](../../../src/qcenn_qml/qcoherent_pebble.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Graph dependent. Execution options — Reversible basis simulation / Qiskit Aer. See the [Original protocol](../../../docs/QCENN32_V631.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host synthesizes the integer graph, allocates reversible work registers and verifies outputs.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Freeze source parameters and scales.

## 10. Inference and Generation

Bounded compiler fixture. Encoding — Restricted basis words.

## 11. Dataset and Experimental Configuration

Frozen small graphs. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V631.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v6.3.1
qcenn verify --model qcenn32-v6.3.1 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v6.3.1`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

operator parity · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v631.py` |

Use the [Original protocol](../../../docs/QCENN32_V631.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-059](../../results/ledger.md#exp-059) | qcenn32-v631-basis50 | logical_qubits 50, input_qubits 12, output_qubits 6 | archived-checksummed | SLICE_BASIS_PASS |
| [exp-060](../../results/ledger.md#exp-060) | qcenn32-v631-aer50 | logical_qubits 50, input_qubits 12, output_qubits 6 | archived-checksummed | SLICE_AER_PASS |
| [exp-061](../../results/ledger.md#exp-061) | qcenn32-v631-aggressive | logical_qubits 50, input_qubits 12, output_qubits 6 | failed | BLOCKED_RESOURCE_BUDGET |

## 17. Classical Baseline Comparison

Compare the same trace with an independent classical interpreter. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Compare the same trace with an independent classical interpreter. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Recomputation adds gates and can exhaust the gate budget.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v631.py](../../../tests/test_qcenn32_v631.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Graph, specification and scales. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V631.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
