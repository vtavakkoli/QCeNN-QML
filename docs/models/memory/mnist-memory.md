# Resident index image memory · mnist-memory

[Model index](../../README.md) / Memory and classification · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Suppress weak matches by retaining the address through successive overlap tests. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Does the encoding preserve useful information after conditioning on accepted outcomes?

## 3. Research Hypothesis

Test whether this design can suppress weak matches by retaining the address through successive overlap tests under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [mnist-exemplar](../../../docs/models/memory/mnist-exemplar.md). Related successors — [mnist-banks](../../../docs/models/memory/mnist-banks.md).

## 5. Mathematical Foundations

$$
w_i\propto p_i^r
$$

Read this relation within the scope of the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 6. Architecture

**Measured memory** · [quantum_mnist.py](../../../src/qcenn_qml/quantum_mnist.py), [quantum_memory.py](../../../src/qcenn_qml/quantum_memory.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Index plus query and work registers. Execution options — Qiskit Aer. See the [Original protocol](../../../docs/QUANTUM_CORE.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Normalize images, prepare states and aggregate measured counts.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Store disjoint reference examples. Choose settings on validation only.

## 10. Inference and Generation

None. Encoding — No text tokenizer required.

## 11. Dataset and Experimental Configuration

MNIST, digits-proxy (smoke only). Use the split and selection policy in the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model mnist-memory
qcenn verify --model mnist-memory --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `mnist-memory`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

classification · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_quantum_core.py` |

Use the [Original protocol](../../../docs/QUANTUM_CORE.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-001](../../results/ledger.md#exp-001) | Tiny retrieval, validation and test · ten examples each | Test accuracy 20.0% | verified-raw | — |

## 17. Classical Baseline Comparison

Compare with exact exemplar overlap, the centroid and equal-shot k=0 retrieval. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.

## 19. Ablation Studies

Control design — Compare with exact exemplar overlap, the centroid and equal-shot k=0 retrieval. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Increasing rounds can reduce accepted shots.

## 21. Reproducibility

Regression coverage — [test_quantum_core.py](../../../tests/test_quantum_core.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Reference records, split IDs and measured counts. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QUANTUM_CORE.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
