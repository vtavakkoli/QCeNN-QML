# Local collision classifier · mnist-recurrent

[Model index](../../README.md) / Memory and classification · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Test whether the retained state improves ten-class decisions. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Does the encoding preserve useful information after conditioning on accepted outcomes?

## 3. Research Hypothesis

Test whether this design can test whether the retained state improves ten-class decisions under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — none recorded.

## 5. Mathematical Foundations

$$
\rho_{t+1}=\mathrm{Tr}_E[U_t(\rho_t\otimes\rho_E)U_t^\dagger]
$$

Read this relation within the scope of the [Original protocol](../../../docs/RECURRENT_MNIST.md).

## 6. Architecture

**Hybrid recurrent channel** · [recurrent.py](../../../src/qcenn_qml/recurrent.py), [recurrent_mnist.py](../../../src/qcenn_qml/recurrent_mnist.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 4 retained plus environment. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/RECURRENT_MNIST.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Normalize images, prepare states and aggregate measured counts.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Explicit legacy SPSA-Adam on reduced density matrices.

## 10. Inference and Generation

None. Encoding — No text tokenizer required.

## 11. Dataset and Experimental Configuration

MNIST, digits-proxy (smoke only). Use the split and selection policy in the [Original protocol](../../../docs/RECURRENT_MNIST.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model mnist-recurrent
qcenn evaluate --model mnist-recurrent --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `mnist-recurrent`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

classification · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_recurrent.py` |
| evaluate | `python -m qcenn_qml.recurrent_mnist` |

Use the [Original protocol](../../../docs/RECURRENT_MNIST.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-002](../../results/ledger.md#exp-002) | Hybrid SPSA smoke · mean and SD across two seeds | Mean accuracy 12.5% across two seeds | archived-checksummed | — |

## 17. Classical Baseline Comparison

Reset memory between steps. Compare with k=0, k=1 and normalized centroid. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.

## 19. Ablation Studies

Control design — Reset memory between steps. Compare with k=0, k=1 and normalized centroid. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Small test cohorts limit conclusions.

## 21. Reproducibility

Regression coverage — [test_recurrent.py](../../../tests/test_recurrent.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Fitted angles and split manifest. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/RECURRENT_MNIST.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
