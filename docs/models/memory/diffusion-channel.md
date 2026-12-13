# Retired replacement channel · diffusion-channel

[Model index](../../README.md) / Memory and classification · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Study controlled replacement of a masked token. **Deprecated** · Experimentally evaluated.

## 2. Scientific Motivation

Does the encoding preserve useful information after conditioning on accepted outcomes?

## 3. Research Hypothesis

Test whether this design can study controlled replacement of a masked token under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — [diffusion-qrom](../../../docs/models/memory/diffusion-qrom.md).

## 5. Mathematical Foundations

$$
p_{t+1}=(1-\eta)p_t+\eta p_*
$$

Read this relation within the scope of the [Original protocol](../../../docs/QUANTUM_DIFFUSION.md).

## 6. Architecture

**Measured corpus memory** · [core.py](../../../src/qcenn_qml/diffusion/core.py), [benchmark.py](../../../src/qcenn_qml/diffusion/benchmark.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 9 in historical fixture. Execution options — Qiskit Aer. See the [Original protocol](../../../docs/QUANTUM_DIFFUSION.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Corpus tokenization, raw window loading and token feedback.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Estimate a historical conditional table from triples.

## 10. Inference and Generation

Retired masked recovery. Encoding — Corpus-specific local IDs.

## 11. Dataset and Experimental Configuration

Toy triples. Use the split and selection policy in the [Original protocol](../../../docs/QUANTUM_DIFFUSION.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

Historical reference only. The active study driver rejects this track.

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `diffusion-channel`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · resources.

No active launcher.

Use the [Original protocol](../../../docs/QUANTUM_DIFFUSION.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-003](../../results/ledger.md#exp-003) | Retired channel · four sequences by step and noise | See record | archived-checksummed | — |

## 17. Classical Baseline Comparison

Compare with empirical counts and context-free memory. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.

## 19. Ablation Studies

Control design — Compare with empirical counts and context-free memory. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Engineered replacement and readout noise differ. Historical tables are classically fitted.

## 21. Reproducibility

Regression coverage — [test_diffusion.py](../../../tests/test_diffusion.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

No learned weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Retain the archived scope and trace any reuse to the original study.

## 25. References

[Original protocol](../../../docs/QUANTUM_DIFFUSION.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
