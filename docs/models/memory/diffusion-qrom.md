# Retired corpus diffusion · diffusion-qrom

[Model index](../../README.md) / Memory and classification · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Replace count-table synthesis with raw-window memory. **Deprecated** · Experimentally evaluated.

## 2. Scientific Motivation

Does the encoding preserve useful information after conditioning on accepted outcomes?

## 3. Research Hypothesis

Test whether this design can replace count-table synthesis with raw-window memory under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [diffusion-channel](../../../docs/models/memory/diffusion-channel.md), [sequence-memory](../../../docs/models/memory/sequence-memory.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
p_t=p_*+(1-\eta)^t(p_0-p_*)
$$

Read this relation within the scope of the [Original protocol](../../../docs/STAGED_STUDIES.md).

## 6. Architecture

**Measured corpus memory** · [study.py](../../../src/qcenn_qml/diffusion/study.py), [matched.py](../../../src/qcenn_qml/diffusion/matched.py), [corpus_memory.py](../../../src/qcenn_qml/corpus_memory.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Corpus dependent. Execution options — Qiskit Aer. See the [Original protocol](../../../docs/STAGED_STUDIES.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Corpus tokenization, raw window loading and token feedback.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Index observed training windows without fitting neural weights.

## 10. Inference and Generation

Retired masked recovery. Encoding — Corpus-specific local IDs.

## 11. Dataset and Experimental Configuration

Toy corpus, WikiText windows. Use the split and selection policy in the [Original protocol](../../../docs/STAGED_STUDIES.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

Historical reference only. The active study driver rejects this track.

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `diffusion-qrom`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · resources.

No active launcher.

Use the [Original protocol](../../../docs/STAGED_STUDIES.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-091](../../results/ledger.md#exp-091) | Retired matched replacement | training_records 48, heldout_records 16, unique_evaluation_contexts 4 | verified-raw | — |

## 17. Classical Baseline Comparison

Compare with empirical counts and context-free memory. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.

## 19. Ablation Studies

Control design — Compare with empirical counts and context-free memory. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

This recurrence describes ideal fixed-target replacement. Preserve abstention mass.

## 21. Reproducibility

Regression coverage — [test_diffusion_study.py](../../../tests/test_diffusion_study.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

No learned weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Retain the archived scope and trace any reuse to the original study.

## 25. References

[Original protocol](../../../docs/STAGED_STUDIES.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
