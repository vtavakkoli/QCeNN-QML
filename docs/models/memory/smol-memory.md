# Smol-inspired associative memory · smol-memory

[Model index](../../README.md) / Memory and classification · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Retrieve a successor from a small observed vocabulary. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Does the encoding preserve useful information after conditioning on accepted outcomes?

## 3. Research Hypothesis

Test whether this design can retrieve a successor from a small observed vocabulary under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — [sequence-memory](../../../docs/models/memory/sequence-memory.md).

## 5. Mathematical Foundations

$$
p(y\mid h)=n(h,y)/n(h)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 6. Architecture

**Measured corpus memory** · [smol135.py](../../../src/qcenn_qml/smol135.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 6 in historical toy. Execution options — Qiskit Aer. See the [Original protocol](../../../docs/QUANTUM_CORE.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Corpus tokenization, raw window loading and token feedback.

Runtime — No pretrained runtime backbone specified. Teacher — Optional offline corpus generation.

## 9. Training Methodology

Index observed training windows without fitting neural weights.

## 10. Inference and Generation

Bounded token sampling. Encoding — Corpus-specific local IDs.

## 11. Dataset and Experimental Configuration

Toy corpus, WikiText windows. Use the split and selection policy in the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model smol-memory
qcenn generate --model smol-memory --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `smol-memory`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_quantum_core.py` |
| generate | `python -m qcenn_qml.smol135` |

Use the [Original protocol](../../../docs/QUANTUM_CORE.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-090](../../results/ledger.md#exp-090) | Two-token corpus trace | order 1, amplify 1 | verified-raw | — |

## 17. Classical Baseline Comparison

Compare with empirical counts and context-free memory. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.

## 19. Ablation Studies

Control design — Compare with empirical counts and context-free memory. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The historical count-table option has no pretrained decoder. At most eight symbols in the toy.

## 21. Reproducibility

Regression coverage — [test_quantum_core.py](../../../tests/test_quantum_core.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

No learned weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QUANTUM_CORE.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
