# Smol operator feasibility audit · smol-feasibility

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Expose missing operations and logical storage requirements. **Implemented** · Incomplete.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can expose missing operations and logical storage requirements under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [transformer-block](../../../docs/models/attention/transformer-block.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
W_\mathrm{basis}=bN
$$

Read this relation within the scope of the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 6. Architecture

**Reversible operator** · [smol_feasibility.py](../../../src/qcenn_qml/smol_feasibility.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Resource estimates only. Execution options — Resource accounting. See the [Original protocol](../../../docs/QUANTUM_CORE.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host encodes inputs, compiles gates and reads measured outputs.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Fixed arithmetic, no optimizer.

## 10. Inference and Generation

None. Encoding — No text tokenizer required.

## 11. Dataset and Experimental Configuration

Synthetic fixtures. Use the split and selection policy in the [Original protocol](../../../docs/QUANTUM_CORE.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model smol-feasibility
qcenn evaluate --model smol-feasibility --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `smol-feasibility`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

resources · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_quantum_core.py` |
| evaluate | `python -m qcenn_qml.smol_feasibility` |

Use the [Original protocol](../../../docs/QUANTUM_CORE.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-148](../../results/ledger.md#exp-148) | Explicit weight-bit encoding only | parameters_from_shapes 1.3452e+08, weight_bits 16, chosen_basis_encoding_weight_qubits 2.1522e+09 | theoretical | — |

## 17. Classical Baseline Comparison

Compare decoded values against the independent fixed-point calculation. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Compare decoded values against the independent fixed-point calculation. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A register bound for N words of b bits does not execute Smol weights.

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
