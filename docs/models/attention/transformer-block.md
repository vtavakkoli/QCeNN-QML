# Coherent two-token block · transformer-block

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Execute a width-two three-bit causal block coherently. **Implemented** · Incomplete.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can execute a width-two three-bit causal block coherently under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [quantum-attention](../../../docs/models/attention/quantum-attention.md). Related successors — [transformer-replacement](../../../docs/models/attention/transformer-replacement.md), [smol-feasibility](../../../docs/models/attention/smol-feasibility.md).

## 5. Mathematical Foundations

$$
x'=x+\mathrm{Attn}(x)
$$

Read this relation within the scope of the [Original protocol](../../../docs/STAGED_STUDIES.md).

## 6. Architecture

**Reversible operator** · [quantum_transformer.py](../../../src/qcenn_qml/quantum_transformer.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Compiler dependent. Execution options — Qiskit Aer / Reversible basis simulation. See the [Original protocol](../../../docs/STAGED_STUDIES.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host encodes inputs, compiles gates and reads measured outputs.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Fixed arithmetic, no optimizer.

## 10. Inference and Generation

None. Encoding — No text tokenizer required.

## 11. Dataset and Experimental Configuration

Synthetic fixtures. Use the split and selection policy in the [Original protocol](../../../docs/STAGED_STUDIES.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model transformer-block
qcenn verify --model transformer-block --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `transformer-block`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

resources · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_quantum_transformer.py` |

Use the [Original protocol](../../../docs/STAGED_STUDIES.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare decoded values against the independent fixed-point calculation. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Compare decoded values against the independent fixed-point calculation. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Fixed quarter turns cannot represent arbitrary learned weights.

## 21. Reproducibility

Regression coverage — [test_quantum_transformer.py](../../../tests/test_quantum_transformer.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

No learned weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/STAGED_STUDIES.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
