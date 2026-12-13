# Full-width target · qcoherent-v4.2

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Stream full-width numerical targets and verify integer primitives. **Implemented** · Incomplete.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can stream full-width numerical targets and verify integer primitives under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcoherent-v4.1](../../../docs/models/attention/qcoherent-v4.1.md), [integer-mac](../../../docs/models/attention/integer-mac.md). Related successors — [qcoherent-v4.3](../../../docs/models/attention/qcoherent-v4.3.md).

## 5. Mathematical Foundations

$$
y_i=\sum_j W_{ij}x_j
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCOHERENT_V42.md).

## 6. Architecture

**Reversible decoder compiler** · [qcoherent_full.py](../../../src/qcenn_qml/qcoherent_full.py), [reversible_integer.py](../../../src/qcenn_qml/reversible_integer.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Full graph estimated. Execution options — Reversible basis simulation / Resource accounting. See the [Original protocol](../../../docs/QCOHERENT_V42.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host quantizes constants, builds a static graph and simulates or counts operations.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Compile a frozen numerical target without fitting new weights.

## 10. Inference and Generation

Bounded compiler fixture. Encoding — Restricted basis codes.

## 11. Dataset and Experimental Configuration

Fixed decoder slices. Use the split and selection policy in the [Original protocol](../../../docs/QCOHERENT_V42.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcoherent-v4.2
qcenn verify --model qcoherent-v4.2 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcoherent-v4.2`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

resources · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcoherent_v42.py` |

Use the [Original protocol](../../../docs/QCOHERENT_V42.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare with an independently computed fixed-point trace. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Compare with an independently computed fixed-point trace. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The full streaming trace is classical.

## 21. Reproducibility

Regression coverage — [test_qcoherent_v42.py](../../../tests/test_qcoherent_v42.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Graph, scales and fixed constants. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCOHERENT_V42.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
