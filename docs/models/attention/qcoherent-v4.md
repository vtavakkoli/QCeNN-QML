# QCoherent V4 · qcoherent-v4

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Unroll narrow autoregression into a coherent graph. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can unroll narrow autoregression into a coherent graph under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qmemory-v3](../../../docs/models/attention/qmemory-v3.md). Related successors — [qcoherent-v4.1](../../../docs/models/attention/qcoherent-v4.1.md).

## 5. Mathematical Foundations

$$
U_f:x,0\mapsto x,f(x)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_QCOHERENT.md).

## 6. Architecture

**Reversible decoder compiler** · [qwen35_qcoherent.py](../../../src/qcenn_qml/qwen35_qcoherent.py), [qwen35_qcoherent_reference.py](../../../src/qcenn_qml/qwen35_qcoherent_reference.py), [qwen35_qcoherent_weights.py](../../../src/qcenn_qml/qwen35_qcoherent_weights.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Graph dependent. Execution options — Reversible basis simulation / Resource accounting. See the [Original protocol](../../../docs/QWEN35_QCOHERENT.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host quantizes constants, builds a static graph and simulates or counts operations.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Compile a frozen numerical target without fitting new weights.

## 10. Inference and Generation

Bounded compiler fixture. Encoding — Restricted basis codes.

## 11. Dataset and Experimental Configuration

Fixed decoder slices. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_QCOHERENT.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcoherent-v4
qcenn verify --model qcoherent-v4 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcoherent-v4`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

resources · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_qcoherent.py` |

Use the [Original protocol](../../../docs/QWEN35_QCOHERENT.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-093](../../results/ledger.md#exp-093) | Reversible basis · 15958232878 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-094](../../results/ledger.md#exp-094) | Reversible basis · 15958586919 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-095](../../results/ledger.md#exp-095) | Reversible basis · 15958667071 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-096](../../results/ledger.md#exp-096) | Reversible basis · 15959372230 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-097](../../results/ledger.md#exp-097) | Reversible basis · 15959406226 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-098](../../results/ledger.md#exp-098) | Reversible basis · 15959576969 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |
| [exp-099](../../results/ledger.md#exp-099) | Reversible basis · 15959870353 | cases 4, distinct_output_sequences 3 | archived-checksummed | COMPLETE |

## 17. Classical Baseline Comparison

Compare with an independently computed fixed-point trace. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Compare with an independently computed fixed-point trace. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A narrow V3 weight slice changes the model.

## 21. Reproducibility

Regression coverage — [test_qwen35_qcoherent.py](../../../tests/test_qwen35_qcoherent.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Graph, scales and fixed constants. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_QCOHERENT.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
