# Attention and DeltaNet replacement · qcenn-24

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Adapt six attention and eighteen recurrent mixers. **Implemented** · Incomplete.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can adapt six attention and eighteen recurrent mixers under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-6](../../../docs/models/attention/qcenn-6.md). Related successors — [qcenn-24-measured](../../../docs/models/attention/qcenn-24-measured.md), [qcenn-v6.5](../../../docs/models/language/qcenn-v6.5.md).

## 5. Mathematical Foundations

$$
L=\lambda L_\mathrm{CE}+(1-\lambda)L_\mathrm{KD}
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_HYBRID.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_hybrid.py](../../../src/qcenn_qml/qwen35_hybrid.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — No circuit in training. Execution options — Classical differentiable emulation. See the [Original protocol](../../../docs/QWEN35_HYBRID.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Classical quantization-aware adapter fitting against frozen teacher outputs.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_HYBRID.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-24
qcenn verify --model qcenn-24 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-24`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_hybrid.py` |

Use the [Original protocol](../../../docs/QWEN35_HYBRID.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The 24 counts token mixers, not wires.

## 21. Reproducibility

Regression coverage — [test_qwen35_hybrid.py](../../../tests/test_qwen35_hybrid.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter bank plus pinned Qwen weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_HYBRID.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
