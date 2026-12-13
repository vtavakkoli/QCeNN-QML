# Extended operator isolation · qcenn-24-extended

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Test projections, normalization and recurrent state terms separately. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can test projections, normalization and recurrent state terms separately under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-24-measured](../../../docs/models/attention/qcenn-24-measured.md). Related successors — [qsv-x-v1](../../../docs/models/attention/qsv-x-v1.md).

## 5. Mathematical Foundations

$$
y_j=w_j^\top x
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_EXTENDED.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_extended.py](../../../src/qcenn_qml/qwen35_extended.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent. Execution options — Classical numerical reference / Qiskit Aer. See the [Original protocol](../../../docs/QWEN35_EXTENDED.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Reuse the frozen adapter checkpoint for isolated operator probes.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_EXTENDED.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-24-extended
qcenn verify --model qcenn-24-extended --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-24-extended`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_extended.py` |

Use the [Original protocol](../../../docs/QWEN35_EXTENDED.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-100](../../results/ledger.md#exp-100) | qcenn24-delta-state-l0 | logit_rmse 0.056005, top1_agreement 1, measured_seconds 87.166 | archived-checksummed | COMPLETE |
| [exp-101](../../results/ledger.md#exp-101) | qcenn24-lm-head128 | logit_rmse 0.30435, top1_agreement 1, measured_seconds 349.67 | archived-checksummed | COMPLETE |
| [exp-102](../../results/ledger.md#exp-102) | qcenn24-norm-l3 | logit_rmse 0.11067, top1_agreement 1, measured_seconds 2.2655 | archived-checksummed | COMPLETE |
| [exp-103](../../results/ledger.md#exp-103) | qcenn24-mlp-l3 | FAILED | failed | FAILED |

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Isolation omits accumulated downstream error.

## 21. Reproducibility

Regression coverage — [test_qwen35_extended.py](../../../tests/test_qwen35_extended.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter bank plus pinned Qwen weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_EXTENDED.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
