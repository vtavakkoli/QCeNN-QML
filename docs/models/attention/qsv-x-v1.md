# QCeNN-24 QSV-X V1 · qsv-x-v1

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Fit an adapter bank and per-feature gains. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can fit an adapter bank and per-feature gains under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-24-extended](../../../docs/models/attention/qcenn-24-extended.md), [qwen-values](../../../docs/models/attention/qwen-values.md). Related successors — [qfull-v2](../../../docs/models/attention/qfull-v2.md).

## 5. Mathematical Foundations

$$
y=g\odot f_\theta(x)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_FINAL.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_final.py](../../../src/qcenn_qml/qwen35_final.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent. Execution options — Classical numerical reference / Qiskit Aer. See the [Original protocol](../../../docs/QWEN35_FINAL.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Classical quantization-aware adapter fitting against frozen teacher outputs.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_FINAL.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qsv-x-v1
qcenn verify --model qsv-x-v1 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qsv-x-v1`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_final.py` |

Use the [Original protocol](../../../docs/QWEN35_FINAL.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-004](../../results/ledger.md#exp-004) | WikiText test windows · partial | NLL 3.2258 over 8128 tokens | archived-checksummed | PARTIAL |
| [exp-157](../../results/ledger.md#exp-157) | Hub task · mmlu-pro | native 14/100 · final 13/100 | archived-checksummed | COMPLETE |
| [exp-158](../../results/ledger.md#exp-158) | Hub task · piqa | native 67/100 · final 60/100 | archived-checksummed | COMPLETE |
| [exp-159](../../results/ledger.md#exp-159) | Hub task · mmmlu-de | native 30/100 · final 24/100 | archived-checksummed | COMPLETE |
| [exp-160](../../results/ledger.md#exp-160) | Hub task · mmlu-redux-ok | native 39/100 · final 39/100 | archived-checksummed | COMPLETE |
| [exp-161](../../results/ledger.md#exp-161) | Hub task · ceval | native 27/100 · final 32/100 | archived-checksummed | COMPLETE |
| [exp-162](../../results/ledger.md#exp-162) | Hub task · supergpqa | native 17/100 · final 12/100 | archived-checksummed | COMPLETE |
| [exp-163](../../results/ledger.md#exp-163) | Hub task · mmlu-prox-de | native 19/100 · final 21/100 | archived-checksummed | COMPLETE |
| [exp-164](../../results/ledger.md#exp-164) | Hub task · mmlu-prox-fr | native 19/100 · final 13/100 | archived-checksummed | COMPLETE |
| [exp-165](../../results/ledger.md#exp-165) | Hub task · mmlu-prox-zh | native 24/100 · final 18/100 | archived-checksummed | COMPLETE |
| [exp-166](../../results/ledger.md#exp-166) | Hub task · include-de | native 24/89 · final 22/89 | archived-checksummed | COMPLETE |
| [exp-167](../../results/ledger.md#exp-167) | Hub task · include-fa | native 30/100 · final 30/100 | archived-checksummed | COMPLETE |
| [exp-168](../../results/ledger.md#exp-168) | Hub task · include-fr | native 34/100 · final 27/100 | archived-checksummed | COMPLETE |
| [exp-169](../../results/ledger.md#exp-169) | Hub task · global-piqa-de | native 28/100 · final 21/100 | archived-checksummed | COMPLETE |
| [exp-170](../../results/ledger.md#exp-170) | Hub task · global-piqa-zh | native 32/100 · final 26/100 | archived-checksummed | COMPLETE |
| [exp-171](../../results/ledger.md#exp-171) | Hub task · mmmlu-fr | native 29/100 · final 28/100 | archived-checksummed | COMPLETE |
| [exp-172](../../results/ledger.md#exp-172) | Hub task · mmmlu-es | native 36/100 · final 29/100 | archived-checksummed | COMPLETE |
| [exp-173](../../results/ledger.md#exp-173) | Hub task · gpqa | UNAVAILABLE | archived-checksummed | UNAVAILABLE |
| [exp-174](../../results/ledger.md#exp-174) | Hub task · hmmt-feb25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-175](../../results/ledger.md#exp-175) | Hub task · hmmt-nov25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-176](../../results/ledger.md#exp-176) | Hub task · ifeval | UNAVAILABLE | archived-checksummed | UNAVAILABLE |

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Published evaluation uses expectation emulation with zero measured circuits.

## 21. Reproducibility

Regression coverage — [test_qwen35_final.py](../../../tests/test_qwen35_final.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter bank plus pinned Qwen weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/tree/749a25d34564e2270eea1a37f53d03f5be88bb8d)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_FINAL.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
