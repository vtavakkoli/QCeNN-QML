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
