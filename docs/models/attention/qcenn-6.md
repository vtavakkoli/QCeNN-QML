# QCeNN-6 attention ablation · qcenn-6

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Estimate fidelity after replacing 6 full-attention mixer(s). **Implemented** · Incomplete.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can estimate fidelity after replacing 6 full-attention mixer(s) under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qwen-attention](../../../docs/models/attention/qwen-attention.md). Related successors — [qcenn-6-calibrated](../../../docs/models/attention/qcenn-6-calibrated.md), [qcenn-24](../../../docs/models/attention/qcenn-24.md).

## 5. Mathematical Foundations

$$
\Delta L=L_{6}-L_{native}
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_FAST_EVAL.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_attention.py](../../../src/qcenn_qml/qwen35_attention.py), [qwen35_fast_eval.py](../../../src/qcenn_qml/qwen35_fast_eval.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Layer count is not circuit width. Execution options — Classical probability emulation / Qiskit Aer. See the [Original protocol](../../../docs/QWEN35_FAST_EVAL.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Use frozen reference weights and the documented calibration split.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_FAST_EVAL.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-6
qcenn verify --model qcenn-6 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-6`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_fast_eval.py` |

Use the [Original protocol](../../../docs/QWEN35_FAST_EVAL.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-139](../../results/ledger.md#exp-139) | Reported LRZ WikiText-2 test | delta_nll 0.23499, perplexity 54.813, agreement 0.7398 | historical | False |
| [exp-141](../../results/ledger.md#exp-141) | Historical letter screen | n_per_task 50, mmlu_pro 0.14, piqa 0.52 | historical | — |

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Quality depends on the selected layers and calibration split.

## 21. Reproducibility

Regression coverage — [test_qwen35_fast_eval.py](../../../tests/test_qwen35_fast_eval.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Frozen backbone and operator settings. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_FAST_EVAL.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
