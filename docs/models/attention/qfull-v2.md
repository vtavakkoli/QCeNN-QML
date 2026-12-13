# QFull V2 · qfull-v2

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Extend the converted arithmetic to remaining decoder projections. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can extend the converted arithmetic to remaining decoder projections under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qsv-x-v1](../../../docs/models/attention/qsv-x-v1.md). Related successors — [qmemory-v3](../../../docs/models/attention/qmemory-v3.md).

## 5. Mathematical Foundations

$$
z=W_\mathrm{out}h
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_QFULL.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_qfull.py](../../../src/qcenn_qml/qwen35_qfull.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Operator dependent. Execution options — Classical numerical reference / Qiskit Aer. See the [Original protocol](../../../docs/QWEN35_QFULL.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Classical quantization-aware adapter fitting against frozen teacher outputs.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_QFULL.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qfull-v2
qcenn verify --model qfull-v2 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qfull-v2`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_qfull.py` |

Use the [Original protocol](../../../docs/QWEN35_QFULL.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-005](../../results/ledger.md#exp-005) | WikiText test windows · partial | NLL 3.3376 over 8128 tokens | archived-checksummed | PARTIAL |
| [exp-177](../../results/ledger.md#exp-177) | Hub task · mmlu-pro | native 14/100 · final 11/100 | archived-checksummed | COMPLETE |
| [exp-178](../../results/ledger.md#exp-178) | Hub task · piqa | native 67/100 · final 62/100 | archived-checksummed | COMPLETE |
| [exp-179](../../results/ledger.md#exp-179) | Hub task · mmmlu-de | native 30/100 · final 32/100 | archived-checksummed | COMPLETE |
| [exp-180](../../results/ledger.md#exp-180) | Hub task · mmlu-redux-ok | native 39/100 · final 32/100 | archived-checksummed | COMPLETE |
| [exp-181](../../results/ledger.md#exp-181) | Hub task · ceval | native 27/100 · final 29/100 | archived-checksummed | COMPLETE |
| [exp-182](../../results/ledger.md#exp-182) | Hub task · supergpqa | native 17/100 · final 7/100 | archived-checksummed | COMPLETE |
| [exp-183](../../results/ledger.md#exp-183) | Hub task · mmlu-prox-de | native 19/100 · final 21/100 | archived-checksummed | COMPLETE |
| [exp-184](../../results/ledger.md#exp-184) | Hub task · mmlu-prox-fr | native 19/100 · final 17/100 | archived-checksummed | COMPLETE |
| [exp-185](../../results/ledger.md#exp-185) | Hub task · mmlu-prox-zh | native 24/100 · final 19/100 | archived-checksummed | COMPLETE |
| [exp-186](../../results/ledger.md#exp-186) | Hub task · include-de | native 24/89 · final 20/89 | archived-checksummed | COMPLETE |
| [exp-187](../../results/ledger.md#exp-187) | Hub task · include-fa | native 30/100 · final 37/100 | archived-checksummed | COMPLETE |
| [exp-188](../../results/ledger.md#exp-188) | Hub task · include-fr | native 34/100 · final 24/100 | archived-checksummed | COMPLETE |
| [exp-189](../../results/ledger.md#exp-189) | Hub task · global-piqa-de | native 28/100 · final 24/100 | archived-checksummed | COMPLETE |
| [exp-190](../../results/ledger.md#exp-190) | Hub task · global-piqa-zh | native 32/100 · final 28/100 | archived-checksummed | COMPLETE |
| [exp-191](../../results/ledger.md#exp-191) | Hub task · mmmlu-fr | native 29/100 · final 30/100 | archived-checksummed | COMPLETE |
| [exp-192](../../results/ledger.md#exp-192) | Hub task · mmmlu-es | native 36/100 · final 34/100 | archived-checksummed | COMPLETE |
| [exp-193](../../results/ledger.md#exp-193) | Hub task · gpqa | UNAVAILABLE | archived-checksummed | UNAVAILABLE |
| [exp-194](../../results/ledger.md#exp-194) | Hub task · hmmt-feb25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-195](../../results/ledger.md#exp-195) | Hub task · hmmt-nov25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-196](../../results/ledger.md#exp-196) | Hub task · ifeval | UNAVAILABLE | archived-checksummed | UNAVAILABLE |

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Frozen embeddings and host arithmetic remain. Partial evaluation.

## 21. Reproducibility

Regression coverage — [test_qwen35_qfull.py](../../../tests/test_qwen35_qfull.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter bank plus pinned Qwen weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/tree/d94b6035af9c84f08f96fe362f22090db872f31d)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_QFULL.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
