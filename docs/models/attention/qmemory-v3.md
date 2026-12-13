# QMemory V3 · qmemory-v3

[Model index](../../README.md) / Attention and transformer replacement · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Represent affine DeltaNet state with heralded amplitude memory. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

How much operator error survives composition into predictions at a fixed context?

## 3. Research Hypothesis

Test whether this design can represent affine DeltaNet state with heralded amplitude memory under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qfull-v2](../../../docs/models/attention/qfull-v2.md). Related successors — [qcoherent-v4](../../../docs/models/attention/qcoherent-v4.md).

## 5. Mathematical Foundations

$$
S_t=A_t S_{t-1}+B_t
$$

Read this relation within the scope of the [Original protocol](../../../docs/QWEN35_QMEMORY.md).

## 6. Architecture

**Hybrid decoder operator** · [qwen35_qmemory.py](../../../src/qcenn_qml/qwen35_qmemory.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — Memory and flag dependent. Execution options — Classical numerical reference / Qiskit Aer. See the [Original protocol](../../../docs/QWEN35_QMEMORY.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen embeddings, projections outside the intervention, sequencing and output decoding run on the host.

Runtime — Qwen3.5-0.8B. Teacher — Qwen3.5-0.8B.

## 9. Training Methodology

Classical quantization-aware adapter fitting against frozen teacher outputs.

## 10. Inference and Generation

Backbone dependent. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

WikiText-2, task subsets. Use the split and selection policy in the [Original protocol](../../../docs/QWEN35_QMEMORY.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qmemory-v3
qcenn verify --model qmemory-v3 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qmemory-v3`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · agreement · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qwen35_qmemory.py` |

Use the [Original protocol](../../../docs/QWEN35_QMEMORY.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-006](../../results/ledger.md#exp-006) | WikiText test windows · partial | NLL 3.3384 over 8128 tokens | archived-checksummed | PARTIAL |
| [exp-136](../../results/ledger.md#exp-136) | Memory conversion | readouts 12, rmse 0.00018059, mae 0.00015608 | archived-checksummed | COMPLETE |
| [exp-197](../../results/ledger.md#exp-197) | Hub task · mmlu-pro | native 14/100 · final 12/100 | archived-checksummed | COMPLETE |
| [exp-198](../../results/ledger.md#exp-198) | Hub task · piqa | native 67/100 · final 61/100 | archived-checksummed | COMPLETE |
| [exp-199](../../results/ledger.md#exp-199) | Hub task · mmmlu-de | native 30/100 · final 30/100 | archived-checksummed | COMPLETE |
| [exp-200](../../results/ledger.md#exp-200) | Hub task · mmlu-redux-ok | native 39/100 · final 38/100 | archived-checksummed | COMPLETE |
| [exp-201](../../results/ledger.md#exp-201) | Hub task · ceval | native 27/100 · final 30/100 | archived-checksummed | COMPLETE |
| [exp-202](../../results/ledger.md#exp-202) | Hub task · supergpqa | native 17/100 · final 11/100 | archived-checksummed | COMPLETE |
| [exp-203](../../results/ledger.md#exp-203) | Hub task · mmlu-prox-de | native 19/100 · final 21/100 | archived-checksummed | COMPLETE |
| [exp-204](../../results/ledger.md#exp-204) | Hub task · mmlu-prox-fr | native 19/100 · final 13/100 | archived-checksummed | COMPLETE |
| [exp-205](../../results/ledger.md#exp-205) | Hub task · mmlu-prox-zh | native 24/100 · final 19/100 | archived-checksummed | COMPLETE |
| [exp-206](../../results/ledger.md#exp-206) | Hub task · include-de | native 24/89 · final 21/89 | archived-checksummed | COMPLETE |
| [exp-207](../../results/ledger.md#exp-207) | Hub task · include-fa | native 30/100 · final 38/100 | archived-checksummed | COMPLETE |
| [exp-208](../../results/ledger.md#exp-208) | Hub task · include-fr | native 34/100 · final 28/100 | archived-checksummed | COMPLETE |
| [exp-209](../../results/ledger.md#exp-209) | Hub task · global-piqa-de | native 28/100 · final 21/100 | archived-checksummed | COMPLETE |
| [exp-210](../../results/ledger.md#exp-210) | Hub task · global-piqa-zh | native 32/100 · final 31/100 | archived-checksummed | COMPLETE |
| [exp-211](../../results/ledger.md#exp-211) | Hub task · mmmlu-fr | native 29/100 · final 33/100 | archived-checksummed | COMPLETE |
| [exp-212](../../results/ledger.md#exp-212) | Hub task · mmmlu-es | native 36/100 · final 31/100 | archived-checksummed | COMPLETE |
| [exp-213](../../results/ledger.md#exp-213) | Hub task · gpqa | UNAVAILABLE | archived-checksummed | UNAVAILABLE |
| [exp-214](../../results/ledger.md#exp-214) | Hub task · hmmt-feb25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-215](../../results/ledger.md#exp-215) | Hub task · hmmt-nov25 | native 0/30 · final 0/30 | archived-checksummed | COMPLETE |
| [exp-216](../../results/ledger.md#exp-216) | Hub task · ifeval | UNAVAILABLE | archived-checksummed | UNAVAILABLE |

## 17. Classical Baseline Comparison

Use unmodified Qwen on identical offsets and compare NLL per target. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Report the number of substituted operations, context, host work and compilation costs separately.

## 19. Ablation Studies

Control design — Use unmodified Qwen on identical offsets and compare NLL per target. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Survival and re-preparation costs accumulate. Partial evaluation.

## 21. Reproducibility

Regression coverage — [test_qwen35_qmemory.py](../../../tests/test_qwen35_qmemory.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter bank plus pinned Qwen weights. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/tree/54ea09043fb196c090edfa7ed066926ff6b6e46e)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QWEN35_QMEMORY.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
