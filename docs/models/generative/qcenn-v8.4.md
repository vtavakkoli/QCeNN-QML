# Hierarchical vocabulary · qcenn-v8.4

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Test whether a semantic codebook improves conditional generation. **Implemented** · Incomplete.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can test whether a semantic codebook improves conditional generation under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.3](../../../docs/models/generative/qcenn-v8.3.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
p(y)=\sum_r p(r)p(c(y)\mid r)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V840.md).

## 6. Architecture

**Masked token circuit** · [quantum_diffusion_v840.py](../../../src/qcenn_qml/quantum_diffusion_v840.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 20, 22 or 24. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V840.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen input embedding lookup and angle encoding precede the circuit. The host schedules masks and decodes token IDs.

Runtime — No pretrained runtime backbone specified. Teacher — SmolLM2-135M-Instruct optional offline distillation.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Token register with host scheduling. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Grouped pairs, Dolly instructions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V840.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.4
qcenn generate --model qcenn-v8.4 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.4`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

heldout · fast50 · generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v840.sh verify --shots 256` |
| generate | `bash scripts/v840.sh generate` |
| evaluate | `bash scripts/v840.sh fast50` |
| train | `bash scripts/v840.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V840.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-156](../../results/ledger.md#exp-156) | Dolly pilot | Incoherent generations and accuracy close to question-blind control. | historical | — |

## 17. Classical Baseline Comparison

Use the matched control and shuffled or question-blind prompts. Compare before and after distillation. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Use the matched control and shuffled or question-blind prompts. Compare before and after distillation. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A bijection preserves vocabulary size but does not guarantee coherent answers.

## 21. Reproducibility

Regression coverage — [test_qcenn_v840.py](../../../tests/test_qcenn_v840.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V840.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
