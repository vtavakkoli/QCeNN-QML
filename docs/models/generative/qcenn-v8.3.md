# Position-conditioned diffusion · qcenn-v8.3

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Distinguish source order by weighting rotations by position. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can distinguish source order by weighting rotations by position under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.1](../../../docs/models/generative/qcenn-v8.1.md). Related successors — [qcenn-v8.4](../../../docs/models/generative/qcenn-v8.4.md), [qcenn-v8.5](../../../docs/models/generative/qcenn-v8.5.md).

## 5. Mathematical Foundations

$$
\theta_j=\sum_i w_{ji}f(x_i)+b_j
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V830.md).

## 6. Architecture

**Masked token circuit** · [quantum_diffusion_v830.py](../../../src/qcenn_qml/quantum_diffusion_v830.py), [run_qcenn_v810.py](../../../scripts/run_qcenn_v810.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 20 or 24 in grid. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V830.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen input embedding lookup and angle encoding precede the circuit. The host schedules masks and decodes token IDs.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Token register with host scheduling. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Grouped pairs, Dolly instructions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V830.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.3
qcenn generate --model qcenn-v8.3 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.3`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

heldout · fast50 · generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v830.sh verify --shots 256` |
| generate | `bash scripts/v830.sh generate` |
| evaluate | `bash scripts/v830.sh fast50` |
| train | `bash scripts/v830.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V830.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-067](../../results/ledger.md#exp-067) | Selected archive model | generation_count 32, token_exact_matches 26, exact_matches 26 | archived-checksummed | — |
| [exp-068](../../results/ledger.md#exp-068) | Separate LRZ transcript · held-out exact rates | ar-q4-s820 0.46875, ar-q8-s820 0.65625, diffusion-q4-s820 0.625 | user-reported | — |
| [exp-153](../../results/ledger.md#exp-153) | Standard | n 32, ar_820 15, ar_821 16 | historical | — |
| [exp-154](../../results/ledger.md#exp-154) | Leading space | n 32, ar_820 17, ar_821 15 | historical | — |
| [exp-155](../../results/ledger.md#exp-155) | Same 32 prompts across schedules | beam_ar 136, beam_diffusion 183, beam_total 256 | historical | — |

## 17. Classical Baseline Comparison

Match causal and masked objectives on split, memory, tokenizer and seed. Separate exact decoding from shot sampling. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Match causal and masked objectives on split, memory, tokenizer and seed. Separate exact decoding from shot sampling. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A leading space changes BPE targets and thus exact match.

## 21. Reproducibility

Regression coverage — [test_qcenn_v830.py](../../../tests/test_qcenn_v830.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V830.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
