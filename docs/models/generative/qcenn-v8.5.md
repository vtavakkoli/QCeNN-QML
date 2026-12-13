# Coherent source address · qcenn-v8.5

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Separate free generation and coherent address-based copying. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can separate free generation and coherent address-based copying under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.3](../../../docs/models/generative/qcenn-v8.3.md). Related successors — [qcenn-v8.6](../../../docs/models/generative/qcenn-v8.6.md).

## 5. Mathematical Foundations

$$
p(y)=p_0p_\mathrm{free}(y)+\sum_{d:x_d=y}p_d
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V850.md).

## 6. Architecture

**Masked token circuit** · [quantum_diffusion_v850.py](../../../src/qcenn_qml/quantum_diffusion_v850.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 20 or 24. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V850.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen input embedding lookup and angle encoding precede the circuit. The host schedules masks and decodes token IDs.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Token register with host scheduling. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Grouped pairs, Dolly instructions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V850.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.5
qcenn generate --model qcenn-v8.5 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.5`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

heldout · fast50 · generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v850.sh verify --shots 256` |
| generate | `bash scripts/v850.sh generate` |
| evaluate | `bash scripts/v850.sh fast50` |
| train | `bash scripts/v850.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V850.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-069](../../results/ledger.md#exp-069) | Held-out exact gate · no-copy | ar-q4-s821 18.8%, diffusion-q4-s820 15.6% | failed | QUALITY_FAILED |
| [exp-070](../../results/ledger.md#exp-070) | Held-out exact gate · comparison | ar-q4-s821 100.0%, ar-q8-s820 100.0%, diffusion-q4-s821 100.0%, diffusion-q8-s820 100.0% | diagnostic | COMPLETE_DIAGNOSTIC |
| [exp-071](../../results/ledger.md#exp-071) | ar-q4-s821 | beam 256/256 · paraphrase 15/32 | archived-checksummed | True |
| [exp-072](../../results/ledger.md#exp-072) | ar-q8-s820 | beam 256/256 · paraphrase 16/32 | archived-checksummed | True |
| [exp-073](../../results/ledger.md#exp-073) | diffusion-q4-s821 | beam 256/256 · paraphrase 11/32 | archived-checksummed | True |
| [exp-074](../../results/ledger.md#exp-074) | diffusion-q8-s820 | beam 256/256 · paraphrase 16/32 | archived-checksummed | True |
| [exp-143](../../results/ledger.md#exp-143) | ar-q4-s820 | beam 256/256 · paraphrase 16/32 | user-reported | True |
| [exp-144](../../results/ledger.md#exp-144) | ar-q8-s821 | beam 256/256 · paraphrase 0/32 | user-reported | True |
| [exp-145](../../results/ledger.md#exp-145) | diffusion-q4-s821 | beam 256/256 · paraphrase 11/32 | user-reported | True |
| [exp-146](../../results/ledger.md#exp-146) | diffusion-q8-s820 | beam 256/256 · paraphrase 16/32 | user-reported | True |

## 17. Classical Baseline Comparison

Match causal and masked objectives on split, memory, tokenizer and seed. Separate exact decoding from shot sampling. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Match causal and masked objectives on split, memory, tokenizer and seed. Separate exact decoding from shot sampling. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Prompt order can be memorized despite perfect composition scores.

## 21. Reproducibility

Regression coverage — [test_qcenn_v850.py](../../../tests/test_qcenn_v850.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V850.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
