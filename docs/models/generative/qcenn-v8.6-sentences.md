# Bounded sentence specialist · qcenn-v8.6-sentences

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Learn masked addresses for short English answers. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can learn masked addresses for short English answers under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — [qcenn-v8.7](../../../docs/models/generative/qcenn-v8.7.md).

## 5. Mathematical Foundations

$$
p(a)=\sum_{r=0}^3 p(r)p(a\mid r)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V860_Sentences.md).

## 6. Architecture

**Masked token circuit** · [sentence_v860.py](../../../src/qcenn_qml/sentence_v860.py), [v860_sentence_data.py](../../../examples/v860_sentence_data.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 8. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V860_Sentences.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Learned token-angle tables, mask schedule and address decoding.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Bounded addresses. Encoding — SmolLM2 BPE mapped to per-slot addresses.

## 11. Dataset and Experimental Configuration

Synthetic English sentences. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V860_Sentences.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.6-sentences
qcenn generate --model qcenn-v8.6-sentences --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.6-sentences`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v860_sentence.sh verify` |
| generate | `bash scripts/v860_sentence.sh generate` |
| evaluate | `bash scripts/v860_sentence.sh evaluate` |
| train | `bash scripts/v860_sentence.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V860_Sentences.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-075](../../results/ledger.md#exp-075) | Sentence slots · 1 shots | novel 39/48, rephrased 41/45, transfer 20/48 | archived-checksummed | COMPLETE_DIAGNOSTIC |
| [exp-076](../../results/ledger.md#exp-076) | Sentence slots · 256 shots | novel 46/48, rephrased 45/45, transfer 46/48 | archived-checksummed | COMPLETE_DIAGNOSTIC |

## 17. Classical Baseline Comparison

Separate novel combinations, paraphrases and transfer. Compare mode with 1 and 256 shots. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Separate novel combinations, paraphrases and transfer. Compare mode with 1 and 256 shots. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Slot alphabets contain at most 50 training tokens. Unseen prompt pieces may be ignored.

## 21. Reproducibility

Regression coverage — [test_sentence_v860.py](../../../tests/test_sentence_v860.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

candidate.pt, training.json and tokenizer.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V860_Sentences.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
