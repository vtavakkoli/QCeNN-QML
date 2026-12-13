# Four-cell denoiser · qcenn-v8.7

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Recover unrestricted native token IDs from contextual memory. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can recover unrestricted native token IDs from contextual memory under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.6-sentences](../../../docs/models/generative/qcenn-v8.6-sentences.md), [qcenn-v8.6](../../../docs/models/generative/qcenn-v8.6.md). Related successors — [qcenn-v8.8](../../../docs/models/generative/qcenn-v8.8.md), [qcenn-v8.9-quantum-first](../../../docs/models/generative/qcenn-v8.9-quantum-first.md).

## 5. Mathematical Foundations

$$
W=8+4+4+16
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V870.md).

## 6. Architecture

**Masked token circuit** · [quantum_diffusion_v870.py](../../../src/qcenn_qml/quantum_diffusion_v870.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 32. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V870.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Token-ID features, learned angle tables, masking and decoding. No pretrained LM forward.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Token register with host scheduling. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Synthetic English sentences, Dolly open QA. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V870.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.7
qcenn generate --model qcenn-v8.7 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.7`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v870.sh verify` |
| generate | `bash scripts/v870.sh generate` |
| evaluate | `bash scripts/v870.sh evaluate` |
| train | `bash scripts/v870.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V870.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-077](../../results/ledger.md#exp-077) | dephased-s870 | novel 33/48, rephrased 38/45, transfer 28/48, dolly 0/64 | archived-checksummed | — |
| [exp-078](../../results/ledger.md#exp-078) | dephased-s871 | novel 30/48, rephrased 43/45, transfer 33/48, dolly 0/64 | archived-checksummed | — |
| [exp-079](../../results/ledger.md#exp-079) | dephased-s872 | novel 31/48, rephrased 44/45, transfer 35/48, dolly 0/64 | archived-checksummed | — |
| [exp-080](../../results/ledger.md#exp-080) | direct-s870 | novel 28/48, rephrased 33/45, transfer 28/48, dolly 0/64 | archived-checksummed | — |
| [exp-081](../../results/ledger.md#exp-081) | direct-s871 | novel 29/48, rephrased 34/45, transfer 30/48, dolly 0/64 | archived-checksummed | — |
| [exp-082](../../results/ledger.md#exp-082) | direct-s872 | novel 28/48, rephrased 35/45, transfer 31/48, dolly 0/64 | archived-checksummed | — |
| [exp-083](../../results/ledger.md#exp-083) | quantum-s870 | novel 33/48, rephrased 42/45, transfer 32/48, dolly 0/64 | archived-checksummed | — |
| [exp-084](../../results/ledger.md#exp-084) | quantum-s871 | novel 31/48, rephrased 42/45, transfer 31/48, dolly 0/64 | archived-checksummed | — |
| [exp-085](../../results/ledger.md#exp-085) | quantum-s872 | novel 32/48, rephrased 42/45, transfer 36/48, dolly 0/64 | archived-checksummed | — |
| [exp-086](../../results/ledger.md#exp-086) | Operator parity | max TV 9.67e-11 over 21 checks | archived-checksummed | PASSED |
| [exp-147](../../results/ledger.md#exp-147) | Separate LRZ parity check | max TV 1.34e-10 over 21 checks | user-reported | — |

## 17. Classical Baseline Comparison

Dephased and direct controls across three seeds. Keep transfer and open QA separate. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Dephased and direct controls across three seeds. Keep transfer and open QA separate. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The selected quantum model ties its dephased control on the combined panel and fails open QA.

## 21. Reproducibility

Regression coverage — [test_qcenn_v870.py](../../../tests/test_qcenn_v870.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

weights.pt, training.json and tokenizer.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V870.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
