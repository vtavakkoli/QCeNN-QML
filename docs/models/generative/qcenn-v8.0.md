# Quantum next-token readout · qcenn-v8.0

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Eliminate the dense output head using an excluded binary prefix. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can eliminate the dense output head using an excluded binary prefix under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — [qcenn-v8.1](../../../docs/models/generative/qcenn-v8.1.md).

## 5. Mathematical Foundations

$$
3\cdot 2^{14}=49152
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V800.md).

## 6. Architecture

**Autoregressive token register** · [quantum_token_v800.py](../../../src/qcenn_qml/quantum_token_v800.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 16. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V800.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Embedding lookup, angle compilation and autoregressive feedback.

Runtime — No pretrained runtime backbone specified. Teacher — No teacher specified.

## 9. Training Methodology

Next-token NLL with exact probabilities.

## 10. Inference and Generation

Host-loop token measurement. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Definitions, Dolly, PIQA. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V800.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.0
qcenn generate --model qcenn-v8.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · fast50 · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn_v800.py` |
| generate | `bash scripts/v800.sh exact` |
| evaluate | `bash scripts/v800.sh fast50` |
| train | `bash scripts/v800.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V800.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-066](../../results/ledger.md#exp-066) | Mean answer token likelihood | seed 12345, rolling_context 48, correct 26 | archived-checksummed | — |
| [exp-149](../../results/ledger.md#exp-149) | Definitions · short training | steps 512, validation_nll 0.107, mean_reference_probability 0.242 | historical | — |
| [exp-150](../../results/ledger.md#exp-150) | Definitions · cosine decay | steps 2048, validation_nll 0.06, mean_reference_probability 0.382 | historical | — |
| [exp-151](../../results/ledger.md#exp-151) | Qubit definition · 4096 shots per position | depth_min 17130, depth_max 20991, compile_seconds_approx 4.2 | historical | — |

## 17. Classical Baseline Comparison

Compare single shots with mode decoding on identical prompts. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Compare single shots with mode decoding on identical prompts. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Greedy definition recall and sampling a full answer have different probabilities.

## 21. Reproducibility

Regression coverage — [test_qcenn_v800.py](../../../tests/test_qcenn_v800.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V800.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
