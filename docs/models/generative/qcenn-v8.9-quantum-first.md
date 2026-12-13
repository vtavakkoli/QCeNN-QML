# Quantum-first token readout · qcenn-v8.9-quantum-first

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Condition native token rotations on all hidden wires and preceding output digits. **Implemented** · Incomplete.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can condition native token rotations on all hidden wires and preceding output digits under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.7](../../../docs/models/generative/qcenn-v8.7.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
p(y)=\sum_h p(h)p(y_1\mid h)\prod_{k=2}^4p(y_k\mid h,y_{k-1})
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V890_QUANTUM_FIRST.md).

## 6. Architecture

**Masked token circuit** · [quantum_diffusion_v890.py](../../../src/qcenn_qml/quantum_diffusion_v890.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 32. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V890_QUANTUM_FIRST.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen input embeddings, token-local affine preparation, prior, optimization, mask scheduling and simulator execution. No classical LM or dense token head at inference.

Runtime — No pretrained runtime backbone specified. Teacher — SmolLM2-135M-Instruct optional offline distillation.

## 9. Training Methodology

Classical differentiation through exact probabilities on masked slots.

## 10. Inference and Generation

Token register with host scheduling. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Grouped pairs, Dolly instructions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V890_QUANTUM_FIRST.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.9-quantum-first
qcenn generate --model qcenn-v8.9-quantum-first --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.9-quantum-first`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

heldout · fast50 · generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v890_quantum.sh verify --shots 256` |
| generate | `bash scripts/v890_quantum.sh generate` |
| evaluate | `bash scripts/v890_quantum.sh fast50` |
| train | `bash scripts/v890_quantum.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V890_QUANTUM_FIRST.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare linked and independent readouts, prior-only and conditioning controls on identical prompts. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Compare linked and independent readouts, prior-only and conditioning controls on identical prompts. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A 16-wire vocabulary can represent an ID without learning its meaning. No validated open-QA improvement yet.

## 21. Reproducibility

Regression coverage — [test_qcenn_v890_quantum.py](../../../tests/test_qcenn_v890_quantum.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V890_QUANTUM_FIRST.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
