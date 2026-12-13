# Quality-first MLP mixing · qcenn-v8.9-hybrid

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Preserve language quality during partial internal MLP substitution. **Implemented** · Incomplete.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can preserve language quality during partial internal MLP substitution under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — none recorded.

## 5. Mathematical Foundations

$$
y=(1-\alpha)f(x)+\alpha g_\theta(x)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V890.md).

## 6. Architecture

**Hybrid transformer** · [hybrid_v890.py](../../../src/qcenn_qml/hybrid_v890.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 4 or 6 per branch. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V890.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Full pretrained attention, native MLP path, trainable projections and vocabulary head remain.

Runtime — SmolLM2-135M-Instruct. Teacher — SmolLM2-135M-Instruct.

## 9. Training Methodology

Distill the frozen decoder into trainable residual branches with teacher KL.

## 10. Inference and Generation

Requires pretrained decoder. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Dolly, Seven FastEval tasks. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V890.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.9-hybrid
qcenn generate --model qcenn-v8.9-hybrid --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.9-hybrid`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

heldout · fast50 · generation · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v890.sh verify --shots 256` |
| generate | `bash scripts/v890.sh generate` |
| evaluate | `bash scripts/v890.sh fast50` |
| train | `bash scripts/v890.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V890.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Use untouched, matched classical and removed-branch controls with identical prompts. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Use untouched, matched classical and removed-branch controls with identical prompts. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A mixing weight is not a FLOP reduction or a fraction of converted weights.

## 21. Reproducibility

Regression coverage — [test_qcenn_v890.py](../../../tests/test_qcenn_v890.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Run-specific tensor state, tokenizer and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V890.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
