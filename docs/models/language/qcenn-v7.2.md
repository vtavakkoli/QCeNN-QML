# Single MLP substitution · qcenn-v7.2

[Model index](../../README.md) / Language models · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Replace one feed-forward branch using measured parity features. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the converted component preserve token probabilities as the prefix grows?

## 3. Research Hypothesis

Test whether this design can replace one feed-forward branch using measured parity features under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v7.0](../../../docs/models/language/qcenn-v7.0.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
\hat y=B\phi_\theta(Ax)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V720.md).

## 6. Architecture

**Hybrid transformer** · [quantum_mlp_v720.py](../../../src/qcenn_qml/quantum_mlp_v720.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V720.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Original attention, other MLPs, normalization, embeddings and token head execute.

Runtime — SmolLM2-135M-Instruct or Qwen3-4B-Instruct-2507. Teacher — Original MLP for fitting.

## 9. Training Methodology

Reduced-rank ridge projections around seeded angles.

## 10. Inference and Generation

Classical vocabulary head. Encoding — Base-specific BPE.

## 11. Dataset and Experimental Configuration

Dolly, Seven FastEval tasks. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V720.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v7.2
qcenn generate --model qcenn-v7.2 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v7.2`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

fast50 · generation · language modeling.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn_v720.py` |
| generate | `python scripts/run_qcenn_v720.py generate` |
| train | `python scripts/run_qcenn_v720.py fit` |
| evaluate | `python scripts/fast_eval_qcenn_v720.py` |

Use the [Original protocol](../../../docs/QCeNN_V720.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-065](../../results/ledger.md#exp-065) | Validation fidelity | fitted_tokens 6144, delta_nll 0.034128 | archived-checksummed | — |

## 17. Classical Baseline Comparison

Compare native, matched sine features and removed MLP on the same tasks. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count circuit calls per prefix and emitted token, plus any remaining decoder passes.

## 19. Ablation Studies

Control design — Compare native, matched sine features and removed MLP on the same tasks. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Layer selection on small validation sets can overfit.

## 21. Reproducibility

Regression coverage — [test_qcenn_v720.py](../../../tests/test_qcenn_v720.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Fitted MLP projections and base revision. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V720.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
