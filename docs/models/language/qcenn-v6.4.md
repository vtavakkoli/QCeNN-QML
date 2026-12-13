# Instruct residual · qcenn-v6.4

[Model index](../../README.md) / Language models · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Modify final hidden states using a small expectation map. **Implemented** · Incomplete.

## 2. Scientific Motivation

Can the converted component preserve token probabilities as the prefix grows?

## 3. Research Hypothesis

Test whether this design can modify final hidden states using a small expectation map under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — none recorded.

## 5. Mathematical Foundations

$$
h_{out}=h+A_\theta(h)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_INSTRUCT_V640.md).

## 6. Architecture

**Hybrid residual** · [instruct_v640.py](../../../src/qcenn_qml/instruct_v640.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 4 or 6. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_INSTRUCT_V640.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

A pretrained decoder provides hidden states, normalization, attention and the vocabulary head.

Runtime — SmolLM2-135M-Instruct. Teacher — No teacher specified.

## 9. Training Methodology

Classical gradient fitting of a residual adapter.

## 10. Inference and Generation

Backbone dependent. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Instruction splits. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_INSTRUCT_V640.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v6.4
qcenn generate --model qcenn-v6.4 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v6.4`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

fast50 · generation · operator parity · eval.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python scripts/run_qcenn_instruct_v640.py verify` |
| generate | `python scripts/run_qcenn_instruct_v640.py generate` |
| evaluate | `python scripts/run_qcenn_instruct_v640.py eval` |
| train | `python scripts/run_qcenn_instruct_v640.py train` |

Use the [Original protocol](../../../docs/QCeNN_INSTRUCT_V640.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Compare native generation with a matched classical residual on the same prompts. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count circuit calls per prefix and emitted token, plus any remaining decoder passes.

## 19. Ablation Studies

Control design — Compare native generation with a matched classical residual on the same prompts. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

KV cache and all attention layers remain classical.

## 21. Reproducibility

Regression coverage — [test_instruct_v640.py](../../../tests/test_instruct_v640.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Adapter state and pinned base. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_INSTRUCT_V640.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
