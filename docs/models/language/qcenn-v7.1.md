# Multiscale sequence core · qcenn-v7.1

[Model index](../../README.md) / Language models · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Combine different history scales before predicting the next token. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the converted component preserve token probabilities as the prefix grows?

## 3. Research Hypothesis

Test whether this design can combine different history scales before predicting the next token under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v7.0](../../../docs/models/language/qcenn-v7.0.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
p=\mathrm{softmax}(W_\mathrm{head}h)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V710.md).

## 6. Architecture

**Hybrid sequence core** · [quantum_core_v700.py](../../../src/qcenn_qml/quantum_core_v700.py), [run_qcenn_v700.py](../../../scripts/run_qcenn_v700.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 24. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V710.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Frozen SmolLM2 embeddings and output head surround a classical adapter and four six-wire cells.

Runtime — SmolLM2-135M-Instruct embedding and head only. Teacher — No teacher specified.

## 9. Training Methodology

Optimize adapter and circuit parameters with exact expectations.

## 10. Inference and Generation

Classical vocabulary head. Encoding — SmolLM2 BPE, 49,152 IDs.

## 11. Dataset and Experimental Configuration

Definitions, chat instructions. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V710.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v7.1
qcenn generate --model qcenn-v7.1 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v7.1`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · language modeling · resources · fast50.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn_v700.py` |
| generate | `bash scripts/v710.sh exact` |
| evaluate | `bash scripts/v710.sh fast50` |
| train | `bash scripts/v710.sh train` |

Use the [Original protocol](../../../docs/QCeNN_V710.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-064](../../results/ledger.md#exp-064) | Single generation trace | steps 15 | archived-checksummed | — |

## 17. Classical Baseline Comparison

Compare exact and finite-shot readouts at the same seed. Separate paraphrases from new topics. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count circuit calls per prefix and emitted token, plus any remaining decoder passes.

## 19. Ablation Studies

Control design — Compare exact and finite-shot readouts at the same seed. Separate paraphrases from new topics. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Definition recall cannot establish topic transfer.

## 21. Reproducibility

Regression coverage — [test_qcenn_v700.py](../../../tests/test_qcenn_v700.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

candidate.pt and training.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V710.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
