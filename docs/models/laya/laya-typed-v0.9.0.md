# Fixed Typed Decisions circuits · laya-typed-v0.9.0

[Model index](../../README.md) / Laya and typed decisions · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Predict a label for one of 20 workflow and question pairs. **Implemented** · Measured-simulator-validated.

## 2. Scientific Motivation

Do valid decisions still track the teacher and ground truth on unseen cases?

## 3. Research Hypothesis

Test whether this design can predict a label for one of 20 workflow and question pairs under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — none recorded. Related successors — none recorded.

## 5. Mathematical Foundations

$$
\hat y=\arg\max_y n_y
$$

Read this relation within the scope of the [Original protocol](../../../laya-v090/README.md).

## 6. Architecture

**Schema-specific Householder reflections** · [model.py](../../../laya-v090/model.py), [circuit.py](../../../laya-v090/circuit.py), [predict.py](../../../laya-v090/predict.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 6, 7, 8. Execution options — Exact simulation and terminal CPU Aer sampling. See the [Original protocol](../../../laya-v090/README.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Workflow indicators, hashing, classical fitting, amplitude preparation and count decoding.

Runtime — No pretrained runtime backbone specified. Teacher — Laya for agreement and a separate small pilot.

## 9. Training Methodology

Fit ridge directions to benchmark probabilities, select on validation and freeze the circuit.

## 10. Inference and Generation

Fixed-schema predictions. Encoding — Workflow features.

## 11. Dataset and Experimental Configuration

Typed Decisions. Use the split and selection policy in the [Original protocol](../../../laya-v090/README.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model laya-typed-v0.9.0
qcenn verify --model laya-typed-v0.9.0 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `laya-typed-v0.9.0`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

accuracy · teacher agreement.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_laya_release.py -k typed` |

Use the [Original protocol](../../../laya-v090/README.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-219](../../results/ledger.md#exp-219) | 6q soft, official split, 4,096 shots per decision | 70.75% (1,415/2,000) | archived-checksummed | Exploratory |
| [exp-220](../../results/ledger.md#exp-220) | 7q soft, official split, 4,096 shots per decision | 72.85% (1,457/2,000) | archived-checksummed | Exploratory |
| [exp-221](../../results/ledger.md#exp-221) | 8q soft, official split, 4,096 shots per decision | 72.75% (1,455/2,000) | archived-checksummed | Exploratory |

## 17. Classical Baseline Comparison

Compare ridge on the same features and paired case bootstrap intervals. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count shots per field and decisions per case. Include legal-label decoding and feature preparation.

## 19. Ablation Studies

Control design — Compare ridge on the same features and paired case bootstrap intervals. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

Synthetic labels and previously inspected tests limit generalization. A tied maximum earns zero credit.

## 21. Reproducibility

Regression coverage — [test_laya_release.py](../../../tests/test_laya_release.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

laya-v090/verified/w{6,7,8}/models/soft.json. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../laya-v090/README.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
