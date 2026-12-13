# Latent recurrent student · qcenn32-v6.3.2

[Model index](../../README.md) / QCeNN-32 and arithmetic · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Model two future coarse tokens from a two-token prefix. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Can the proposed representation reduce resource costs while retaining the reference outputs?

## 3. Research Hypothesis

Test whether this design can model two future coarse tokens from a two-token prefix under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn32-v6.2.2](../../../docs/models/qcenn32/qcenn32-v6.2.2.md). Related successors — [qcenn32-v6.3.2-release](../../../docs/models/qcenn32/qcenn32-v6.3.2-release.md), [qcenn32-v6.3.3](../../../docs/models/qcenn32/qcenn32-v6.3.3.md).

## 5. Mathematical Foundations

$$
p(y_1,y_2)=\sum_h p(h)p(y_1\mid h)p(y_2\mid h,y_1)
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCENN32_V632.md).

## 6. Architecture

**Recurrent quantum student** · [qcoherent_student.py](../../../src/qcenn_qml/qcoherent_student.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 30. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCENN32_V632.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host encodes context and optimizes angles. Conditional streaming can rebind observed history.

Runtime — No pretrained runtime backbone specified. Teacher — V6.2.2 offline.

## 9. Training Methodology

Fit exact trajectory probabilities with a classical optimizer.

## 10. Inference and Generation

Two coarse codes. Encoding — 64 codes including OTHER.

## 11. Dataset and Experimental Configuration

WikiText-2. Use the split and selection policy in the [Original protocol](../../../docs/QCENN32_V632.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn32-v6.3.2
qcenn evaluate --model qcenn32-v6.3.2 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn32-v6.3.2`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

language modeling · fast50 · resources.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python -m pytest -q tests/test_qcenn32_v632.py` |
| train | `python scripts/run_qcenn32_v632.py train` |
| evaluate | `python scripts/run_qcenn32_v632.py test` |

Use the [Original protocol](../../../docs/QCENN32_V632.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-007](../../results/ledger.md#exp-007) | Restricted test buckets including OTHER | Bucket NLL 2.4064 | archived-checksummed | QUALITY_PASS |
| [exp-008](../../results/ledger.md#exp-008) | Fast evaluation · denominator includes abstentions | Letters eligible 0/250 | archived-checksummed | COMPLETE_DIAGNOSTIC |
| [exp-217](../../results/ledger.md#exp-217) | Teacher-forced sample | examples 64, shots_per_example 2048, total_shots 1.3107e+05 | archived-checksummed | QUALITY_PASS |

## 17. Classical Baseline Comparison

Unigram and known-code conditional NLL [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.

## 19. Ablation Studies

Control design — Unigram and known-code conditional NLL Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

OTHER pools distinct tokens. Report conditional known-token accuracy.

## 21. Reproducibility

Regression coverage — [test_qcenn32_v632.py](../../../tests/test_qcenn32_v632.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Selected angles NPZ plus config. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-LM-v6.3.2](https://huggingface.co/vtava/QCeNN-LM-v6.3.2/tree/702e46b0cf5405edff4a310dcab855660a826b4f)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCENN32_V632.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
