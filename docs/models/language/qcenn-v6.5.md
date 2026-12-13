# Progressive decoder conversion · qcenn-v6.5

[Model index](../../README.md) / Language models · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Match teacher boundaries before terminal vocabulary prediction. **Implemented** · Incomplete.

## 2. Scientific Motivation

Can the converted component preserve token probabilities as the prefix grows?

## 3. Research Hypothesis

Test whether this design can match teacher boundaries before terminal vocabulary prediction under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-24](../../../docs/models/attention/qcenn-24.md). Related successors — [qcenn-v6.6](../../../docs/models/language/qcenn-v6.6.md).

## 5. Mathematical Foundations

$$
W=m+\lceil\log_2 V\rceil+I_\mathrm{boundary}
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V650.md).

## 6. Architecture

**Progressive circuit decoder** · [quantum_decoder_v650.py](../../../src/qcenn_qml/quantum_decoder_v650.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 6 or 8 memory + token bits + boundary flag. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V650.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Host tokenizes, binds prefix rotations and chooses tokens from terminal outcomes.

Runtime — No pretrained runtime backbone specified. Teacher — Trained QCeNN-24 reference.

## 9. Training Methodology

Classical optimization of circuit angles over teacher or response targets.

## 10. Inference and Generation

Host-loop tokens without a pretrained forward. Encoding — Qwen3.5 tokenizer.

## 11. Dataset and Experimental Configuration

Qwen calibration, chat responses. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V650.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v6.5
qcenn generate --model qcenn-v6.5 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v6.5`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

generation · fast50 · operator parity · eval.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `python scripts/run_qcenn_v650.py verify` |
| generate | `python scripts/run_qcenn_v650.py generate` |
| evaluate | `python scripts/run_qcenn_v650.py eval` |
| train | `python scripts/run_qcenn_v650.py train` |
| export | `python scripts/run_qcenn_v650.py export` |

Use the [Original protocol](../../../docs/QCeNN_V650.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

No independent result attached here. Treat any protocol examples as historical until reconciled.

## 17. Classical Baseline Comparison

Match the frozen teacher on the same task and record invalid outputs and abstention. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count circuit calls per prefix and emitted token, plus any remaining decoder passes.

## 19. Ablation Studies

Control design — Match the frozen teacher on the same task and record invalid outputs and abstention. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

A fixed projection loses hidden information.

## 21. Reproducibility

Regression coverage — [test_qcenn_v650.py](../../../tests/test_qcenn_v650.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Decoder state and run report. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

No independently identified release for this identifier.

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V650.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
