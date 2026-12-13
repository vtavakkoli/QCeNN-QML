# Qwen-guided reranking · qcenn-v8.8

[Model index](../../README.md) / Generation and diffusion · [Registry](../../../configs/model-registry.json)

## 1. Executive Summary

Correct mean Qwen scores with bounded masked-token evidence. **Implemented** · Experimentally evaluated.

## 2. Scientific Motivation

Does prompt conditioning improve held-out generation beyond the simplest matched control?

## 3. Research Hypothesis

Test whether this design can correct mean Qwen scores with bounded masked-token evidence under the [comparison protocol](../../benchmarks/references.md).

## 4. Relationship to Previous Models

Predecessors — [qcenn-v8.7](../../../docs/models/generative/qcenn-v8.7.md). Related successors — none recorded.

## 5. Mathematical Foundations

$$
s=q+0.1\tanh(2(e_\mathrm{prompt}-e_\mathrm{blind}))
$$

Read this relation within the scope of the [Original protocol](../../../docs/QCeNN_V880.md).

## 6. Architecture

**Hybrid candidate reranker** · [quantum_diffusion_v880.py](../../../src/qcenn_qml/quantum_diffusion_v880.py), [v880_qwen.py](../../../scripts/v880_qwen.py). [Architecture diagrams](../../architecture/atlas.md).

## 7. Quantum Circuit Design

Logical qubits — 32 per scorer. Execution options — Exact classical contraction / Qiskit Aer. See the [Original protocol](../../../docs/QCeNN_V880.md) for register and operator scope.

## 8. Classical and Quantum Component Boundaries

Qwen generates and scores candidates. The host combines mean scores and selects the winner.

Runtime — Qwen3.5-0.8B. Teacher — No teacher specified.

## 9. Training Methodology

Freeze Qwen and a V8.7 quantum checkpoint. No additional fitting.

## 10. Inference and Generation

Requires Qwen proposals. Encoding — Qwen for proposals and SmolLM2 for scoring.

## 11. Dataset and Experimental Configuration

Seven FastEval tasks, Open prompts. Use the split and selection policy in the [Original protocol](../../../docs/QCeNN_V880.md).

## 12. Installation and Dependencies

[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.

## 13. Local Execution

```bash
qcenn describe --model qcenn-v8.8
qcenn generate --model qcenn-v8.8 --dry-run
```

## 14. LRZ and HPC Execution

[Allocate a fresh run directory](../../infrastructure/lrz.md) for `qcenn-v8.8`. Preserve the runner’s seed and device options.

## 15. Benchmark Commands

fast50 · generation · operator parity.

| Action | Original entry point · append protocol options |
| --- | --- |
| verify | `bash scripts/v880.sh verify` |
| generate | `bash scripts/v880.sh generate` |
| evaluate | `bash scripts/v880.sh fast50` |
| export | `bash scripts/v880.sh check` |

Use the [Original protocol](../../../docs/QCeNN_V880.md) for required paths and arguments. Pytest verifies code only.

## 16. Experimental Results

| Record | Panel | Observed summary | Evidence | Gate or status |
| --- | --- | --- | --- | --- |
| [exp-013](../../results/ledger.md#exp-013) | Hub continuation | qwen 100/350 · hybrid 100/350 | archived-checksummed | — |
| [exp-014](../../results/ledger.md#exp-014) | Hub letter | qwen 130/350 · hybrid 130/350 | archived-checksummed | — |
| [exp-087](../../results/ledger.md#exp-087) | Archive continuation | qwen 100/350 · hybrid 100/350 | archived-checksummed | COMPLETE |
| [exp-088](../../results/ledger.md#exp-088) | Archive letter | qwen 128/350 · hybrid 129/350 | archived-checksummed | COMPLETE |

## 17. Classical Baseline Comparison

Compare Qwen, hybrid, blind and shuffled scores within each scoring mode. [Reference definitions](../../benchmarks/references.md).

## 18. Computational Complexity and Resource Requirements

Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.

## 19. Ablation Studies

Control design — Compare Qwen, hybrid, blind and shuffled scores within each scoring mode. Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.

## 20. Scientific Limitations and Failure Cases

The scorer cannot introduce answers that Qwen never proposed.

## 21. Reproducibility

Regression coverage — [test_qcenn_v880.py](../../../tests/test_qcenn_v880.py), [test_publish_v880.py](../../../tests/test_publish_v880.py). [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).

## 22. Checkpoint Export and Deployment

Two local snapshots, config.json or exported safetensors. [Distribution and offline checks](../../deployment/distribution.md).

## 23. Hugging Face and Zenodo Availability

[vtava/QCeNN-V8.8](https://huggingface.co/vtava/QCeNN-V8.8/tree/e85607efc956fe06af8e7110fcddd6a8043e38a9)

## 24. Future Research Directions

Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.

## 25. References

[Original protocol](../../../docs/QCeNN_V880.md) · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).
