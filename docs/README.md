# Research library

[Overview](../README.md) · [Install](getting-started/setup.md) · [Architecture atlas](architecture/atlas.md) · [LRZ](infrastructure/lrz.md)

[Model comparison](models/comparison.md) · [Benchmark protocols](benchmarks/protocols.md) · [Classical controls](benchmarks/references.md) · [Results](results/ledger.md)

[Evidence](reproducibility/evidence.md) · [Distribution](deployment/distribution.md) · [Repository audit](development/repository-audit.md) · [Migration](development/migration-guide.md) · [Consolidation](development/consolidation-report.md)

[QCeNN-Laya quick start](getting-started/laya.md) · [Typed Decisions](../laya-v090/README.md) · [Text benchmarks](../laya-bench/TEXT8.md) · [Structured pilot](benchmarks/laya-v0.8.md)

Generated from the [registry](../configs/model-registry.json). Each model links to its original study instructions. An unlinked result means no record was reconciled in this ledger.

## A · Memory and classification

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [mnist-exemplar](models/memory/mnist-exemplar.md) | Fidelity exemplar classifier | Implemented | Incomplete |
| [mnist-memory](models/memory/mnist-memory.md) | Resident index image memory | Implemented | Measured-simulator-validated |
| [mnist-banks](models/memory/mnist-banks.md) | Balanced image banks | Implemented | Incomplete |
| [mnist-recurrent](models/memory/mnist-recurrent.md) | Local collision classifier | Implemented | Experimentally evaluated |
| [smol-memory](models/memory/smol-memory.md) | Smol-inspired associative memory | Implemented | Measured-simulator-validated |
| [sequence-memory](models/memory/sequence-memory.md) | Coherent sequence memory | Implemented | Incomplete |
| [diffusion-channel](models/memory/diffusion-channel.md) | Retired replacement channel | Deprecated | Experimentally evaluated |
| [diffusion-qrom](models/memory/diffusion-qrom.md) | Retired corpus diffusion | Deprecated | Experimentally evaluated |

## B · Attention and transformer replacement

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [quantum-attention](models/attention/quantum-attention.md) | Signed ternary attention | Implemented | Measured-simulator-validated |
| [transformer-block](models/attention/transformer-block.md) | Coherent two-token block | Implemented | Incomplete |
| [transformer-replacement](models/attention/transformer-replacement.md) | Complete small transformer | Implemented | Incomplete |
| [smol-feasibility](models/attention/smol-feasibility.md) | Smol operator feasibility audit | Implemented | Incomplete |
| [integer-mac](models/attention/integer-mac.md) | Reversible integer MAC | Implemented | Incomplete |
| [qwen-attention](models/attention/qwen-attention.md) | Full attention intervention | Implemented | Incomplete |
| [qwen-softmax](models/attention/qwen-softmax.md) | Fixed-point softmax | Implemented | Incomplete |
| [qwen-values](models/attention/qwen-values.md) | Fused value readout | Implemented | Incomplete |
| [qcenn-1](models/attention/qcenn-1.md) | QCeNN-1 attention ablation | Implemented | Incomplete |
| [qcenn-4](models/attention/qcenn-4.md) | QCeNN-4 attention ablation | Implemented | Incomplete |
| [qcenn-6](models/attention/qcenn-6.md) | QCeNN-6 attention ablation | Implemented | Incomplete |
| [qcenn-6-calibrated](models/attention/qcenn-6-calibrated.md) | Calibrated six-layer intervention | Implemented | Incomplete |
| [qcenn-24](models/attention/qcenn-24.md) | Attention and DeltaNet replacement | Implemented | Incomplete |
| [qcenn-24-measured](models/attention/qcenn-24-measured.md) | Measured overlap replay | Implemented | Incomplete |
| [qcenn-24-extended](models/attention/qcenn-24-extended.md) | Extended operator isolation | Implemented | Experimentally evaluated |
| [qsv-x-v1](models/attention/qsv-x-v1.md) | QCeNN-24 QSV-X V1 | Implemented | Experimentally evaluated |
| [qfull-v2](models/attention/qfull-v2.md) | QFull V2 | Implemented | Experimentally evaluated |
| [qmemory-v3](models/attention/qmemory-v3.md) | QMemory V3 | Implemented | Experimentally evaluated |
| [qcoherent-v4](models/attention/qcoherent-v4.md) | QCoherent V4 | Implemented | Experimentally evaluated |
| [qcoherent-v4.1](models/attention/qcoherent-v4.1.md) | Scale-aware compiler | Implemented | Incomplete |
| [qcoherent-v4.2](models/attention/qcoherent-v4.2.md) | Full-width target | Implemented | Incomplete |
| [qcoherent-v4.3](models/attention/qcoherent-v4.3.md) | Precision sweep | Implemented | Incomplete |

## C · QCeNN-32 and arithmetic

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [qcenn32-v5.0](models/qcenn32/qcenn32-v5.0.md) | QCeNN-32 5.0 · Amplitude memory | Implemented | Incomplete |
| [qcenn32-v5.1](models/qcenn32/qcenn32-v5.1.md) | QCeNN-32 5.1 · Query-dual history | Implemented | Experimentally evaluated |
| [qcenn32-v5.2](models/qcenn32/qcenn32-v5.2.md) | QCeNN-32 5.2 · Shot-aware fitting | Implemented | Experimentally evaluated |
| [qcenn32-v5.3](models/qcenn32/qcenn32-v5.3.md) | QCeNN-32 5.3 · Batched measured decoder | Implemented | Incomplete |
| [qcenn32-v5.4](models/qcenn32/qcenn32-v5.4.md) | QCeNN-32 5.4 · Parallel projections | Implemented | Experimentally evaluated |
| [qcenn32-v5.5](models/qcenn32/qcenn32-v5.5.md) | QCeNN-32 5.5 · Precision isolation | Implemented | Experimentally evaluated |
| [qcenn32-v5.6](models/qcenn32/qcenn32-v5.6.md) | QCeNN-32 5.6 · Targeted precision | Implemented | Quality gate failed |
| [qcenn32-v5.7](models/qcenn32/qcenn32-v5.7.md) | QCeNN-32 5.7 · Variance bounds | Implemented | Experimentally evaluated |
| [qcenn32-v5.8](models/qcenn32/qcenn32-v5.8.md) | QCeNN-32 5.8 · Shot allocation | Implemented | Experimentally evaluated |
| [qcenn32-v5.9](models/qcenn32/qcenn32-v5.9.md) | QCeNN-32 5.9 · Progressive decoder gates | Implemented | Incomplete |
| [qcenn32-v6.0](models/qcenn32/qcenn32-v6.0.md) | QCeNN-32 6.0 · Integer hybrid | Implemented | Experimentally evaluated |
| [qcenn32-v6.1](models/qcenn32/qcenn32-v6.1.md) | QCeNN-32 6.1 · Layerwise conversion | Implemented | Experimentally evaluated |
| [qcenn32-v6.2](models/qcenn32/qcenn32-v6.2.md) | QCeNN-32 6.2 · Scheduled joint distillation | Implemented | Incomplete |
| [qcenn32-v6.2.1](models/qcenn32/qcenn32-v6.2.1.md) | QCeNN-32 6.2.1 · Guarded learning-rate sweep | Implemented | Experimentally evaluated |
| [qcenn32-v6.2.2](models/qcenn32/qcenn32-v6.2.2.md) | QCeNN-32 6.2.2 · Warm-start refinement | Implemented | Incomplete |
| [qcenn32-v6.3-nll](models/qcenn32/qcenn32-v6.3-nll.md) | QCeNN-32 6.3 · Task NLL profiles | Implemented | Incomplete |
| [qcenn32-v5.7-integer](models/qcenn32/qcenn32-v5.7-integer.md) | Reversible dot tile | Implemented | Incomplete |
| [qcenn32-v6.0-accumulator](models/qcenn32/qcenn32-v6.0-accumulator.md) | Direct integer accumulation | Implemented | Incomplete |
| [qcenn32-v6.0-release](models/qcenn32/qcenn32-v6.0-release.md) | Final model qualification | Implemented | Incomplete |
| [qcenn32-v6.3-coherent](models/qcenn32/qcenn32-v6.3-coherent.md) | Terminal-only compilation | Implemented | Incomplete |
| [qcenn32-v6.3.1](models/qcenn32/qcenn32-v6.3.1.md) | Pebbled reversible compilation | Implemented | Experimentally evaluated |
| [qcenn32-v6.3.2](models/qcenn32/qcenn32-v6.3.2.md) | Latent recurrent student | Implemented | Experimentally evaluated |
| [qcenn32-v6.3.2-release](models/qcenn32/qcenn32-v6.3.2-release.md) | Frozen student evaluation | Implemented | Quality gate passed |
| [qcenn32-v6.3.3](models/qcenn32/qcenn32-v6.3.3.md) | Coherent byte pair | Implemented | Incomplete |
| [qcenn32-v6.3.4](models/qcenn32/qcenn32-v6.3.4.md) | Adaptive byte model | Implemented | Incomplete |
| [qcenn32-v6.3.5](models/qcenn32/qcenn32-v6.3.5.md) | Long-context stream | Implemented | Incomplete |
| [qcenn32-v6.3.6](models/qcenn32/qcenn32-v6.3.6.md) | Streaming recovery protocol | Implemented | Incomplete |
| [qcenn32-v6.3.7](models/qcenn32/qcenn32-v6.3.7.md) | Segmented stream | Implemented | Incomplete |
| [qcenn32-v6.3.8](models/qcenn32/qcenn32-v6.3.8.md) | Prior-bound streaming | Implemented | Incomplete |
| [qcenn32-v6.3.9](models/qcenn32/qcenn32-v6.3.9.md) | Disjoint adaptive prior | Implemented | Incomplete |

## D · Laya and typed decisions

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [qcenn-laya-v0.4.0](models/laya/qcenn-laya-v0.4.0.md) | Laya typed decisions | Implemented | Incomplete |
| [qcenn-laya-v0.5.0](models/laya/qcenn-laya-v0.5.0.md) | Laya typed revision | Implemented | Incomplete |
| [qcenn-laya-v0.6.0](models/laya/qcenn-laya-v0.6.0.md) | Laya specialist | Implemented | Quality gate failed |
| [laya-fast50](models/laya/laya-fast50.md) | Laya FastEval | Implemented | Measured-simulator-validated |
| [laya-quantum-core](models/laya/laya-quantum-core.md) | Fixed-gate quantum decision core | Implemented | Measured-simulator-validated |
| [qcenn-laya-v1.0.0](models/laya/qcenn-laya-v1.0.0.md) | Laya source distribution | Archived | Smoke-tested |
| [laya-visibility](models/laya/laya-visibility.md) | Laya readout visibility | Implemented | Smoke-tested |
| [qcenn-laya-v0.8.0](models/laya/qcenn-laya-v0.8.0.md) | Structured Laya pilot | Implemented | Smoke-tested |
| [laya-typed-v0.9.0](models/laya/laya-typed-v0.9.0.md) | Fixed Typed Decisions circuits | Implemented | Measured-simulator-validated |
| [laya-text](models/laya/laya-text.md) | AG News and Banking77 classifiers | Implemented | Experimentally evaluated |

## E · Language models

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [qcenn-v6.4](models/language/qcenn-v6.4.md) | Instruct residual | Implemented | Incomplete |
| [qcenn-v6.5](models/language/qcenn-v6.5.md) | Progressive decoder conversion | Implemented | Incomplete |
| [qcenn-v6.6](models/language/qcenn-v6.6.md) | Measured chat policy | Implemented | Incomplete |
| [qcenn-v6.8](models/language/qcenn-v6.8.md) | Full-prefix response tree | Implemented | Experimentally evaluated |
| [qcenn-v7.0](models/language/qcenn-v7.0.md) | Sequence core | Implemented | Experimentally evaluated |
| [qcenn-v7.1](models/language/qcenn-v7.1.md) | Multiscale sequence core | Implemented | Experimentally evaluated |
| [qcenn-v7.2](models/language/qcenn-v7.2.md) | Single MLP substitution | Implemented | Experimentally evaluated |

## F · Generation and diffusion

| ID | Scope | Implementation | Validation |
| --- | --- | --- | --- |
| [qcenn-v8.0](models/generative/qcenn-v8.0.md) | Quantum next-token readout | Implemented | Experimentally evaluated |
| [qcenn-v8.1](models/generative/qcenn-v8.1.md) | Masked block denoiser | Implemented | Incomplete |
| [qcenn-v8.2](models/generative/qcenn-v8.2.md) | Quantum pointer-generator | Implemented | Incomplete |
| [qcenn-v8.3](models/generative/qcenn-v8.3.md) | Position-conditioned diffusion | Implemented | Experimentally evaluated |
| [qcenn-v8.4](models/generative/qcenn-v8.4.md) | Hierarchical vocabulary | Implemented | Incomplete |
| [qcenn-v8.5](models/generative/qcenn-v8.5.md) | Coherent source address | Implemented | Experimentally evaluated |
| [qcenn-v8.6](models/generative/qcenn-v8.6.md) | Recurrent denoiser | Implemented | Incomplete |
| [qcenn-v8.6-sentences](models/generative/qcenn-v8.6-sentences.md) | Bounded sentence specialist | Implemented | Measured-simulator-validated |
| [qcenn-v8.7](models/generative/qcenn-v8.7.md) | Four-cell denoiser | Implemented | Measured-simulator-validated |
| [qcenn-v8.8](models/generative/qcenn-v8.8.md) | Qwen-guided reranking | Implemented | Experimentally evaluated |
| [qcenn-v8.9-hybrid](models/generative/qcenn-v8.9-hybrid.md) | Quality-first MLP mixing | Implemented | Incomplete |
| [qcenn-v8.9-quantum-first](models/generative/qcenn-v8.9-quantum-first.md) | Quantum-first token readout | Implemented | Incomplete |
