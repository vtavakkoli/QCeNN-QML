# QCeNN-QML

**Quantum Cellular Neural Networks for Quantum Machine Learning and Generative Intelligence**

Vahid Tavakkoli · Kabeh Mohsenzadegan

[![CPU CI](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml)
[![Package version](https://img.shields.io/badge/package-0.6.1-blue)](pyproject.toml)
[![QCeNN-Laya v1.0.0 DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25073044-blue)](https://doi.org/10.5281/zenodo.25073044)

**[Run a small circuit](#8-getting-started) · [Browse models](docs/README.md) · [Read the evidence](docs/results/ledger.md) · [Run on LRZ](docs/infrastructure/lrz.md)**

[1 Overview](#1-project-overview) · [2 Theory](#2-theoretical-foundations) · [3 Architecture](#3-qcenn-research-architecture) · [4 Families](#4-model-families) · [5 Evolution](#5-model-evolution) · [6 Comparison](#6-model-comparison) · [7 Results](#7-experimental-results) · [8 Setup](#8-getting-started) · [9 HPC](#9-hpc-and-lrz-execution) · [10 Distribution](#10-model-distribution) · [11 Reproducibility](#11-reproducibility) · [12 Structure](#12-repository-structure) · [13 Docs](#13-documentation-index) · [14 Citation](#14-research-publications-and-citations) · [15 Roadmap](#15-research-roadmap) · [16 Team](#16-research-team-and-acknowledgements) · [17 License](#17-contributions-and-licensing)

<a id="research-overview"></a>

## 1. Project Overview

### 1.1 Scientific Vision

Can a small system of interacting quantum cells retain context and make useful decisions? QCeNN-QML tests that question at three scales, from an isolated circuit to a component inside a pretrained decoder and finally to a sequence of token decisions.

### 1.2 Research Objectives

Determine which operations can run as circuits, measure how approximation affects predictions and test whether a quantum component contributes beyond a matched classical alternative. Quantum-first generation targets native token readout without invoking a pretrained language model at inference.

### 1.3 Main Contributions

The repository includes measured memory experiments, reversible arithmetic, teacher-guided decision circuits and generative studies. The [registry](configs/model-registry.json) connects each architecture to code, controls, validation and known failures.

### 1.4 Current Research Status

**Simulator research.** The V8.7 model reproduced a controlled sentence and its operator checks passed. It scored 0/64 exact on an external open-QA probe. V8.8 uses Qwen for language ability. The two V8.9 designs investigate different responses to this limitation. No physical-QPU validation or quantum advantage is established.

## 2. Theoretical Foundations

### 2.1 Quantum Cellular Neural Networks

A cell carries a local state. Controlled operations couple cells or expose a retained state to successive inputs. The architecture determines which variables remain quantum between operations.

### 2.2 Quantum Recurrent Memory

The [collision model](docs/RECURRENT_MNIST.md) couples retained wires to an input environment and traces out the environment. The [index memory](docs/QUANTUM_CORE.md) instead conditions retrieval on successive overlap tests. Report postselection acceptance with conditional accuracy.

### 2.3 Quantum Attention and Transformer Replacement

An attention intervention can replace a similarity, a normalized probability, a value aggregate or a complete toy block. The [measured operator protocol](docs/QWEN35_MEASURED.md) specifies how classical preparation and readout enter the computation.

### 2.4 Reversible and Quantized Quantum Arithmetic

Fixed-point encodings make finite-register arithmetic explicit. Gates, scratch space, rounding, saturation or overflow, and uncomputation all enter the cost. [QCoherent](docs/QCOHERENT_V42.md) separates numerical simulation from compiled operator verification.

### 2.5 Quantum Generative Models and Diffusion

V8 models learn conditional token probabilities. A classical schedule masks, reveals and refines positions. The [retired replacement channel](results/benchmarks/2026-10-25/REPORT.md) used an engineered transition and remains historical.

## 3. QCeNN Research Architecture

### 3.1 Overall Platform Architecture

```mermaid
flowchart TD
  R[Registry and original protocols] --> C[CLI or native study launcher]
  C --> M[Model and fixed dataset split]
  M --> T[Classical fitting or frozen loading]
  T --> X[Exact contraction]
  T --> A[Aer circuit execution]
  T --> B[Classical controls]
  X --> E[Paired evaluation]
  A --> E
  B --> E
  E --> D[Reports and provenance]
```

### 3.2 Quantum and Classical Component Boundaries

Check the [architecture atlas](docs/architecture/atlas.md) for what runs at each token. Classical state preparation, parameter optimization and decoding still consume resources in quantum-first experiments.

### 3.3 Execution Backends

Analytical contraction computes a distribution. Aer runs a circuit using a configured simulator such as MPS. Finite-shot results have sampling error. Measurements in this repository refer to simulated circuits unless an independent hardware record exists.

### 3.4 Training and Inference Lifecycle

Freeze splits, fit on training data, select on validation, save hashes, verify operators, then score held-out examples. Preserve failed trials. Test examples inspected during development become exploratory.

## 4. Model Families

### 4.1 Quantum Memory and Classification

[Image studies](docs/ACCURACY_AND_REPLACEMENT.md) contrast exemplar, banked and recurrent memory. [Text retrieval](docs/models/memory/sequence-memory.md) stores raw context windows.

<a id="qcenn-24-hybrid-architecture"></a>

### 4.2 QCeNN-24 and Quantum Attention

[QCeNN-24](docs/QWEN35_HYBRID.md) targets six full-attention cores and 18 DeltaNet mixers. Compare [QSV-X](docs/QWEN35_FINAL.md), [QFull](docs/QWEN35_QFULL.md) and [QMemory](docs/QWEN35_QMEMORY.md) by operator coverage.

### 4.3 QCoherent

[Reversible decoder studies](docs/QWEN35_QCOHERENT.md) trace finite arithmetic from numerical calibration to bounded coherent generation.

### 4.4 QCeNN-32

[Precision](docs/QCENN32_V56.md), [integer accumulation](docs/QCENN32_V60.md) and [streaming](docs/models/qcenn32/qcenn32-v6.3.9.md) use different budgets. The family name does not fix every circuit width.

### 4.5 QCeNN-Laya

[QCeNN-Laya V0.8](docs/LAYA_V080.md) adds structured input features, matched nonlinear controls and a training-only pilot. Run `bash experiments/run_laya_v080_lrz.sh` inside the 320-CPU, eight-GPU allocation.

The [visibility study guide](docs/LAYA_VISIBILITY.md) includes the eight-GPU LRZ launcher and FastEval archive audit.

[Typed decisions](docs/QCeNN_LAYA_V060.md), [multiple choice](docs/LAYA_FAST50_LRZ.md) and [fixed-gate decisions](docs/LAYA_QUANTUM_CORE.md) have distinct outputs and teacher controls.

### 4.6 Quantum Language Models

Follow [decoder distillation](docs/QCeNN_V650.md), [sequence cores](docs/QCeNN_V700.md) and [MLP conversion](docs/QCeNN_V720.md). A classical vocabulary head can remain even when a circuit computes the recurrent state.

### 4.7 Quantum Diffusion and Generative Models

[V8.0](docs/QCeNN_V800.md) introduces token readout. [V8.5](docs/QCeNN_V850.md) tests composition. V8.6 has both a [sequential denoiser](docs/QCeNN_V860.md) and a [bounded specialist](docs/QCeNN_V860_Sentences.md). [V8.7](docs/QCeNN_V870.md) exposes the full 49,152-token alphabet. [V8.8](docs/QCeNN_V880.md) reranks Qwen proposals.

### 4.8 Latest V8.9 Research Directions

| Path | Runtime dependency | Quantum scope |
|---|---|---|
| [Hybrid](docs/QCeNN_V890.md) | SmolLM2-135M-Instruct, projections and LM head | Blend 4- or 6-qubit branch outputs with the existing MLP |
| [Quantum-first](docs/QCeNN_V890_QUANTUM_FIRST.md) | Tokenization, frozen features, angle preparation and host schedule | 8 memory + 4 context + 4 diffusion + 16 readout wires per position |

## 5. Model Evolution

Arrows show selected research relationships. Independent roots represent distinct questions.

```mermaid
flowchart TD
  A[Memory] --> A1[Collision and index designs]
  B[Token mixer studies] --> B1[QCeNN-24 variants]
  B --> B2[QCoherent]
  B2 --> C[Quantized and streaming arithmetic]
  D[Laya decisions] --> D1[Typed students and fixed core]
  E[Language modeling] --> E1[Sequence core and MLP studies]
  F[Token readout] --> F1[Learned masked generation]
  F1 --> F2[V8.7 full vocabulary]
  F2 --> F3[V8.8 reranking]
  F2 --> F4[V8.9 quantum-first]
  E1 --> H[V8.9 hybrid]
```

## 6. Model Comparison

The [full comparison matrix](docs/models/comparison.md) lists width, circuit scope, classical dependencies, execution, generation, validation and evidence for each study. Within a family, distinguish operator checks from quality gates.

<a id="reported-exploratory-results"></a>

## 7. Experimental Results

### 7.1 Classification

[Original MNIST smoke](evidence/recurrent-mnist-smoke/README.md) averaged 12.5% for retained memory, 7.5% for reset and 87.5% for classical centroids across two seeds. This is a small execution check. The CI digits proxy is a separate dataset.

### 7.2 Language Modeling

[Partial QSV-X](docs/results/ledger.md#exp-004) reports NLL 3.22583 versus native 3.66937 over 8,128 WikiText predictions in classical expectation mode. The report lists zero measured circuits.

### 7.3 Reasoning and FastEval-50

[Laya CPU](docs/results/ledger.md#exp-015) scored 70/300 quantum, 66/300 matched classical and 84/300 teacher. [V8.8](docs/QCeNN_V880.md) uses seven tasks and Qwen. Compare only within each row below. The Hub and compact archive use different quantum checkpoints.

![Qwen and hybrid correct counts by checkpoint and protocol](docs/results/paired.svg)

### 7.4 Sentence Generation

[Bounded V8.6](docs/results/ledger.md#exp-076) achieved 46/48 novel and 45/45 rephrased sentences at 256 Aer shots. [V8.7](docs/QCeNN_V870.md) achieved 75/93 across those panels with unrestricted mode decoding, tying its selected dephased control. All nine trials missed all 64 external QA references under exact match.

### 7.5 Quantum Resource Consumption

[Seven V5.6 configurations](docs/results/precision.svg) consumed billions of shots on one prediction each. Every configuration failed a quality gate. Width alone understates cost.

### 7.6 Comparison with Classical Reference Models

Use [paired references](docs/benchmarks/references.md) to separate teacher fidelity, task accuracy and the effect of removing a quantum component. Different task lists and score reductions cannot be pooled.

### 7.7 Negative Results and Research Limitations

[V8.5 without copying](docs/results/ledger.md#exp-069) failed its exact gate. The [Laya confirmation](docs/QCeNN_LAYA_V060.md) missed teacher agreement and distribution thresholds. Exact circuit parity alone cannot demonstrate generalization.

<a id="quick-start-qwen35"></a>

## 8. Getting Started

### 8.1 Installation

```bash
python3 -m venv .venv-qcenn
source .venv-qcenn/bin/activate
python -m pip install -e '.[test,accelerated]'
```

### 8.2 Environment Setup

```bash
export PY="$PWD/.venv-qcenn/bin/python"
export PYTHONPATH=src:scripts:examples
qcenn list-models --family F
qcenn describe --model qcenn-v8.9-quantum-first
```

### 8.3 Quick Inference

This small Aer example uses an included text fixture and requires no checkpoint.

```bash
qcenn generate --model smol-memory --corpus-file tests/fixtures/quantum_sequence.txt \
  --prompt cat --new-tokens 2 --shots 128 --output-dir "$(mktemp -d)"
```

For the controlled sentence demo, use [V8.7 setup](docs/QCeNN_V870.md). For Qwen-guided answers, use [V8.8 setup](docs/QCeNN_V880.md). See [optional dependencies](docs/getting-started/setup.md).

### 8.4 Training

Preview the native command with `qcenn train --model qcenn-v8.7 --mode quantum --seed 870 --dry-run`. Prepare the required tokenizer and select a fresh output directory before running it.

### 8.5 Benchmarking

```bash
qcenn verify --model mnist-exemplar
qcenn evaluate --model qcenn-v8.8 --benchmark fast50 --scoring letter --dry-run
```

<a id="measured-quantum-research"></a>

## 9. HPC and LRZ Execution

### 9.1 CPU Execution

Start with one BLAS thread per worker. Follow the [allocation checklist](docs/infrastructure/lrz.md).

### 9.2 GPU-Accelerated Training

Check device visibility, driver and framework compatibility. Qualify circuit simulation separately from tensor training.

### 9.3 Multi-GPU Execution

Use [distributed training](docs/QCeNN_V800.md) or [separate leased trials](docs/QCeNN_V890_QUANTUM_FIRST.md#lrz) as required by the study.

### 9.4 Qiskit Aer and MPS Simulation

Keep [backend qualification and memory guards](docs/ACCELERATED_RUNS.md) active. MPS runtime depends on entanglement.

### 9.5 LRZ Qaptiva and qlm2

Confirm allocation and backend before launch. The documented eight-A30 qlm2 campaign is a resource example. Access to an HPC environment does not establish hardware quantum execution.

Run the [V8.9 QCeNN-QDiffusion paper experiments](qd-tests/README.md) directly from a checkout with the QCeNN environment. The offline checks and smoke test are separate from the 40-fit GPU study.

```bash
python3 setup_qdiffusion.py check
python3 setup_qdiffusion.py smoke
```

For an existing paper checkpoint, the [Linked seed 890 statevector guide](qd-tests/README.md#linked-statevector-verification) covers the separate 32-wire CPU Aer check, log monitoring and result validation. No retraining is required.

### 9.6 Experiment Monitoring and Recovery

Check heartbeats, exit codes, frozen manifests and gate status. Use [version-specific recovery](docs/infrastructure/lrz.md) and avoid updating active checkouts.

## 10. Model Distribution

### 10.1 Standalone Models

The [Laya package](packages/qcenn-laya/README.md) requires separately supplied trusted model files. A self-contained V8.8 folder includes a classical proposal generator.

### 10.2 Hugging Face

The [distribution guide](docs/deployment/distribution.md) links six model repositories through pinned model pages and lists offline entry points. The task-specific QCeNN-Laya text experiments and measured seven-/eight-qubit results are documented in [laya-bench/TEXT.md](laya-bench/TEXT.md) and [laya-bench/TEXT8.md](laya-bench/TEXT8.md). Publish checkpoints using the root-level [upload_hf.py](upload_hf.py) with `.venv-qcenn/bin/python`; see [Hugging Face upload instructions](qcenn_laya_hf_update/UPLOAD.md).

### 10.3 Zenodo

[QCeNN-Laya 1.0.0](https://doi.org/10.5281/zenodo.25073044) is the archived software release.

### 10.4 Checkpoint Export and Offline Execution

`qcenn export --model qcenn-v8.8 --dry-run` previews the [local bundle check](docs/QCeNN_V880.md#standalone-export). Publication is separate.

## 11. Reproducibility

Use `python tools/collect_experimental_evidence.py --run-root results/ --output qcenn-evidence.zip` to inventory reports offline. Review the [evidence policy](docs/reproducibility/evidence.md) before sharing.

## 12. Repository Structure

| Location | Responsibility |
|---|---|
| [src](src/qcenn_qml) · [configs](configs) | Model implementations, simulator paths, CLI and registry |
| [scripts](scripts) · [experiments](experiments) · [examples](examples) | Compatible launchers, campaign orchestration and fixtures |
| [results](results) · [evidence](evidence) | Curated summaries, manifests and retained small archives |
| [tools](tools) · [tests](tests) · [CI](.github/workflows) | Collection, rendering and regression checks |
| [packages](packages) · [docs](docs) | Independent distributions and research guides |

## 13. Documentation Index

[All models](docs/README.md) · [Benchmark protocols](docs/benchmarks/protocols.md) · [Migration](docs/development/migration-guide.md) · [Audit](docs/development/repository-audit.md) · [Integration report](docs/development/consolidation-report.md)

## 14. Research Publications and Citations

Cite [the software record](CITATION.cff) when publicly reporting research that materially uses QCeNN-QML. Preserve [separate upstream citations](NOTICE.md) including QCeNN-MI where applicable.

## 15. Research Roadmap

The [roadmap](ROADMAP.md) prioritizes blinded evaluation of native token readout and matched-resource controls.

## 16. Research Team and Acknowledgements

Vahid Tavakkoli and Kabeh Mohsenzadegan are the recorded software authors. See [NOTICE](NOTICE.md) for related research and upstream acknowledgements.

<a id="license-attribution-and-commercial-use"></a>

## 17. Contributions and Licensing

QCeNN-QML — Vahid Tavakkoli (2026)
https://github.com/vtavakkoli/QCeNN-QML

Source-available for non-commercial use under the [custom license](LICENSE). Attribution and public research citation are mandatory. Commercial use requires a separate paid written license. Previously granted MIT permissions remain applicable to those earlier copies. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).
