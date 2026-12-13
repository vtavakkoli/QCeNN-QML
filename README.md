<div align="center">

# QCeNN-QML

### Quantum Cellular Neural Networks for Quantum Machine Learning & Language Models

**From measured quantum memory and coherent toy transformers to trainable, quantized replacement of pretrained language-model token mixers.**

**Vahid Tavakkoli · Kabeh Mohsenzadegan**

[![CI](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml)
[![Package version](https://img.shields.io/badge/package-0.6.1-blue)](pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Qiskit](https://img.shields.io/badge/Qiskit-circuit%20simulation-6929C4)](https://www.ibm.com/quantum/qiskit)
[![PyTorch](https://img.shields.io/badge/PyTorch-differentiable%20emulation-EE4C2C?logo=pytorch&logoColor=white)](docs/QWEN35_HYBRID.md)
[![Qwen3.5](https://img.shields.io/badge/Qwen3.5-0.8B-615CED)](docs/QWEN35_ATTENTION.md)
[![Research](https://img.shields.io/badge/QCeNN--24-experimental-0D9488)](docs/QWEN35_HYBRID.md)
[![License](https://img.shields.io/badge/license-source%20available%20%7C%20NC-amber)](LICENSE)
[![QCeNN-Laya v1.0.0 DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25073044-blue)](https://doi.org/10.5281/zenodo.25073044)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-2563EB)](CITATION.cff)

[Research overview](#research-overview) · [QCeNN-24](#qcenn-24-hybrid-architecture) · [Results](#reported-exploratory-results) · [Quick start](#quick-start-qwen35) · [Measured circuits](#measured-quantum-research) · [Citation & license](#license-attribution-and-commercial-use)

</div>

---

## Research overview

The V8 research scripts are available together on `main`. Use the guides for each model's checkpoint format and evaluation protocol.

| Model | Launcher | Purpose |
| --- | --- | --- |
| [V8.3](docs/QCeNN_V830.md), [V8.4](docs/QCeNN_V840.md), [V8.5](docs/QCeNN_V850.md) | `scripts/v830.sh`, `scripts/v840.sh`, `scripts/v850.sh` | Composition, instruction learning and reliability |
| [V8.6](docs/QCeNN_V860.md) and [sentence generation](docs/QCeNN_V860_Sentences.md) | `scripts/v860.sh`, `scripts/v860_sentence.sh` | Sequential denoising and bounded English sentences |
| [V8.7](docs/QCeNN_V870.md) | `scripts/v870.sh` | 32-qubit masked diffusion with classical controls |
| [V8.8](docs/QCeNN_V880.md) | `scripts/v880.sh` | Qwen3.5-0.8B proposals, quantum reranking, FastEval-50 and [standalone export](docs/QCeNN_V880.md#standalone-export) |
| [V8.9 hybrid](docs/QCeNN_V890.md) | `scripts/v890.sh` | Partial MLP replacement in SmolLM2 |
| [V8.9 quantum-first](docs/QCeNN_V890_QUANTUM_FIRST.md) | `scripts/v890_quantum.sh` | 32-qubit token circuits with a native vocabulary readout |

[QCeNN V8.0](docs/QCeNN_V800.md) uses classical token embeddings and a coherent 16-qubit circuit through terminal vocabulary measurement. The guide separates single-shot generation, multi-shot counting, and exact diagnostics, with measured results and generalization failures.

[QCeNN V7.0 on LRZ](docs/QCeNN_V700.md#run-on-lrz-from-git) uses a 24-qubit sequence circuit with classical SmolLM2 input and output layers. The guide covers training from Git, loading an existing checkpoint, and comparing ideal and measured generation on eight familiar definitions.

QCeNN-QML investigates quantum cellular neural network (QCeNN) mechanisms for classification, recurrent memory and language-model token mixing. It combines independent circuit experiments with a separate, explicitly classical differentiable research track for adapting pretrained Qwen3.5-0.8B.

| Research track | Mechanism | Evidence / maturity |
| --- | --- | --- |
| Quantum-memory MNIST | Balanced raw-record banks, coherent overlap and measured readout | Simulator experiments; 100% fresh-test accuracy is a target |
| Coherent small transformer | Quantum embeddings, one/two complete three-bit blocks and vocabulary readout | Bounded toy-model circuit tests |
| Quantum attention | Reversible ternary scores and postselected key sampling | Measured simulator circuits; host value aggregation |
| QCeNN-6 | Pretrained Qwen full-attention kernel replacement | Classical probability emulation plus a short measured-circuit experiment |
| QCeNN-24 | Trainable multi-bit full attention and independent gated delta recurrence | Experimental classical implementation; full-model training/evaluation pending |
| Quantum hardware | Physical backend execution of these models | Not demonstrated |

> **Scientific scope:** measured circuit simulation, exact probability emulation, differentiable hybrid training and physical QPU execution are different evidence levels. This repository does not establish quantum advantage, full pretrained model execution on a QPU, or an entirely quantum training pipeline.

## QCeNN-24 hybrid architecture

Qwen3.5-0.8B contains six full-attention and eighteen gated-delta token mixers. QCeNN-24 targets all 24 of those cores while preserving the original pretrained projections, causal convolution, RoPE, output gating, residuals and MLPs. The frozen backbone remains classical.

```mermaid
flowchart TB
    A["Input tokens / frozen embeddings"] --> B["24-layer pretrained Qwen backbone"]
    B --> C["6 full-attention cores"]
    B --> D["18 gated-delta cores"]
    C --> E["QCeNN-A: adaptive signed Q/K quantization"]
    D --> F["QCeNN-Delta: quantized recurrent matrix state"]
    E --> G["Trainable output adapters"]
    F --> G
    G --> H["Frozen remaining decoder operations and LM head"]
    T["Frozen teacher logits"] -. "KL + NLL distillation" .-> G
    classDef native fill:#e8eef8,stroke:#315b9d,color:#172b4d
    classDef proposed fill:#e2f5ef,stroke:#087f67,color:#064e3b
    class A,B,C,D,H,T native
    class E,F,G proposed
```

| QCeNN-A (full attention) | QCeNN-Delta (linear attention) |
| --- | --- |
| Signed 2/3/4/8-bit fake quantization | Independent causal matrix-state recurrence |
| Learned head/feature gains and clipping | Trainable Q/K adapters and quantization |
| Learned head temperatures | Learned decay and write gates |
| Low-rank Q/K and output adapters | Bounded chunked triangular solve and output adapters |

The diagram groups layer types for clarity, not parallel branches in the actual decoder. Both replacements are currently classical computations. The multi-bit score construction, recurrent state storage, triangular solve and adapters have **not** been mapped to measured quantum circuits. See [architecture and experimental protocol](docs/QWEN35_HYBRID.md).

### Training curriculum

| Phase | Replacement scope | Planned steps | Learning rate |
| --- | --- | ---: | --- |
| Full attention | 6 cores | 2,000 | 0.01 → 0.0005 |
| DeltaNet | 18 cores; full replacements enabled | 3,000 | 0.1 → 0.005 (experimental slow cosine) |
| Joint | All 24 cores | 5,000 | 0.0005 |

The default 4-bit/rank-8 design uses AdamW and teacher-student distillation with a frozen backbone. Checkpoints are selected using separate WikiText validation data, never benchmark answers. Early stopping can shorten the budget; convergence is an experimental outcome, not guaranteed.

## Measured QCeNN-24 reference experiment

A separate experimental backend uses signed amplitude-interference circuits for all selected full-attention Q/K and DeltaNet causal Q/K and K/K dot products, keeping the trained 4-bit adapter checkpoint frozen. Host normalization, softmax, value aggregation and recurrence remain classical. Circuit widths are bounded to 10 qubits, actual sampled counts are required, and no measured quality or acceleration claim is made before execution. See [measured reference experiment](docs/QWEN35_MEASURED.md).

## QCoherent V4.2 — full-width numerical target

All 24 text decoder layers, full dimensions/heads/vocabulary, independent streaming fixed-scale numerical evaluation and exact scoped integer MAC circuits. The full quantum lowering remains unimplemented; quantum mode explicitly refuses fallback. See [V4.2 documentation](docs/QCOHERENT_V42.md).

## QCoherent V4.1 — scale-aware arithmetic and workspace recycling

Static per-register calibration, independent floating-slice diagnostics, quality gates, Boolean synthesis and reversible workspace checkpointing. See [V4.1 documentation](docs/QCOHERENT_V41.md). This remains a narrow prototype, not a full pretrained model conversion.

## QCeNN-24-QCoherent V4 — coherent autoregressive proof of concept

A bounded reversible hybrid decoder with DeltaNet, causal attention, MLPs, quantum token selection and in-circuit generation. No intermediate activation measurement or classical hidden-state reconstruction. Synthetic and exact-checkpoint-verified V3 weight-slice experiments are supported; the full pretrained 0.8B decoder is not yet converted. See [V4 documentation](docs/QWEN35_QCOHERENT.md).

## QCeNN-24-QMemory V3 — persistent heralded recurrent registers

V3 extends QFull with a signed amplitude memory representation and one-ancilla block dilation of the Gated DeltaNet affine update. The actual memory remains in the quantum register throughout each measured prefix; readout requires prefix replay and host communication. Classical exact-memory training and matched V1/V2/V3 evaluation, bounded measured memory and optional operator circuits, and standalone export are provided. No claim of fully coherent end-to-end inference or measured results until validation. See [V3 documentation](docs/QWEN35_QMEMORY.md).

## QCeNN-24-QFull text decoder arithmetic conversion

A new pipeline retains original embeddings and extends the actual 24-layer Qwen model with circuit implementations for remaining projections, Conv1D, gating, RoPE application, normalization arithmetic, adapters, residuals and recurrent coefficients. Includes classical instruction/EOS-aware training, matched V1 ablations, scoped measured-circuit validation and standalone export. Classical encoding, measurement aggregation and host recurrent history remain explicit. No completed QFull training/measurement results are claimed yet. See [QFull documentation](docs/QWEN35_QFULL.md).

## Standalone QCeNN-24-QSV-X training and release

A new research pipeline composes all five implemented operator families, trains the frozen-backbone adapter/calibration state with a finite-shot variance surrogate, evaluates paired ablations and benchmarks, executes explicitly scoped Qiskit measurements on the trained candidate, and exports full local model weights plus a verified offline loader and statistics. The fast model is a classical expectation emulator, not a fully quantum LLM. No training or measured results for this new candidate are claimed yet. See [training, evaluation and standalone export](docs/QWEN35_FINAL.md).

## Reported exploratory results

The following values are from a user-reported LRZ simulator study of the **earlier six-full-attention model**, not measurements of the new QCeNN-24 architecture. Exact mode uses classical circuit-probability emulation. The model revision was `2fc06364715b967f1860aea9cf38778875588b17`; WikiText-2 test used 64 sequences of 128 tokens (8,128 next-token predictions per configuration).

| Configuration | Replaced cores | ΔNLL ↓ | Perplexity ↓ | Top-1 agreement ↑ |
| --- | ---: | ---: | ---: | ---: |
| Native Qwen3.5 | 0/24 | 0.00000 | 43.33375 | 100.00% |
| Earlier QCeNN-1 (L11) | 1/24 | 0.01062 | 43.79662 | 93.98% |
| Earlier QCeNN-4 | 4/24 | 0.09619 | 47.70921 | 82.50% |
| Earlier QCeNN-6 | 6/24 | 0.23499 | 54.81275 | 73.98% |
| Earlier QCeNN-6, calibrated | 6/24 | 0.20124 | 52.99337 | 75.23% |
| New QCeNN-24 | 24/24 targeted | Pending | Pending | Pending |

Temperature-only calibration (48 parameters) reduced the excess held-out NLL by approximately 14.4%. Four earlier full-attention replacements passed the exploratory gate (ΔNLL ≤ 0.1 and agreement ≥ 80%); six did not. The new trainable architecture is intended to address this gap.

<details>
<summary><strong>FastEval-50 screening — earlier QCeNN-6</strong></summary>

| Dataset (50 questions) | Native Qwen | Untrained QCeNN-6 | Calibrated QCeNN-6 |
| --- | ---: | ---: | ---: |
| MMLU-Pro | 20% | 14% | 14% |
| PIQA validation | 52% | 52% | 52% |
| MMMLU German | 32% | 24% | 26% |
| GPQA-Diamond | Unavailable | Unavailable | Unavailable |

Zero-shot answer-letter likelihood, not the full official leaderboard protocol. One correct answer changes a dataset's score by two percentage points. GPQA requires authorized access. Results do not demonstrate statistically significant reasoning improvement. The full machine-readable LRZ evidence for these Qwen runs is not archived in this documentation commit.

</details>

<details>
<summary><strong>Measured ternary attention experiment</strong></summary>

An earlier short-context run executed 192 Qiskit Aer circuits across all six full-attention layers at 4,096 shots per circuit (786,432 total shots; approximately 19.48% postselection acceptance; maximum 15 logical qubits). It used one four-token input and classical value aggregation. ΔNLL was 0.54159 over just three predictions, failing the exploratory quality gate. This is measured simulator feasibility evidence, not physical hardware or a large-sample accuracy result.

</details>

## Quick start: Qwen3.5

Use an existing CUDA-enabled environment with compatible PyTorch, Transformers (Qwen3.5 support), Hugging Face Hub, PyArrow and pytest. The LRZ experiments use direct CSV/Parquet ingestion and do not require the `datasets` package. Verify package compatibility before running; the hybrid architecture's full GPU integration is not yet validated.

```bash
git clone https://github.com/vtavakkoli/QCeNN-QML.git
cd QCeNN-QML
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs results

# In the already configured Python environment:
python -m pytest -q tests/test_qwen35_hybrid.py tests/test_qwen35_fast_eval.py
python -u scripts/run_qwen35_hybrid_study.py --gpu 0 --threads 16 --smoke
```

The smoke run is a diagnostic only. Use resources assigned to you.

### One-command training, evaluation and reporting

```bash
nohup python -u scripts/run_qwen35_hybrid_study.py \
  --gpu 0 --threads 16 --bits 4 --rank 8 \
  --full-steps 2000 --delta-steps 3000 --joint-steps 5000 \
  --train-windows 4096 --val-windows 64 --seq-len 128 \
  --lr-start 0.01 --lr-end 0.0005 \
  --delta-lr-start 0.1 --delta-lr-end 0.005 --delta-lr-power 1.5 \
  --patience 0 \
  --limit 50 --lm-test-windows 64 --generate 512 \
  > logs/qwen35-hybrid.log 2>&1 &

tail -f logs/qwen35-hybrid.log
```

The runner verifies floating-point parity before quantized training, selects a validation checkpoint and evaluates native Qwen, previous QCeNN-6, initial hybrid-24, trained full-only, trained delta-only and trained hybrid-24. Benchmark inputs are paired across configurations. GPQA-Diamond requires authorized dataset access (or `--gpqa-csv` with an authorized local file).

```text
results/qwen35-hybrid-TIMESTAMP/
├── status.json
├── REPORT.md
├── summary.json
├── training/
│   ├── report.json
│   ├── initial.pt
│   └── trained.pt
├── evaluation/
│   └── report.json
└── research-results.zip
```

`COMPLETE` means all requested stages and benchmarks completed; `PARTIAL` flags unavailable benchmarks and `FAILED` flags execution errors. The compact ZIP excludes checkpoints by default; `--include-checkpoint` adds the selected adapter checkpoint. Full backbone weights are not exported. See [QCeNN-24](docs/QWEN35_HYBRID.md), [earlier integrated study](docs/QWEN35_FULL_STUDY.md), [FastEval-50](docs/QWEN35_FAST_EVAL.md) and [measured attention](docs/QWEN35_ATTENTION.md).

## Measured quantum research

The established v0.6/v0.6.1 tracks remain available. MNIST is a nonparametric raw-record quantum memory, not neural-weight training. Predictions use measured counts; loading, fixed input encoding, compilation, simulation and decoding are classical. The bounded coherent transformer forward is separate from the hybrid autoregressive host. Diffusion is retired from active launchers, downloads and CI benchmarks; historical implementation and negative evidence remain for reproducibility.

**100% held-out MNIST accuracy is a target, not an achieved or guaranteed result.** Full pretrained Smol weights, quantum neural training, physical QPU runs and quantum advantage remain unimplemented or undemonstrated.

## Install and verify

```bash
python -m pip install -e '.[accelerated,mnist,test]'
python -m pytest -q
```

Original MNIST uses checksummed IDX archives and does not require PyTorch.
The tested simulator is Qiskit 2.6.1 / Aer 0.18.2; see requirements-tested.txt.

## Run the improved experiments

From the project directory, first run the small diagnostic:

```bash
bash scripts/update_and_run_research.sh --smoke --cpu-only
```

Then start a fresh full run:

```bash
mkdir -p results
nohup bash scripts/update_and_run_research.sh \
  > results/research-launch.log 2>&1 < /dev/null &
bash scripts/update_and_run_research.sh --status
```

The updater creates immutable source and isolated environments. Results and
separate per-experiment ZIPs are saved inside the original project's `results/`.
Version 0.6.1 also writes **`archives/analysis.zip`**, the compact file to share
for model review. It keeps reports, measured counts, predictions, splits/seeds,
frozen settings, resources, task receipts and selected raw memory examples.
Large logs, QPY circuit binaries, pretrained weights and redundant caches are
omitted from ZIPs. Original files stay on the host. Each ZIP has a CRC check,
SHA256 sidecar and an included-file/omission manifest; log tails are bounded.
CPU/GPU workers share bounded resources. GPU selection uses the supported Aer
runtime option; actual CUDA qualification is still required on the execution
machine. Unsupported wide circuits remain on CPU MPS.

Run just one track with `--study-only mnist` or `--study-only transformer`.
Direct commands using an already prepared environment:

```bash
.venv-qcenn/bin/python -m qcenn_qml.mnist_study --accuracy-profile \
  --image-batch-size 1 --shot-budgets 4096 16384 65536 \
  --gate-shot-budgets 4096 16384 65536 --validation-per-class 5 \
  --jobs 6 --cpu-budget 6 --output-dir results/mnist-accuracy
.venv-qcenn/bin/python -m qcenn_qml.transformer_replacement \
  --layers 1 2 --measurement-seeds 101 202 303 --shots 1024 \
  --jobs 6 --cpu-budget 6 --output-dir results/transformer-replacement
```

Use fresh output directories and CPU budgets within your allocation. A full run
can take substantially longer than a smoke test. `DONE` means requested work and
archives completed; scientific metrics and target achievement are separate.
Exit 2 means MNIST fit/stability gates blocked testing. Source/configuration
changes require a fresh run; existing evidence is never silently relabeled.

To make a compact export of an existing finished run without rerunning models:

```bash
.venv-qcenn/bin/python -m qcenn_qml.analysis_archive \
  --run-root results/EXISTING_RUN \
  --output results/EXISTING_RUN/archives/analysis.zip
```

Use the current installed environment for this export command. The ZIP is for
analysis, while resuming computation uses the original full run directory.

## MNIST accuracy protocol

- Establish convergence at 10 records, then evaluate 20 and 30 records.
- Compare fixed centering/deskew and class-sum/nearest-record measured readout.
- Grow to 40, 80 and 160 records, in balanced 20-record quantum banks. Each bank
  receives equal shots; rejected shots and every bank's CNOT cost are charged.
- Require 100% measured stored-image retrieval before each candidate's validation,
  and at least 95% measurement agreement. Numeric roundoff does not lower that gate.
- Select on validation only; freeze before evaluating 3,000 reserved fresh test
  images across seeds 42/43/44. Keep k=0 and both equal-shot/equal-CNOT comparisons.

Damping is off by default. Request it explicitly with `--damping-values .05`
for a separate bounded investigation. The accuracy profile uses independently
resumable measurement tasks and a locked, hashed native-QPY compilation cache.
`--growth-memories 4 8` bounds a smaller campaign; values through 64 are supported.
No test-driven tuning or analytic prediction fallback is used.

## Complete small transformer replacement

The new test executes quantum token embeddings, all transformer block operators
(RMSNorm, QKV, RoPE, causal softmax, weighted values, output projection, residuals
and SwiGLU), and quantum vocabulary projection/argmax. One and two complete
blocks are checked against an independent classical reference. All 16 input-token
pairs are sampled in small coherent groups that can run in parallel; separate interference tests
check phase coherence and clean workspace. An explicit hybrid host then checks
two-token autoregressive generation using the same measured forward operation.

This is a four-token, two-context-token, width-two, three-bit, fixed-weight model.
It tests replacement correctness for that declared model. It does not demonstrate
pretrained Smol replacement, useful language quality, or neural training.

See [the detailed v0.6 protocol](docs/ACCURACY_AND_REPLACEMENT.md),
[bounded execution and recovery](docs/ACCELERATED_RUNS.md),
[research rules](AGENTS.md), and [historical instructions](docs/README_V05_ARCHIVE.md).

## Research team and related work

| Research author | Project credit |
| --- | --- |
| **Vahid Tavakkoli** | QCeNN-QML |
| **Kabeh Mohsenzadegan** | QCeNN-QML research credit and QCeNN-MI |

Use [CITATION.cff](CITATION.cff) for the updated software-author record. Preserve the mandatory attribution and citation specified in [LICENSE](LICENSE), including the original legal credit. Authorship credit does not modify copyright ownership or license terms.

Related research: [QCeNN-MI](https://github.com/vtavakkoli/QCeNN-MI) — Vahid Tavakkoli and Kabeh Mohsenzadegan (2026). Its independent license/citation obligations and all third-party rights remain applicable.


## License, attribution, and commercial use

**QCeNN-QML uses a custom source-available license, not an OSI-approved open-source license.** The current code is free for **non-commercial personal, educational, and academic research use**, provided the required attribution is included. **All commercial use requires a separately negotiated and paid written license before use**, including commercial research and development, internal business use, products, APIs, and consulting.

**Mandatory project credit:**

> QCeNN-QML — Vahid Tavakkoli (2026)  
> https://github.com/vtavakkoli/QCeNN-QML

If you publish research, benchmarks, presentations, or reports materially using this repository, you must also cite QCeNN-QML using [CITATION.cff](CITATION.cff). To request a commercial license and pricing, contact the copyright holder through [the GitHub repository](https://github.com/vtavakkoli/QCeNN-QML). No fixed price or automatic payment authorization is offered here.

See [LICENSE](LICENSE) for legally controlling terms, [NOTICE.md](NOTICE.md) for attribution and upstream provenance, and [CITATION.cff](CITATION.cff) for the recommended software citation. Versions previously distributed under MIT retain their original MIT permissions; this change does not retroactively remove them.

## QCeNN-32 V5 (research branch)

Strict <=32-logical-qubit amplitude circuits for a joint DeltaNet head, selected full-width coherent embedding rows, and full-input-width overlap probes. Full coherent LLM conversion remains unresolved. See [V5 scope and commands](docs/QCENN32_V5.md).

## QCeNN-32 V5.1

Signal-normalized hybrid query-dual history readout with actual finite-shot injection and strict circuit/shot budgets. Preserves V5 persistent memory as a separate baseline. See [V5.1 experiment and limitations](docs/QCENN32_V51.md).

## QCeNN-32 V5.2

Shot-aware classical adapter fine-tuning with ideal binomial noise, clean preservation, independent validation and actual sampled checkpoint re-evaluation. See [training protocol](docs/QCENN32_V52.md).

## QCeNN-32 V5.3

Batched sampled experiments for all recurrent heads across test windows, all six full-attention layers, and budget-gated full-model hybrid arithmetic. See [V5.3 experiment protocol and boundaries](docs/QCENN32_V53.md).

## QCeNN-Laya typed decisions

[QCeNN-Laya v0.6.0](docs/QCeNN_LAYA_V060.md) trains and checks a 24–32-qubit circuit student on LRZ. The guide includes the v0.5.0 cache import, measured speed, held-out agreement with Laya and frozen-checkpoint inference.

[LRZ Laya FastEval-50](docs/LAYA_FAST50_LRZ.md) runs the Laya teacher, a 24–32-qubit circuit student and a matched classical student on 50 questions per benchmark. The guide includes the eight-A30 launch command and measured CPU reference results.


### QCeNN-Laya archival release

[QCeNN-Laya 1.0.0](https://github.com/vtavakkoli/QCeNN-QML/releases/tag/qcenn-laya-v1.0.0) · DOI: [10.5281/zenodo.25073044](https://doi.org/10.5281/zenodo.25073044). See [layer construction and experimental evidence](packages/qcenn-laya/docs/EXPERIMENTAL_EVIDENCE.md).
