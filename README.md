# QCeNN-QML

[![CPU tests](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/ci.yml)
[![QCeNN-Laya software DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25073044-blue)](https://doi.org/10.5281/zenodo.25073044)

**Quantum Cellular Neural Networks for machine learning**

Vahid Tavakkoli · Kabeh Mohsenzadegan

QCeNN-QML studies how small quantum circuits store information, classify inputs and contribute to language models. Each experiment identifies the work done by the circuit and the classical host. The results below come from CPU simulation. They establish neither physical QPU performance nor quantum advantage.

[Research catalog](docs/README.md) · [Results and sources](docs/results/ledger.md) · [Architecture](docs/architecture/atlas.md) · [Installation](docs/getting-started/setup.md) · [Migration guide](docs/development/migration-guide.md)

<a id="8-getting-started"></a>
<a id="quick-start-qwen35"></a>

## Run a decision locally

The checkout includes frozen Typed Decisions checkpoints. With Python 3.12, run the following from the repository root. Once the dependencies are installed, this example works offline.

```bash
python3.12 -m venv .venv-qcenn
source .venv-qcenn/bin/activate
python -m pip install -e '.[test,accelerated]'
python laya-v090/predict.py laya-v090/example.json --root laya-v090/verified --width 7
```

Inspect `prediction` and the per-label `counts`. Each decision uses 4,096 simulated shots. A tied maximum returns `null`. Change the workflow, question and state using the [supported schemas](laya-v090/schemas.json).

For a Python application, use the [Router quick start](docs/getting-started/laya.md). It covers local customer-service decisions, AG News and Banking77. The Router maps supported questions to fixed checkpoints. It cannot answer arbitrary prompts or generate free text.

<a id="reported-exploratory-results"></a>

## QCeNN-Laya results

| Task | Evaluation | 6 qubits | 7 qubits | 8 qubits |
|---|---|---:|---:|---:|
| [Typed Decisions](laya-v090/reference/metrics.csv) | 2,000 synthetic decisions, soft targets | 70.75% | **72.85%** | 72.75% |
| [AG News](laya-bench/TEXT.md) | Original 400 / additional 400 | — | 82.25% / 85.75% | 82.25% / 84.25% |
| [Banking77](laya-bench/TEXT8.md) | Original 400 / additional 400 | — | 62.75% / 64.25% | 69.25% / 70.25% |

**Typed Decisions.** Seven qubits gave 1,457 correct answers, two more than eight. The [paired 95% case bootstrap interval](laya-v090/verified/paired.csv) for the difference spans −1.35 to +1.50 percentage points. Seven qubits used 50.4% fewer mean logical CX gates. The [same-feature ridge control](laya-v090/verified/w7/results/summary.csv) scored 73.20%.

**Text classification.** The eight-qubit Banking77 model gained 6.50 and 6.00 percentage points on the two samples. AG News was unchanged on the first and down 1.50 points on the second. Feature dimensions also increased from 127 to 255. AG News used a classical TF-IDF/SVD encoder of 68.4 MB at seven qubits and 129.8 MB at eight. Banking77 used signed hashing. These exploratory scores include shot noise and use separate task-specific fits. See the [width comparison](laya-bench/TEXT8.md) for resource counts and ideal probabilities.

<a id="research-overview"></a>
<a id="qcenn-24-hybrid-architecture"></a>
<a id="measured-quantum-research"></a>

## Explore the experiments

| Research area | Start here | What to check |
|---|---|---|
| Memory and classification | [MNIST](docs/ACCURACY_AND_REPLACEMENT.md) · [Recurrent memory](docs/RECURRENT_MNIST.md) | Retrieval, rejection rates and reset controls |
| Attention | [QCeNN-24](docs/QWEN35_HYBRID.md) · [QCoherent](docs/QWEN35_QCOHERENT.md) | Replaced operators and retained classical components |
| QCeNN-32 | [Precision study](docs/QCENN32_V56.md) · [Streaming](docs/models/qcenn32/qcenn32-v6.3.9.md) | Width, shot budgets and failed quality gates |
| Structured decisions | [Visibility](docs/benchmarks/laya-visibility.md) · [V0.8 pilot](docs/benchmarks/laya-v0.8.md) · [Fixed circuits](laya-v090/README.md) | Teacher agreement, benchmark accuracy and calibration |
| Language modeling | [Distillation](docs/QCeNN_V650.md) · [Sequence core](docs/QCeNN_V700.md) | Token loss and vocabulary readout |
| Generation | [V8.7](docs/QCeNN_V870.md) · [V8.8](docs/QCeNN_V880.md) · [V8.9](qd-tests/README.md) | Bounded tasks, language-model dependencies and external QA failures |

Use the installed CLI to inspect a study or run the small associative memory example with an included corpus.

```bash
qcenn list-models --family D
qcenn describe --model laya-text
qcenn generate --model smol-memory --corpus-file tests/fixtures/quantum_sequence.txt \
  --prompt cat --new-tokens 2 --shots 128 --output-dir "$(mktemp -d)"
```

The last command samples a tiny corpus memory. See the [comparison matrix](docs/models/comparison.md) for model scope and the [benchmark protocols](docs/benchmarks/protocols.md) for evaluation rules.

## Repository layout

| Location | Contents |
|---|---|
| [src/qcenn_qml](src/qcenn_qml) · [configs](configs) | Python implementations, CLI and model registry |
| [scripts](scripts) · [experiments](experiments) · [examples](examples) | Individual studies, launchers and example inputs |
| [laya-v090](laya-v090) · [laya-bench](laya-bench) | Frozen decision circuits and text benchmark code |
| [qcenn_laya_hf_update](qcenn_laya_hf_update) · [packages](packages) | Router 1.1 and the separately versioned legacy CLI |
| [qd-tests](qd-tests) | QDiffusion verification and its standalone launcher |
| [results](results) · [evidence](evidence) | Reviewed summaries, source hashes and retained records |
| [tools](tools) · [tests](tests) · [workflows](.github/workflows) | Catalog generation, integrity checks and continuous integration |

For larger runs, review the [compute guide](docs/infrastructure/lrz.md), [evidence policy](docs/reproducibility/evidence.md) and [distribution instructions](docs/deployment/distribution.md). Keep generated runs out of Git. Run `python tools/validate_research.py` to check metadata, links and generated pages.

<a id="license-attribution-and-commercial-use"></a>

## Attribution and use

QCeNN-QML — Vahid Tavakkoli (2026)
<https://github.com/vtavakkoli/QCeNN-QML>

The [license](LICENSE) permits non-commercial use with attribution and requires [citation](CITATION.cff) for public research. Commercial use requires a separate paid written license. Previously granted MIT permissions remain applicable to earlier copies. See [NOTICE](NOTICE.md) for upstream obligations, including QCeNN-MI.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md) · [Roadmap](ROADMAP.md)
