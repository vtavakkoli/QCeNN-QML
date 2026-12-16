---
license: other
license_name: qcenn-qml-noncommercial
license_link: LICENSE
language:
  - en
tags:
  - quantum-computing
  - qiskit
  - text-classification
  - intent-classification
  - reproducibility
  - research
datasets:
  - LocalLLaMA/typed-decisions
  - fancyzhx/ag_news
  - PolyAI/banking77
---

# QCeNN-Laya

**Task-specific quantum decision circuits for structured decisions and English text classification.**

QCeNN-Laya is an experimental research release from [QCeNN-QML](https://github.com/vtavakkoli/QCeNN-QML). It contains fixed circuit checkpoints, their required classical feature encoders, evaluation records and a standalone inference script.

It is **not** a general-purpose language model, does not generate free text and is not directly compatible with the Hugging Face Transformers pipeline. The released text checkpoints classify English AG News topics and Banking77 banking intents. The Typed Decisions checkpoint handles a separate set of fixed question schemas.

> **Execution and evidence:** all reported circuit results were produced with Qiskit Aer simulation on classical CPU hardware. No physical QPU execution or quantum advantage is claimed.

## What is included

| Release | Task | Circuit widths | Files |
|---|---|---:|---|
| Typed Decisions 1.0.0 | 20 fixed question schemas | 6, 7 and 8 qubits | Fixed schema-specific gate parameters and replay artifacts |
| Text classification | AG News (4 classes) | 7 and 8 qubits | Circuit checkpoint plus TF-IDF/SVD encoder |
| Text classification | Banking77 (77 intents) | 7 and 8 qubits | Circuit checkpoint plus signed feature hashing |

The text classifiers are separate task-specific models. Do not mix a checkpoint and encoder from different runs or qubit widths.

## Text-classification results

Each sampled test column below contains 400 examples. The fresh sample is non-overlapping with the original sample.

### Seven-qubit results

| Task | Representation | Validation accuracy (ideal) | Original sample | Fresh sample |
|---|---|---:|---:|---:|
| AG News | TF-IDF + 127-component unsupervised SVD | 84.75% | 82.25% (329/400) | **85.75%** (343/400) |
| Banking77 | Revised signed feature hashing | 65.00% | 62.75% (251/400) | **64.25%** (257/400) |

### Eight-qubit results

| Task | Original sample | Fresh sample | Ideal remaining accuracy | Ideal full-test accuracy |
|---|---:|---:|---:|---:|
| AG News | 82.25% (329/400) | **84.25%** (337/400) | 86.5972% (7,200 examples) | 86.4605% |
| Banking77 | 69.25% (277/400) | **70.25%** (281/400) | 70.9701% (2,680 examples) | 70.8117% |

The eight-qubit Banking77 fresh-sample result is 6.00 percentage points above the seven-qubit result. AG News is 1.50 percentage points below its seven-qubit fresh-sample result. These are descriptive comparisons; paired statistical tests and multiple training seeds are still needed.

**This is not a qubit-only ablation.** The feature dimension also increases from 127 to 255. AG News uses a 129.8 MB unsupervised classical TF-IDF/SVD encoder. Banking77 uses signed feature hashing and no separate encoder file.

### Eight-qubit circuit resources

| Task | Checkpoint size | Encoder size | Circuit depth | CX gates | RY gates | RZ gates | Measurements |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG News | 14,574 B | 129,841,284 B | 6,363 | 3,302 | 2,295 | 1,020 | 8 |
| Banking77 | 161,294 B | none | 113,308 | 58,928 | 39,525 | 19,635 | 8 |

The reported text evaluations use 4,096 terminal samples per decision. Raw and temperature-scaled ECE are different measures; temperature scaling adjusts confidence estimates, not the predicted class. Banking77's eight-qubit circuit is substantially deeper than AG News.

Detailed protocols and per-example results:
- [Seven-qubit experiment](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT.md)
- [Eight-qubit experiment](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT8.md)
- [Benchmark implementation](https://github.com/vtavakkoli/QCeNN-QML/tree/main/laya-bench)

## Run the released text checkpoints

The repository includes `predict_text.py` and `requirements.txt`. This inference
path is self-contained: it downloads no dataset, requires no training and does
not need access to the source-code repository. It runs the fixed decision
circuit with Qiskit Aer on a CPU.

### 1. Create an environment

Python 3.12 is recommended.

Linux or macOS:

~~~bash
mkdir qcenn-laya
cd qcenn-laya
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub==0.36.0
~~~

Windows PowerShell:

~~~powershell
mkdir qcenn-laya
cd qcenn-laya
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install huggingface_hub==0.36.0
~~~

### 2. Download the model files

Choose a run folder under `text-experiments/8q/` in the Files tab. The example
below uses run `text8-20261216-144652`.

~~~python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="vtava/QCeNN-Laya",
    repo_type="model",
    allow_patterns=[
        "predict_text.py",
        "requirements.txt",
        "text-experiments/8q/text8-20261216-144652/*",
    ],
    local_dir=".",
)
~~~

Install the pinned inference dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

### 3. Classify text

AG News:

~~~bash
python predict_text.py --task ag --qubits 8 \
  --model-dir text-experiments/8q/text8-20261216-144652 \
  --text "The government announced a new trade agreement."
~~~

Banking77:

~~~bash
python predict_text.py --task bank --qubits 8 \
  --model-dir text-experiments/8q/text8-20261216-144652 \
  --text "My card was swallowed by the ATM."
~~~

You can pass `--text` more than once or use `--text-file` with one input per
line. The script returns the predicted class ID, sampled confidence, shot
counts and ideal class probabilities. AG News class IDs map to World, Sports,
Business and Sci/Tech. Banking77 returns the original dataset class ID; use
`--labels-json` if you want to supply a list of intent names.

The default is 4,096 shots per input. Use `--shots` and `--seed` to change the
sampling configuration. Predictions are produced by a classical simulator,
not a physical quantum processor.

## Architecture

The text-classification pipeline is hybrid:

1. **Classical text representation.** AG News uses TF-IDF followed by an unsupervised 255-component SVD encoder in the eight-qubit release. Banking77 uses signed word and character-trigram feature hashing.
2. **Classical state preparation.** The host normalizes and maps the feature vector into a 256-amplitude input state.
3. **Quantum decision circuit.** Fixed RY, RZ and controlled-X operations implement the learned transformation on eight simulated qubits.
4. **Measurement and decoding.** The simulator samples terminal measurements; the host aggregates counts into task classes.

There is no learned classical prediction head in the reported text-classification path. Text preprocessing, feature extraction, parameter fitting, state preparation, circuit construction and output decoding are classical. The quantum decision circuit is simulated by Qiskit Aer.

## Reproduce the experiments

To reproduce training and evaluation, use the public source repository:

[QCeNN-QML source code](https://github.com/vtavakkoli/QCeNN-QML)

The text benchmark downloads pinned public Parquet revisions from the dataset repositories and verifies their SHA-256 checksums. No private data, proprietary teacher weights or account credentials are required.

~~~bash
git clone https://github.com/vtavakkoli/QCeNN-QML.git
cd QCeNN-QML
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r laya-bench/requirements-text.txt

export LAYA_QUBITS=8
OUT="results/text8-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python laya-bench/semantic.py "$OUT" --task ag
python laya-bench/semantic.py "$OUT" --task bank
cat "$OUT"/*-summary.json
~~~

On Windows PowerShell, set the width with `$env:LAYA_QUBITS = "8"` and use `python` to run the same Python scripts. Use a new output directory for each training run.

Dataset revisions:
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), revision `eb185aade064a813bc0b7f42de02595523103ca4`.
- [Banking77](https://huggingface.co/datasets/PolyAI/banking77), revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`.
- [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions).

## Typed Decisions 1.0.0

The archived 1.0.0 configuration evaluates 2,000 synthetic Typed Decisions questions. The seven-qubit circuit answered **1,457 of 2,000** questions correctly in CPU simulation.

| Configuration | Accuracy | Match to Laya | Raw ECE | Mean CX gates |
|---|---:|---:|---:|---:|
| 6 qubits | 70.75% | 79.20% | 0.2743 | 722.3 |
| 7 qubits | **72.85%** | 79.75% | 0.3063 | 1,467.9 |
| 8 qubits | 72.75% | **80.00%** | 0.2994 | 2,959.1 |

The seven-qubit accuracy lead over eight qubits is only 0.10 percentage points and is not statistically resolved: the paired 95% case-bootstrap interval is −1.35 to +1.50 percentage points. Seven qubits use 50.4% fewer logical controlled-X gates. A classical ridge classifier using the same seven-qubit features scored 73.20%.

These models were trained using benchmark probabilities. The benchmark labels are model-generated and have been explored previously. Raw ECE uses 15 equal-width bins. No configuration met both earlier teacher-fidelity criteria.

For the Typed Decisions prediction interface and protocol, see the [Typed Decisions source guide](https://github.com/vtavakkoli/QCeNN-QML/tree/main/laya-v090).

## Limitations

- English-only text classification for the two released text tasks; no free-text generation.
- The classical feature encoder materially contributes to AG News performance.
- The seven- versus eight-qubit comparison changes both circuit width and feature dimension.
- Calibration remains imperfect, particularly before temperature scaling.
- Circuit depth and gate counts are logical simulator metrics, not physical hardware costs.
- No physical QPU execution, quantum advantage, general multilingual capability or superiority to classical baselines has been established.

## Attribution and licensing

QCeNN-QML — Vahid Tavakkoli (2026). See the [source repository](https://github.com/vtavakkoli/QCeNN-QML), [LICENSE](LICENSE), [NOTICE](NOTICE.md) and [CITATION.cff](CITATION.cff).

The QCeNN-QML software is distributed under the non-commercial terms in the repository license; commercial use requires a separate written license. Third-party datasets retain their own terms. In particular, consult the AG News and Banking77 dataset cards before redistributing dataset material. Original Laya model weights are not included.

The [Laya comparison package](https://pypi.org/project/laya/0.4.14/) provides external Jev and routed Laya reference figures only; those results use different systems and evaluation protocols.
