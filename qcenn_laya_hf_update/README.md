---
license: other
language:
  - en
tags:
  - quantum-computing
  - qiskit
  - classification
  - reproducibility
  - research
datasets:
  - LocalLLaMA/typed-decisions
  - fancyzhx/ag_news
  - PolyAI/banking77
---

# QCeNN-Laya

**Compact quantum decision circuits for fixed-schema decisions and experimental text classification.**

QCeNN-Laya is a research prototype from QCeNN-QML. The archived **1.0.0** release contains fixed quantum gate parameters for Typed Decisions. Separate task-specific experiments extend the approach to English AG News and Banking77 classification using seven- and eight-qubit circuits.

This repository distributes research checkpoints and reproducibility artifacts. It is not a general-purpose language model: it does not generate free text and supports only the task schemas and label sets for which checkpoints have been trained.

> **Execution status:** all results below are Qiskit Aer simulations on classical hardware. No physical quantum processing unit (QPU) result or quantum advantage is claimed.

## 1. QCeNN-Laya 1.0.0 — Typed Decisions

The archived 1.0.0 configuration evaluates 2,000 synthetic Typed Decisions questions. The seven-qubit circuit answered **1,457 of 2,000** questions correctly in CPU simulation.

| Configuration | Accuracy | Match to Laya | Raw ECE | Mean CX gates |
|:--:|--:|--:|--:|--:|
| 6 qubits | 70.75% | 79.20% | 0.2743 | 722.3 |
| 7 qubits | **72.85%** | 79.75% | 0.3063 | 1,467.9 |
| 8 qubits | 72.75% | **80.00%** | 0.2994 | 2,959.1 |

The seven-qubit model's 0.10-percentage-point accuracy lead over the eight-qubit model is not statistically resolved: the paired 95% case-bootstrap interval is −1.35 to +1.50 percentage points. The seven-qubit configuration uses 50.4% fewer logical controlled-X gates than the eight-qubit configuration. A classical ridge classifier using the same seven-qubit features scored 73.20%.

These models were trained using benchmark probabilities. The benchmark uses model-generated labels and has been explored previously. Raw ECE uses 15 equal-width bins. No configuration met both earlier teacher-fidelity criteria.

## 2. Experimental text classification

Two English-language classification tasks were evaluated using task-specific quantum decision circuits. The classical feature encoder is part of the model and must be distributed together with its circuit checkpoint whenever the checkpoint depends on it.

### 2.1 Seven-qubit results

Each reported test column contains 400 examples. The additional 400-example sample is non-overlapping with the original test sample.

| Task | Selected representation | Validation accuracy (ideal) | Original sample (400) | Fresh sample (400) |
|---|---|--:|--:|--:|
| AG News | TF-IDF + unsupervised 127-component SVD | 84.75% | 82.25% (329/400) | **85.75%** (343/400) |
| Banking77 | Revised signed feature hashing | 65.00% | 62.75% (251/400) | **64.25%** (257/400) |

The seven-qubit runner uses 4,096 terminal samples per decision. AG News performance includes classical feature engineering. Banking77 uses the revised compact hashing representation. These text experiments are separate from the original Typed Decisions 1.0.0 checkpoint release.

### 2.2 Eight-qubit results

Original is the original 400-example test sample; Fresh is a separate 400-example sample drawn from the remaining test examples. Ideal full-test accuracy is computed from ideal output distributions over the complete test split, not from finite-shot counts.

| Task | Original sample (400) | Fresh sample (400) | Ideal remaining accuracy | Ideal full-test accuracy |
|---|--:|--:|--:|--:|
| AG News | 82.25% (329/400) | **84.25%** (337/400) | 86.5972% (7,200 examples) | 86.4605% |
| Banking77 | 69.25% (277/400) | **70.25%** (281/400) | 70.9701% (2,680 examples) | 70.8117% |

#### Eight-qubit circuit resources

| Task | Circuit checkpoint | Classical encoder | Depth | CX | RY | RZ | Measurements |
|---|--:|--:|--:|--:|--:|--:|--:|
| AG News | 14,574 B | 129,841,284 B | 6,363 | 3,302 | 2,295 | 1,020 | 8 |
| Banking77 | 161,294 B | none (hashing) | 113,308 | 58,928 | 39,525 | 19,635 | 8 |

On the fresh sample, AG News raw ECE was 0.5628 and temperature-scaled ECE was 0.0754. Banking77 raw ECE was 0.6529 and temperature-scaled ECE was 0.0567. Temperature scaling changes confidence estimates but not predicted classes.

The eight-qubit Banking77 result is 6.00 percentage points above the seven-qubit fresh-sample result. AG News is 1.50 percentage points below its seven-qubit fresh-sample result. These are descriptive paired-sample comparisons; statistical tests and multiple training seeds are still needed.

**This is not a qubit-only ablation.** The input feature dimension also increases from 127 to 255. The eight-qubit AG News encoder is approximately 129.8 MB, so the result includes a larger classical feature representation.

Implementation and protocol: [eight-qubit report](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT8.md), [seven-qubit report](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT.md), [semantic runner](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/semantic.py), [benchmark runner](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/bench.py).

## 3. Architecture and classical/quantum boundary

The text-classification pipeline is hybrid:

1. **Classical text representation.** AG News uses TF-IDF/SVD. Banking77 uses signed feature hashing.
2. **Classical state preparation.** The host transforms the feature vector into a normalized amplitude input and constructs the circuit.
3. **Quantum decision circuit.** The eight-qubit circuit has an amplitude dimension of 256 and 255 input-feature coordinates. Fixed RY, RZ and controlled-X operations implement the learned transformation.
4. **Measurement and decoding.** Terminal measurement counts are aggregated by the host and decoded into a task label.

There is no learned classical prediction head in the reported text-classification path. However, text preprocessing, feature extraction, parameter fitting, circuit construction and output decoding are classical operations. The architecture is therefore a **hybrid classical–quantum model with a quantum decision core**, not a fully quantum end-to-end language system.

## 4. Datasets and evaluation

- **Typed Decisions:** LocalLLaMA/typed-decisions.
- **AG News:** [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news), pinned revision eb185aade064a813bc0b7f42de02595523103ca4.
- **Banking77:** [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), pinned revision 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6.

The text protocol uses seed 411 for the training shuffle and original test sample; the fresh sample uses seed 921. Dataset source records contain file checksums. Per-example JSON files preserve labels, sampled counts and test indices. Each uploaded run includes a manifest with the source commit, dataset revisions, file sizes and SHA-256 hashes.

Ideal-distribution accuracy excludes finite-shot sampling noise; sampled accuracy includes it. Raw ECE and temperature-scaled ECE are distinct. External Jev and routed Laya figures are reference results from different protocols, not controlled baselines.

## 5. Reproduction

### 5.1 Typed Decisions 1.0.0

Use Python 3.12 from the upstream repository root:

~~~bash
python -m pip install -r laya-v090/requirements.txt
cd laya-v090
python predict.py example.json --width 7
python dashboard.py verified reports
bash lrz.sh
~~~

Open reports/evaluation.html. See [LRZ instructions](https://huggingface.co/vtava/QCeNN-Laya/blob/main/laya-v090/LRZ.md), [reference metrics](https://huggingface.co/vtava/QCeNN-Laya/blob/main/laya-v090/reference/metrics.csv) and [method and sources](https://huggingface.co/vtava/QCeNN-Laya/blob/main/laya-v090/README.md).

### 5.2 Seven- and eight-qubit text experiments

From the [QCeNN-QML repository](https://github.com/vtavakkoli/QCeNN-QML), use the project environment:

~~~bash
.venv-qcenn/bin/python -m pip install scikit-learn==1.8.0
export LAYA_QUBITS=8  # use 7 for the seven-qubit experiment

OUT="results/text8-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

for TASK in ag bank; do
  .venv-qcenn/bin/python -u laya-bench/semantic.py "$OUT" --task "$TASK"
done
~~~

Set HF_HUB_OFFLINE=1 only if the pinned dataset files are already cached. Use a fresh output directory for each fit. The seven- and eight-qubit checkpoints and encoders are not interchangeable.

### 5.3 Uploading a run

The companion [upload utility](https://github.com/vtavakkoli/QCeNN-QML/tree/main/qcenn_laya_hf_update) validates checkpoint/summary pairs, stages the required encoder and per-example records, and uploads a SHA-256 manifest. It uses .venv-qcenn/bin/python through the supplied launcher. See [upload instructions](https://github.com/vtavakkoli/QCeNN-QML/blob/main/qcenn_laya_hf_update/UPLOAD.md).

## 6. Artifact layout

Each new text run is stored in a versioned folder:

~~~text
text-experiments/
└── 8q/
    └── <run-id>/
        ├── ag.npz
        ├── ag-encoder.npz
        ├── bank-hash.npz
        ├── ag-summary.json
        ├── bank-hash-summary.json
        ├── original/fresh prediction records
        ├── source metadata
        └── manifest.json
~~~

The exact uploaded filenames follow the selected run. Older checkpoints are retained rather than overwritten.

## 7. Scope and limitations

- English-language AG News and Banking77 classification only; no free-text generation.
- The classical encoder materially contributes to AG News performance.
- Banking77's eight-qubit circuit is substantially deeper than AG News.
- Calibration remains imperfect, especially before temperature scaling.
- The width comparison changes feature dimension as well as qubit count.
- All reported circuits were simulated with Qiskit Aer on classical hardware. No physical QPU execution, quantum advantage or general multilingual capability has been established.

## 8. Attribution and use

QCeNN-QML — Vahid Tavakkoli (2026). [Upstream source](https://github.com/vtavakkoli/QCeNN-QML). See [LICENSE](https://huggingface.co/vtava/QCeNN-Laya/tree/main/LICENSE), [NOTICE](https://huggingface.co/vtava/QCeNN-Laya/blob/main/NOTICE.md) and [CITATION.cff](https://huggingface.co/vtava/QCeNN-Laya/blob/main/CITATION.cff). Non-commercial use requires attribution and research citation. Commercial use requires a separate paid written license. Third-party materials retain their own licenses, including the [Apache 2.0 dataset license](https://huggingface.co/vtava/QCeNN-QML/blob/main/laya-v090/Apache-2.0).

The [Laya comparison package](https://pypi.org/project/laya/0.4.14/) provides external Jev and routed Laya figures only. Original Laya weights are not included.
