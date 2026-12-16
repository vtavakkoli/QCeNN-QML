---
license: other
license_name: qcenn-qml-noncommercial
license_link: LICENSE
language:
- en
datasets:
- LocalLLaMA/typed-decisions
tags:
- quantum-computing
- qiskit
- classification
- reproducibility
---
# QCeNN-Laya 0.9.0

A seven-qubit circuit answered **1,457 of 2,000** synthetic Typed Decisions questions correctly in a CPU simulation. This repository contains fixed quantum gate parameters for 20 question schemas per configuration, source code, input snapshots, shot counts and a reproducible evaluation.

## Measured results

| Configuration | Accuracy | Match to Laya | Raw ECE | Mean CX |
|---|---:|---:|---:|---:|
| 6 qubits | 70.75% | 79.20% | 0.2743 | 722.3 |
| 7 qubits | 72.85% | 79.75% | 0.3063 | 1,467.9 |
| 8 qubits | 72.75% | 80.00% | 0.2994 | 2,959.1 |

These three models use benchmark probabilities for training. The seven-qubit advantage over eight was 0.10 percentage points with a paired 95% case bootstrap interval of −1.35 to +1.50. Seven qubits save 50.4% of logical controlled-X gates. A classical ridge classifier with the same seven-qubit features scored 73.20%. The benchmark uses model-generated labels and has been explored previously. Raw ECE uses 15 equal-width bins. No configuration met both earlier teacher-fidelity criteria.

## Run locally

Download the repository and use Python 3.12 from its root.

```bash
python -m pip install -r laya-v090/requirements.txt
cd laya-v090
python predict.py example.json --width 7
python dashboard.py verified reports
bash lrz.sh
```

Open reports/evaluation.html for the saved evaluation. The launcher prints a separate live report location and performs a complete CPU replay. See [LRZ instructions](laya-v090/LRZ.md), [results](laya-v090/reference/metrics.csv) and [method and sources](laya-v090/README.md).

## Scope

Classical feature preparation and offline fitting produce inputs and fixed Householder transformations. After encoding, a circuit of RY, RZ and controlled-X gates performs the learned transformation. The host pools 4,096 terminal samples per decision without postselection. The model requires a supported workflow and question schema. It does not generate free text. These are Qiskit Aer simulation results. No physical QPU benchmark, quantum advantage or general multilingual capability has been established.

The [Laya comparison](https://pypi.org/project/laya/0.4.14/) provides external Jev and routed Laya figures only. The supplied teacher probabilities are for evaluation and a separate small distillation pilot. Original Laya weights are excluded.

## Attribution and use

QCeNN-QML — Vahid Tavakkoli (2026). [Upstream source](https://github.com/vtavakkoli/QCeNN-QML/tree/main/laya-v090). See [LICENSE](LICENSE), [NOTICE](NOTICE.md) and [CITATION.cff](CITATION.cff). Non-commercial use requires attribution and research citation. Commercial use requires a separate paid written license. Third-party materials retain their own licenses, including the [Apache 2.0 dataset license](laya-v090/Apache-2.0).
