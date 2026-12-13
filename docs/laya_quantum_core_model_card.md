---
license: other
license_name: qcenn-qml-non-commercial-research
license_link: LICENSE
tags:
- quantum-machine-learning
- qiskit
- text-classification
---

# QCeNN-Laya Quantum Core 50

The fixed classical embedding supplies input angles. Trained parameters control quantum gates, and terminal Aer MPS counts determine the answer. Classical optimization fits the gate parameters. The bundle runs inference with the frozen checkpoints and Aer, independent of Laya and benchmark datasets.

## LRZ evaluation

<!-- RESULTS -->

Each task includes its checkpoint, report, and per-item predictions and shot counts. Typed Decisions evaluates every decision in the selected cases. Banking77 uses a hierarchical Laya comparator across 77 labels. These small cohorts measure diagnostic accuracy. The report records the dataset revisions and comparator checkpoint.

## Standalone inference

Run from the downloaded model folder.

```bash
python -m pip install -r requirements.txt
printf '%s\n' '{"state":"The team won the championship on Sunday."}' > input.json
python experiments/launch_laya_quantum_core.py \
  --root . --tasks ag-news --request input.json --shots 1024
```

For Typed Decisions, supply the workflow, question name as `name`, original question object as `question`, and input as `state`. Inference selects the corresponding trained schema.

QCeNN-QML by Vahid Tavakkoli (2026). See the included [license](../LICENSE), [citation](../CITATION.cff), and [source repository](https://github.com/vtavakkoli/QCeNN-QML).
