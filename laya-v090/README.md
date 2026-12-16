# QCeNN-Laya 0.9.0 | Fixed quantum decision circuits

This archived release provides fixed quantum gate parameters for the Typed Decisions benchmark. The checkpoints contain schema-specific sets of fixed rotations represented by Householder vectors. They do not implement a general language model.

## Requirements

Python 3.12 is recommended. Install the dependencies in this directory:

~~~bash
python -m pip install -r requirements.txt
~~~

## Run one prediction

From this directory:

~~~bash
python predict.py example.json --width 7 --qasm compiled.qasm
python predict.py example.json --width 8 --arm hard
~~~

The optional QASM path must be new. Input JSON contains workflow, question and state. See `example.json` and `schemas.json`. Widths 6 and 7 support the soft arm. Width 8 supports soft (default), hard and laya. The output shows sampled counts, predicted label, gate counts and depth. Ties return null. No teacher, trained classical classification head, target probabilities or test files are needed for prediction. The host selects a schema, builds features and loader angles, and pools counts. The decision circuit runs on the Qiskit Aer CPU simulator.

## Reproduce the study

Keep assertions enabled and use a fresh output directory for each replay. From this directory:

~~~bash
sha256sum --quiet -c SHA256SUMS
for w in 6 7 8; do LAYA_QUBITS=$w python checks.py; done
bash run.sh replay
python compare.py replay
python score_legacy.py legacy_new.json
python legacy_comparison.py
python legacy/train_original.py legacy_fit
~~~

The replay script uses three concurrent single-thread CPU workers. Each trains on the designated fit partition, selects using validation, freezes a JSON checkpoint, runs shot-based circuit evaluation, then computes paired bootstrap summaries. No GPU or QPU is required. See `replay/w7/results/summary.csv` and `replay/paired.csv`. Compare with `verified/`. To use another checkpoint root, pass `--root replay` to `predict.py`. Simulator builds and floating-point libraries may affect results.

## Protocol and limitations

- Four workflows, five questions per case. Shuffle each 300-case training partition with NumPy default_rng(411). Use the first 192 cases to fit and the next 48 to select standard models. Score the final 60 per workflow as development (1,200 decisions). The separate official test has 100 cases per workflow (2,000 decisions). Both evaluations have previously been explored in the project.
- Soft uses benchmark probabilities and hard uses the one-hot benchmark label. The Laya pilot uses cached Laya probabilities on 24 fit plus 8 validation cases per workflow. Its lower data budget precludes a matched training-target comparison. The benchmark labels are model-generated. Teacher agreement compares unique modes, while accuracy scores the benchmark label. A tied sampled maximum earns zero credit.
- Workflow-specific numerical indicators and text hashing replace the earlier compressed hash. Validation selects mixing and scaling of the deterministic encoder, ridge penalty and singular-value exponent. The normalized input uses a discrete cosine transform and has 56, 120 or 248 feature slots at widths 6, 7 or 8. Ridge initialization is converted into orthonormal rows and then into fixed Householder reflections. Both the features and the circuit changed from the earlier model; the gain cannot be attributed to the circuit alone.
- A real amplitude loader precedes K fixed reflections. Each reflection uses the inverse of a state preparation, a zero-state phase flip and the forward preparation, up to global phase. The emitted gates are RY, RZ and CX. All wires are measured once at the end. Every measured integer contributes to its class modulo K. No shots are rejected.
- For each model the simulator samples 4,096 shots per decision. Evaluation also saves the premeasurement distribution to verify the circuit against the analytic implementation. This diagnostic and the ridge control never supply the sampled prediction. Bootstrap intervals exclude training variation.
- Model fitting and feature design are classical. The experiment demonstrates a small simulated quantum decision core, with no evidence of a hardware speedup or predictive advantage over ridge.

## Source data and attribution

The benchmark uses [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), revision `fab1839aa329dab5429c3084a62b3e96ba2b3113`, under Apache 2.0. See the included `Apache-2.0` file. Teacher probabilities and external comparison figures are documented in the archived evaluation artifacts. Original Laya weights are not included.

QCeNN-QML — Vahid Tavakkoli (2026). See the [source repository](https://github.com/vtavakkoli/QCeNN-QML), [LICENSE](../LICENSE), [NOTICE](../NOTICE.md) and [CITATION.cff](../CITATION.cff).
