# QCeNN-Laya v0.6.0 on LRZ

This pilot trains a schema-specific quantum circuit student that returns typed answers for the four official workflows. Each decision uses 24–32 active logical qubits in a single circuit. A binary question uses one output wire and the rest as memory. A 16-label question uses four output wires. The experiment reports measured answer distributions, agreement with the 421M-parameter **Laya Typed-Decisions** checkpoint, benchmark gold scores and wall time by stage. Training is hybrid.

## Run on qlm2

From the repository root in the existing v0.5.0 environment, choose a **new output directory** on each run. The fast path can use a finished v0.5.0 preparation even while its later GPU training is still running. The command checks for `data/manifest.json`, which v0.5.0 publishes last. If preparation is still running, it starts a bounded live pilot on the CPU. Use CPU fitting on a few allocated CPU threads for this path.

```bash
mkdir -p logs
nohup timeout -s INT -k 20s 20m .venv-qcenn/bin/python -u experiments/launch_qcenn_laya_v060.py \
  --prefer-v050-data results/qcenn-laya-v050-full/data --device cpu --threads 4 \
  --qubits 24 --root results/qcenn-laya-v060-fast > logs/laya-v060-fast.log 2>&1 &
tail -f logs/laya-v060-fast.log
```

For strict cache-only execution, use `--v050-data` in place of `--prefer-v050-data`. For an unconditional fresh run, omit both flags. With one free allocated GPU, use `--device cuda:0`. CPU also supports the real teacher. Existing v0.5.0 GPU leases are respected. In addition to NumPy and Qiskit Aer, the pilot needs `threadpoolctl`. A fresh live run requires the Laya Python SDK, datasets, huggingface_hub, PyTorch and access to their public model/data snapshots. A cold download can dominate wall time. Use `--dataset-revision SHA --teacher-revision SHA` to repeat specific live snapshots.

The default selects **64 train, 12 validation and 8 test cases per workflow**. All five answers from a case stay together. For a fresh run only eight train and eight test cases per workflow go through Laya (64 cases total). Predictions are saved atomically per input, keyed by checkpoint revision, dataset revision and SDK version. For other training cases the student fits the benchmark's soft targets. An imported cache uses all available teacher targets on the selected cases. Where both are available, the fitting target is their equal mixture. Validation uses the same target rule. The report lists every split case ID, actual teacher coverage and data source.

Use `--qubits 32` with another output root to run the upper width. The default tests 160 decisions with 1,024 terminal shots each. It also checks up to 12 decisions across workflows and question types using independent CPU Aer MPS simulation. For broader evidence, increase `--test-per-workflow` up to 100 and freeze the choice of width and fitting protocol before that evaluation.

The first 24-qubit CPU pilot matched 103 of 160 held-out Laya answers (64.4%, case-bootstrap interval 56.3–71.9%). The training prior matched 47.5%. Mean teacher TV was 0.186, above the 0.10 gate. Preparation took 365.27 s, fit and freeze 0.082 s, and evaluation 0.599 s. This run used 64 training cases per workflow. [Run and trained checkpoint](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48552473267)

For a separate confirmation, pass `--train-per-workflow 240 --exclude-pilot-cases`. This uses 960 training cases, excludes the original 32 pilot cases before sampling the official test split, and retains the original thresholds. The report lists the excluded IDs. With a completed v0.5.0 cache this fits with Laya targets on all 960 training cases. With fresh data the default teacher budget remains 64 cases.

The 24-qubit confirmation matched 104 of 160 Laya answers (65.0%, case-bootstrap interval 56.9–72.5%). The training prior matched 48.1%. Mean teacher TV was 0.187. The run passed independent Aer checks and finished with `PILOT_QUALITY_FAILED`. CPU timings were 609.52 s for preparation, 0.255 s for fitting and freezing, and 0.713 s for evaluation. All 32 confirmation cases were distinct from the first pilot. [Confirmation report and trained checkpoint](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48554265976)

## Model and interpretation

Each memory wire receives a feature-dependent RY. A CX chain computes each cell's parity. A prefix-controlled RY binds the fitted angle on each output wire and another controlled rotation flips its outcome on odd parity for legal branches. All output measurements are terminal. The feature hash, angle fitting, circuit construction, simulation and label decoding run on conventional hardware. The design has limited entanglement and admits efficient classical simulation. It does not execute Laya's original weights or establish quantum advantage.

The training code inverts the circuit's binary Born law at each active prefix and solves three small weighted ridge systems per node, selecting the regularization by validation cross-entropy. There is no 1,024-step optimizer loop. Full-width reference probabilities use the product of the cell's cosines to obtain its parity expectation. The main shot sampler draws individual memory controls before terminal-output sampling. This is equivalent to tracing out the orthogonal memory strings for this specific gate family. Aer independently executes the emitted RY/CX gates. Circuit widths count active wires, not dense statevector capacity.

`report.json` contains measured top-answer agreement, a case-bootstrap 95% interval stratified by workflow, probability total variation, Brier scores, half-count-smoothed gold cross-entropy, prior comparisons, resource and timing information. `predictions.json` contains raw counts, teacher and exact probabilities, sampled answers and independent Aer audits. A sampled tie abstains and counts as disagreement. Benchmark gold is itself teacher-generated. The bootstrap interval describes this small sample.

`PILOT_PASS` requires all simulator checks, at least eight test cases per workflow, a lower agreement interval endpoint of 0.80 or more, mean teacher TV at most 0.10, and lower teacher TV than the training prior. These are pilot acceptance thresholds. `PILOT_QUALITY_FAILED` (exit 2) means the comparison completed and missed a threshold. `SIMULATION_CHECK_FAILED` (exit 2) flags inconsistent circuit results. Errors produce `FAILED`. The offline fixture always remains a smoke test. Compare timing on the same host with the data, case budget, circuit architecture and teacher coverage recorded.

## Use the frozen student

Give the checkpoint a JSON object with `state` and `questions`. Use the same question names, primitive types and ordered label schema as the training workflow. The lexical encoder also reads the question instructions. Inference restores the checksummed model and returns probabilities plus `choice`, `score` or `noul`. It can run with only CPU resources. Append `--infer-aer` for direct Aer measurement.

```bash
.venv-qcenn/bin/python experiments/launch_qcenn_laya_v060.py \
  --run results/qcenn-laya-v060-fast --request request.json --shots 2048
```

Verify locally with `PYTHONPATH=src python -m unittest discover -s tests -p test_laya_v060.py -v`. The tests cover the gate emitter against an independent dense simulator, multiple widths with Aer, fitting, frozen inference and corrupt checkpoints. The separate GitHub Actions pilot can compare the real teacher on a CPU runner via workflow dispatch.

[Laya Typed-Decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions) · [Typed Decisions benchmark](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) · [QCeNN-QML license](../LICENSE)
