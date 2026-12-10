# Laya FastEval-50 on qlm2

Train a multiple-choice student of the pinned Laya Typed-Decisions teacher and a matched classical student. Score all three on the identical 50 labelled questions from each of MMLU-Pro, PIQA, MMMLU-DE, MMLU-Redux-OK, C-Eval and SuperGPQA. Each run produces 300 paired decisions. The four-workflow v0.6.0 checkpoint uses different question schemas. This experiment fits a separate multiple-choice checkpoint using its circuit architecture.

## Eight A30s and 320 allocated CPU slots

In an allocation containing your eight A30s, run from the repository root with the existing Laya environment (NumPy, PyTorch with CUDA, Laya 0.6.0, datasets, huggingface_hub, threadpoolctl, Qiskit and Aer). Use a new result directory for each run. Keep the teacher cache between runs.

```bash
git pull --ff-only origin main
mkdir -p logs
nohup timeout -s INT -k 30s 90m .venv-qcenn/bin/python -u \
  experiments/launch_laya_fast50.py --root results/laya-fast50-a30 \
  --gpus 8 --cpus 320 --host-threads 8 --teacher-batch 16 --cpu-workers 32 \
  --qubits 24 28 32 --train 384 --validation 64 --shots 1024 \
  > logs/laya-fast50-a30.log 2>&1 &
tail -f logs/laya-fast50-a30.log
```

* Each visible GPU receives one Laya replica with separate CPU affinity and the repository GPU lease. Cases with the same option count are batched by input length. Batches go to the least-loaded worker. A CUDA out-of-memory error halves that batch down to a single question before reporting failure. GPU memory is independent on each card. Only uncached teacher requests require GPU work.
* CPU workers hash input features concurrently with the teacher. The coordinator fits the small ridge systems using at most eight BLAS threads. Validation cross-entropy selects a quantum width and ridge penalty. A CPU Aer MPS pool then executes one terminal measurement circuit per test question. Its default 32 single-thread workers leave room for concurrent workloads and avoid dense 32-qubit statevectors. CPU affinity and GPU visibility follow the allocation; the report records the slots actually used.
* `--gpus 0` supports a CPU reference run. `--manifest PREVIOUS_RUN/manifest.json` replays the original train/validation/test data. To use the first 50 questions from an existing 100-question run, supply `--questions questions.json` with `tasks[TASK].items` containing ID, question, ordered choices and integer gold index. Aggregate percentages cannot identify those 50 questions.
* The benchmark loader uses the repository's existing source adapters, seed 12345 and shuffled option order. Training and validation use separate samples of ARC training questions. Normalized question text is checked against all 300 test items. The SDK's native tokenizer and input length limits apply to Laya.

## Interpreting the comparison

Laya answers one typed choice per question. Each student fits the same mixture of the Laya distribution and labelled training answer, using identical hashed features, train/validation splits, candidate ridge penalties and 513 learned coefficients. At each answer-tree branch the classical model uses a logistic probability, and the quantum model binds a rotation angle and reads the final answer register. Quantum angle fitting is classical. One sampled quantum prediction per question supplies the primary quantum score. A tied maximum counts as an abstention and an incorrect answer for any of the three models. The students' separate multiple-choice training gives them a different training history from the pretrained teacher.

`report.json` includes correct counts, accuracy, teacher agreement, timing and selected width. `predictions.json` includes item fingerprints, labels, all three predictions, exact diagnostic probabilities, measured counts and circuit resources. `model.npz` holds both frozen students. The report distinguishes successful diagnostic execution from failed simulation checks. These small samples have two-percentage-point accuracy increments per task. They do not establish benchmark-wide parity or A30 speedup. Worker seconds are cumulative across parallel workers. Stage timings are wall clock.

```bash
jq -r '.tasks | to_entries[] | [.key, .value.n, .value.accuracy.laya_teacher, .value.accuracy.quantum, .value.accuracy.classical] | @tsv' results/laya-fast50-a30/report.json
```

## Verified CPU reference

The [reference run and trained checkpoints](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48619788400) used four CPU slots, 384 ARC training cases, 64 validation cases and the default seed. Validation selected 24 qubits. Gold accuracy below was recomputed from all 300 saved predictions. The circuit used 1,024 Aer shots per question, 307,200 in total.

| Task | Questions | Laya teacher | Quantum student | Classical student |
|---|---:|---:|---:|---:|
| MMLU-Pro | 50 | 14% | 12% | 12% |
| PIQA | 50 | 60% | 54% | 54% |
| MMMLU-DE | 50 | 30% | 36% | 36% |
| MMLU-Redux-OK | 50 | 28% | 14% | 12% |
| C-Eval | 50 | 22% | 16% | 12% |
| SuperGPQA | 50 | 14% | 8% | 6% |
| Overall | 300 | 28.0% | 23.3% | 22.0% |

Data loading took 87.3 s, teacher inference plus encoding 530.6 s, fitting and freezing both students 0.60 s, and evaluation 21.0 s. These are CPU timings. The quantum student answered 13 questions correctly that the classical student missed, and the classical student answered 9 that the quantum student missed. This four-answer difference is too small to establish an advantage. The earlier 100-question aggregate table used a different cohort and model comparison.
