# QCeNN-Laya | Text classification and benchmark suite

[Local CPU measurements](reference/report.md) · [Per-task and per-locale CSV](reference/results.csv) · [Published comparisons](https://pypi.org/project/laya/0.4.14/)

Run from the repository root with the existing Python 3.12 environment. The v0.9 dependencies are in laya-v090/requirements.txt. Install missing packages after checking for conflicts with the existing Aer environment. The additional download client used here was huggingface_hub 0.36.0.

```bash
.venv-qcenn/bin/python -c 'import numpy, scipy, pyarrow, qiskit, qiskit_aer, huggingface_hub'
.venv-qcenn/bin/python laya-bench/data.py
```

The second command fetches only pinned public Parquet shards from sources.json and verifies their SHA-256 digests. The text-specific `semantic.py` runner supports seven or eight qubits through `LAYA_QUBITS`; the general benchmark launcher keeps its seven-qubit default. See [the eight-qubit text report](TEXT8.md) for the matched AG News and Banking77 experiment. Share the Hugging Face cache between login and compute nodes. Set HF_HOME to the same shared location before both commands if needed. No API billing or Laya weights are required.

On an allocated node such as qlm2 run

```bash
HF_HUB_OFFLINE=1 WORKERS=8 nohup bash laya-bench/lrz.sh > laya-bench.log 2>&1 &
tail -f laya-bench.log
```

Alternatively use Slurm from the checkout root and add local account and partition flags as needed.

```bash
HF_HUB_OFFLINE=1 sbatch --export=ALL laya-bench/lrz.sh
```

For only the original checkpoint, run this without downloading any additional data.

```bash
bash laya-bench/lrz.sh --tasks typed
```

Other task names are ag, emotion, bank and massive. The script prints the run directory and updates report.md and results.csv as tasks complete. Check for EVALUATION_COMPLETE. Keep the matching JSON files for counts and test indices, .npz files for new model parameters, and latency-ms.json for all timed observations. A failed or partial run can leave intermediate reports. The launcher uses CPU Aer. It requests eight CPU workers and no GPUs. Set WORKERS to fit the allocation. To test synthetic wiring only run .venv-qcenn/bin/python laya-bench/smoke.py.

## Protocol and interpretation

* **Typed Decisions** replays the frozen v0.9 seven-qubit soft-target model and checks counts for all 3,200 decisions. The official 2,000 determine accuracy. One temperature is fitted by minimizing log loss on the previously explored 1,200 development decisions. The temperature is a classical confidence adjustment. It leaves the quantum prediction and accuracy unchanged. Latency measures one CPU simulator request, including state parsing, feature creation, circuit assembly, sampling and count decoding after caching fixed gates. Each of 20 schemas has one warmup and five timed calls. Disk reads, teacher inference and process startup are excluded.
* **New supervised models** use fixed signed CRC32 unigram and within-word character trigram features, a constant reference and 127 hashed coordinates. A ridge map with unit penalty is projected onto orthonormal rows by SVD. Each row generates one Householder reflection. The original modular measurement decoder and seven-wire RY, RZ and CX circuit are reused. Training is classical. One model is trained per dataset or locale. No pretrained semantic encoder or general zero-shot model is evaluated.
* AG News, split DAIR Emotion and Banking77 each use 400 sampled test examples. The seed 411 training shuffle reserves up to 400 examples for calibration while preserving class coverage, followed by uniform test sampling without replacement. Banking77 uses all 77 options. Jev used 72. Its figure cannot establish a direct ranking. Published Jev and Laya scores use separate systems and samples. No external API or routed model is executed.
* MASSIVE 1.0 uses the 20 most common intents in English training data with ID tie breaking. Each of 51 locales trains its own model on those intents and evaluates 100 sampled test utterances. Above three times uniform chance requires at least 16 correct. The label distribution is unbalanced. The result cannot be interpreted as coverage by one multilingual model. Test indices refer to the filtered split. Locale samples can be correlated across translations.
* All reported decisions use 4,096 Aer shots with terminal measurements. Ties count as errors. A 15-bin equal-width expected calibration error uses maximum class confidence. Scaling applies softmax(log(max(p, 1e-12))/T) with T selected on calibration data. Small ECE can coexist with poor accuracy. No quantum advantage, latency advantage, zero hosting cost or hardware execution is established. Model sizes are file bytes and include different metadata for JSON and NPZ. See the project LICENSE for original code and each dataset card for data terms.

The reference files combine local CPU runs of typed and the four external tasks. These measurements are independent of the LRZ machine. Latency will vary. This directory is separate from the v0.9 Hugging Face release. Check outputs before incorporating new checkpoints into a published model.

## Regenerate a report without simulation

From the repository root, select the run containing results.csv. This only rewrites report.md and summary.txt. New runs refresh both automatically.

```bash
RUN=$(ls -dt results/laya-bench-*/results.csv | head -1)
RUN=$(dirname "$RUN")
.venv-qcenn/bin/python laya-bench/render.py "$RUN"
less "$RUN/report.md"
```

For a live terminal overview on new runs use `watch -n 10 "cat '$RUN/summary.txt'"`. For an older run still in progress, rerun render.py as rows arrive. The 51 individual MASSIVE rows appear in report.md. Confirm EVALUATION_COMPLETE in the launcher log separately.

See [revised AG News and Banking77 experiments](TEXT.md) for a separate seven-qubit runner and matched evaluation.


See [seven-qubit AG News and Banking77 experiments](TEXT.md) and the [eight-qubit width experiment](TEXT8.md).
