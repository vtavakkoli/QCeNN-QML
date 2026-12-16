# QCeNN-Laya benchmark suite

This directory contains reproducible benchmark code for the QCeNN-Laya research release, including Typed Decisions, AG News, DAIR Emotion, Banking77 and MASSIVE intent classification.

All benchmark circuits in the reported experiments are simulated with Qiskit Aer on classical hardware. The scripts use public, pinned dataset snapshots and verify downloaded Parquet files with SHA-256 checksums. No proprietary model weights or paid inference APIs are required.

## Environment

Python 3.12 is recommended. From the repository root:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r laya-bench/requirements-text.txt
~~~

On Windows PowerShell, use `py -3.12 -m venv .venv`, activate with `.\.venv\Scripts\Activate.ps1`, and install the same requirements.

## Text classification benchmarks

The width is selected through the `LAYA_QUBITS` environment variable. Use a fresh output directory for each run.

~~~bash
export LAYA_QUBITS=8
OUT="results/text8-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python -u laya-bench/semantic.py "$OUT" --task ag
python -u laya-bench/semantic.py "$OUT" --task bank
cat "$OUT"/*-summary.json
~~~

Supported widths are 7 and 8. The AG News model uses TF-IDF/SVD; Banking77 uses signed feature hashing in the selected configuration. The runner downloads the pinned public datasets on first use. Set `HF_HUB_OFFLINE=1` only after all required dataset files have been cached.

For a new experiment, preserve the complete output directory, including checkpoint NPZ files, encoder NPZ files, summary JSON files, per-example prediction records and source metadata.

## Additional benchmark suite

The general benchmark runner is:

~~~bash
python laya-bench/bench.py results/benchmark-run --tasks typed ag emotion bank --workers 4
~~~

The supported tasks and exact protocols are described in [TEXT.md](TEXT.md), [TEXT8.md](TEXT8.md) and the reference reports in this directory.

## Scientific scope

The classical feature encoder, training, state preparation, circuit construction and decoding are classical. The fixed decision circuits are simulated using Qiskit Aer. The experiments do not establish physical-QPU execution, quantum advantage or general-purpose language generation.
