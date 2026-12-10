# QCeNN-Laya V0.50 (0.5.0)

Additive revision of V0.40, with the same typed-decision architecture, feature hashing, matched classical baseline, soft targets and independent terminal-only Aer validation. No language-model or physical-QPU claim. Training uses exact differentiable Born probabilities on conventional hardware.

## Smoke test (one allocated GPU, offline fixtures)

From repository root, with the existing QCeNN environment:

```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python -m pytest -q tests/test_laya_v050.py
.venv-qcenn/bin/python -u experiments/launch_qcenn_laya_v050.py --root results/qcenn-laya-v050-smoke --synthetic --gpus 1 --cpus 8 --memories 3 --features 32 --blocks 2 --steps 16 --batch 8 --microbatch 4 --replicates 1 --aer-contexts 4 --aer-workers 2 --aer-threads 2 --aer-shots 1024 --total-timeout 600
```

Expected status: SMOKE_COMPLETE (not scientific evidence). Run only when the selected GPU is allocated and free. This does not bypass shared leases.

## Full LRZ training and evaluation (8 allocated GPUs)

```bash
mkdir -p logs
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn_laya_v050.py --root results/qcenn-laya-v050-full --gpus 8 --cpus 320 --steps 1024 --batch 32 --microbatch 8 --replicates 2 --memories 8 12 --aer-contexts 64 --aer-workers 8 --aer-threads 4 --aer-shots 1024 > logs/laya-v050-full.log 2>&1 &
tail -f logs/laya-v050-full.log
```

The default real experiment downloads/pins the official dataset and Laya teacher. The installed Laya SDK, accessible HF checkpoint and dataset, CUDA, and Qiskit Aer are required. If the teacher is unavailable, use a **new output root** and explicitly pass --gold-only; that run is not teacher distillation. --training-only ends after model selection, with TRAINING_COMPLETE and no final independent validation. Run directories must be new; V0.50 does not resume a failed training run automatically. Per-stage limits are adjustable; default prepare 7200 s, train 3600 s per worker, GPU eval 1800 s, Aer 900 s per shard and global 14400 s. All limits are deadlines, not promises of successful completion. CPU and GPU stages run sequentially; GPU leases are closed after GPU workers complete. Other jobs must still respect the LRZ scheduler and CPU/memory allocation.

Microbatch gradient accumulation preserves effective batch size and reduces peak autograd storage. Training emits step progress; Aer prints start/completion and saves partial measurements. The original quality gates remain unchanged; QUALITY_FAILED is a valid completed experiment, not a simulator failure. The smoke tests and real run must be executed in the target environment before claiming V0.50 works there.

For bounded inference from a completed real run (QUALITY_PASS or QUALITY_FAILED), use a fresh output directory and a JSON request with state and questions:

```bash
timeout -k 10s 600s env PYTHONPATH=src:scripts .venv-qcenn/bin/python -u scripts/run_qcenn_laya_v050.py infer --run results/qcenn-laya-v050-full --request request.json --output-dir results/laya-v050-infer-1 --threads 4 --shots 4096
```
