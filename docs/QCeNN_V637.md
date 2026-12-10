# QCeNN V6.3.7 — bounded 16-qubit segmented verification

This version trains fresh matched quantum/classical models and entanglement ablations using the existing recurrent architecture. It does not claim a new learned architecture or physical QPU training. Actual independent gate circuits use 8 memory + 8 output qubits. Short and full prefixes each receive 16,384 genuine Aer terminal measurement shots per context; independent sampled conditional paths use Aer statevectors, output projection, and simulator-only state injection, **not** a single physical multi-byte circuit or actual Aer multi-byte measurement shots. The 512-byte generation study uses exact instrument trajectories. Quality gates compare with the classical/ngram baselines and require conditional path max TV <=1e-4.

## Quick smoke (allocated free GPU)
```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python -m pytest -q tests/test_qcenn32_v637.py
.venv-qcenn/bin/python -u experiments/launch_qcenn32_v637.py --root results/qcenn32-v637-smoke --synthetic --gpus 1 --cpus 8 --contexts 8 32 --data-context 32 --steps 4 --batch 8 --replicates 1 --targets 4 --train-examples 32 --val-examples 8 --test-examples 8 --probe-contexts 2 --generation-contexts 2 --generate-bytes 8 --aer-contexts 2 --aer-workers 2 --aer-threads 2 --aer-shots 16384 --total-timeout 600
```

## Full study (exclusive allocated resources)
```bash
mkdir -p logs
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn32_v637.py --root results/qcenn32-v637-full --gpus 8 --cpus 1000 --aer-workers 1000 --aer-threads 4 --contexts 32 128 512 4096 --steps 1024 --batch 128 --replicates 2 --aer-contexts 320 --aer-shots 16384 --aer-bytes 4 --total-timeout 14400 > logs/v637-full.log 2>&1 &
tail -f logs/v637-full.log
```
The CPU request is capped by Linux affinity (not a scheduler allocation request). At 320 allocated logical CPUs and four threads per shard this permits 80 concurrent CPU shards with 320 disjoint CPU slots. Check your LRZ quota and memory allocation first; process imports and datasets consume memory per shard. Set --aer-workers lower or --aer-threads higher if necessary. 100% CPU use is not guaranteed. GPU stages precede CPU verification; GPU leases are released after GPU evaluation. Existing models and results are untouched. Stop any previous CPU/GPU job or partition resources first. Default training context*steps cap is 524288: 4096-byte models get 128 steps and batch <=32, shorter contexts up to 1024. Set --max-encoding-steps 0 for uncapped training, with appropriate deadlines. Defaults: 900 s prepare, 3600 s per training or GPU evaluation process, 600 s per Aer shard, 14400 s global. Limits include process startup and do not guarantee quality or successful completion. Each run needs a fresh output directory; partial measurement files are for diagnosis, not automatic resume. Smoke status is not real evidence.

```bash
jq '{status,stages,evaluation_allocation}' results/qcenn32-v637-full/pipeline-report.json
jq '{status,quality_gates,independent_aer,conditional_segments}' results/qcenn32-v637-full/final/report.json
```
