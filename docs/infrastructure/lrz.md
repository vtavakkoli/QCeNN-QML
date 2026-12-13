# LRZ and local execution

The [Laya allocation example](../LAYA_FAST50_LRZ.md) describes eight A30s and 320 CPU slots on qlm2. These are campaign budgets. Use only visible devices and CPUs granted to the job. A CUDA-enabled training wheel does not establish Aer GPU support. The [GPU qualification guide](../ACCELERATED_RUNS.md) covers separate environments and memory limits. The tested CPU simulator pair is Qiskit 2.6.1 and Aer 0.18.2. No physical QPU or Qaptiva hardware execution was confirmed here.

## Inspect without launching a study

```bash
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -c 'import os,qiskit,qiskit_aer as a; print(len(os.sched_getaffinity(0)),qiskit.__version__,a.__version__,a.AerSimulator().available_devices())'
"$PY" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.device_count())'
"$PY" -m qcenn_qml.cli describe --model qcenn-v8.9-quantum-first
```

Record the driver and GPU model with `nvidia-smi` when available. Qualify actual circuits, noise and numerical behavior after driver, CUDA or Aer changes. Never select dense statevector by width alone. A 32-wire complex128 state already occupies 64 GiB. Keep the wide toy block on its supported backend.

## Allocation and monitoring

Use the repository's existing GPU leases when a launcher supports them. Respect scheduler visibility. Limit simultaneous workers × threads to the allocation and reserve capacity for the coordinator. Distinguish eight independent trials from data-parallel training. The [V8.0 launcher](../../scripts/v800.sh) provides distributed chat training. The [V8.9 campaign](../QCeNN_V890_QUANTUM_FIRST.md#lrz) schedules separate matched trials, teacher caching and verification with individual and global timeouts.

Within a permitted compute allocation, a bounded background check can use a fresh log.

```bash
mkdir -p logs
log=$(mktemp logs/v890q-tests.XXXXXX)
nohup timeout 20m "$PY" -m pytest -q tests/test_qcenn_v890_quantum.py >"$log" 2>&1 &
job=$!
printf '%s %s\n' "$job" "$log"
tail -n 25 "$log"
wait "$job"
```

Check the process exit code, launcher heartbeat, worker counts, final status and per-trial gate. A heartbeat alone does not establish completion. For [staged studies](../ACCELERATED_RUNS.md) use the original status command. Do not start a second coordinator on the same root. Make a separate checkout while jobs run. Freeze source, device settings, validation selection and all checkpoint files before resuming. Use a runner's documented recovery mode only when available, including the [V6.3.6 recovery procedure](../QCeNN_V636_RECOVERY.md). Otherwise preserve partial data and choose a new run directory. Collect reports with the [offline utility](../reproducibility/evidence.md).
