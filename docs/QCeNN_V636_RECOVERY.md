# QCeNN V6.3.6 recovery (6.3.6-recovery.1)

CPU-only, bounded independent quantum evaluation of a completed V6.3.5 training/GPU evaluation. No retraining, GPU leases, checkpoint rewrites, reduced qubit count, or fabricated quantum results. The original source, data, selection and GPU shards are reused in place. This is a recovery utility, not a replacement implementation of the entire model.

## Install on LRZ

Run [the recovery utility](../scripts/recover_qcenn32_v636.py) from the repository root using the original study environment. The source script `scripts/run_qcenn32_v635.py`, its dependencies, the original checkpoint directories, and the original data and GPU outputs must still be present. The small downloaded reports archive does not contain these numerical artifacts.

Stop the old V6.3.5 invocation cleanly first. Verify PIDs and command lines using `ps` before sending signals; do not delete GPU lease files. Recovery refuses a pipeline report still marked RUNNING. If the launcher was killed without updating the report, inspect its actual process state and preserve the original report rather than changing status blindly.

## Pilot (32 shots, original context, first strict circuit)

Confirm the CPU and memory allocation permits the following values. `--memory-budget-gib` declares the total memory available to this recovery, not node RAM; `--worker-memory-gib` sets Aer's per-worker state memory option and is used in scheduling checks, not an OS-enforced RSS limit. Allow additional headroom for simulator and OS overhead. This example uses one 32-thread worker and a 192 GiB declared job budget.

```bash
mkdir -p logs
.venv-qcenn/bin/python -u scripts/recover_qcenn32_v636.py run \
  --workers 1 --threads 32 --worker-memory-gib 128 \
  --memory-budget-gib 192 --timeout 1800 --total-timeout 1900 \
  --pilot-only 2>&1 | tee logs/v636-pilot.log
```

The pilot is a real evaluation task. It uses all 32 original shots and counts toward the 24 tasks. It is not a one-shot substitute. The script infers the V6.3.5 default seed from the source; if it cannot determine it unambiguously, confirm the original default and pass `--seed` explicitly.

## Full evaluation (resume from pilot)

Only after `PILOT_COMPLETE`. Example for an allocation with at least 64 CPU threads and 384 GiB total memory budget, reserving 128 GiB for each of two Aer workers with extra headroom. Otherwise use one worker with the pilot's resource settings. Do not share the same CPU allocation with Laya unless it has an independent non-overlapping resource allocation.

```bash
nohup .venv-qcenn/bin/python -u scripts/recover_qcenn32_v636.py run \
  --workers 2 --threads 32 --worker-memory-gib 128 \
  --memory-budget-gib 384 --timeout 1800 --total-timeout 7200 \
  > logs/v636-full.log 2>&1 &
```

```bash
tail -f logs/v636-full.log
jq '{status,completed,expected,tasks}' results/qcenn32-v636-recovery/recovery-report.json
```

A per-task timeout covers imports, model loading, circuit building, Aer and reference evaluation. A global timeout bounds the task scheduling and aggregation phase. A 30-second heartbeat reports elapsed time even inside blocking native code; the supervisor terminates timed-out worker process groups (SIGTERM then SIGKILL). Linux uninterruptible kernel states cannot be guaranteed to terminate; such a process is marked UNREAPED and no new work is scheduled. Preflight filesystem checks and operating system failures are outside the subprocess timeout guarantee.

Individual completed tasks are atomically checkpointed and skipped on rerun with the same scientific configuration. Raw counts/metadata are written before the reference calculation; a task lacking a complete measurement checkpoint will be rerun. Failure stops new task submission by default; `--continue-on-error` allows other tasks to be attempted under the same deadline. A different simulation method or seed requires a new `--out`. Default is double-precision CPU statevector with terminal sampling when Aer supports it. The stream and long-prefix circuits are audited separately; terminal sampling is not assumed for them. `--method matrix_product_state` is an explicit alternate backend, not an automatic fallback. It must use a separate output directory if the statevector run already exists.

## Status meanings

- PILOT_COMPLETE: one of 24 tasks passed execution, not a model quality pass.
- PILOT_FAILED / INCOMPLETE: bounded failure or timeout, not validated quantum results.
- AGGREGATE_FAILED: all tasks may exist, but the original aggregator did not produce an accepted report.
- COMPLETE: original aggregator returned QUALITY_PASS.
- QUALITY_NOT_PASSED: aggregation produced another quality status; inspect original report.

Outputs: `run-config.json`, `recovery-report.json`, per-task `worker.log`, `circuit.qpy`, `simulation.json`, `measurement.json`, reconstructed `aer-eval-*` shards and original aggregator's `final/report.json` (or unique final attempt path). The old pipeline is not changed. The original aggregation CLI is reused, with only the exact known `a.aershots` spelling replaced in memory if present. No thresholds are relaxed. Backend metadata, source and selection hashes, GPU artifact hashes and shot counts are checked or recorded. Simulation seeds are identical to the V6.3.5 invocation by default; different simulation methods need not produce identical bitstrings.

## Local checks

`python -m unittest -v test_recovery.py` exercises hard timeouts, an expired deadline, original seed extraction and mocked pilot/resume/aggregation logic. Qiskit Aer and the LRZ model source/checkpoints are not available in the creation environment, so full quantum execution and the original aggregator have not been tested there. A real LRZ pilot is mandatory. The software prevents indefinite ordinary worker execution; it cannot guarantee successful completion of a 32-qubit circuit within a particular time budget.
