# QCeNN V5.4 — parallel sampled decoder, classical input embedding

This experiment targets every routed arithmetic family of the 24-layer decoder,
including the full vocabulary head and explicit causal recurrence. Unlike V5.3,
input embedding is the unmodified classical pretrained lookup and the recurrent
path uses measured Gram products, decay, innovations and reads rather than a
host query-dual triangular solve. Independent signed overlaps use full vectors.
This is **not** a coherent quantum LLM or physical QPU result. Host preparation,
scales, lookup tables, score encoding, fixed parameters, masks, clipping,
rounding, readout, memory and inter-layer orchestration remain classical.

Each persistent spawned process builds, transpiles to u/cx, samples and decodes
bounded independent circuit chunks using CPU Aer. The parent preserves order,
commits raw counts to SQLite, then appends the audit. Decoder dependencies
remain serial. The model's CUDA flag controls the classical backbone, not Aer.
Set workers * worker_threads <= threads <= allocated CPU affinity, and choose
worker_chunk/batch_circuits to keep workers busy. Large dense circuits and IPC
can be expensive; speedup must be measured, not assumed.

Run from repository root with PYTHONPATH=src:scripts, same pinned V3 and V5.2
artifacts as V5.3. Default checkpoint is V3 to isolate sampling from fine-tuning.
Run a plan first; the full recurrence changes circuit counts vs V5.3. Example
with 16 allocated cores (adjust to actual allocation):

    python scripts/run_qcenn32_v54.py --experiment full --v3-dir results/qcenn24-qmemory-v3 --checkpoint v3 --device cpu --threads 16 --compile-workers 16 --worker-threads 1 --worker-chunk 16 --batch-circuits 512 --windows 1 --seq-len 2 --token-ids 264,3177 --shots 4096 --max-qubits 32 --max-circuits 10000000 --max-total-shots 40960000000 --plan-only --output-dir results/qcenn32-v54-full-plan

Repeat without --plan-only, with --execute-full --save-logits and a fresh output
directory, after reviewing the plan and allocated resources. A two-token run
is diagnostic only, never evidence of generalization. Keep V5.3 K running in
its original directory. For a strict comparison use --checkpoint v52.

progress.json is atomically updated after each batch, and report.json after each
window. --resume with identical arguments and output directory replays committed
batches, verifies serialized circuit-input digests and continues sampling at the
first missing batch. Same source, libraries, device and configuration required.
Do not run two processes on the same output directory. SQLite is retained
locally (not in the results ZIP); preserve it for restart. Resume reconstructs
the forward pass and may be slow. It cannot resume V5.3 K. Seed schedule is
fixed for a configuration, not invariant to changing batch/chunk size.
The ZIP contains report, raw audit, progress and optional full logits. Worker
timing totals are summed worker seconds, not elapsed wall seconds. Actual
parallel wall timing and replay/new counters are separate. Check disk quota:
the SQLite and JSONL audit intentionally duplicate counts for recovery.

After a diagnostic, evaluate fresh independent windows, fixed quality gates
and repeated seeds. Benchmark throughput at 1, 4, 8, 16 workers under the same
allocation, and compare fidelity and runtime with classical V3.
