# V5.5 parallel precision study

The V5.4 run executed 6,379,966 circuits but failed fidelity. V5.5 tests the
cause and possible remedies. This is a staged experiment, not a claim that the
full LLM has recovered. All independent diagnostics may execute concurrently;
dependent full-model validation is gated.

- A: actual ideal-statevector expectations for signed overlaps, nonlinear
  tables, RMS moments and scalar products (synthetic controls).
- B: matched-input dense overlap sweep, 128/1024/3584 dimensions, normal and
  outlier cases; full vectors and 32/64/128/256 blocks, matched total shots
  per dot (4096/65536/262144). Classical block readout sum is explicitly
  counted as host work. Block partitioning does not guarantee variance reduction.
- C: row versus dyadic per-operand scaling, fused SwiGLU and reversible signed
  integer MAC (3/4/5-bit, 20/26/32 qubits). These are kernel experiments;
  fused/reversible kernels are not yet integrated into the full model.
- D/E: original, dyadic-only, higher-shots-only and combined policies on actual layer 0 and
  first 4 layers, using the same pinned V3 weights and token IDs. Hidden-state
  errors against expectation and teacher are logged across all 24 layers.
  Other layers use deterministic expectation; no claim of full sampling.
- H: actual joint recurrence and attention, independent test windows; default
  4 x 4 tokens is diagnostic, --deep selects 16 x 8 (112 predictions).
- I: CPU worker scaling and optional matched GPU simulation-only benchmark
  if a spare authorized GPU and GPU-enabled Aer are present.
- F/G: full nonembedding routed arithmetic including full vocabulary head;
  opt-in only after A/D/E gates. Preflight checks exact shot and circuit budgets.
  This two-token run remains a diagnostic. If it passes, next step is a
  preregistered independent full-model test set, not simply changing gates.

The model runner implements dyadic scales, optional blockwise full linear
overlaps and per-kind shot allocation. It preserves V5.4 checkpoint/replay
and records original model quality gates. The prefix gate is additional,
not a replacement for end-to-end quality. No fully coherent/QPU claim.

Use an explicit resource allocation, excluding running V5.3 or other users.
On Linux, taskset divides CPUs across slots. GPU indices are relative to the
current CUDA_VISIBLE_DEVICES. The launcher reserves a GPU for I if at least
two are supplied; otherwise I tests CPU only. Model jobs queue if fewer GPU
slots are available. Aer model workers are CPU workers. Node visibility does
not imply allocation. Adjust --max-workers-per-slot if memory is constrained.

Example (only with 240 free allocated logical CPUs and GPUs 0,1,2,3):

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    PY="$PWD/.venv-qcenn/bin/python"
    "$PY" scripts/launch_qcenn32_v55.py --cpus 240 --gpus 0,1,2,3 --root results/qcenn32-v55-suite

Use --deep for the larger joint test. The root contains independent report
directories, raw counts and logs, plus suite-status.json. Use the same root
with --stage full only after prerequisite reports pass. The full shot cap
defaults to 100 billion. Increase only after reviewing the resource plan.

The launcher does not restart/kill existing jobs, auto-merge changes, or
publish to HF. No speedup or quality result is claimed until measured.
