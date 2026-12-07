# V5.7 — variance-aware overlaps, fused gates and integer tile probes

## Final V5.6 evidence

All seven V5.6 prefix-one runs completed; none passed the combined
quality gate. Final uploaded results (one diagnostic next-token prediction):

| Run | Hidden relative RMSE | Teacher logit relative RMSE | Delta NLL | Shots |
|---|---:|---:|---:|---:|
| O | .1966111713 | .0416987060 | .1031727791 | 8895528960 |
| P | .1266150152 | .0313261281 | -.0038957596 | 14419427328 |
| Q | .1114711072 | .0339784375 | .0343923569 | 24559484928 |
| R | .2480290412 | .0600173785 | .0132474899 | 6338510848 |
| S | .1058392989 | .0362990754 | .0811347961 | 67726344192 |
| T | .0845762358 | .0347157653 | .0035333633 | 83899580416 |
| U | .0709160400 | .0246045162 | .0414533615 | 70893961216 |

U is the best hidden/logit baseline and T/U fail only the hidden gate.
The earlier M reference had .240870 hidden RMSE. These are diagnostic
results, not held-out generalization. Neither the source report nor a
completed measurement is rewritten to turn a failed gate into a pass.

## New mechanisms

* Family isolation: projection, MLP+gates, adapter, normalization and
  recurrence. Other operators remain deterministic. ISOLATION_COMPLETE
  reports a completed ablation, never a successful full-prefix model.
  One-at-a-time isolation does not measure all interactions.
* U-based hybrid precision: smaller blocks for QKV/Z/A/B, gate/up
  projections and Q/K adapter-A overlaps, higher shots for adapter-A
  and recurrent QK/KK; preserve U's high-precision output projections.
* Norm-bound partition selection: compare contiguous, magnitude-ratio
  sorted and magnitude-striped coordinate permutations. Minimize
  sum_j ||a_j||^2 ||b_j||^2 over these candidates without computing
  the native dot product. All coordinate pairs are preserved exactly
  once, including tail and bias; every block result is a sampled
  overlap. With equal shots per block the selector reduces or preserves
  a variance upper bound, not necessarily actual error or runtime.
  Host partitioning and block summation remain explicit classical work.
* Fused ten-bit SwiGLU: a fixed sigmoid table and two signed rotations
  produce a measured signed parity conditioned on the sigmoid flag in
  a single 13-qubit circuit. Compare against the same encoded sigmoid
  expectation. It replaces three measured primitive calls, not the
  projections. Its measured variance/latency trade-off is unverified.
* Real integer tile probes: seeded 32-coordinate partial dot products
  from actual layer-0 projection/adapter operands. Evaluate four- and
  five-bit single- and two-limb signed MAC circuits (26/32 qubits)
  using CPU MPS and measured output registers. Two-limb balanced radix
  quantization reduces representational error at four times the
  digit-product circuit count. Host quantization and radix-weighted
  readout sums are explicit. This is NOT a full integer model backend.

## Cases

A57-projection, B57-mlp-gates, C57-adapter, D57-normalization,
E57-recurrence are isolation diagnostics.
F57-U-bound, G57-hybrid, H57-hybrid-bound, I57-hybrid-fused
sample all routed arithmetic of the selected prefix.
J57-integer-probe is an independent tile diagnostic.
Only the four full-scope cases can qualify for deeper prefix conversion.

## Run on main

After all jobs using this checkout have finished, update from main.
Use a separate checkout if an older job may need checkpoint replay
under its original source manifest.

    export PY="$PWD/.venv-qcenn/bin/python"
    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -v tests/test_qcenn32_v57.py tests/test_qcenn32_v56.py tests/test_qcenn32_v55.py tests/test_qcenn32_v54.py

Example with seven free, authorized GPUs and 224 free logical CPUs.
GPU 5 is excluded here; verify actual allocation before running.
Put the four full-prefix cases first, then the cheap diagnostics.

    "$PY" experiments/launch_qcenn32_v57.py --root results/qcenn32-v57-prefix1 --gpus 0,1,2,3,4,6,7 --cpus 224 --threads-per-gpu 32 --shot-cap 100000000000 --cases F57-U-bound G57-hybrid H57-hybrid-bound I57-hybrid-fused A57-projection B57-mlp-gates J57-integer-probe C57-adapter D57-normalization E57-recurrence

Each case preflights circuit and shot budgets; over-budget cases are
not executed. GPU indices refer to nvidia-smi, not masked torch
indices. CPU affinity partitions are disjoint within this suite only.
Use --cpu-offset or an outer taskset/cgroup to exclude other jobs.

    "$PY" experiments/launch_qcenn32_v57.py --root results/qcenn32-v57-prefix1 --report-only

If a full-scope case passes both gates, replicate with another seed and
then pass the successful predecessor report to the next prefix.
For example (conditional on H57-hybrid-bound passing):

    "$PY" experiments/launch_qcenn32_v57.py --root results/qcenn32-v57-prefix2 --gpus 0 --cpus 32 --cases H57-hybrid-bound --prefix-layers 2 --prior-root results/qcenn32-v57-prefix1

The strict 5% hidden/logit relative RMSE, 95% top-1 agreement, 0.05
NLL-increase and 100 prediction minimum generalization requirements
are unchanged. Prefixes 2/4/8/12/16/24 are predecessor-gated. A full
held-out run needs a successful full diagnostic and reviewed resource
budgets. The integer tile probe cannot authorize expansion.
No QPU, coherent full-model, or generalization claim follows from
these single-window experiments. No successful V5.7 model is claimed
until actual execution verifies the gates.
